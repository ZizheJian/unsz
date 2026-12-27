// CPU和GPU共用的浮点计算。整个程序都不用FMA：CPU用-ffp-contract=off编译，GPU用-fmad=false编译，代码里也不显式调用fma，
// 所以a*b+c总是先把a*b舍入、再加c、再舍入，两边每一步运算都相同，结果逐位相同。
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>

#ifdef __CUDACC__
#define UNSZ_HOST_DEVICE __host__ __device__
#else
#define UNSZ_HOST_DEVICE
#endif

namespace unsz
{
    // 两点距离平方，按维度依次累加
    template<typename T>
    UNSZ_HOST_DEVICE inline T canonical_squared_distance(const T*coord1,const T*coord2,uint32_t dim)
    {
        T dist=0;
        for(uint32_t d=0;d<dim;d++)
        {
            T difference=coord1[d]-coord2[d];
            dist+=difference*difference;
        }
        return dist;
    }

    // 由一个64位整数算出另一个看起来随机的64位整数（splitmix64），相邻的输入给出互不相关的输出
    UNSZ_HOST_DEVICE inline uint64_t mix_random_bits(uint64_t value)
    {
        value+=0x9e3779b97f4a7c15ull;
        value=(value^(value>>30))*0xbf58476d1ce4e5b9ull;
        value=(value^(value>>27))*0x94d049bb133111ebull;
        return value^(value>>31);
    }

    // 从位置[0,position_num)里均匀地随机抽selected_num个（不超过position_num），返回第index个，按位置从小到大：
    // 位置平均分成selected_num段，每段随机取一个。每段的随机数只由种子和段号算出，各段互不依赖，CPU和GPU结果相同
    UNSZ_HOST_DEVICE inline uint64_t stratified_position(uint64_t index,uint64_t position_num,uint64_t selected_num,
        uint64_t seed)
    {
        uint64_t begin=index*position_num/selected_num,end=(index+1)*position_num/selected_num;
        // 把64位随机数均匀地变成[0,end-begin)里的整数
        return begin+(uint64_t)(((unsigned __int128)mix_random_bits(seed^mix_random_bits(index))*(end-begin))>>64);
    }

    // 点到包围盒的距离平方。包围盒的边界就是盒内某些点的坐标，每一步舍入都是单调的，所以算出的值不会大于盒内任何一点算出的距离，剪枝是安全的。
    template<typename T>
    UNSZ_HOST_DEVICE inline T canonical_squared_distance_to_block(const T*coord,const T*min_coord,const T*max_coord,uint32_t dim)
    {
        T dist=0;
        for(uint32_t d=0;d<dim;d++)
        {
            T difference=0;
            if(coord[d]<min_coord[d])
                difference=coord[d]-min_coord[d];
            else if(coord[d]>max_coord[d])
                difference=coord[d]-max_coord[d];
            dist+=difference*difference;
        }
        return dist;
    }

    // 反向构造挑下一个预测目标时的两条规则，CPU和GPU相同。
    // 反向层号=引用这个点的点里最大的层号加1，没有点引用的是0层（最后压缩的点都是0层），所以DAG深度=最大层号+1。
    // 层号只用来比较，超过255时记成255。按候选点到最近已压缩点的距离挑点时，规则网格上常有许多距离完全相等，
    // 平局时一个接一个地沿网格线走，每个点都参考前一个点，链很长（TAPS有3.5万层），所以挑点时要看层号。
    // 层号门槛：层号到了门槛的候选排在没到的后面，都到了门槛时挑层号最小的。它不是深度的上限：
    // 一片区域的点都到了门槛以后，层号仍要往上加，最后每个partition平均约50层
    constexpr uint32_t reverse_construction_layer_threshold=15;
    UNSZ_HOST_DEVICE inline uint32_t reverse_construction_layer_key(uint8_t layer)
    {
        return layer>=reverse_construction_layer_threshold?layer:0u;
    }

    // 没到门槛时，分数乘(16+层号)，层号高的候选要近一些才会被挑中，一开始就不让层号长得太快。
    // 没有深度轴的82个field、每个partition最多4096个点，和门槛31、分数不看层号相比：平均层数从67降到48，
    // 同PSNR下文件在REL 1e-2、1e-3、1e-4时平均小1.4%、0.7%、0.1%
    UNSZ_HOST_DEVICE inline uint32_t reverse_construction_layer_weight(uint8_t layer)
    {
        return 16u+layer;
    }

    // 分数是候选点到最近已压缩点的距离平方乘层号的系数，小的优先。距离平方是格点上的整数，乘积用64位整数算，没有舍入
    UNSZ_HOST_DEVICE inline uint64_t reverse_construction_score(double squared_distance,uint8_t layer)
    {
        // 21位网格上距离平方最大约1.3e13，乘271以后仍小于2^64；没有别的已压缩点时距离是无穷大
        if(!(squared_distance<1e16))
            return UINT64_MAX;
        return (uint64_t)squared_distance*reverse_construction_layer_weight(layer);
    }

    // 每个partition内的整数网格。反向构造生成预测序列、找参考点时，partition里的点换成这个网格上的整数坐标，
    // RBF权重和预测仍用原坐标。
    // 网格间距是partition包围盒最长边除以(2^bits-1)，各维间距相同。每维的位数压缩时按partition的点数上限定，写进压缩文件头，解压时从文件头读：
    // 上限不超过partition_grid_small_point_num时每维10位（3维以内），一个点的坐标正好打包进一个32位整数，GPU靠它在每个SM上同时放更多partition。
    // 这个点数是在LES和Katrina上测的：同样的划分下，每个partition最多4096、8192个点时10位和21位相差不到0.7%，16384个点时LES的10位大3.4%，32768个点时大9.3%。
    // GPU上现在每个partition最多4096个点，用10位。
    // 上限更大时每维21位，坐标放进64位整数。10位对大partition太粗：Katrina一个slice只分1个partition（41.7万个点，包围盒很扁）时压缩文件大63%，21位和不用网格相同。
    // 格点之间的距离平方在CPU上用64位整数算，GPU上用10位格点算出的整数转成float，都是精确值，没有舍入
    constexpr uint32_t partition_grid_small_point_num=8192;
    UNSZ_HOST_DEVICE inline uint32_t partition_grid_small_bits(uint32_t dim){return dim<=3?10:32/dim;}
    UNSZ_HOST_DEVICE inline uint32_t partition_grid_bits(uint32_t dim,uint64_t partition_point_limit)
    {
        if(partition_point_limit<=partition_grid_small_point_num)
            return partition_grid_small_bits(dim);
        return dim<=3?21:63/dim;
    }

    UNSZ_HOST_DEVICE inline double partition_grid_spacing(const float*lower,const float*upper,uint32_t dim,uint32_t bits)
    {
        double extent=0;
        for(uint32_t d=0;d<dim;d++)
        {
            double length=(double)upper[d]-(double)lower[d];
            extent=length>extent?length:extent;
        }
        return extent>0?extent/(double)((1u<<bits)-1):1;
    }

    // 坐标到包围盒最小角有几格，四舍五入到整数
    UNSZ_HOST_DEVICE inline uint32_t partition_grid_cell(float value,float lower,double spacing,uint32_t bits)
    {
        double cell=rint(((double)value-(double)lower)/spacing),maximum=(double)((1u<<bits)-1);
        return (uint32_t)(cell<0?0:(cell>maximum?maximum:cell));
    }

    // canonical_expf用的表：第i项是2^(i/32)的double位模式减去i<<47
#define UNSZ_CANONICAL_EXPF_TABLE {0x3ff0000000000000ull,0x3fefd9b0d3158574ull,0x3fefb5586cf9890full,0x3fef9301d0125b51ull,0x3fef72b83c7d517bull,0x3fef54873168b9aaull,0x3fef387a6e756238ull,0x3fef1e9df51fdee1ull,0x3fef06fe0a31b715ull,0x3feef1a7373aa9cbull,0x3feedea64c123422ull,0x3feece086061892dull,0x3feebfdad5362a27ull,0x3feeb42b569d4f82ull,0x3feeab07dd485429ull,0x3feea47eb03a5585ull,0x3feea09e667f3bcdull,0x3fee9f75e8ec5f74ull,0x3feea11473eb0187ull,0x3feea589994cce13ull,0x3feeace5422aa0dbull,0x3feeb737b0cdc5e5ull,0x3feec49182a3f090ull,0x3feed503b23e255dull,0x3feee89f995ad3adull,0x3feeff76f2fb5e47ull,0x3fef199bdd85529cull,0x3fef3720dcef9069ull,0x3fef5818dcfba487ull,0x3fef7c97337b9b5full,0x3fefa4afa2a490daull,0x3fefd0765b6e4540ull}
    inline constexpr uint64_t canonical_expf_host_table[32]=UNSZ_CANONICAL_EXPF_TABLE;
#ifdef __CUDACC__
    static __constant__ uint64_t canonical_expf_device_table[32]=UNSZ_CANONICAL_EXPF_TABLE;
#endif
#undef UNSZ_CANONICAL_EXPF_TABLE

    UNSZ_HOST_DEVICE inline uint32_t float_to_bits(float value){uint32_t bits;memcpy(&bits,&value,sizeof(bits));return bits;}
    UNSZ_HOST_DEVICE inline uint64_t double_to_bits(double value){uint64_t bits;memcpy(&bits,&value,sizeof(bits));return bits;}
    UNSZ_HOST_DEVICE inline double bits_to_double(uint64_t bits){double value;memcpy(&value,&bits,sizeof(value));return value;}

    // 指数函数。系统库的expf和CUDA的expf在一部分输入上最后一位不同，所以两边都用这个版本。
    // 算法和glibc的expf相同：x/ln2=k/32+r，exp(x)=2^(k/32)·2^(r/32)，2^(k/32)查表，2^(r/32)用三次多项式在double里算，最后舍入成float。
    UNSZ_HOST_DEVICE inline float canonical_expf(float x)
    {
#ifdef __CUDA_ARCH__
        const uint64_t*table=canonical_expf_device_table;
#else
        const uint64_t*table=canonical_expf_host_table;
#endif
        const double inv_ln2_n=0x1.71547652b82fep+0*32,shift=0x1.8p+52;
        const double c0=0x1.c6af84b912394p-5/32/32/32,c1=0x1.ebfce50fac4f3p-3/32/32,c2=0x1.62e42ff0c52d6p-1/32;
        uint32_t abstop=(float_to_bits(x)>>20)&0x7ff;
        if(abstop>=(float_to_bits(88.0f)>>20))
        {
            if(float_to_bits(x)==float_to_bits(-INFINITY))
                return 0.0f;
            if(abstop>=(float_to_bits(INFINITY)>>20))
                return x+x;
            if(x>0x1.62e42ep6f)
                return INFINITY;
            if(x<-0x1.9fe368p6f)
                return 0.0f;
        }
        double z=inv_ln2_n*(double)x;
        double kd=z+shift;
        uint64_t ki=double_to_bits(kd);
        kd-=shift;
        double r=z-kd;
        double s=bits_to_double(table[ki%32]+(ki<<47));
        double p=c0*r+c1;
        double r2=r*r;
        double y=c2*r+1.0;
        y=p*r2+y;
        return (float)(y*s);
    }

    // 参考点够数、有RBF权重时，把能用的参考点累加起来预测数值。有的参考点可能不能用：标签不同，或者没有残差。
    // 全部能用时就是加权和。否则只用能用的参考点里权重为正的，把权重按比例放大到合计为1，预测值不会超出这些参考点的值；
    // 没有这样的参考点时用最近的能用的参考点
    template<typename T_calc>
    struct usable_reference_sum_c
    {
        T_calc weighted_sum=0,positive_weighted_sum=0,positive_weight_sum=0;

        UNSZ_HOST_DEVICE inline void add(T_calc weight,T_calc value)
        {
            T_calc product=weight*value;
            weighted_sum+=product;
            if(weight>0)
            {
                positive_weighted_sum+=product;
                positive_weight_sum+=weight;
            }
        }
        template<typename T_data>
        UNSZ_HOST_DEVICE inline T_data predict(bool all_usable,T_data nearest_value) const
        {
            if(!all_usable&&!(positive_weight_sum>0))
                return nearest_value;
            T_calc prediction=all_usable?weighted_sum:positive_weighted_sum/positive_weight_sum;
            return prediction-prediction==0?(T_data)prediction:nearest_value;
        }
    };
}
