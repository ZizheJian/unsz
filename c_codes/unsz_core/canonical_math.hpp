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

    // 每个partition内的整数网格。多头反向构造生成预测序列、找参考点时，partition里的点换成这个网格上的整数坐标，RBF权重和预测仍用原坐标。
    // 网格间距是partition包围盒最长边除以(2^bits-1)，各维间距相同。每维的位数压缩时按partition的点数上限定，写进压缩文件头，解压时从文件头读：
    // 上限不超过partition_grid_small_point_num时每维10位（3维以内），一个点的坐标正好打包进一个32位整数，GPU靠它在每个SM上同时放更多partition。
    // 这个点数比A100、H100一个block的共享内存能放下的partition都大，所以GPU上的partition都用10位。
    // 上限更大时每维21位，坐标放进64位整数。10位对大partition太粗：Katrina一个slice只分1个partition（41.7万个点，包围盒很扁）时压缩文件大63%，21位和不用网格相同。
    // 格点之间的距离平方在CPU上用64位整数算，GPU上用10位格点算出的整数转成float，都是精确值，没有舍入
    constexpr uint32_t partition_grid_small_point_num=32768;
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
}
