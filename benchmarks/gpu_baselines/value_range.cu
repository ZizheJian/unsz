// 在GPU上求一个数组里有效值的最小值和最大值，用来把相对误差界换成绝对误差界。
// 大数组时速度到了读显存的上限（A100 40GB上约1450GB/s）
#include "value_range.hpp"
#include "codec.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

static constexpr uint32_t chunk_value_num=4096;//一个warp一次处理这么多个数

// 换成大小次序不变的无符号整数，这样能用原子操作取最小、最大
static __device__ inline uint32_t ordered_bits(float value)
{
    uint32_t bits=__float_as_uint(value);
    return bits>>31?~bits:bits|0x80000000u;
}

static float from_ordered_bits(uint32_t ordered)
{
    uint32_t bits=ordered>>31?ordered&0x7fffffffu:~ordered;
    float value;
    memcpy(&value,&bits,sizeof(value));
    return value;
}

static __global__ void value_range_kernel(const float*values,size_t value_num,float missing_value,float valid_minimum,
    uint32_t*result)
{
    constexpr uint32_t load_ahead_num=4;//每个线程一次先读好4组、每组4个数，等显存的时间叠在一起
    uint32_t lane=threadIdx.x&31,block_warp_num=blockDim.x>>5;
    size_t warp=(size_t)blockIdx.x*block_warp_num+(threadIdx.x>>5),warp_num=(size_t)gridDim.x*block_warp_num;
    float minimum=INFINITY,maximum=-INFINITY;
    auto visit=[&](float value)
    {
        bool is_valid=value>=valid_minimum&&value<INFINITY&&value!=missing_value;
        minimum=is_valid?fminf(minimum,value):minimum;
        maximum=is_valid?fmaxf(maximum,value):maximum;
    };
    for(size_t begin=warp*chunk_value_num;begin<value_num;begin+=warp_num*chunk_value_num)
        if(begin+chunk_value_num<=value_num)
        {
            const float4*groups=(const float4*)(values+begin)+lane;
            for(uint32_t first=0;first<chunk_value_num/128;first+=load_ahead_num)
            {
                float4 loaded[load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<load_ahead_num;ahead++)
                    loaded[ahead]=groups[(first+ahead)*32];
#pragma unroll
                for(uint32_t ahead=0;ahead<load_ahead_num;ahead++)
                {
                    visit(loaded[ahead].x);
                    visit(loaded[ahead].y);
                    visit(loaded[ahead].z);
                    visit(loaded[ahead].w);
                }
            }
        }
        else
            for(size_t id=begin+lane;id<value_num;id+=32)
                visit(values[id]);
    for(uint32_t offset=16;offset>0;offset>>=1)
    {
        minimum=fminf(minimum,__shfl_down_sync(0xffffffffu,minimum,offset));
        maximum=fmaxf(maximum,__shfl_down_sync(0xffffffffu,maximum,offset));
    }
    if(lane==0)
    {
        atomicMin(result,ordered_bits(minimum));
        atomicMax(result+1,ordered_bits(maximum));
    }
}

value_range_c::value_range_c(){result=device_allocate<uint32_t>(2);}

value_range_c::~value_range_c(){cudaFree(result);}

void value_range_c::run(const float*values,size_t value_num,float missing_value,float valid_minimum)
{
    uint32_t host[2]={0xffffffffu,0};
    check_cuda(cudaMemcpy(result,host,sizeof(host),cudaMemcpyHostToDevice),"求值域");
    size_t chunk_num=(value_num+chunk_value_num-1)/chunk_value_num;
    value_range_kernel<<<(unsigned)std::min<size_t>(432,(chunk_num+7)/8),256>>>(values,value_num,missing_value,
        valid_minimum,result);
    check_cuda(cudaMemcpy(host,result,sizeof(host),cudaMemcpyDeviceToHost),"求值域");
    minimum=from_ordered_bits(host[0]);
    maximum=from_ordered_bits(host[1]);
}
