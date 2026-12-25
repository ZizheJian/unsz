// 在GPU上求一个数组里有效值的最小值和最大值，用来把相对误差界换成绝对误差界。写法和UNSZ的标签统计kernel相同
#include "value_range.hpp"
#include "codec.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

static __global__ void value_range_kernel(const float*values,size_t value_num,float missing_value,float valid_minimum,
    float*results)
{
    uint32_t lane=threadIdx.x&31,block_warp_num=blockDim.x>>5;
    size_t warp=(size_t)blockIdx.x*block_warp_num+(threadIdx.x>>5),warp_num=(size_t)gridDim.x*block_warp_num;
    float minimum=INFINITY,maximum=-INFINITY;
    constexpr size_t chunk_value_num=1024;
    for(size_t begin=warp*chunk_value_num;begin<value_num;begin+=warp_num*chunk_value_num)
        for(size_t id=begin+lane;id<begin+chunk_value_num&&id<value_num;id+=32)
        {
            float value=values[id];
            if(!isfinite(value)||value==missing_value||value<valid_minimum)
                continue;
            minimum=value<minimum?value:minimum;
            maximum=value>maximum?value:maximum;
        }
    for(uint32_t offset=16;offset>0;offset>>=1)
    {
        minimum=fminf(minimum,__shfl_down_sync(0xffffffffu,minimum,offset));
        maximum=fmaxf(maximum,__shfl_down_sync(0xffffffffu,maximum,offset));
    }
    if(lane==0)
    {
        results[warp*2]=minimum;
        results[warp*2+1]=maximum;
    }
}

value_range_c::value_range_c(){results=device_allocate<float>(block_num*8*2);}

value_range_c::~value_range_c(){cudaFree(results);}

void value_range_c::run(const float*values,size_t value_num,float missing_value,float valid_minimum)
{
    value_range_kernel<<<block_num,256>>>(values,value_num,missing_value,valid_minimum,results);
    std::vector<float> host(block_num*8*2);
    check_cuda(cudaMemcpy(host.data(),results,host.size()*sizeof(float),cudaMemcpyDeviceToHost),"求值域");
    minimum=INFINITY;
    maximum=-INFINITY;
    for(size_t warp=0;warp<host.size()/2;warp++)
    {
        minimum=std::min(minimum,host[warp*2]);
        maximum=std::max(maximum,host[warp*2+1]);
    }
}
