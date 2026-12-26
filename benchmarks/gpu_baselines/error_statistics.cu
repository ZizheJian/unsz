// 误差统计放在GPU上，省掉每个误差界把重建值下载回来的时间。只为检查结果，不计时
#include "error_statistics.hpp"
#include "codec.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

static __global__ void error_statistics_kernel(const float*original,const float*reconstructed,size_t value_num,
    double limit,float missing_value,float valid_minimum,error_statistics_c*results)
{
    size_t thread=(size_t)blockIdx.x*blockDim.x+threadIdx.x,thread_num=(size_t)gridDim.x*blockDim.x;
    size_t valid_num=0,exceeded_num=0;
    double squared_error=0,max_error=0;
    for(size_t id=thread;id<value_num;id+=thread_num)
    {
        float value=original[id];
        double error=fabs((double)value-reconstructed[id]);
        if(!isfinite(error))
            error=isfinite(value)?INFINITY:0;
        max_error=fmax(max_error,error);
        exceeded_num+=error>limit;
        if(isfinite(value)&&value!=missing_value&&value>=valid_minimum)
        {
            valid_num++;
            squared_error+=error*error;
        }
    }
    results[thread]={valid_num,exceeded_num,squared_error,max_error};
}

error_statistics_c compute_error_statistics(const float*original,const float*reconstructed,size_t value_num,
    double limit,float missing_value,float valid_minimum)
{
    constexpr unsigned block_num=1024,block_size=256;
    error_statistics_c*results=device_allocate<error_statistics_c>(block_num*block_size);
    error_statistics_kernel<<<block_num,block_size>>>(original,reconstructed,value_num,limit,missing_value,
        valid_minimum,results);
    std::vector<error_statistics_c> host(block_num*block_size);
    size_t byte_num=host.size()*sizeof(error_statistics_c);
    check_cuda(cudaMemcpy(host.data(),results,byte_num,cudaMemcpyDeviceToHost),"误差统计");
    cudaFree(results);
    error_statistics_c total;
    for(const error_statistics_c&part:host)
    {
        total.valid_num+=part.valid_num;
        total.exceeded_num+=part.exceeded_num;
        total.squared_error+=part.squared_error;
        total.max_error=std::max(total.max_error,part.max_error);
    }
    return total;
}
