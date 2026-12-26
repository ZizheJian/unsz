// 每个block负责128个点的全部层，先读进共享内存，再按另一种顺序写出，读写显存时相邻线程的地址都连着
#include "month_transpose.hpp"
#include <cuda_runtime.h>

static constexpr uint32_t tile_point_num=128;

template<bool restores>
static __global__ void month_transpose_kernel(const float*input,float*output,const uint32_t*order,size_t point_num,
    uint32_t slice_num)
{
    extern __shared__ float tile[];
    size_t point_begin=(size_t)blockIdx.x*tile_point_num;
    uint32_t tile_value_num=tile_point_num*slice_num;
    for(int pass=0;pass<2;pass++)
    {
        // 点优先的那一边：一个warp读写同一个点的相邻各层
        if((pass==0)!=restores)
        {
            for(uint32_t id=threadIdx.x;id<tile_value_num;id+=blockDim.x)
            {
                uint32_t slice_id=id%slice_num,tile_point_id=id/slice_num;
                size_t position=point_begin+tile_point_id;
                if(position>=point_num)
                    break;
                size_t address=(order?order[position]:position)*slice_num+slice_id;
                float&value=tile[slice_id*tile_point_num+tile_point_id];
                if(restores)
                    output[address]=value;
                else
                    value=input[address];
            }
        }
        else
            for(uint32_t slice_id=0;slice_id<slice_num;slice_id++)
                for(uint32_t tile_point_id=threadIdx.x;tile_point_id<tile_point_num;tile_point_id+=blockDim.x)
                {
                    size_t position=point_begin+tile_point_id;
                    if(position>=point_num)
                        break;
                    float&value=tile[slice_id*tile_point_num+tile_point_id];
                    if(restores)
                        value=input[slice_id*point_num+position];
                    else
                        output[slice_id*point_num+position]=value;
                }
        __syncthreads();
    }
}

template<bool restores>
void month_transpose(const float*input,float*output,const uint32_t*order,size_t point_num,uint32_t slice_num)
{
    uint32_t block_num=(uint32_t)((point_num+tile_point_num-1)/tile_point_num);
    month_transpose_kernel<restores><<<block_num,128,tile_point_num*slice_num*sizeof(float)>>>(input,output,order,
        point_num,slice_num);
}

template void month_transpose<false>(const float*,float*,const uint32_t*,size_t,uint32_t);
template void month_transpose<true>(const float*,float*,const uint32_t*,size_t,uint32_t);
