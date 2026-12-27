// 测先按空间排序再压缩时，压缩器以外要多花的时间：
// 算出Morton顺序（每套网格一次），压缩前按这个顺序重排数据，解压后放回原来的顺序（每次压缩、解压都要做）
#include "month_transpose.hpp"
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/sort.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

constexpr int block_size=256;

__global__ void morton_kernel(const float*coordinates,uint64_t*keys,uint32_t*order,uint32_t point_num,int dim_num,
    float3 lower,float extent)
{
    uint32_t point_id=blockIdx.x*block_size+threadIdx.x;
    if(point_id>=point_num)
        return;
    const float bounds[3]={lower.x,lower.y,lower.z};
    uint64_t key=0;
    for(int dim_id=0;dim_id<dim_num;dim_id++)
    {
        double position=(double)(coordinates[(size_t)point_id*dim_num+dim_id]-bounds[dim_id])/extent;
        uint64_t cell=(uint64_t)(position*((1<<21)-1));
        for(int bit=0;bit<21;bit++)
            key|=(cell>>bit&1)<<(bit*dim_num+dim_id);
    }
    keys[point_id]=key;
    order[point_id]=point_id;
}

// 每个线程负责一个点的全部slice。restores为真时方向相反：把重建值放回原来的顺序
// order为空表示不排序，只把同一个点的各slice排到一起
template<bool restores>
__global__ void reorder_kernel(const float*input,float*output,const uint32_t*order,uint32_t point_num,uint32_t slice_num,
    bool point_first)
{
    uint32_t position=blockIdx.x*block_size+threadIdx.x;
    if(position>=point_num)
        return;
    size_t point_id=order?order[position]:position;
    for(size_t slice_id=0;slice_id<slice_num;slice_id++)
    {
        size_t original=slice_id*point_num+point_id;
        size_t reordered=point_first?(size_t)position*slice_num+slice_id:slice_id*point_num+position;
        if(restores)
            output[original]=input[reordered];
        else
            output[reordered]=input[original];
    }
}

// 和上面的结果相同，每个block负责128个点、最多80个slice，先读进共享内存再写出，读写显存时相邻线程的地址都连着
constexpr uint32_t tile_point_num=128,tile_slice_num=80;
template<bool restores>
__global__ void tiled_reorder_kernel(const float*input,float*output,const uint32_t*order,uint32_t point_num,
    uint32_t slice_num,uint32_t slice_begin,uint32_t slice_count)
{
    extern __shared__ float tile[];
    size_t point_begin=(size_t)blockIdx.x*tile_point_num;
    for(int pass=0;pass<2;pass++)
    {
        // 每个slice的点挨在一起的那一边
        if((pass==0)!=restores)
        {
            size_t position=point_begin+threadIdx.x;
            if(position<point_num)
                for(uint32_t id=0;id<slice_count;id++)
                {
                    size_t address=(size_t)(slice_begin+id)*point_num+(order?order[position]:position);
                    float&value=tile[threadIdx.x*slice_count+id];
                    if(restores)
                        output[address]=value;
                    else
                        value=input[address];
                }
        }
        // 同一个点的各slice挨在一起的那一边
        else
            for(uint32_t id=threadIdx.x;id<tile_point_num*slice_count;id+=blockDim.x)
            {
                size_t position=point_begin+id/slice_count;
                if(position>=point_num)
                    break;
                size_t address=position*slice_num+slice_begin+id%slice_count;
                if(restores)
                    tile[id]=input[address];
                else
                    output[address]=tile[id];
            }
        __syncthreads();
    }
}

template<bool restores>
void tiled_reorder(const float*input,float*output,const uint32_t*order,uint32_t point_num,uint32_t slice_num)
{
    for(uint32_t begin=0;begin<slice_num;begin+=tile_slice_num)
    {
        uint32_t count=min(tile_slice_num,slice_num-begin);
        tiled_reorder_kernel<restores><<<(point_num+tile_point_num-1)/tile_point_num,tile_point_num,
            tile_point_num*count*sizeof(float)>>>(input,output,order,point_num,slice_num,begin,count);
    }
}

// 逐个slice重排
template<bool restores>
void slice_reorder(const float*input,float*output,const uint32_t*order,uint32_t point_num,uint32_t slice_num)
{
    for(size_t slice_id=0;slice_id<slice_num;slice_id++)
        reorder_kernel<restores><<<(point_num+block_size-1)/block_size,block_size>>>(input+slice_id*point_num,
            output+slice_id*point_num,order,point_num,1,false);
}

// 坐标交错存放，取第id个点的某一维
struct coordinate_access_c
{
    const float*data;
    int dim_num;

    __host__ __device__ float operator()(size_t id) const{return data[id*dim_num];}
};

static double median_time(const function<void()>&run)
{
    vector<double> times;
    for(int run_id=0;run_id<12;run_id++)
    {
        cudaDeviceSynchronize();
        auto begin=chrono::steady_clock::now();
        run();
        cudaDeviceSynchronize();
        if(run_id>=3)
            times.push_back(chrono::duration<double>(chrono::steady_clock::now()-begin).count());
    }
    sort(times.begin(),times.end());
    return times[times.size()/2];
}

// 用法：gpu_reorder <coords.dat> <点数> <slice数>
int main(int argc,char**argv)
{
    if(argc!=4)
        return 1;
    uint32_t point_num=stoul(argv[2]),slice_num=stoul(argv[3]),block_num=(point_num+block_size-1)/block_size;
    ifstream file(argv[1],ios::binary|ios::ate);
    vector<float> host_coordinates((size_t)file.tellg()/sizeof(float));
    file.seekg(0);
    file.read((char*)host_coordinates.data(),host_coordinates.size()*sizeof(float));
    int dim_num=host_coordinates.size()/point_num;
    thrust::device_vector<float> coordinates(host_coordinates.begin(),host_coordinates.end());
    thrust::device_vector<uint64_t> keys(point_num);
    thrust::device_vector<uint32_t> order(point_num);
    size_t value_num=(size_t)point_num*slice_num;
    thrust::device_vector<float> input(value_num),reordered(value_num),restored(value_num);
    for(size_t begin=0;begin<value_num;begin+=point_num)
        cudaMemcpy(input.data().get()+begin,host_coordinates.data(),point_num*sizeof(float),cudaMemcpyHostToDevice);
    double order_time=median_time([&]
    {
        float3 lower{0,0,0};
        float extent=0;
        for(int dim_id=0;dim_id<dim_num;dim_id++)
        {
            coordinate_access_c access{coordinates.data().get()+dim_id,dim_num};
            auto values=thrust::make_transform_iterator(thrust::counting_iterator<size_t>(0),access);
            auto range=thrust::minmax_element(thrust::device,values,values+point_num);
            float ends[2]={host_coordinates[(range.first-values)*dim_num+dim_id],
                host_coordinates[(range.second-values)*dim_num+dim_id]};
            (dim_id==0?lower.x:dim_id==1?lower.y:lower.z)=ends[0];
            extent=max(extent,ends[1]-ends[0]);
        }
        morton_kernel<<<block_num,block_size>>>(coordinates.data().get(),keys.data().get(),order.data().get(),point_num,
            dim_num,lower,extent);
        thrust::sort_by_key(thrust::device,keys.begin(),keys.end(),order.begin());
    });
    printf("REORDER points=%u slices=%u order_time=%.9g",point_num,slice_num,order_time);
    for(bool point_first:{false,true})
        for(bool sorts:{false,true})
        {
            // 顺序不变、形状也不变时不用重排
            if(!sorts&&(!point_first||slice_num==1)||point_first&&slice_num==1)
                continue;
            const uint32_t*used_order=sorts?order.data().get():nullptr;
            double gather_time=median_time([&]{reorder_kernel<false><<<block_num,block_size>>>(input.data().get(),
                reordered.data().get(),used_order,point_num,slice_num,point_first);});
            double restore_time=median_time([&]{reorder_kernel<true><<<block_num,block_size>>>(reordered.data().get(),
                restored.data().get(),used_order,point_num,slice_num,point_first);});
            bool same=thrust::equal(thrust::device,input.begin(),input.end(),restored.begin());
            // 另一种写法结果相同，两个方向各取快的，不让对手因为重排写得慢而吃亏
            if(slice_num>1)
            {
                auto gather=point_first?tiled_reorder<false>:slice_reorder<false>;
                auto restore=point_first?tiled_reorder<true>:slice_reorder<true>;
                thrust::device_vector<float> expected=reordered;
                gather_time=min(gather_time,median_time([&]{gather(input.data().get(),reordered.data().get(),used_order,
                    point_num,slice_num);}));
                restore_time=min(restore_time,median_time([&]{restore(reordered.data().get(),restored.data().get(),
                    used_order,point_num,slice_num);}));
                same&=thrust::equal(thrust::device,expected.begin(),expected.end(),reordered.begin())&&
                    thrust::equal(thrust::device,input.begin(),input.end(),restored.begin());
            }
            string name=string(point_first?"point_first":"slice_first")+(sorts?"_morton":"_file");
            printf(" %s_gather_time=%.9g %s_restore_time=%.9g %s_restored=%d",name.c_str(),gather_time,name.c_str(),
                restore_time,name.c_str(),same);
        }
    // 从原始文件的顺序（同一个点的各层挨在一起）改成每层的点挨在一起，再改回去。共享内存放得下时才测
    if(slice_num>1&&slice_num<=90)
        for(bool sorts:{false,true})
        {
            const uint32_t*used_order=sorts?order.data().get():nullptr;
            double gather_time=median_time([&]{month_transpose<false>(input.data().get(),reordered.data().get(),
                used_order,point_num,slice_num);});
            double restore_time=median_time([&]{month_transpose<true>(reordered.data().get(),restored.data().get(),
                used_order,point_num,slice_num);});
            bool same=thrust::equal(thrust::device,input.begin(),input.end(),restored.begin());
            const char*name=sorts?"month_morton":"month_file";
            printf(" %s_gather_time=%.9g %s_restore_time=%.9g %s_restored=%d",name,gather_time,name,restore_time,name,
                same);
        }
    printf("\n");
}
