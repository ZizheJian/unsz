// 单slice空间预测的GPU预处理、压缩和解压。预处理先在GPU上逐层切分得到partition，切分规则和CPU上的build_partitions相同。
// 然后一个kernel做完每个partition内部的全部步骤，一个thread block处理一个partition，见scan_preprocessing_kernel。
// 生成预测序列和找参考点时，每个partition的点换成它自己的整数网格坐标（见canonical_math.hpp），RBF权重仍用原坐标。
// 距离用canonical_math.hpp里两边共用的函数，编译时用-fmad=false不让编译器合并乘加，所以结果和CPU版本逐位相同。
// 压缩和解压各用一个kernel，见rice_compress_kernel和rice_decompress_kernel。
// 用Huffman编码时GPU统计频次、CPU建树、GPU写码字，结果和CPU版本逐字节相同。
#include "spatial_preprocessing_gpu.hpp"
#include "../huffman.hpp"
#include "../unsz_core/rice_codec.hpp"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace std;

namespace unsz
{
    namespace
    {
        constexpr uint32_t max_dim=4;
        constexpr uint32_t max_query_num=16;//候选点和参考点都来自同一次搜索，最多搜索这么多个点
        constexpr unsigned full_warp_mask=0xffffffffu;
        constexpr uint32_t search_stack_capacity=64;

        void check_cuda(cudaError_t error,const char*operation)
        {
            if(error!=cudaSuccess)
                throw runtime_error(string(operation)+"失败："+cudaGetErrorString(error));
        }

        // 这个线程里主机和GPU之间传输累计用的纳秒数，以及正在进行的传输嵌套了几层，见头文件里的gpu_transfer_scope_c
        thread_local uint64_t transfer_nanoseconds=0;
        thread_local uint32_t transfer_depth=0;

        // 计时用的时钟，和unsz.hpp里的timing_now相同：减去这个线程到现在为止的传输时间
        chrono::steady_clock::time_point gpu_timing_now(){return chrono::steady_clock::now()-chrono::nanoseconds(transfer_nanoseconds);}

        // 主机和GPU之间的拷贝，算进时间。原始数据、压缩文件和解压结果的拷贝不计时，由调用者放在gpu_transfer_scope_c里。
        // 从普通内存上传时，cudaMemcpy在最后一段还没传完时就会返回，所以再等一下
        void copy_between_host_and_device(void*destination,const void*source,size_t byte_num,cudaMemcpyKind kind,const char*operation)
        {
            check_cuda(cudaMemcpy(destination,source,byte_num,kind),operation);
            if(kind==cudaMemcpyHostToDevice)
                check_cuda(cudaDeviceSynchronize(),operation);
        }

        template<typename T>
        class device_buffer_c
        {
            public:
                T*data=nullptr;
                size_t size=0;
                bool owns_memory=true;

                // data是别的缓冲区里的一段，不由这里释放
                device_buffer_c(T*data,size_t size)
                {
                    this->data=data;
                    this->size=size;
                    this->owns_memory=false;
                }
                device_buffer_c(size_t size)
                {
                    this->size=size;
                    if(size>0)
                        check_cuda(cudaMalloc(&data,size*sizeof(T)),"cudaMalloc");
                }
                ~device_buffer_c()
                {
                    if(data&&owns_memory)
                        cudaFree(data);
                }
                device_buffer_c(const device_buffer_c&)=delete;
                device_buffer_c&operator=(const device_buffer_c&)=delete;
                void upload(const vector<T>&host)
                {
                    if(size>0)
                        copy_between_host_and_device(data,host.data(),size*sizeof(T),cudaMemcpyHostToDevice,"cudaMemcpy上传");
                }
                void download(vector<T>&host)
                {
                    host.resize(size);
                    if(size>0)
                        copy_between_host_and_device(host.data(),data,size*sizeof(T),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
                }
        };

        // 从GPU往CPU下载：两块锁页中转区轮流用，GPU往一块里传的同时，CPU线程把另一块分到各段的目标数组里。
        // 现开一整块锁页内存要1秒多，直接下载到普通内存只有5 GB/s左右，这样两头都省
        class staged_downloader_c
        {
            public:
                static constexpr size_t chunk_byte_num=(size_t)32<<20;
                char*stages[2]={nullptr,nullptr};
                cudaEvent_t stage_ready[2]={nullptr,nullptr};
                cudaStream_t stream=nullptr;
                uint32_t thread_num=1;

                staged_downloader_c(uint32_t thread_num)
                {
                    this->thread_num=max(thread_num,1u);
                    for(uint32_t stage_id=0;stage_id<2;stage_id++)
                    {
                        check_cuda(cudaMallocHost(&stages[stage_id],chunk_byte_num),"cudaMallocHost");
                        check_cuda(cudaEventCreateWithFlags(&stage_ready[stage_id],cudaEventDisableTiming),"cudaEventCreate");
                    }
                    check_cuda(cudaStreamCreate(&stream),"cudaStreamCreate");
                }
                ~staged_downloader_c()
                {
                    for(uint32_t stage_id=0;stage_id<2;stage_id++)
                    {
                        if(stages[stage_id])
                            cudaFreeHost(stages[stage_id]);
                        if(stage_ready[stage_id])
                            cudaEventDestroy(stage_ready[stage_id]);
                    }
                    if(stream)
                        cudaStreamDestroy(stream);
                }
                staged_downloader_c(const staged_downloader_c&)=delete;
                staged_downloader_c&operator=(const staged_downloader_c&)=delete;

                // device_data按offsets分成若干段，第s段拷到destinations[s]。destinations为空时不下载
                template<typename T>
                void download(const T*device_data,const vector<uint64_t>&offsets,const vector<T*>&destinations)
                {
                    if(destinations.empty())
                        return;
                    if(destinations.size()+1!=offsets.size())
                        throw runtime_error("下载目标的段数和偏移数组不一致");
                    uint64_t total_num=offsets.back(),chunk_element_num=chunk_byte_num/sizeof(T);
                    uint64_t chunk_num=(total_num+chunk_element_num-1)/chunk_element_num;
                    auto start_chunk=[&](uint64_t chunk_id)
                    {
                        uint64_t begin=chunk_id*chunk_element_num,num=min(chunk_element_num,total_num-begin);
                        check_cuda(cudaMemcpyAsync(stages[chunk_id%2],device_data+begin,num*sizeof(T),cudaMemcpyDeviceToHost,stream),"cudaMemcpyAsync下载");
                        check_cuda(cudaEventRecord(stage_ready[chunk_id%2],stream),"cudaEventRecord");
                    };
                    if(chunk_num>0)
                        start_chunk(0);
                    for(uint64_t chunk_id=0;chunk_id<chunk_num;chunk_id++)
                    {
                        if(chunk_id+1<chunk_num)
                            start_chunk(chunk_id+1);
                        check_cuda(cudaEventSynchronize(stage_ready[chunk_id%2]),"等待下载");
                        uint64_t chunk_begin=chunk_id*chunk_element_num,chunk_end=min(chunk_begin+chunk_element_num,total_num);
                        const T*staged=(const T*)stages[chunk_id%2];
                        // 这一块平均分给各线程，每个线程把自己那一份按段拷出去
                        #pragma omp parallel num_threads(thread_num)
                        {
                            uint64_t part_id=omp_get_thread_num(),part_num=omp_get_num_threads();
                            uint64_t position=chunk_begin+(chunk_end-chunk_begin)*part_id/part_num,part_end=chunk_begin+(chunk_end-chunk_begin)*(part_id+1)/part_num;
                            if(position<part_end)
                            {
                                uint64_t segment_id=upper_bound(offsets.begin(),offsets.end(),position)-offsets.begin()-1;
                                for(;position<part_end;segment_id++)
                                {
                                    uint64_t piece_end=min(part_end,offsets[segment_id+1]);
                                    if(piece_end>position)
                                        memcpy(destinations[segment_id]+(position-offsets[segment_id]),staged+(position-chunk_begin),(piece_end-position)*sizeof(T));
                                    position=max(position,piece_end);
                                }
                            }
                        }
                    }
                }
        };
    }

    // 每个partition内部的全部预处理在这一个kernel里做完：换成整数网格坐标、反向构造、RBF权重、
    // 换成预测顺序下标、按层排列。
    // 反向构造不走kd树。partition里的点先按空间位置排好，每32个点是一个盒子，记下包围盒。
    // 一个partition只有一百个左右的盒子，每次搜索由各个warp分着把所有盒子比一遍，只扫够近的盒子里的点。
    // 选点规则和CPU上的sort_targets_by_reverse_construction相同，结果逐位相同。
    // 主循环里不读全局内存：距离相等时要比点编号，而传进来的点在每个partition里按点编号从小到大排列，
    // 所以比它在partition里的序号就行，点编号最后统一换算。下面把点在共享内存里的下标叫位置，和序号区分
    namespace
    {
        // 每个partition用几个warp：在LES、TAPS和Ocean上测过1、2、4、8个，4个最快
        constexpr uint32_t scan_warp_num=4,scan_thread_num=scan_warp_num*32;
        // 序号和位置各用index_bits位：每个partition最多4096个点时用12位，最多8192个点时用13位
        constexpr uint32_t scan_small_index_bits=12,scan_max_index_bits=13;
        // 坐标只用低30位，最高位为1表示这个点已经标记为未压缩，或者这个盒子里没有已压缩点了
        constexpr uint32_t scan_removed=0x80000000u;
        constexpr uint32_t scan_no_bound=scan_removed-1;
        constexpr uint32_t scan_coordinate_bits=10,scan_coordinate_mask=(1u<<scan_coordinate_bits)-1;
        constexpr unsigned long long scan_no_key=UINT64_MAX;

        struct scan_arguments_c
        {
            uint32_t dim,candidate_num,reference_num,grid_bits;
            const uint64_t*point_offsets,*reference_offsets;
            const float*coords;//按点编号
            const int*original_ids;//按partition，每个partition里从小到大
            uint32_t*grid_coords;//只在kernel里暂存
            int*prediction_sequences;
            int*reference_ids;//预测顺序下标
            uint32_t weight_thread_num;//同时算权重的线程数，中间结果都放在共享内存里，见scan_weight_slot_num
            float squared_shape,nugget,tiny;
            float*weights;
            uint8_t*fallback_flags;
            int*original_to_prediction_order;
            uint16_t*level_order;
            uint32_t*level_offsets,*level_nums;
            uint16_t*level_references;
            float*level_weights;
            int*level_point_ids;
        };
        constexpr uint32_t scan_max_level_num=256;//和max_codec_level_num相同
        constexpr uint32_t scan_weight_reference_num=10;//只支持10个参考点
        // 算一个权重要的中间结果：下三角矩阵、两个右端向量、参考点坐标
        constexpr uint32_t scan_matrix_slot_num=scan_weight_reference_num*(scan_weight_reference_num+1)/2;
        constexpr uint32_t scan_weight_slot_num=scan_matrix_slot_num+5*scan_weight_reference_num;

        // 一个partition的点，按空间位置排列。每个点占9字节，每个盒子占9字节
        struct scan_view_c
        {
            uint32_t point_num,box_num;
            uint32_t*words;//网格坐标打包成一个32位整数，最高位见scan_removed
            // 从低位起：序号，最近的已压缩点的位置，最高位表示有没有记最近的已压缩点。
            // 序号和位置各12位时，中间还有7位放分数的随机系数；各13位时放不下，用到时再由点编号算
            uint32_t*infos;
            uint32_t*box_lower,*box_upper;//每个盒子的包围盒，格式同words
            uint8_t*layers;//反向层号
            uint8_t*box_point_nums;//每个盒子里还有几个已压缩点

            __device__ scan_view_c(uint32_t*shared_words,uint32_t point_num)
            {
                this->point_num=point_num;
                box_num=(point_num+31)/32;
                words=shared_words;
                infos=words+point_num;
                box_lower=infos+point_num;
                box_upper=box_lower+box_num;
                layers=(uint8_t*)(box_upper+box_num);
                box_point_nums=layers+point_num;
            }
        };

        // 开始时要按空间位置排序，排序的数组长度是不小于点数的2的幂
        UNSZ_HOST_DEVICE inline uint32_t scan_sort_size(uint32_t point_num)
        {
            uint32_t size=1;
            while(size<point_num)
                size*=2;
            return size;
        }
        UNSZ_HOST_DEVICE inline uint32_t scan_shared_byte_num(uint32_t point_num)
        {
            uint32_t box_num=(point_num+31)/32,byte_num=(point_num*2+box_num*2)*4+point_num+box_num;
            byte_num=(byte_num+7)/8*8;
            // 开始时的排序、后面算权重和按层排列也用这块内存，取最大的
            uint32_t sort_byte_num=scan_sort_size(point_num)*4,weight_byte_num=scan_weight_slot_num*4*32;
            uint32_t level_byte_num=(scan_max_level_num*4+point_num*3+7)/8*8;
            byte_num=byte_num>sort_byte_num?byte_num:sort_byte_num;
            byte_num=byte_num>weight_byte_num?byte_num:weight_byte_num;
            return byte_num>level_byte_num?byte_num:level_byte_num;
        }

        __device__ inline int scan_coordinate(uint32_t word,uint32_t d)
        {
            return (int)(word>>d*scan_coordinate_bits&scan_coordinate_mask);
        }

        // 不到3维时没用到的位都是0，不影响结果。距离平方小于2^22
        __device__ inline uint32_t scan_distance(uint32_t word1,uint32_t word2)
        {
            int x=scan_coordinate(word1,0)-scan_coordinate(word2,0);
            int y=scan_coordinate(word1,1)-scan_coordinate(word2,1);
            int z=scan_coordinate(word1,2)-scan_coordinate(word2,2);
            return (uint32_t)(x*x+y*y+z*z);
        }

        __device__ inline uint32_t scan_box_distance(uint32_t word,uint32_t lower,uint32_t upper)
        {
            uint32_t sum=0;
            #pragma unroll
            for(uint32_t d=0;d<3;d++)
            {
                int coordinate=scan_coordinate(word,d);
                int outside=max(max(scan_coordinate(lower,d)-coordinate,coordinate-scan_coordinate(upper,d)),0);
                sum+=(uint32_t)(outside*outside);
            }
            return sum;
        }

        // 比较用的键：高位到低位依次是距离平方、序号、位置
        template<uint32_t index_bits>
        struct scan_key_c
        {
            static constexpr uint32_t mask=(1u<<index_bits)-1;
            __device__ static unsigned long long make(const scan_view_c&view,uint32_t distance,uint32_t position)
            {
                uint32_t index=view.infos[position]&mask;
                return (unsigned long long)distance<<2*index_bits|index<<index_bits|position;
            }
            __device__ static uint32_t position(unsigned long long key){return (uint32_t)key&mask;}
            __device__ static uint32_t distance(unsigned long long key){return (uint32_t)(key>>2*index_bits);}
        };

        template<typename T>
        __device__ inline T warp_min(T value,uint32_t lane_num=32)
        {
            for(uint32_t offset=lane_num/2;offset>0;offset/=2)
            {
                T other=__shfl_xor_sync(full_warp_mask,value,offset);
                value=other<value?other:value;
            }
            return value;
        }

        // 一个warp比第first_box、first_box+box_step……个盒子，对每个离query_word不超过bound的盒子，
        // 用盒子里的点到query_word的距离平方调用visit(位置,距离平方)。
        // 已经标记的点和超出范围的位置，距离平方不小于scan_removed
        template<typename T_visit>
        __device__ inline void scan_near_boxes(const scan_view_c&view,uint32_t query_word,uint32_t bound,
            uint32_t first_box,uint32_t box_step,
            T_visit visit)
        {
            uint32_t lane=threadIdx.x&31;
            for(uint32_t begin=first_box;begin<view.box_num;begin+=32*box_step)
            {
                uint32_t box=begin+lane*box_step,lower=box<view.box_num?view.box_lower[box]:scan_removed;
                bool near=!(lower&scan_removed)&&scan_box_distance(query_word,lower,
                    view.box_upper[box<view.box_num?box:0])<=bound;
                uint32_t near_mask=__ballot_sync(full_warp_mask,near);
                while(near_mask!=0)
                {
                    uint32_t position=(begin+(__ffs(near_mask)-1)*box_step)*32+lane;
                    near_mask&=near_mask-1;
                    uint32_t word=position<view.point_num?view.words[position]:scan_removed;
                    visit(position,scan_distance(query_word,word)|(word&scan_removed));
                }
            }
        }

        // 一个warp从自己那几个盒子里找最近的nearest_num个点，从近到远，第j近的键在j号线程。
        // 只在距离上限太松、名单放不下时用
        template<uint32_t index_bits>
        __device__ uint32_t scan_nearest_warp(const scan_view_c&view,uint32_t query_word,uint32_t bound,
            uint32_t nearest_num,uint32_t warp_id,
            unsigned long long&list_key)
        {
            uint32_t lane=threadIdx.x&31,result_num=0;
            unsigned long long kth_key=(unsigned long long)(bound+1)<<2*index_bits,list=scan_no_key;
            scan_near_boxes(view,query_word,bound,warp_id,scan_warp_num,[&](uint32_t position,uint32_t distance)
            {
                unsigned long long key=distance<=bound?scan_key_c<index_bits>::make(view,distance,position):scan_no_key;
                uint32_t better_mask=__ballot_sync(full_warp_mask,key<kth_key);
                while(better_mask!=0)
                {
                    int source_lane=__ffs(better_mask)-1;
                    better_mask&=better_mask-1;
                    unsigned long long new_key=__shfl_sync(full_warp_mask,key,source_lane);
                    uint32_t rank=__popc(__ballot_sync(full_warp_mask,list<new_key));
                    if(rank>=nearest_num)
                        continue;
                    unsigned long long shifted_key=__shfl_up_sync(full_warp_mask,list,1);
                    list=lane==rank?new_key:lane>rank&&lane<nearest_num?shifted_key:list;
                    result_num=min(result_num+1,nearest_num);
                }
                if(result_num==nearest_num)
                    kth_key=__shfl_sync(full_warp_mask,list,nearest_num-1);
            });
            list_key=list;
            return result_num;
        }

        // 把10位坐标的各位隔两位放一个，三维交错起来就是Morton顺序
        __device__ inline uint32_t spread_bits(uint32_t value)
        {
            value=(value|value<<16)&0x030000ffu;
            value=(value|value<<8)&0x0300f00fu;
            value=(value|value<<4)&0x030c30c3u;
            return (value|value<<2)&0x09249249u;
        }

        // 一个block的全部线程对共享内存里的size个数做双调排序，从小到大。size是2的幂
        __device__ void sort_shared(uint32_t*values,uint32_t size)
        {
            for(uint32_t length=2;length<=size;length*=2)
                for(uint32_t distance=length/2;distance>0;distance/=2)
                {
                    for(uint32_t pair_id=threadIdx.x;pair_id<size/2;pair_id+=blockDim.x)
                    {
                        uint32_t first=pair_id/distance*2*distance+pair_id%distance,second;
                        // 每段第一轮和对称位置比，后面几轮和固定间隔的位置比，这样每段都是从小到大
                        if(distance==length/2)
                            second=first/length*length+length-1-first%length;
                        else
                            second=first+distance;
                        uint32_t smaller=min(values[first],values[second]),larger=max(values[first],values[second]);
                        values[first]=smaller;
                        values[second]=larger;
                    }
                    __syncthreads();
                }
        }

        __device__ inline float evaluate_rbf_kernel(float normalized_squared_distance,float squared_shape)
        {
            float scaled_squared_distance=squared_shape*normalized_squared_distance;
            float scaled_distance=sqrtf(scaled_squared_distance);
            return canonical_expf(-scaled_distance);
        }

        // 每个线程一次算一个预测位置的权重，每一步的运算和顺序都和rbf_weight_kernel相同，所以权重逐位相同。
        // 中间结果放在共享内存而不是寄存器里：寄存器用多了，反向构造时每个SM能同时放的partition会变少。
        // 这时prediction_sequence和reference_ids里还是partition内的序号
        __device__ void scan_compute_weights(const scan_arguments_c&arguments,const int*original_ids,
            const int*prediction_sequence,const int*partition_reference_ids,float*work,uint32_t point_num,
            uint64_t point_begin,uint64_t reference_begin)
        {
            constexpr uint32_t reference_num=scan_weight_reference_num;
            uint32_t thread_id=threadIdx.x,thread_num=arguments.weight_thread_num,dim=arguments.dim;
            if(thread_id>=thread_num)
                return;
            auto slot=[&](uint32_t slot_id)->float&{return work[slot_id*thread_num+thread_id];};
            auto matrix=[&](uint32_t row,uint32_t column)->float&{return slot(row*(row+1)/2+column);};
            auto target_solution=[&](uint32_t row)->float&{return slot(scan_matrix_slot_num+row);};
            auto constant_solution=[&](uint32_t row)->float&{return slot(scan_matrix_slot_num+reference_num+row);};
            auto reference_coord=[&](uint32_t row,uint32_t d)->float&
            {
                return slot(scan_matrix_slot_num+2*reference_num+row*3+d);
            };
            for(uint32_t position=thread_id;position<point_num;position+=thread_num)
            {
                uint32_t reference_offset=(uint32_t)standard_reference_offset(position,reference_num);
                float*weights=arguments.weights+reference_begin+reference_offset;
                uint8_t*fallback_flag=arguments.fallback_flags+point_begin+position;
                // 预测序列最前面的点参考点不足reference_num个，权重全给最近的参考点
                if(position<reference_num)
                {
                    for(uint32_t row=0;row<position;row++)
                        weights[row]=row==0?1.0f:0.0f;
                    *fallback_flag=1;
                    continue;
                }
                // 第1步：目标到各参考点的平方距离和归一化系数h。和某个参考点重合时直接复制它
                // 坐标的小数组用固定次数、展开的循环访问，原因见scan_preprocessing_kernel；不到3维时没用到的填0，
                // 不影响距离
                const float*target_source=arguments.coords+(uint64_t)original_ids[prediction_sequence[position]]*dim;
                float target_coord[3]={0,0,0},distance_sum=0;
                #pragma unroll
                for(uint32_t d=0;d<3;d++)
                    if(d<dim)
                        target_coord[d]=target_source[d];
                uint32_t equal_row=reference_num;
                for(uint32_t row=0;row<reference_num&&equal_row==reference_num;row++)
                {
                    uint64_t point_id=(uint64_t)original_ids[partition_reference_ids[reference_offset+row]];
                    const float*source=arguments.coords+point_id*dim;
                    float coord[3]={0,0,0};
                    #pragma unroll
                    for(uint32_t d=0;d<3;d++)
                    {
                        if(d<dim)
                            coord[d]=source[d];
                        reference_coord(row,d)=coord[d];
                    }
                    float squared_distance=canonical_squared_distance(coord,target_coord,3);
                    target_solution(row)=squared_distance;
                    distance_sum+=squared_distance;
                    if(squared_distance==0)
                        equal_row=row;
                }
                if(equal_row<reference_num)
                {
                    for(uint32_t row=0;row<reference_num;row++)
                        weights[row]=row==equal_row?1.0f:0.0f;
                    *fallback_flag=0;
                    continue;
                }
                float distance_normalizer=distance_sum/(float)reference_num;
                bool valid=distance_normalizer>0&&isfinite(distance_normalizer);
                // 第2步：对称矩阵A的下三角，右端向量k
                for(uint32_t row=0;row<reference_num;row++)
                {
                    float row_coord[3];
                    #pragma unroll
                    for(uint32_t d=0;d<3;d++)
                        row_coord[d]=reference_coord(row,d);
                    for(uint32_t column=row;column<reference_num;column++)
                    {
                        float column_coord[3];
                        #pragma unroll
                        for(uint32_t d=0;d<3;d++)
                            column_coord[d]=reference_coord(column,d);
                        float squared_distance=canonical_squared_distance(row_coord,column_coord,3);
                        matrix(column,row)=valid?evaluate_rbf_kernel(squared_distance/distance_normalizer,
                            arguments.squared_shape):
                            (row==column?1.0f:0.0f);
                    }
                    matrix(row,row)+=arguments.nugget;
                    target_solution(row)=valid?evaluate_rbf_kernel(target_solution(row)/distance_normalizer,
                        arguments.squared_shape):0.0f;
                }
                // 第3步：LDLᵀ分解，对角线存D，下三角存L
                for(uint32_t row=0;row<reference_num;row++)
                {
                    float work_value=matrix(row,row);
                    for(uint32_t column=0;column<row;column++)
                        work_value-=matrix(row,column)*matrix(row,column)*matrix(column,column);
                    if(!(work_value>arguments.tiny)||!isfinite(work_value))
                        valid=false;
                    float diagonal=valid?work_value:1.0f;
                    matrix(row,row)=diagonal;
                    for(uint32_t next_row=row+1;next_row<reference_num;next_row++)
                    {
                        float next_value=matrix(next_row,row);
                        for(uint32_t column=0;column<row;column++)
                            next_value-=matrix(next_row,column)*matrix(row,column)*matrix(column,column);
                        matrix(next_row,row)=valid?next_value/diagonal:0.0f;
                    }
                }
                // 第4步：同时解A u=k和A v=1，前代、除以D、回代
                for(uint32_t row=0;row<reference_num;row++)
                {
                    float target_value=target_solution(row),constant_value=1;
                    for(uint32_t column=0;column<row;column++)
                    {
                        float factor=matrix(row,column);
                        target_value-=factor*target_solution(column);
                        constant_value-=factor*constant_solution(column);
                    }
                    target_solution(row)=target_value;
                    constant_solution(row)=constant_value;
                }
                for(uint32_t row=0;row<reference_num;row++)
                {
                    float diagonal=matrix(row,row);
                    target_solution(row)/=diagonal;
                    constant_solution(row)/=diagonal;
                }
                for(uint32_t reverse_row=reference_num;reverse_row>0;reverse_row--)
                {
                    uint32_t row=reverse_row-1;
                    float target_value=target_solution(row),constant_value=constant_solution(row);
                    for(uint32_t next_row=row+1;next_row<reference_num;next_row++)
                    {
                        float factor=matrix(next_row,row);
                        target_value-=factor*target_solution(next_row);
                        constant_value-=factor*constant_solution(next_row);
                    }
                    target_solution(row)=target_value;
                    constant_solution(row)=constant_value;
                }
                // 第5步：μ=(1ᵀu-1)/(1ᵀv)，w=u-μv。退化时退回最近参考点
                float target_sum=0,constant_sum=0;
                for(uint32_t row=0;row<reference_num;row++)
                {
                    target_sum+=target_solution(row);
                    constant_sum+=constant_solution(row);
                }
                if(fabsf(constant_sum)<arguments.tiny||!isfinite(constant_sum))
                    valid=false;
                float lagrange_multiplier=valid?(target_sum-1)/constant_sum:0.0f;
                for(uint32_t row=0;row<reference_num;row++)
                {
                    float weight=target_solution(row)-constant_solution(row)*lagrange_multiplier;
                    if(!isfinite(weight))
                        valid=false;
                    weights[row]=weight;
                }
                if(!valid)
                    for(uint32_t row=0;row<reference_num;row++)
                        weights[row]=row==0?1.0f:0.0f;
                *fallback_flag=!valid;
            }
        }

        // 把序号换成点编号和预测顺序下标，再按层排列，输出和scatter_prediction_order_kernel、remap_references_kernel、
        // level_order_kernel、level_layout_kernel依次做完相同（同一层里各点的先后不影响结果）
        __device__ void scan_arrange_levels(const scan_arguments_c&arguments,const int*original_ids,
            int*prediction_sequence,int*reference_ids,uint32_t*shared_words,uint32_t&shared_level_num,
            uint32_t point_num,uint64_t point_begin,uint64_t reference_begin)
        {
            uint32_t thread_id=threadIdx.x,lane=thread_id&31,partition_id=blockIdx.x,
                reference_num=arguments.reference_num;
            uint32_t*level_counts=shared_words;//每层的点数，scan_max_level_num个
            uint16_t*positions=(uint16_t*)(level_counts+scan_max_level_num);//每个序号的预测位置
            uint8_t*levels=(uint8_t*)(positions+point_num);//每个预测位置的层号
            for(uint32_t position=thread_id;position<point_num;position+=scan_thread_num)
            {
                int index=__ldcg(prediction_sequence+position),point_id=original_ids[index];
                positions[index]=(uint16_t)position;
                prediction_sequence[position]=point_id;
                arguments.original_to_prediction_order[point_id]=(int)(point_begin+position);
            }
            __syncthreads();
            uint32_t total_reference_num=(uint32_t)standard_reference_offset(point_num,reference_num);
            for(uint32_t index=thread_id;index<total_reference_num;index+=scan_thread_num)
                reference_ids[index]=(int)(point_begin+positions[__ldcg(reference_ids+index)]);
            for(uint32_t level=thread_id;level<scan_max_level_num;level+=scan_thread_num)
                level_counts[level]=0;
            __syncthreads();
            // 0号warp按预测顺序算出各位置的层号：参考点里最大的层号加1。参考点编号一次提前读几个位置的，
            // 把读显存的等待叠在一起
            if(thread_id<32)
            {
                constexpr uint32_t ahead_num=8,no_reference=UINT32_MAX;
                uint32_t max_level=0;
                for(uint32_t begin=0;begin<point_num;begin+=ahead_num)
                {
                    uint32_t references[ahead_num];
                    #pragma unroll
                    for(uint32_t ahead=0;ahead<ahead_num;ahead++)
                    {
                        uint32_t position=begin+ahead;
                        references[ahead]=no_reference;
                        if(position>=point_num||lane>=min(position,reference_num))
                            continue;
                        uint32_t reference_offset=(uint32_t)standard_reference_offset(position,reference_num);
                        references[ahead]=(uint32_t)(__ldcg(reference_ids+reference_offset+lane)-point_begin);
                    }
                    #pragma unroll
                    for(uint32_t ahead=0;ahead<ahead_num;ahead++)
                    {
                        if(begin+ahead>=point_num)
                            break;
                        uint32_t level=references[ahead]==no_reference?0:levels[references[ahead]]+1u;
                        level=~warp_min(~level);
                        if(lane==0)
                            levels[begin+ahead]=(uint8_t)min(level,255u);
                        max_level=max(max_level,level);
                        __syncwarp();
                    }
                }
                if(lane==0)
                {
                    shared_level_num=max_level+1;
                    arguments.level_nums[partition_id]=max_level+1;
                }
            }
            __syncthreads();
            // 层数超过上限时主机改用按步预测，不用这些排列
            if(shared_level_num>scan_max_level_num)
                return;
            for(uint32_t position=thread_id;position<point_num;position+=scan_thread_num)
                atomicAdd(&level_counts[levels[position]],1u);
            __syncthreads();
            if(thread_id==0)
            {
                uint32_t*offsets=arguments.level_offsets+(uint64_t)partition_id*(scan_max_level_num+1),sum=0;
                for(uint32_t level=0;level<shared_level_num;level++)
                {
                    uint32_t count=level_counts[level];
                    offsets[level]=sum;
                    level_counts[level]=sum;
                    sum+=count;
                }
                offsets[shared_level_num]=sum;
            }
            __syncthreads();
            for(uint32_t position=thread_id;position<point_num;position+=scan_thread_num)
            {
                uint32_t place=atomicAdd(&level_counts[levels[position]],1u),own_num=min(position,reference_num);
                uint32_t reference_offset=(uint32_t)standard_reference_offset(position,reference_num);
                arguments.level_order[point_begin+place]=(uint16_t)position;
                arguments.level_point_ids[point_begin+place]=__ldcg(prediction_sequence+position);
                for(uint32_t row=0;row<reference_num;row++)
                {
                    uint64_t slot=point_begin*reference_num+(uint64_t)row*point_num+place;
                    bool valid=row<own_num;
                    arguments.level_references[slot]=valid
                        ?(uint16_t)(__ldcg(reference_ids+reference_offset+row)-point_begin):0;
                    arguments.level_weights[slot]=valid
                        ?__ldcg(arguments.weights+reference_begin+reference_offset+row):0;
                }
            }
        }

        // 让寄存器够每个SM放5个block。每个partition 3000个点左右时，共享内存也正好放得下5个
        template<uint32_t index_bits>
        __global__ void __launch_bounds__(scan_thread_num,5) scan_preprocessing_kernel(scan_arguments_c arguments)
        {
            using key_c=scan_key_c<index_bits>;
            constexpr uint32_t index_mask=key_c::mask;
            constexpr bool stores_score_factor=index_bits==scan_small_index_bits;
            extern __shared__ uint32_t shared_words[];
            // 各warp把距离不超过上限的点的键记在这里，每个线程最多记一个，没用到的位置是scan_no_key
            __shared__ unsigned long long hit_keys[scan_warp_num][32];
            __shared__ uint32_t hit_nums[scan_warp_num];
            // 当前预测目标最近的已压缩点，从近到远
            __shared__ unsigned long long group_keys[max_query_num],part_keys[scan_warp_num],start_key;
            __shared__ uint32_t scores[max_query_num];
            __shared__ uint32_t target,search_mask;
            uint32_t partition_id=blockIdx.x,thread_id=threadIdx.x,lane=thread_id&31,warp_id=thread_id/32;
            uint32_t dim=arguments.dim,reference_num=arguments.reference_num,candidate_num=arguments.candidate_num;
            uint32_t query_num=max(candidate_num,reference_num);
            uint64_t point_begin=arguments.point_offsets[partition_id],
                reference_begin=arguments.reference_offsets[partition_id];
            const int*original_ids=arguments.original_ids+point_begin;
            uint32_t*grid_coords=arguments.grid_coords+point_begin;
            int*prediction_sequence=arguments.prediction_sequences+point_begin,
                *reference_ids=arguments.reference_ids+reference_begin;
            uint32_t point_num=arguments.point_offsets[partition_id+1]-point_begin;
            scan_view_c view(shared_words,point_num);
            // 求partition的包围盒，定出网格，见canonical_math.hpp。上界存成相反数，和下界一样取最小值。
            // bounds和doubled_center只用固定次数、展开的循环访问，这样它们都在寄存器里：用变量下标访问时会放进栈内存，
            // nvcc 12.9会把这两个同时在用的数组放到同一块栈内存上，读出错误的值
            float bounds[6]={INFINITY,INFINITY,INFINITY,INFINITY,INFINITY,INFINITY};
            for(uint32_t index=thread_id;index<point_num;index+=scan_thread_num)
            {
                const float*coord=arguments.coords+(uint64_t)original_ids[index]*dim;
                #pragma unroll
                for(uint32_t d=0;d<3;d++)
                    if(d<dim)
                    {
                        bounds[d]=fminf(bounds[d],coord[d]);
                        bounds[3+d]=fminf(bounds[3+d],-coord[d]);
                    }
            }
            float*part_bounds=(float*)hit_keys;//先借用一下，每个warp写6个数
            #pragma unroll
            for(uint32_t index=0;index<6;index++)
            {
                bounds[index]=warp_min(bounds[index]);
                if(lane==0)
                    part_bounds[warp_id*6+index]=bounds[index];
            }
            __syncthreads();
            for(uint32_t part_id=0;part_id<scan_warp_num;part_id++)
                #pragma unroll
                for(uint32_t index=0;index<6;index++)
                    bounds[index]=fminf(bounds[index],part_bounds[part_id*6+index]);
            #pragma unroll
            for(uint32_t d=0;d<3;d++)
                bounds[3+d]=-bounds[3+d];
            // 不到3维时，没用到的维的下界是正无穷、上界是负无穷，不影响间距
            double spacing=partition_grid_spacing(bounds,bounds+3,3,arguments.grid_bits);
            // 按Morton顺序的高位和序号排序，一共32位。同时找起点：离包围盒中心最近的点。坐标都乘2，中心就是整数，
            // 距离没有舍入
            int doubled_center[3]={0,0,0};
            #pragma unroll
            for(uint32_t d=0;d<3;d++)
                if(d<dim)
                    doubled_center[d]=(int)partition_grid_cell(bounds[3+d],bounds[d],spacing,arguments.grid_bits);
            uint32_t sort_size=scan_sort_size(point_num);
            unsigned long long own_key=scan_no_key;
            for(uint32_t index=thread_id;index<sort_size;index+=scan_thread_num)
            {
                if(index>=point_num)
                {
                    shared_words[index]=UINT32_MAX;
                    continue;
                }
                const float*coord=arguments.coords+(uint64_t)original_ids[index]*dim;
                uint32_t word=0,morton=0,distance=0;
                #pragma unroll
                for(uint32_t d=0;d<3;d++)
                    if(d<dim)
                        word|=partition_grid_cell(coord[d],bounds[d],spacing,arguments.grid_bits)
                            <<d*scan_coordinate_bits;
                grid_coords[index]=word;
                #pragma unroll
                for(uint32_t d=0;d<3;d++)
                {
                    int coordinate=scan_coordinate(word,d),difference=2*coordinate-doubled_center[d];
                    morton|=spread_bits(coordinate)<<d;
                    distance+=(uint32_t)(difference*difference);
                }
                shared_words[index]=morton>>(index_bits-2)<<index_bits|index;
                unsigned long long key=(unsigned long long)distance<<32|index;
                own_key=key<own_key?key:own_key;
            }
            if(thread_id==0)
            {
                start_key=scan_no_key;
                search_mask=0;
            }
            __syncthreads();
            atomicMin(&start_key,own_key);
            sort_shared(shared_words,sort_size);
            // 排好的序号先借用输出数组存一下，再按这个顺序装入各数组
            for(uint32_t position=thread_id;position<point_num;position+=scan_thread_num)
                prediction_sequence[position]=(int)(shared_words[position]&index_mask);
            __syncthreads();
            for(uint32_t box=warp_id;box<view.box_num;box+=scan_warp_num)
            {
                uint32_t position=box*32+lane;
                bool valid=position<point_num;
                uint32_t index=valid?(uint32_t)__ldcg(prediction_sequence+position):0,lower=0,upper=0;
                uint32_t word=valid?__ldcg(grid_coords+index):0;
                for(uint32_t d=0;d<3;d++)
                {
                    uint32_t coordinate=scan_coordinate(word,d);
                    lower|=warp_min(valid?coordinate:scan_coordinate_mask)<<d*scan_coordinate_bits;
                    uint32_t smallest_complement=warp_min(valid?scan_coordinate_mask-coordinate:scan_coordinate_mask);
                    upper|=(scan_coordinate_mask-smallest_complement)<<d*scan_coordinate_bits;
                }
                if(valid)
                {
                    view.words[position]=word;
                    view.infos[position]=index;
                    if constexpr(stores_score_factor)
                        view.infos[position]|=reverse_construction_score_factor(original_ids[index])<<2*index_bits;
                    view.layers[position]=0;
                    if(index==(uint32_t)start_key)
                        target=position;
                }
                if(lane==0)
                {
                    view.box_lower[box]=lower;
                    view.box_upper[box]=upper;
                    view.box_point_nums[box]=min(32u,point_num-box*32);
                }
            }
            __syncthreads();
            // 标记一个点为未压缩，它的预测位置就是剩下的已压缩点数
            uint32_t compressed_num=point_num-1,group_size=0;
            auto mark=[&](uint32_t position)
            {
                prediction_sequence[compressed_num]=(int)(view.infos[position]&index_mask);
                view.words[position]|=scan_removed;
                uint32_t box=position/32,left_num=view.box_point_nums[box]-1u;
                view.box_point_nums[box]=(uint8_t)left_num;
                if(left_num==0)
                    view.box_lower[box]=scan_removed;
                target=position;
            };
            if(thread_id==0)
                mark(target);
            __syncthreads();
            while(true)
            {
                // 1. 找当前预测目标最近的已压缩点。先估一个距离上限，绝大多数盒子一比就能排除：
                // 上一个目标周围和这里的疏密差不多，所以用上一次第query_num近的距离放宽一点；
                // 上一次名单里的点都在附近，它们到新目标的最大距离放宽一点也可以，取两者中小的。
                // 上限偶尔太小、找到的点不够时，放宽以后重找
                uint32_t target_position=target,target_word=view.words[target_position]&~scan_removed,
                    wanted_num=min(query_num,compressed_num);
                uint32_t bound=scan_no_bound;
                if(group_size==query_num&&wanted_num==query_num)
                {
                    uint32_t position=lane<group_size?key_c::position(group_keys[lane]):target_position;
                    uint32_t farthest=~warp_min(~scan_distance(target_word,view.words[position]));
                    bound=min(farthest,key_c::distance(group_keys[query_num-1]));
                    bound+=bound/2+1;
                }
                while(wanted_num>0)
                {
                    uint32_t hit_num=0;
                    scan_near_boxes(view,target_word,bound,warp_id,scan_warp_num,
                        [&](uint32_t position,uint32_t distance)
                    {
                        bool hit=distance<=bound;
                        uint32_t mask=__ballot_sync(full_warp_mask,hit),slot=hit_num+__popc(mask&((1u<<lane)-1));
                        if(hit&&slot<32)
                            hit_keys[warp_id][slot]=key_c::make(view,distance,position);
                        hit_num+=__popc(mask);
                    });
                    if(hit_num>32)
                    {
                        unsigned long long list_key;
                        hit_num=scan_nearest_warp<index_bits>(view,target_word,bound,wanted_num,warp_id,list_key);
                        if(lane<hit_num)
                            hit_keys[warp_id][lane]=list_key;
                    }
                    if(lane>=hit_num)
                        hit_keys[warp_id][lane]=scan_no_key;
                    if(lane==0)
                        hit_nums[warp_id]=hit_num;
                    __syncthreads();
                    uint32_t found_num=0,longest_num=0;
                    #pragma unroll
                    for(uint32_t other_id=0;other_id<scan_warp_num;other_id++)
                    {
                        uint32_t other_num=hit_nums[other_id];
                        found_num+=other_num;
                        longest_num=max(longest_num,other_num);
                    }
                    if(found_num>=wanted_num)
                    {
                        // 每个线程管自己位置上的那个点，数一数有几个比它近，得到名次
                        if(lane<hit_num)
                        {
                            unsigned long long key=hit_keys[warp_id][lane];
                            uint32_t rank=0;
                            for(uint32_t index=0;index<longest_num;index++)
                                #pragma unroll
                                for(uint32_t other_id=0;other_id<scan_warp_num;other_id++)
                                    rank+=hit_keys[other_id][index]<key;
                            if(rank<wanted_num)
                                group_keys[rank]=key;
                        }
                        break;
                    }
                    bound=bound<scan_no_bound/4?bound*4:scan_no_bound;
                    __syncthreads();
                }
                __syncthreads();
                group_size=min(wanted_num,candidate_num);
                uint32_t search_num=0;
                if(warp_id==0)
                {
                    // 最近的reference_num个是参考点，它们的反向层号至少是当前预测目标的层号加1
                    if(lane<min(reference_num,compressed_num))
                    {
                        uint32_t position=key_c::position(group_keys[lane]);
                        uint32_t reference_offset=(uint32_t)standard_reference_offset(compressed_num,reference_num);
                        reference_ids[reference_offset+lane]=(int)(view.infos[position]&index_mask);
                        view.layers[position]=(uint8_t)max((uint32_t)view.layers[position],
                            min(view.layers[target_position]+1u,255u));
                    }
                    // 2. 打分：求每个候选点到最近的另一个已压缩点的距离。每个线程管一个候选点，
                    // 先看记下的最近点还是不是已压缩点；
                    // 不是的记进search_mask，由全部warp分着搜
                    bool searches=false;
                    if(lane<group_size)
                    {
                        uint32_t position=key_c::position(group_keys[lane]),info=view.infos[position];
                        uint32_t nearest_word=info&scan_removed
                            ?view.words[info>>index_bits&index_mask]:scan_removed;
                        searches=nearest_word&scan_removed;
                        if(!searches)
                            scores[lane]=scan_distance(view.words[position],nearest_word);
                    }
                    uint32_t mask=__ballot_sync(full_warp_mask,searches);
                    if(lane==0)
                        search_mask=mask;
                }
                if(compressed_num==0)
                    break;
                __syncthreads();
                uint32_t mask=search_mask;
                search_num=__popc(mask);
                for(uint32_t search_begin=0;search_begin<search_num;search_begin+=scan_warp_num)
                {
                    // 这一轮搜parallel_num个候选点，第k个由第k、k+parallel_num……号warp一起搜，各比一部分盒子
                    uint32_t parallel_num=min(scan_warp_num,search_num-search_begin),search_index=warp_id%parallel_num;
                    uint32_t member_id=warp_id/parallel_num,
                        member_num=(scan_warp_num-search_index+parallel_num-1)/parallel_num;
                    uint32_t rest_mask=mask;
                    for(uint32_t skipped_num=search_begin+search_index;skipped_num>0;skipped_num--)
                        rest_mask&=rest_mask-1;
                    uint32_t candidate_index=__ffs(rest_mask)-1,
                        own_position=key_c::position(group_keys[candidate_index]);
                    uint32_t word=view.words[own_position];
                    // 别的候选点都是已压缩点，离它最近的那个的距离就是上限
                    uint32_t peer_position=lane<group_size?key_c::position(group_keys[lane]):own_position;
                    uint32_t bound=warp_min(peer_position==own_position
                        ?scan_no_bound:scan_distance(word,view.words[peer_position]));
                    unsigned long long key=scan_no_key;
                    scan_near_boxes(view,word,bound,member_id,member_num,[&](uint32_t position,uint32_t distance)
                    {
                        if(distance<=bound&&position!=own_position)
                        {
                            unsigned long long new_key=key_c::make(view,distance,position);
                            key=new_key<key?new_key:key;
                        }
                    });
                    key=warp_min(key);
                    if(lane==0)
                        part_keys[warp_id]=key;
                    __syncthreads();
                    if(lane==0&&member_id==0)
                    {
                        for(uint32_t part_id=search_index+parallel_num;part_id<scan_warp_num;part_id+=parallel_num)
                            key=part_keys[part_id]<key?part_keys[part_id]:key;
                        // 没有别的已压缩点时只剩这一个候选点，分数是多少都一样
                        scores[candidate_index]=key_c::distance(key);
                        uint32_t info=view.infos[own_position]&~(scan_removed|index_mask<<index_bits);
                        view.infos[own_position]=key==scan_no_key
                            ?info:info|scan_removed|key_c::position(key)<<index_bits;
                    }
                    __syncthreads();
                }
                // 3. 选点，规则见sort_targets_by_reverse_construction：先比反向层号，再比乘了随机系数和层号的分数，
                // 都一样时名次靠前的优先，名次就是按(到当前预测目标的距离,点编号)排的。
                // 层号键不超过8位，分数乘随机系数以后小于2^32，再乘层号的系数以后小于2^41，合成一个50位的键
                compressed_num--;
                if(warp_id==0)
                {
                    unsigned long long key=scan_no_key;
                    if(lane<group_size)
                    {
                        uint32_t position=key_c::position(group_keys[lane]),score=scores[lane]&((1u<<22)-1);
                        uint32_t score_factor;
                        if constexpr(stores_score_factor)
                            score_factor=view.infos[position]>>2*index_bits&0x7fu;
                        else
                            score_factor=reverse_construction_score_factor(
                                original_ids[view.infos[position]&index_mask]);
                        uint8_t layer=view.layers[position];
                        unsigned long long scaled_score=(unsigned long long)(score*(1024u+score_factor))*
                            reverse_construction_layer_weight(layer);
                        key=(unsigned long long)reverse_construction_layer_key(layer)<<42|scaled_score;
                    }
                    uint32_t best_lane=__ffs(__ballot_sync(full_warp_mask,key==warp_min(key)))-1;
                    if(lane==0)
                        mark(key_c::position(group_keys[best_lane]));
                }
                __syncthreads();
            }
            __syncthreads();
            // 反向构造用的共享内存到这里都空出来了
            scan_compute_weights(arguments,original_ids,prediction_sequence,reference_ids,(float*)shared_words,
                point_num,point_begin,reference_begin);
            __syncthreads();
            scan_arrange_levels(arguments,original_ids,prediction_sequence,reference_ids,shared_words,target,
                point_num,point_begin,reference_begin);
        }
    }

    namespace
    {
        uint32_t grid_size(uint64_t thread_num,uint32_t block_size){return (uint32_t)((thread_num+block_size-1)/block_size);}

        // ---------- 在GPU上划分partition并建kd树 ----------
        // 每一层的分段只和点数有关：前log2(partition_num)层每段都切成两半，之后点数超过leaf_point_num的段继续切，切出的每一段是一个kd树节点。
        // 主机先按点数推演出每一层的分段、节点编号和子节点，GPU再按坐标算每段的包围盒、选切分方向，按(段,切分方向的坐标,点编号)排序完成切分。
        // 切出的左半是前一半点（点数向下取整），和split_ids_at_median相同
        struct split_level_c
        {
            vector<uint64_t> offsets;//这一层各段的起点，最后一个是总点数
            vector<uint8_t> splits;//这一段是否切成两半
            vector<int64_t> block_indexes;//这一段是这一层新出现的kd树节点时，它在全局block数组里的下标，否则是-1
        };

        struct partition_plan_c
        {
            vector<split_level_c> levels;
            vector<uint64_t> point_offsets,block_offsets;
            vector<int> block_children;//partition内的节点编号，-1表示没有
            vector<uint32_t> block_ranges;//partition内的点下标范围
        };

        partition_plan_c plan_partitions(uint64_t point_num,uint32_t partition_num,uint32_t leaf_point_num)
        {
            partition_plan_c plan;
            uint32_t partition_level_num=0;
            while((1ull<<partition_level_num)<partition_num)
                partition_level_num++;
            // 一个partition的kd树节点数只和它的点数有关
            map<uint64_t,uint64_t> node_num_cache;
            function<uint64_t(uint64_t)> node_num=[&](uint64_t num)->uint64_t
            {
                if(num<=leaf_point_num)
                    return 1;
                auto found=node_num_cache.find(num);
                if(found!=node_num_cache.end())
                    return found->second;
                uint64_t result=1+node_num(num/2)+node_num(num-num/2);
                node_num_cache[num]=result;
                return result;
            };
            vector<uint64_t> offsets={0,point_num},next_block_ids;
            // 进入kd树的各层以后，每段记录所在的partition、父节点的全局下标、是不是这一层新切出来的、是不是左半
            vector<uint32_t> segment_partitions;
            vector<int64_t> segment_parents;
            vector<uint8_t> segment_is_new,segment_is_left;
            for(uint32_t level=0;;level++)
            {
                uint64_t segment_num=offsets.size()-1;
                if(level==partition_level_num)
                {
                    plan.point_offsets=offsets;
                    plan.block_offsets.assign(segment_num+1,0);
                    for(uint64_t partition_id=0;partition_id<segment_num;partition_id++)
                        plan.block_offsets[partition_id+1]=plan.block_offsets[partition_id]+node_num(offsets[partition_id+1]-offsets[partition_id]);
                    plan.block_children.assign(plan.block_offsets.back()*2,-1);
                    plan.block_ranges.assign(plan.block_offsets.back()*2,0);
                    next_block_ids.assign(segment_num,0);
                    segment_partitions.resize(segment_num);
                    iota(segment_partitions.begin(),segment_partitions.end(),0);
                    segment_parents.assign(segment_num,-1);
                    segment_is_new.assign(segment_num,1);
                    segment_is_left.assign(segment_num,0);
                }
                split_level_c split_level;
                split_level.offsets=offsets;
                split_level.splits.assign(segment_num,0);
                split_level.block_indexes.assign(segment_num,-1);
                bool any_split=false;
                for(uint64_t segment_id=0;segment_id<segment_num;segment_id++)
                {
                    uint64_t segment_size=offsets[segment_id+1]-offsets[segment_id];
                    if(level<partition_level_num)
                    {
                        if(segment_size<2)
                            throw runtime_error("点数不足，无法继续划分partition");
                        split_level.splits[segment_id]=1;
                    }
                    else if(segment_is_new[segment_id])
                    {
                        uint32_t partition_id=segment_partitions[segment_id];
                        uint64_t local_block_id=next_block_ids[partition_id]++;
                        int64_t block_index=plan.block_offsets[partition_id]+local_block_id;
                        split_level.block_indexes[segment_id]=block_index;
                        plan.block_ranges[2*block_index]=offsets[segment_id]-plan.point_offsets[partition_id];
                        plan.block_ranges[2*block_index+1]=offsets[segment_id+1]-plan.point_offsets[partition_id];
                        if(segment_parents[segment_id]>=0)
                            plan.block_children[2*segment_parents[segment_id]+(segment_is_left[segment_id]?0:1)]=(int)local_block_id;
                        split_level.splits[segment_id]=segment_size>leaf_point_num;
                    }
                    any_split|=split_level.splits[segment_id];
                }
                plan.levels.push_back(move(split_level));
                if(!any_split)
                    break;
                const split_level_c&current=plan.levels.back();
                bool at_tree_level=level>=partition_level_num;
                vector<uint64_t> next_offsets;
                vector<uint32_t> next_partitions;
                vector<int64_t> next_parents;
                vector<uint8_t> next_is_new,next_is_left;
                for(uint64_t segment_id=0;segment_id<segment_num;segment_id++)
                {
                    auto add_segment=[&](uint64_t begin,bool is_new,bool is_left)
                    {
                        next_offsets.push_back(begin);
                        if(!at_tree_level)
                            return;
                        next_partitions.push_back(segment_partitions[segment_id]);
                        next_parents.push_back(is_new?current.block_indexes[segment_id]:-1);
                        next_is_new.push_back(is_new);
                        next_is_left.push_back(is_left);
                    };
                    uint64_t begin=offsets[segment_id],end=offsets[segment_id+1];
                    if(current.splits[segment_id])
                    {
                        add_segment(begin,true,true);
                        add_segment(begin+(end-begin)/2,true,false);
                    }
                    else
                        add_segment(begin,false,false);
                }
                next_offsets.push_back(point_num);
                offsets.swap(next_offsets);
                if(at_tree_level)
                {
                    segment_partitions.swap(next_partitions);
                    segment_parents.swap(next_parents);
                    segment_is_new.swap(next_is_new);
                    segment_is_left.swap(next_is_left);
                }
            }
            for(uint64_t partition_id=0;partition_id+1<plan.block_offsets.size();partition_id++)
                if(next_block_ids[partition_id]!=plan.block_offsets[partition_id+1]-plan.block_offsets[partition_id])
                    throw runtime_error("GPU划分时kd树的节点数和推演的不一致");
            return plan;
        }

        uint32_t bit_num_below(uint64_t value)
        {
            uint32_t bit_num=0;
            while(bit_num<64&&(1ull<<bit_num)<value)
                bit_num++;
            return bit_num;
        }

        struct bounding_box_c
        {
            float lower[max_dim],upper[max_dim];
        };

        struct point_bounding_box_c
        {
            const float*coords;
            const int*ids;
            uint32_t dim;

            __host__ __device__ bounding_box_c operator()(uint64_t position) const
            {
                bounding_box_c box;
                const float*coord=coords+(uint64_t)ids[position]*dim;
                for(uint32_t d=0;d<max_dim;d++)
                {
                    float value=d<dim?coord[d]:0.0f;
                    box.lower[d]=value;
                    box.upper[d]=value;
                }
                return box;
            }
        };

        // 和compute_bounding_box一样逐维取较小、较大的值
        struct bounding_box_union_c
        {
            __host__ __device__ bounding_box_c operator()(const bounding_box_c&a,const bounding_box_c&b) const
            {
                bounding_box_c box;
                for(uint32_t d=0;d<max_dim;d++)
                {
                    box.lower[d]=b.lower[d]<a.lower[d]?b.lower[d]:a.lower[d];
                    box.upper[d]=a.upper[d]<b.upper[d]?b.upper[d]:a.upper[d];
                }
                return box;
            }
        };

        // 排序用的无符号整数，大小顺序和float相同。0和-0用<比较是相等的，所以先都变成0
        __device__ inline uint32_t ordered_coord_key(float value)
        {
            uint32_t bits=float_to_bits(value==0.0f?0.0f:value);
            return (bits&0x80000000u)?~bits:(bits|0x80000000u);
        }

        // 最后一个起点不大于position的段
        __device__ inline uint64_t find_segment(const uint64_t*offsets,uint64_t segment_num,uint64_t position)
        {
            uint64_t low=0,high=segment_num;
            while(high-low>1)
            {
                uint64_t middle=(low+high)/2;
                if(offsets[middle]<=position)
                    low=middle;
                else
                    high=middle;
            }
            return low;
        }

        __global__ void iota_kernel(uint64_t point_num,int*ids)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position<point_num)
                ids[position]=(int)position;
        }

        // 记下这一层新节点的包围盒，给要切的段选切分方向：和choose_split_dim相同，取紧包围盒最长的一维。不切的段记0xff
        __global__ void record_level_kernel(uint64_t segment_num,uint32_t dim,const bounding_box_c*boxes,const uint8_t*splits,const int64_t*block_indexes,float*block_bounds,uint8_t*split_dims)
        {
            uint64_t segment_id=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(segment_id>=segment_num)
                return;
            const bounding_box_c&box=boxes[segment_id];
            int64_t block_index=block_indexes[segment_id];
            if(block_index>=0)
                for(uint32_t d=0;d<dim;d++)
                {
                    block_bounds[block_index*2*dim+d]=box.lower[d];
                    block_bounds[block_index*2*dim+dim+d]=box.upper[d];
                }
            uint32_t split_dim=0;
            for(uint32_t d=1;d<dim;d++)
                if(box.upper[d]-box.lower[d]>box.upper[split_dim]-box.lower[split_dim])
                    split_dim=d;
            split_dims[segment_id]=splits[segment_id]?split_dim:0xff;
        }

        // 按(段,切分方向的坐标)排序的键。不切的段坐标部分是0。排序是稳定的，每段排序前已经按点编号从小到大，所以坐标相同时按点编号排
        __global__ void split_key_kernel(uint64_t point_num,uint32_t dim,const float*coords,const int*ids,const uint64_t*offsets,uint64_t segment_num,const uint8_t*split_dims,uint64_t*keys)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position>=point_num)
                return;
            uint64_t segment_id=find_segment(offsets,segment_num,position);
            uint32_t split_dim=split_dims[segment_id];
            uint64_t coord_key=split_dim==0xff?0:ordered_coord_key(coords[(uint64_t)ids[position]*dim+split_dim]);
            keys[position]=(segment_id<<32)|coord_key;
        }

        // 按坐标排好以后，第rank个是排序前的第positions[rank]个。goes_right记下排序前的每个位置分到右半边没有，
        // 不切的段都算左半边
        __global__ void split_side_kernel(uint64_t point_num,const int*positions,const uint64_t*offsets,
            uint64_t segment_num,const uint64_t*next_offsets,uint64_t next_segment_num,uint32_t*goes_right)
        {
            uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(rank<point_num)
                goes_right[positions[rank]]=next_offsets[find_segment(next_offsets,next_segment_num,rank)]!=
                    offsets[find_segment(offsets,segment_num,rank)];
        }

        // 每段按原来的先后分成左右两半，所以每段仍按点编号从小到大。right_nums[i]是前i个位置里分到右半边的个数
        __global__ void split_points_kernel(uint64_t point_num,const int*ids,const uint64_t*offsets,
            uint64_t segment_num,const uint32_t*right_nums,int*next_ids)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position>=point_num)
                return;
            uint64_t segment_id=find_segment(offsets,segment_num,position);
            uint64_t begin=offsets[segment_id],end=offsets[segment_id+1];
            uint32_t rights_before=right_nums[position]-right_nums[begin];
            uint64_t next_position=right_nums[position+1]!=right_nums[position]?
                end-(right_nums[end]-right_nums[begin])+rights_before:position-rights_before;
            next_ids[next_position]=ids[position];
        }

        // 按plan逐层切分coords里的point_num个点，得到partition和每个partition的kd树。initial_ids给出参与切分的点编号，必须从小到大排列，为空指针时是0到point_num-1。
        // 结果是kd树顺序的点编号tree_ids，以及每个kd树节点的紧包围盒block_bounds（节点下标见plan）。
        // ids是当前的点编号排列，每段按点编号从小到大。每层按(段,坐标)排序，看每个点分到哪一半，再按原来的先后分成两半
        void split_into_kd_trees(const partition_plan_c&plan,const float*coords,uint32_t dim,uint64_t point_num,
            const int*initial_ids,int*tree_ids,float*block_bounds)
        {
            device_buffer_c<uint64_t> key_buffer_a(point_num),key_buffer_b(point_num);
            device_buffer_c<int> id_buffer_b(point_num),position_buffer_a(point_num),position_buffer_b(point_num);
            device_buffer_c<uint32_t> goes_right(point_num+1),right_nums(point_num+1);
            check_cuda(cudaMemset(goes_right.data+point_num,0,sizeof(uint32_t)),"cudaMemset");
            cub::DoubleBuffer<uint64_t> keys(key_buffer_a.data,key_buffer_b.data);
            int*ids=tree_ids,*next_ids=id_buffer_b.data;
            if(initial_ids)
                check_cuda(cudaMemcpy(tree_ids,initial_ids,point_num*sizeof(int),cudaMemcpyDeviceToDevice),"cudaMemcpy");
            else
            {
                iota_kernel<<<grid_size(point_num,256),256>>>(point_num,tree_ids);
                check_cuda(cudaGetLastError(),"启动iota kernel");
            }
            size_t pair_sort_byte_num=0,scan_byte_num=0,reduce_byte_num=0;
            cub::DoubleBuffer<int> sized_positions(position_buffer_a.data,position_buffer_b.data);
            check_cuda(cub::DeviceRadixSort::SortPairs(nullptr,pair_sort_byte_num,keys,sized_positions,point_num,0,64),
                "cub::DeviceRadixSort::SortPairs");
            check_cuda(cub::DeviceScan::ExclusiveSum(nullptr,scan_byte_num,goes_right.data,right_nums.data,point_num+1),
                "cub::DeviceScan::ExclusiveSum");
            uint64_t maximum_segment_num=0;
            for(const split_level_c&split_level:plan.levels)
                maximum_segment_num=max<uint64_t>(maximum_segment_num,split_level.offsets.size()-1);
            device_buffer_c<uint64_t> segment_offsets(maximum_segment_num+1),next_segment_offsets(maximum_segment_num+1);
            device_buffer_c<uint8_t> segment_splits(maximum_segment_num),split_dims(maximum_segment_num);
            device_buffer_c<int64_t> segment_block_indexes(maximum_segment_num);
            device_buffer_c<bounding_box_c> boxes(maximum_segment_num);
            bounding_box_c empty_box;
            for(uint32_t d=0;d<max_dim;d++)
            {
                empty_box.lower[d]=INFINITY;
                empty_box.upper[d]=-INFINITY;
            }
            auto box_input=[&]()
            {
                return thrust::make_transform_iterator(thrust::make_counting_iterator<uint64_t>(0),
                    point_bounding_box_c{coords,ids,dim});
            };
            check_cuda(cub::DeviceSegmentedReduce::Reduce(nullptr,reduce_byte_num,box_input(),boxes.data,(int64_t)maximum_segment_num,segment_offsets.data,segment_offsets.data+1,bounding_box_union_c(),empty_box),"cub::DeviceSegmentedReduce::Reduce");
            device_buffer_c<char> temporary(max({pair_sort_byte_num,scan_byte_num,reduce_byte_num}));
            auto upload_offsets=[&](device_buffer_c<uint64_t>&buffer,const vector<uint64_t>&offsets){copy_between_host_and_device(buffer.data,offsets.data(),offsets.size()*sizeof(uint64_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");};
            upload_offsets(segment_offsets,plan.levels[0].offsets);
            for(uint32_t level=0;level<plan.levels.size();level++)
            {
                const split_level_c&split_level=plan.levels[level];
                uint64_t segment_num=split_level.offsets.size()-1;
                copy_between_host_and_device(segment_splits.data,split_level.splits.data(),segment_num,cudaMemcpyHostToDevice,"cudaMemcpy上传");
                copy_between_host_and_device(segment_block_indexes.data,split_level.block_indexes.data(),segment_num*sizeof(int64_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");
                size_t byte_num=temporary.size;
                check_cuda(cub::DeviceSegmentedReduce::Reduce(temporary.data,byte_num,box_input(),boxes.data,(int64_t)segment_num,segment_offsets.data,segment_offsets.data+1,bounding_box_union_c(),empty_box),"cub::DeviceSegmentedReduce::Reduce");
                record_level_kernel<<<grid_size(segment_num,256),256>>>(segment_num,dim,boxes.data,segment_splits.data,segment_block_indexes.data,block_bounds,split_dims.data);
                check_cuda(cudaGetLastError(),"启动记录包围盒的kernel");
                if(level+1==plan.levels.size())
                    break;
                split_key_kernel<<<grid_size(point_num,256),256>>>(point_num,dim,coords,ids,segment_offsets.data,
                    segment_num,split_dims.data,keys.Current());
                check_cuda(cudaGetLastError(),"启动切分键kernel");
                cub::DoubleBuffer<int> positions(position_buffer_a.data,position_buffer_b.data);
                iota_kernel<<<grid_size(point_num,256),256>>>(point_num,positions.Current());
                check_cuda(cudaGetLastError(),"启动iota kernel");
                byte_num=temporary.size;
                check_cuda(cub::DeviceRadixSort::SortPairs(temporary.data,byte_num,keys,positions,point_num,0,
                    32+bit_num_below(segment_num)),"cub::DeviceRadixSort::SortPairs");
                const vector<uint64_t>&next_offsets=plan.levels[level+1].offsets;
                upload_offsets(next_segment_offsets,next_offsets);
                split_side_kernel<<<grid_size(point_num,256),256>>>(point_num,positions.Current(),segment_offsets.data,
                    segment_num,next_segment_offsets.data,next_offsets.size()-1,goes_right.data);
                check_cuda(cudaGetLastError(),"启动分左右的kernel");
                byte_num=temporary.size;
                check_cuda(cub::DeviceScan::ExclusiveSum(temporary.data,byte_num,goes_right.data,right_nums.data,
                    point_num+1),"cub::DeviceScan::ExclusiveSum");
                split_points_kernel<<<grid_size(point_num,256),256>>>(point_num,ids,segment_offsets.data,segment_num,
                    right_nums.data,next_ids);
                check_cuda(cudaGetLastError(),"启动分成两半的kernel");
                swap(ids,next_ids);
                swap(segment_offsets.data,next_segment_offsets.data);
            }
            if(ids!=tree_ids)
                check_cuda(cudaMemcpy(tree_ids,ids,point_num*sizeof(int),cudaMemcpyDeviceToDevice),"cudaMemcpy");
        }

        // ---------- 精确k近邻 ----------
        // 给候选点建一棵kd树（整棵当成一个partition，切分规则和划分partition相同），每个查询点一个线程沿树搜索最近的nearest_num个
        constexpr uint32_t max_exact_nearest_num=16,nearest_leaf_point_num=32;

        __device__ inline bool distance_id_less(float distance1,int id1,float distance2,int id2)
        {
            return distance1<distance2||(distance1==distance2&&id1<id2);
        }

        // 把(distance,id)插进按从近到远排好、最多nearest_num个的名单
        __device__ inline void insert_nearest(float*distances,int*ids,uint32_t&count,uint32_t nearest_num,float distance,int id)
        {
            if(count==nearest_num&&!distance_id_less(distance,id,distances[count-1],ids[count-1]))
                return;
            uint32_t position=count<nearest_num?count:nearest_num-1;
            while(position>0&&distance_id_less(distance,id,distances[position-1],ids[position-1]))
            {
                distances[position]=distances[position-1];
                ids[position]=ids[position-1];
                position--;
            }
            distances[position]=distance;
            ids[position]=id;
            if(count<nearest_num)
                count++;
        }

        // 坐标按kd树顺序排好，叶节点里的点挨着读
        __global__ void gather_coords_kernel(uint64_t point_num,uint32_t dim,const float*coords,const int*ids,float*tree_coords)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position<point_num)
                for(uint32_t d=0;d<dim;d++)
                    tree_coords[position*dim+d]=coords[(uint64_t)ids[position]*dim+d];
        }

        // 和find_canonical_nearest相同：只跳过包围盒距离严格大于当前第nearest_num近距离的子树，距离相同时按点编号取舍，结果和遍历顺序无关
        __global__ void tree_nearest_kernel(uint32_t dim,uint32_t nearest_num,uint64_t query_num,const float*coords,const int*query_ids,const float*tree_coords,const int*tree_ids,const float*block_bounds,const int*block_children,const uint32_t*block_ranges,int*result_ids,int*error_code)
        {
            uint64_t query_index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(query_index>=query_num)
                return;
            float query_coord[max_dim];
            for(uint32_t d=0;d<dim;d++)
                query_coord[d]=coords[(uint64_t)query_ids[query_index]*dim+d];
            float distances[max_exact_nearest_num];
            int ids[max_exact_nearest_num];
            uint32_t count=0;
            int block_stack[search_stack_capacity];
            uint32_t stack_size=0;
            block_stack[stack_size++]=0;
            auto block_distance=[&](int block_id){return canonical_squared_distance_to_block(query_coord,block_bounds+(uint64_t)block_id*2*dim,block_bounds+(uint64_t)block_id*2*dim+dim,dim);};
            while(stack_size>0)
            {
                int block_id=block_stack[--stack_size];
                if(count==nearest_num&&block_distance(block_id)>distances[count-1])
                    continue;
                int left_child_id=block_children[2*block_id],right_child_id=block_children[2*block_id+1];
                if(left_child_id==-1&&right_child_id==-1)
                {
                    for(uint32_t tree_id=block_ranges[2*block_id];tree_id<block_ranges[2*block_id+1];tree_id++)
                        insert_nearest(distances,ids,count,nearest_num,canonical_squared_distance(query_coord,tree_coords+(uint64_t)tree_id*dim,dim),tree_ids[tree_id]);
                    continue;
                }
                // 先压远的子节点，再压近的，近的先出栈
                int near_child_id=left_child_id,far_child_id=right_child_id;
                if(near_child_id!=-1&&far_child_id!=-1&&block_distance(near_child_id)>block_distance(far_child_id))
                {
                    near_child_id=right_child_id;
                    far_child_id=left_child_id;
                }
                if(stack_size+2>search_stack_capacity)
                {
                    atomicExch(error_code,1);
                    return;
                }
                if(far_child_id!=-1)
                    block_stack[stack_size++]=far_child_id;
                if(near_child_id!=-1)
                    block_stack[stack_size++]=near_child_id;
            }
            for(uint32_t rank=0;rank<nearest_num;rank++)
                result_ids[query_index*nearest_num+rank]=rank<count?ids[rank]:-1;
        }

        // ---------- 预测、量化和重建 ----------
        // 压缩和解压共用一个kernel，预测部分完全相同：压缩时由原值算出量化码和重建值，解压时由量化码算出重建值
        struct codec_arguments_c
        {
            uint32_t reference_num;
            float label_abs_eb[2],label_inverse_double_abs_eb[2],label_constant_values[2];
            bool label_is_constant[2];
            const uint64_t*point_offsets,*reference_offsets,*multiplier_offsets;
            const int*reference_ids;//参考点是预测顺序下标
            const uint8_t*fallback_flags;
            const float*weights,*eb_multipliers,*inverse_eb_multipliers;
            const int*prediction_sequences;//压缩时按预测顺序读原值
            const float*values;//压缩时的原值，按点编号
            const uint8_t*labels;//压缩、两种标签时每个预测位置的标签
            int32_t*label_codes[2];//各标签的量化码，在各partition自己的预测位置区间里从头依次存放。压缩时写，解压时读
            uint8_t*label_symbols;//两种标签时按预测顺序，标签预测错了是1。压缩时写，解压时读
            float*unpredictable_values;//压缩时写在各partition自己的预测位置区间里；解压时按partition拼紧，第p个partition的从unpredictable_offsets[p]开始
            const uint64_t*unpredictable_offsets;
            float*reconstructed_values;//按预测顺序
            uint8_t*decoded_labels;//解压、两种标签时每个预测位置解出的标签
            uint32_t*label_code_counts[2],*unpredictable_counts;//每个partition每个标签写了或用了几个量化码、几个不可预测值
        };

        // 和quantize_or_store_unpredictable相同。返回量化码，不可预测时返回int32的最小值，重建值就是原值
        __device__ inline int32_t quantize_value(float value,float prediction,float abs_eb,float inverse_double_abs_eb,float&reconstructed_value)
        {
            float scaled_error=(value-prediction)*inverse_double_abs_eb;
            if(scaled_error>(float)INT32_MIN&&scaled_error<(float)INT32_MAX)
            {
                int32_t code=__float2int_rn(scaled_error);
                reconstructed_value=prediction+(float)code*(2.0f*abs_eb);
                if(fabsf(value-reconstructed_value)<=abs_eb)
                    return code;
            }
            reconstructed_value=value;
            return INT32_MIN;
        }

        // warp里满足条件的线程按线程号依次排在count后面，返回这个线程排到的位置，count加上满足条件的线程数
        __device__ inline uint32_t lane_order_index(bool condition,uint32_t&count)
        {
            uint32_t mask=__ballot_sync(full_warp_mask,condition),index=count+__popc(mask&((1u<<threadIdx.x)-1));
            count+=__popc(mask);
            return index;
        }

        // 一个warp处理一个partition，按预测序列一步一步往前走。同一步的点是各个头在反向构造的同一步标记的，在预测顺序里挨着、头编号依次递减，
        // 它们的参考点都在更早的步里，所以同一步的点可以同时预测。参考点的重建值和标签放在共享内存里。
        // 单标签时和compress_structure_values、decompress_values逐位相同，两种标签时和compress_labels_and_values、decompress_labels_and_values逐位相同
        template<bool two_labels,bool reconstructs>
        __global__ void spatial_codec_kernel(codec_arguments_c arguments)
        {
            extern __shared__ float reconstructed[];
            uint32_t partition_id=blockIdx.x,lane=threadIdx.x;
            uint64_t point_begin=arguments.point_offsets[partition_id],reference_begin=arguments.reference_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,reference_num=arguments.reference_num;
            uint8_t*labels=(uint8_t*)(reconstructed+point_count);
            const float*eb_multipliers=arguments.eb_multipliers+arguments.multiplier_offsets[partition_id];
            const float*inverse_eb_multipliers=arguments.inverse_eb_multipliers+arguments.multiplier_offsets[partition_id];
            uint64_t unpredictable_begin=0,unpredictable_end=0;
            if constexpr(reconstructs)
            {
                unpredictable_begin=arguments.unpredictable_offsets[partition_id];
                unpredictable_end=arguments.unpredictable_offsets[partition_id+1];
            }
            uint32_t unpredictable_count=0,code_counts[2]={0,0};
            for(uint32_t step_begin=0;step_begin<point_count;)
            {
                // 一步只做一个点，它可能参考前一个点
                uint32_t position=step_begin+lane,step_size=1;
                bool active=lane==0;
                uint32_t actual_label=0;
                float prediction=0;
                if(active)
                {
                    uint32_t ref_num=min(position,reference_num);
                    uint64_t ref_begin=reference_begin+standard_reference_offset(position,reference_num);
                    const int*refs=arguments.reference_ids+ref_begin;
                    const float*weights=arguments.weights+ref_begin;
                    auto reference_value=[&](uint32_t index){return reconstructed[refs[index]-point_begin];};
                    if constexpr(two_labels)
                    {
                        // 和predict_fused_spatial_rbf相同：参考点标签的加权和大于0.5时预测为标签1；数值只用同标签的参考点
                        float label_prediction=0;
                        for(uint32_t index=0;index<ref_num;index++)
                            label_prediction+=weights[index]*(float)labels[refs[index]-point_begin];
                        uint32_t predicted_label=label_prediction>0.5f;
                        if constexpr(reconstructs)
                        {
                            actual_label=predicted_label^arguments.label_symbols[point_begin+position];
                            arguments.decoded_labels[point_begin+position]=actual_label;
                        }
                        else
                        {
                            actual_label=arguments.labels[point_begin+position];
                            arguments.label_symbols[point_begin+position]=predicted_label!=actual_label;
                        }
                        labels[position]=actual_label;
                        if(!arguments.label_is_constant[actual_label])
                        {
                            bool has_rbf_weights=!arguments.fallback_flags[point_begin+position],all_refs_match=ref_num>0;
                            usable_reference_sum_c<float> sum;
                            int nearest_ref=-1;
                            for(uint32_t index=0;index<ref_num;index++)
                            {
                                if(labels[refs[index]-point_begin]!=actual_label)
                                    all_refs_match=false;
                                else
                                {
                                    if(nearest_ref<0)
                                        nearest_ref=index;
                                    if(has_rbf_weights)
                                        sum.add(weights[index],reference_value(index));
                                }
                            }
                            if(nearest_ref>=0)
                                prediction=!has_rbf_weights||ref_num<reference_num?reference_value(nearest_ref):
                                    sum.predict(all_refs_match,reference_value(nearest_ref));
                        }
                    }
                    else if(ref_num==10)
                    {
                        // 和predict_value_single_label_10相同，两两相加
                        float pair0=weights[0]*reference_value(0)+weights[1]*reference_value(1),pair1=weights[2]*reference_value(2)+weights[3]*reference_value(3),pair2=weights[4]*reference_value(4)+weights[5]*reference_value(5),pair3=weights[6]*reference_value(6)+weights[7]*reference_value(7),pair4=weights[8]*reference_value(8)+weights[9]*reference_value(9);
                        prediction=(pair0+pair1)+(pair2+pair3)+pair4;
                    }
                    else
                        for(uint32_t index=0;index<ref_num;index++)
                            prediction+=weights[index]*reference_value(index);
                }
                bool has_code=active&&!arguments.label_is_constant[actual_label],unpredictable=false;
                float abs_eb=has_code?arguments.label_abs_eb[actual_label]*eb_multipliers[position]:0,reconstructed_value=arguments.label_constant_values[actual_label];
                if constexpr(reconstructs)
                {
                    // 各标签的量化码和不可预测值按预测顺序依次取用
                    int32_t code=0;
                    for(uint32_t label_id=0;label_id<(two_labels?2u:1u);label_id++)
                    {
                        uint32_t index=lane_order_index(has_code&&actual_label==label_id,code_counts[label_id]);
                        if(has_code&&actual_label==label_id&&index<point_count)
                            code=arguments.label_codes[label_id][point_begin+index];
                    }
                    unpredictable=has_code&&code==INT32_MIN;
                    uint64_t unpredictable_index=unpredictable_begin+lane_order_index(unpredictable,unpredictable_count);
                    if(unpredictable)
                        reconstructed_value=unpredictable_index<unpredictable_end?arguments.unpredictable_values[unpredictable_index]:0;
                    else if(has_code)
                        reconstructed_value=prediction+(float)code*(2.0f*abs_eb);
                }
                else
                {
                    // 各标签的量化码和不可预测值按预测顺序接着写
                    int32_t code=0;
                    float value=0;
                    if(has_code)
                    {
                        value=arguments.values[arguments.prediction_sequences[point_begin+position]];
                        code=quantize_value(value,prediction,abs_eb,arguments.label_inverse_double_abs_eb[actual_label]*inverse_eb_multipliers[position],reconstructed_value);
                        unpredictable=code==INT32_MIN;
                    }
                    for(uint32_t label_id=0;label_id<(two_labels?2u:1u);label_id++)
                    {
                        uint32_t index=lane_order_index(has_code&&actual_label==label_id,code_counts[label_id]);
                        if(has_code&&actual_label==label_id)
                            arguments.label_codes[label_id][point_begin+index]=code;
                    }
                    uint32_t index=lane_order_index(unpredictable,unpredictable_count);
                    if(unpredictable)
                        arguments.unpredictable_values[point_begin+index]=value;
                }
                if(active)
                {
                    arguments.reconstructed_values[point_begin+position]=reconstructed_value;
                    reconstructed[position]=reconstructed_value;
                }
                __syncwarp();
                step_begin+=step_size;
            }
            if(lane==0)
            {
                arguments.unpredictable_counts[partition_id]=unpredictable_count;
                for(uint32_t label_id=0;label_id<(two_labels?2u:1u);label_id++)
                    arguments.label_code_counts[label_id][partition_id]=code_counts[label_id];
            }
        }

        // ---------- 按DAG的层预测 ----------
        // 一个点的层号是它各参考点的层号加1里最大的，没有参考点的点在0层。参考点的层号都比它小，所以同一层的点互不参考，可以同时预测。
        // 反向构造有层号上限，每个partition的层数不多，层数超过max_codec_level_num时退回按步预测
        constexpr uint32_t max_codec_level_num=256;
        constexpr uint32_t level_codec_thread_num=128;

        // 单标签、标签不是常量时按层预测：每个partition一个block，同一层的点分给block里的线程同时做，层与层之间用__syncthreads()对齐。
        // 每个点的预测只用参考点的重建值，和spatial_codec_kernel按预测顺序做的结果逐位相同。量化码按预测位置存放。
        // 压缩时不可预测值先写在自己的预测位置上，最后按预测顺序拼紧到partition区间的开头。
        // 解压时先数出每32个预测位置里有几个不可预测的点，前缀和放在共享内存里，用来找每个不可预测点在码流里的下标
        template<bool reconstructs>
        __global__ void __launch_bounds__(level_codec_thread_num) level_codec_kernel(codec_arguments_c arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums)
        {
            extern __shared__ float reconstructed[];
            __shared__ uint32_t warp_counts[level_codec_thread_num/32];
            uint32_t partition_id=blockIdx.x,thread=threadIdx.x,lane=thread&31,warp=thread>>5;
            uint64_t point_begin=arguments.point_offsets[partition_id],reference_begin=arguments.reference_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,reference_num=arguments.reference_num;
            uint32_t chunk_num=(point_count+31)/32;
            uint32_t*chunk_prefix=(uint32_t*)(reconstructed+point_count);
            const float*eb_multipliers=arguments.eb_multipliers+arguments.multiplier_offsets[partition_id];
            const float*inverse_eb_multipliers=arguments.inverse_eb_multipliers+arguments.multiplier_offsets[partition_id];
            float label_abs_eb=arguments.label_abs_eb[0],inverse_double_abs_eb=arguments.label_inverse_double_abs_eb[0];
            int32_t*codes=arguments.label_codes[0]+point_begin;
            uint64_t unpredictable_begin=0,unpredictable_end=0;
            if constexpr(reconstructs)
            {
                unpredictable_begin=arguments.unpredictable_offsets[partition_id];
                unpredictable_end=arguments.unpredictable_offsets[partition_id+1];
                for(uint32_t chunk=warp;chunk<chunk_num;chunk+=level_codec_thread_num/32)
                {
                    uint32_t position=chunk*32+lane;
                    uint32_t count=__popc(__ballot_sync(full_warp_mask,position<point_count&&codes[position]==INT32_MIN));
                    if(lane==0)
                        chunk_prefix[chunk+1]=count;
                }
                __syncthreads();
                if(thread==0)
                {
                    chunk_prefix[0]=0;
                    for(uint32_t chunk=0;chunk<chunk_num;chunk++)
                        chunk_prefix[chunk+1]+=chunk_prefix[chunk];
                }
                __syncthreads();
            }
            const uint32_t*offsets=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            uint32_t level_num=level_nums[partition_id];
            for(uint32_t level=0;level<level_num;level++)
            {
                uint32_t end=offsets[level+1];
                for(uint32_t index=offsets[level]+thread;index<end;index+=level_codec_thread_num)
                {
                    uint32_t position=level_order[point_begin+index],ref_num=min(position,reference_num);
                    uint64_t ref_begin=reference_begin+standard_reference_offset(position,reference_num);
                    const int*refs=arguments.reference_ids+ref_begin;
                    const float*weights=arguments.weights+ref_begin;
                    auto reference_value=[&](uint32_t index){return reconstructed[refs[index]-point_begin];};
                    float prediction=0;
                    if(ref_num==10)
                    {
                        // 和predict_value_single_label_10相同，两两相加
                        float pair0=weights[0]*reference_value(0)+weights[1]*reference_value(1),pair1=weights[2]*reference_value(2)+weights[3]*reference_value(3),pair2=weights[4]*reference_value(4)+weights[5]*reference_value(5),pair3=weights[6]*reference_value(6)+weights[7]*reference_value(7),pair4=weights[8]*reference_value(8)+weights[9]*reference_value(9);
                        prediction=(pair0+pair1)+(pair2+pair3)+pair4;
                    }
                    else
                        for(uint32_t index=0;index<ref_num;index++)
                            prediction+=weights[index]*reference_value(index);
                    float abs_eb=label_abs_eb*eb_multipliers[position],reconstructed_value;
                    if constexpr(reconstructs)
                    {
                        int32_t code=codes[position];
                        if(code==INT32_MIN)
                        {
                            uint64_t unpredictable_index=unpredictable_begin+chunk_prefix[position>>5];
                            for(uint32_t earlier=position&~31u;earlier<position;earlier++)
                                unpredictable_index+=codes[earlier]==INT32_MIN;
                            reconstructed_value=unpredictable_index<unpredictable_end?arguments.unpredictable_values[unpredictable_index]:0;
                        }
                        else
                            reconstructed_value=prediction+(float)code*(2.0f*abs_eb);
                    }
                    else
                    {
                        float value=arguments.values[arguments.prediction_sequences[point_begin+position]];
                        int32_t code=quantize_value(value,prediction,abs_eb,inverse_double_abs_eb*inverse_eb_multipliers[position],reconstructed_value);
                        codes[position]=code;
                        if(code==INT32_MIN)
                            arguments.unpredictable_values[point_begin+position]=value;
                    }
                    arguments.reconstructed_values[point_begin+position]=reconstructed_value;
                    reconstructed[position]=reconstructed_value;
                }
                __syncthreads();
            }
            uint32_t unpredictable_count=0;
            if constexpr(reconstructs)
                unpredictable_count=chunk_prefix[chunk_num];
            else
                // 每轮看level_codec_thread_num个预测位置，读完这一轮的值再写，写的位置不超过自己的预测位置，不会盖掉还没读的值
                for(uint32_t round_begin=0;round_begin<point_count;round_begin+=level_codec_thread_num)
                {
                    uint32_t position=round_begin+thread;
                    bool unpredictable=position<point_count&&codes[position]==INT32_MIN;
                    float value=unpredictable?arguments.unpredictable_values[point_begin+position]:0;
                    uint32_t mask=__ballot_sync(full_warp_mask,unpredictable);
                    if(lane==0)
                        warp_counts[warp]=__popc(mask);
                    __syncthreads();
                    uint32_t index=unpredictable_count+__popc(mask&((1u<<lane)-1));
                    for(uint32_t other=0;other<level_codec_thread_num/32;other++)
                    {
                        if(other<warp)
                            index+=warp_counts[other];
                        unpredictable_count+=warp_counts[other];
                    }
                    if(unpredictable)
                        arguments.unpredictable_values[point_begin+index]=value;
                    __syncthreads();
                }
            if(thread==0)
            {
                arguments.label_code_counts[0][partition_id]=point_count;
                arguments.unpredictable_counts[partition_id]=unpredictable_count;
            }
        }

        // 每个partition一个block。共享内存放这个partition的重建值，两种标签时后面再放标签，超过48 KB时要先声明
        template<bool two_labels,bool reconstructs>
        void launch_spatial_codec_kernel(uint32_t partition_num,uint32_t maximum_point_count,const codec_arguments_c&arguments)
        {
            size_t shared_byte_num=(size_t)maximum_point_count*(sizeof(float)+(two_labels?1:0));
            if(shared_byte_num>48*1024)
                check_cuda(cudaFuncSetAttribute(spatial_codec_kernel<two_labels,reconstructs>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared_byte_num),"cudaFuncSetAttribute");
            spatial_codec_kernel<two_labels,reconstructs><<<partition_num,32,shared_byte_num>>>(arguments);
        }

        // 每个partition一个block，共享内存放重建值，解压时后面再放每32个位置的不可预测点数的前缀和
        template<bool reconstructs>
        void launch_level_codec_kernel(uint32_t partition_num,uint32_t maximum_point_count,const codec_arguments_c&arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums)
        {
            size_t shared_byte_num=(size_t)maximum_point_count*sizeof(float)+(reconstructs?((maximum_point_count+31)/32+1)*sizeof(uint32_t):0);
            if(shared_byte_num>48*1024)
                check_cuda(cudaFuncSetAttribute(level_codec_kernel<reconstructs>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared_byte_num),"cudaFuncSetAttribute");
            level_codec_kernel<reconstructs><<<partition_num,level_codec_thread_num,shared_byte_num>>>(arguments,level_order,level_offsets,level_nums);
        }

        // ---------- 分partition Rice编码：压缩、解压各一个kernel ----------
        // 单标签、标签不是常量，或者两种标签、最多一个标签要预测时可用，要有按层预测的排列，码流格式见rice_codec.hpp。
        // 压缩：每个block按领号顺序处理一个partition，先按层预测和量化，再给每串码选写法、算出每组的比特数和k，
        // 用decoupled look-back得到这个partition在输出里的起点（字节），然后按位或写码流（输出先清零）。领号保证编号小的partition都已经开始，不会死等。
        // 解压：每个block处理一个partition，0号warp解出全部量化码（同一组的32个码同时解），再按层重建，直接按点编号写出
        constexpr uint32_t rice_thread_num=128,rice_warp_num=rice_thread_num/32;
        constexpr uint32_t rice_zero_group=0xffffffffu,rice_tail_word_num=128;

        // 一批slice一起压缩或解压时每个slice自己的参数：各标签的误差界和常量值、跨slice预测，以及同一批里要等哪些slice
        struct rice_slice_c
        {
            float label_abs_eb[2],label_inverse_double_abs_eb[2],label_constant_values[2];
            bool label_is_constant[2];
            uint32_t cross_mode,label_cross_mode;
            bool spatial_residual;
            float cross_weights[2];
            const float*cross_left,*cross_right;
            const uint8_t*cross_left_labels,*cross_right_labels,*label_cross_left,*label_cross_right;
            int32_t wait_slices[4];//同一批里的参考slice（批内编号），没有是-1
            bool structural_labels;
            int64_t structural_height_limit;
            // 这个slice按预测顺序的重建值和标签写到哪里。要留给后面的批参考的直接写进参考slice的显存，不用再复制。
            // 没有别的slice参考的不写重建值，是空指针
            // 单标签时重建值按层的顺序存，和参考点、权重一样，见rice_load_level_point；两种标签时按预测顺序存
            float*reconstructed_values;
            uint8_t*labels;
            // 同一批里相邻、互不参考的slice是一组，这是组里的第一个slice和组的大小，见rice_ticket_stream
            uint32_t group_begin,group_num;
            uint32_t time_index,height_index;//数据按列放时，这个slice在哪一列块、是列里的第几个，见rice_gather_columns
        };

        // 压缩一个slice的结果：码流在输出里从第几个字节开始、有几个字节，编好的两张表有几个字节，标签1有几个点
        struct rice_slice_result_c
        {
            unsigned long long stream_byte_begin,stream_byte_num;
            uint32_t table_byte_num,label_one_num;
        };

        constexpr uint32_t rice_values_ready=1,rice_reconstructed=2;

        // 解完一个码流以后，重建这个partition的block还要用的：不可预测点的原值从第几位开始、有几个，码有几个
        struct rice_decoded_stream_c
        {
            unsigned long long value_bit;
            uint32_t unpredictable_num,code_num;
            uint32_t quiet;//码全是0，也没有不可预测点
        };

        struct rice_arguments_c
        {
            uint32_t slice_num;
            // 一批slice：第b个slice的按点数组从b*point_num开始，按partition的数组从b*partition_num开始；
            // done_flags在(slice,partition)的原值排好（解压时是码流解完）以后写rice_values_ready，
            // 重建完以后写rice_reconstructed，
            // 用到它的block等到再开始。最后多一个：分组时有码流比临时位置长，这一批要不分组重做
            const rice_slice_c*slices;
            uint32_t*done_flags;
            uint64_t point_num;
            // 按有效层数分标签时：各点的有效层数（按点编号），这个slice的层号减偏移，见gpu_value_codec_input_c
            const uint32_t*active_level_counts;
            bool structural_labels;
            int64_t structural_height_limit;
            uint32_t*words;//码流，各partition按编号依次按字节拼接，末尾多留一些清零的字；压缩前要清零
            // 压缩时在GPU上编两张表（各partition码流的字节数和第0个码，见rice_encode_tables），每个slice编在自己的
            // table_word_bound个字里。table_values是编的时候放各项的z的地方，每个slice两串，各partition_num个
            uint32_t*table_words,*table_values;
            uint64_t table_word_bound;
            rice_slice_result_c*slice_results;
            const unsigned long long*partition_byte_begins;//解压时各partition码流的起点（字节），最后再加一个终点
            unsigned long long*lookback_states;
            uint32_t*ticket;
            uint32_t epoch;
            uint32_t*error_flags;//解压时码流和内容对不上的partition记成1
            rice_decoded_stream_c*decoded_streams;//解压时各码流的解码结果
            float*point_order_values;//解压时按点编号写
            // 数据按列放时（同一个点的各层挨在一起，即[时间][点][层]，和模型输出的文件相同），整个field在这里，
            // 压缩时读、解压时写。column_height是一列几个数，1表示不按列放
            float*columns;
            uint32_t column_height;
            // 解压时这一批能写完整列的几个时间。[第几个时间][层]的重建值在哪里，在这一批里时要等第几个slice（不在是-1）
            uint32_t column_time_num;
            const uint32_t*column_times;
            const float*const*column_sources;
            const int32_t*column_wait_slices;
            const uint16_t*level_references;//按层排好的参考点、权重和点编号，见level_layout_kernel
            const float*level_weights;
            const int*level_point_ids;
            // 按层排好的误差界倍数和倒数。没有RBF权重的点，倍数的符号是负的
            const float*level_multipliers,*level_inverse_multipliers;
            // 跨slice预测，见gpu_value_codec_input_c：参考slice按预测顺序的重建值
            const float*cross_left,*cross_right;
            const uint8_t*cross_left_labels,*cross_right_labels;//两种标签时数值参考slice同一点的标签
            const uint8_t*label_cross_left,*label_cross_right;//两种标签时标签参考slice同一点的标签
            float cross_weights[2];
            uint32_t cross_mode,label_cross_mode;
            bool spatial_residual;
            int32_t*first_codes;//各partition的第0个码：压缩时写（int32的最小值表示不记），解压时读
            uint32_t*run_positions,*run_values;//零游程写法时非0码的位置和z-1，各partition从2*point_begin开始，两串码各占point_count个
            int32_t*codes;//量化码按预测位置放在显存里，各partition从point_begin开始；放在共享内存里会让一个SM能放的block变少
            // 两种标签时：拼紧的码、每个码所在的预测位置，按数值分标签的规则，各partition标签1的点数，解压时按点编号和按预测顺序的标签
            int32_t*compact_codes;
            int*code_positions;
            uint8_t label_comparison;
            double label_threshold;
            uint32_t*label_one_counts;
            uint8_t*prediction_order_labels;//这个slice的，见rice_slice_c
        };

        // 把value的低n位（n不超过32）按位或进码流，从第bit位开始
        __device__ inline void rice_or_bits(uint32_t*words,uint64_t bit,uint64_t value,uint32_t n)
        {
            if(n==0)
                return;
            uint64_t shifted=(value&(n==32?0xffffffffull:((1ull<<n)-1)))<<(bit&31);
            if((uint32_t)shifted)
                atomicOr(words+(bit>>5),(uint32_t)shifted);
            if(shifted>>32)
                atomicOr(words+(bit>>5)+1,(uint32_t)(shifted>>32));
        }

        __device__ inline void rice_write_gamma(uint32_t*words,uint64_t bit,uint32_t x)
        {
            uint64_t pattern=rice_gamma_pattern(x);
            uint32_t bit_num=rice_gamma_bits(x);
            rice_or_bits(words,bit,pattern,min(bit_num,32u));
            if(bit_num>32)
                rice_or_bits(words,bit+32,pattern>>32,bit_num-32);
        }

        // decoupled look-back的状态：高16位是这次启动的编号（旧启动留下的不算数），中间2位是状态，低46位是字节数。
        // 状态1：只有自己的字节数；2：包含自己的前缀和；3：只有自己的字节数，码流在临时位置，等搬运的block来搬
        __device__ inline unsigned long long rice_lookback_state(uint32_t epoch,uint32_t flag,uint64_t value)
        {
            return ((unsigned long long)epoch<<48)|((unsigned long long)flag<<46)|value;
        }

        // 返回编号更小的各partition的字节数之和，并把自己的状态换成包含自己的前缀和
        __device__ inline uint64_t rice_lookback(unsigned long long*states,uint32_t epoch,uint32_t partition_id,
            uint64_t byte_num)
        {
            uint64_t prefix=0;
            for(int64_t other=(int64_t)partition_id-1;other>=0;)
            {
                unsigned long long state=atomicAdd(states+other,0ull);
                uint32_t flag=(state>>46)&3u;
                if((uint32_t)(state>>48)!=epoch||flag==0)
                    continue;
                prefix+=state&((1ull<<46)-1);
                if(flag==2)
                    break;
                other--;
            }
            atomicExch(states+partition_id,rice_lookback_state(epoch,2,prefix+byte_num));
            return prefix;
        }

        // 0号线程或0号warp顺序读码流用：从第bit位起取32比特（码流末尾多留了清零的字）
        __device__ inline uint32_t rice_window(const uint32_t*words,uint64_t bit)
        {
            uint64_t word=bit>>5;
            return (uint32_t)((((uint64_t)words[word+1]<<32)|words[word])>>(bit&31));
        }

        __device__ inline uint32_t rice_get_bits(const uint32_t*words,uint64_t&bit,uint32_t bit_num)
        {
            if(bit_num==0)
                return 0;
            uint32_t value=rice_window(words,bit)&(bit_num==32?0xffffffffu:((1u<<bit_num)-1));
            bit+=bit_num;
            return value;
        }

        __device__ inline uint32_t rice_get_gamma(const uint32_t*words,uint64_t&bit,bool&error)
        {
            uint32_t window=rice_window(words,bit);
            if(window==0)
            {
                error=true;
                return 1;
            }
            uint32_t zeros=__ffs(window)-1;
            bit+=zeros;
            return __brev(rice_get_bits(words,bit,zeros+1))>>(31-zeros);
        }

        // 一个warp里coded的线程各有一个值z，参数k时这一段最少的比特数和对应的k（一样少时取小的）
        __device__ inline uint32_t rice_warp_best_k(uint32_t z,bool coded,uint32_t&best_bits)
        {
            uint32_t best_k=0;
            best_bits=0xffffffffu;
            for(uint32_t k=0;k<=rice_max_k;k++)
            {
                uint32_t bits=__reduce_add_sync(full_warp_mask,coded?rice_code_bits(z,k):0u);
                if(bits<best_bits)
                {
                    best_bits=bits;
                    best_k=k;
                }
            }
            return best_k;
        }

        // 全warp一起写一段（见rice_codec.hpp）：coded的线程写自己的z，从第base位开始
        __device__ inline void rice_write_section(uint32_t*words,uint64_t base,uint32_t z,uint32_t k,bool coded,uint32_t lane)
        {
            uint32_t lower_mask=(1u<<lane)-1,coded_mask=__ballot_sync(full_warp_mask,coded);
            uint32_t coded_num=__popc(coded_mask),rank=__popc(coded_mask&lower_mask);
            uint32_t q=min(z>>k,rice_escape_quotient),unary_bits=coded?q+1:0,prefix=unary_bits;
            for(uint32_t offset=1;offset<32;offset<<=1)
            {
                uint32_t other=__shfl_up_sync(full_warp_mask,prefix,offset);
                if(lane>=offset)
                    prefix+=other;
            }
            uint32_t unary_total=__shfl_sync(full_warp_mask,prefix,31);
            bool escaped=coded&&q==rice_escape_quotient;
            uint32_t escape_mask=__ballot_sync(full_warp_mask,escaped);
            uint64_t unary_begin=base+(uint64_t)coded_num*k,escape_begin=unary_begin+unary_total;
            if(coded)
            {
                rice_or_bits(words,base+(uint64_t)rank*k,z,k);
                uint64_t unary_bit=unary_begin+prefix-unary_bits;
                rice_or_bits(words,unary_bit,0xffffffffu,min(q,32u));
                if(q>32)
                    rice_or_bits(words,unary_bit+32,0xffffffffu,q-32);
            }
            if(escaped)
                rice_or_bits(words,escape_begin+32ull*__popc(escape_mask&lower_mask),z,32);
        }

        // 0号warp读一段：coded_mask标出的线程得到自己的z，bit前进到段尾。同一段的32个值同时解出：低k位在定长的部分里；
        // 商的部分里第r个0标出第r个值的商的结尾，每个线程看96比特，数出各自范围里的0，再找到自己那个值的结尾
        __device__ inline uint32_t rice_read_section(const uint32_t*words,uint64_t&bit,uint32_t k,uint32_t coded_mask,uint32_t lane,bool&error)
        {
            uint32_t lower_mask=(1u<<lane)-1,coded_num=__popc(coded_mask),rank=__popc(coded_mask&lower_mask);
            bool coded=(coded_mask>>lane)&1u;
            if(coded_num==0)
                return 0;
            uint32_t remainder=coded&&k>0?rice_window(words,bit+(uint64_t)rank*k)&((1u<<k)-1):0;
            uint64_t unary_begin=bit+(uint64_t)coded_num*k;
            uint32_t zero_words[3],zero_count=0;
            for(uint32_t part=0;part<3;part++)
            {
                zero_words[part]=~rice_window(words,unary_begin+96ull*lane+32*part);
                zero_count+=__popc(zero_words[part]);
            }
            uint32_t zero_prefix=zero_count;
            for(uint32_t offset=1;offset<32;offset<<=1)
            {
                uint32_t other=__shfl_up_sync(full_warp_mask,zero_prefix,offset);
                if(lane>=offset)
                    zero_prefix+=other;
            }
            zero_prefix-=zero_count;
            // 第rank个0所在的线程：zero_prefix不超过rank的最后一个线程
            uint32_t target=coded?rank:0,owner=0;
            for(uint32_t step=16;step>0;step>>=1)
            {
                uint32_t candidate=owner+step,candidate_prefix=__shfl_sync(full_warp_mask,zero_prefix,candidate&31);
                if(candidate<32&&candidate_prefix<=target)
                    owner=candidate;
            }
            uint32_t owner_prefix=__shfl_sync(full_warp_mask,zero_prefix,owner),local=target-owner_prefix+1,end=0;
            uint32_t owner_words[3];
            for(uint32_t part=0;part<3;part++)
                owner_words[part]=__shfl_sync(full_warp_mask,zero_words[part],owner);
            for(uint32_t part=0;part<3;part++)
            {
                uint32_t part_count=__popc(owner_words[part]);
                if(local<=part_count)
                {
                    end=96*owner+32*part+__fns(owner_words[part],0,local);
                    break;
                }
                local-=part_count;
            }
            // 上一个值的商结尾在排在前一个的线程手里
            uint32_t previous_lane=coded&&rank>0?__fns(coded_mask,0,rank):lane;
            int64_t previous_end=__shfl_sync(full_warp_mask,end,previous_lane);
            if(!coded||rank==0)
                previous_end=-1;
            uint32_t q=(uint32_t)((int64_t)end-previous_end-1);
            uint32_t last_end=__shfl_sync(full_warp_mask,end,__fns(coded_mask,0,coded_num));
            uint32_t total_zeros=__shfl_sync(full_warp_mask,zero_prefix,31)+__shfl_sync(full_warp_mask,zero_count,31);
            if(__any_sync(full_warp_mask,coded&&q>rice_escape_quotient)||total_zeros<coded_num)
                error=true;
            bool escaped=coded&&q==rice_escape_quotient;
            uint32_t escape_mask=__ballot_sync(full_warp_mask,escaped);
            uint64_t escape_begin=unary_begin+last_end+1;
            uint32_t z=escaped?rice_window(words,escape_begin+32ull*__popc(escape_mask&lower_mask)):(q<<k)|remainder;
            bit=escape_begin+32ull*__popc(escape_mask);
            return coded?z:0;
        }

        // 一串码的计划：5种写法各自的比特数（含前缀），选中的写法，非0码数
        struct rice_sequence_plan_c
        {
            uint32_t mode_bits[rice_mode_num];
            uint32_t mode,nonzero_num;
        };

        // 不分层的几遍，每个线程一次先读好这么多个点，等待叠在一起
        constexpr uint32_t rice_load_ahead_num=4;

        // 全block一起调用：算出一串count个码5种写法的比特数，选最少的，再把这种写法每组（零游程时是每批）的比特数和k放进items：
        // 稠密写法是(比特数<<4)|k，全0组是rice_zero_group；零游程是(比特数<<8)|(kr<<4)|kv。
        // 零游程要的非0码位置和z-1放在run_positions、run_values里，写码流时还要用
        // binary时码只有0和1，零游程写法不写值，见rice_codec.hpp
        template<typename T_get>
        __device__ void rice_plan_sequence(uint32_t count,const T_get&get_z,uint32_t*items,uint32_t*run_positions,uint32_t*run_values,rice_sequence_plan_c&plan,uint32_t*warp_counts,uint32_t thread,bool binary=false)
        {
            uint32_t lane=thread&31,warp=thread>>5,group_num=(count+31)/32;
            if(thread==0)
            {
                for(uint32_t mode=0;mode<rice_mode_num;mode++)
                    plan.mode_bits[mode]=0;
                plan.nonzero_num=0;
            }
            __syncthreads();
            uint32_t dense_bits[rice_mode_num-1]={0,0,0,0};
            for(uint32_t group=warp;group<group_num;group+=rice_warp_num)
            {
                uint32_t index=group*32+lane,z=index<count?get_z(index):0,nonzero_mask=__ballot_sync(full_warp_mask,z!=0);
                if(lane==0)
                    items[group]=nonzero_mask?0:rice_zero_group;
                if(nonzero_mask==0)
                    continue;
                uint32_t len=min(32u,count-group*32);
                for(uint32_t mode=1;mode<rice_mode_num;mode++)
                {
                    uint32_t subgroup_size=rice_mode_subgroup_size(mode),bits=0;
                    rice_warp_best_k(z,(rice_coded_mask(nonzero_mask,len,subgroup_size)>>lane)&1u,bits);
                    dense_bits[mode-1]+=4+rice_subgroup_num(len,subgroup_size)+bits;
                }
            }
            if(lane==0)
                for(uint32_t mode=1;mode<rice_mode_num;mode++)
                    atomicAdd(&plan.mode_bits[mode],dense_bits[mode-1]);
            // 零游程：把非0码按先后拼紧
            uint32_t rank_begin=0;
            for(uint32_t round_begin=0;round_begin<count;round_begin+=rice_thread_num)
            {
                uint32_t index=round_begin+thread,z=index<count?get_z(index):0;
                uint32_t mask=__ballot_sync(full_warp_mask,z!=0);
                if(lane==0)
                    warp_counts[warp]=__popc(mask);
                __syncthreads();
                uint32_t rank=rank_begin+__popc(mask&((1u<<lane)-1)),round_count=0;
                for(uint32_t other=0;other<rice_warp_num;other++)
                {
                    if(other<warp)
                        rank+=warp_counts[other];
                    round_count+=warp_counts[other];
                }
                if(z!=0)
                {
                    run_positions[rank]=index;
                    run_values[rank]=z-1;
                }
                rank_begin+=round_count;
                __syncthreads();
            }
            uint32_t nonzero_num=rank_begin,batch_num=(nonzero_num+31)/32,run_bits=0;
            auto load_run=[&](uint32_t batch,uint32_t&run,uint32_t&value)
            {
                uint32_t rank=batch*32+lane;
                bool valid=rank<nonzero_num;
                run=valid?run_positions[rank]-(rank>0?run_positions[rank-1]+1:0):0;
                value=valid?run_values[rank]:0;
                return valid;
            };
            for(uint32_t batch=warp;batch<batch_num;batch+=rice_warp_num)
            {
                uint32_t run,value,bits_r=0,bits_v=0;
                bool valid=load_run(batch,run,value);
                rice_warp_best_k(run,valid,bits_r);
                if(!binary)
                    rice_warp_best_k(value,valid,bits_v);
                run_bits+=(binary?4:8)+bits_r+bits_v;
            }
            if(lane==0)
                atomicAdd(&plan.mode_bits[0],run_bits);
            __syncthreads();
            if(thread==0)
            {
                // 稠密写法里全0组游程的gamma，几种小组大小都一样
                uint32_t gamma_total=0,run=0;
                for(uint32_t group=0;group<group_num;group++)
                    if(items[group]==rice_zero_group)
                        run++;
                    else
                    {
                        gamma_total+=rice_gamma_bits(run+1);
                        run=0;
                    }
                if(run>0)
                    gamma_total+=rice_gamma_bits(run+1);
                plan.nonzero_num=nonzero_num;
                plan.mode_bits[0]+=rice_mode_header_bits(0)+rice_gamma_bits(nonzero_num+1);
                plan.mode=0;
                for(uint32_t mode=1;mode<rice_mode_num;mode++)
                {
                    plan.mode_bits[mode]+=rice_mode_header_bits(mode)+gamma_total;
                    if(plan.mode_bits[mode]<plan.mode_bits[plan.mode])
                        plan.mode=mode;
                }
            }
            __syncthreads();
            uint32_t mode=plan.mode;
            if(mode==0)
                for(uint32_t batch=warp;batch<batch_num;batch+=rice_warp_num)
                {
                    uint32_t run,value,bits_r=0,bits_v=0;
                    bool valid=load_run(batch,run,value);
                    uint32_t run_k=rice_warp_best_k(run,valid,bits_r),value_k=binary?0:rice_warp_best_k(value,valid,bits_v);
                    if(lane==0)
                        items[batch]=(((binary?4:8)+bits_r+bits_v)<<8)|(run_k<<4)|value_k;
                }
            else
            {
                uint32_t subgroup_size=rice_mode_subgroup_size(mode);
                for(uint32_t group=warp;group<group_num;group+=rice_warp_num)
                {
                    if(items[group]==rice_zero_group)
                        continue;
                    uint32_t index=group*32+lane,z=index<count?get_z(index):0,nonzero_mask=__ballot_sync(full_warp_mask,z!=0);
                    uint32_t len=min(32u,count-group*32),bits=0;
                    uint32_t k=rice_warp_best_k(z,(rice_coded_mask(nonzero_mask,len,subgroup_size)>>lane)&1u,bits);
                    if(lane==0)
                        items[group]=((4+rice_subgroup_num(len,subgroup_size)+bits)<<4)|k;
                }
            }
            __syncthreads();
        }

        // 每个block把一个partition的误差界倍数按层排好，没有RBF权重的点倍数取负
        __global__ void level_multiplier_kernel(codec_arguments_c arguments,const uint16_t*level_order,
            float*multipliers,float*inverse_multipliers)
        {
            uint32_t partition_id=blockIdx.x;
            uint64_t offset=arguments.multiplier_offsets[partition_id],end=arguments.point_offsets[partition_id+1];
            for(uint64_t index=arguments.point_offsets[partition_id]+threadIdx.x;index<end;index+=blockDim.x)
            {
                uint32_t position=level_order[index];
                float multiplier=arguments.eb_multipliers[offset+position];
                bool fallback=arguments.fallback_flags[arguments.point_offsets[partition_id]+position]!=0;
                multipliers[index]=fallback?-multiplier:multiplier;
                inverse_multipliers[index]=arguments.inverse_eb_multipliers[offset+position];
            }
        }

        // 编码要反复读量化码。按层那一遍做完以后共享内存空出来，先把前count个码（折叠成非负整数）搬进去，每个16位，
        // 放不下的记65535，用到时再读原来的码
        template<typename T_get>
        __device__ inline void rice_cache_codes(uint32_t count,const T_get&get_z,uint16_t*cache,uint32_t thread)
        {
            for(uint32_t first=thread;first<count;first+=rice_load_ahead_num*rice_thread_num)
            {
                uint32_t z[rice_load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    z[ahead]=get_z(min(first+ahead*rice_thread_num,count-1));
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    if(first+ahead*rice_thread_num<count)
                        cache[first+ahead*rice_thread_num]=(uint16_t)min(z[ahead],65535u);
            }
            __syncthreads();
        }

        // 0号线程：一串码从partition码流的第bit位开始，排好每组（每批）的起点（相对partition码流开头），返回这串码结束的位置
        __device__ inline uint32_t rice_place_sequence(uint32_t bit,uint32_t count,const rice_sequence_plan_c&plan,const uint32_t*items,uint32_t*offsets)
        {
            bit+=rice_mode_header_bits(plan.mode);
            if(plan.mode==0)
            {
                bit+=rice_gamma_bits(plan.nonzero_num+1);
                for(uint32_t batch=0;batch<(plan.nonzero_num+31)/32;batch++)
                {
                    offsets[batch]=bit;
                    bit+=items[batch]>>8;
                }
                return bit;
            }
            uint32_t group_num=(count+31)/32;
            int64_t previous=-1;
            for(uint32_t group=0;group<group_num;group++)
                if(items[group]!=rice_zero_group)
                {
                    bit+=rice_gamma_bits(group-previous);
                    offsets[group]=bit;
                    bit+=items[group]>>4;
                    previous=group;
                }
            if(previous+1<group_num)
                bit+=rice_gamma_bits(group_num-previous);
            return bit;
        }

        // 全block一起写一串码，这串码从partition码流的第begin位开始，partition码流从全局第stream_bit位开始
        template<typename T_get>
        __device__ void rice_write_sequence(uint32_t*words,uint64_t stream_bit,uint32_t begin,uint32_t count,const T_get&get_z,const rice_sequence_plan_c&plan,const uint32_t*items,const uint32_t*offsets,const uint32_t*run_positions,const uint32_t*run_values,uint32_t thread,bool binary=false)
        {
            uint32_t lane=thread&31,warp=thread>>5,mode=plan.mode,group_num=(count+31)/32;
            if(thread==0)
            {
                rice_or_bits(words,stream_bit+begin,rice_mode_header_pattern(mode),rice_mode_header_bits(mode));
                uint32_t bit=begin+rice_mode_header_bits(mode);
                if(mode==0)
                    rice_write_gamma(words,stream_bit+bit,plan.nonzero_num+1);
                else
                {
                    int64_t previous=-1;
                    for(uint32_t group=0;group<group_num;group++)
                        if(items[group]!=rice_zero_group)
                        {
                            uint32_t run=group-previous;
                            rice_write_gamma(words,stream_bit+offsets[group]-rice_gamma_bits(run),run);
                            bit=offsets[group]+(items[group]>>4);
                            previous=group;
                        }
                    if(previous+1<group_num)
                        rice_write_gamma(words,stream_bit+bit,group_num-previous);
                }
            }
            if(mode==0)
            {
                uint32_t nonzero_num=plan.nonzero_num;
                for(uint32_t batch=warp;batch<(nonzero_num+31)/32;batch+=rice_warp_num)
                {
                    uint32_t rank=batch*32+lane,item=items[batch],run_k=(item>>4)&15u,value_k=item&15u;
                    bool valid=rank<nonzero_num;
                    uint32_t run=valid?run_positions[rank]-(rank>0?run_positions[rank-1]+1:0):0,value=valid?run_values[rank]:0;
                    uint64_t base=stream_bit+offsets[batch];
                    if(binary)
                    {
                        if(lane==0)
                            rice_or_bits(words,base,run_k,4);
                        rice_write_section(words,base+4,run,run_k,valid,lane);
                        continue;
                    }
                    if(lane==0)
                        rice_or_bits(words,base,(value_k<<4)|run_k,8);
                    uint32_t run_section_bits=__reduce_add_sync(full_warp_mask,valid?rice_code_bits(run,run_k):0u);
                    rice_write_section(words,base+8,run,run_k,valid,lane);
                    rice_write_section(words,base+8+run_section_bits,value,value_k,valid,lane);
                }
                return;
            }
            uint32_t subgroup_size=rice_mode_subgroup_size(mode);
            for(uint32_t group=warp;group<group_num;group+=rice_warp_num)
            {
                uint32_t item=items[group];
                if(item==rice_zero_group)
                    continue;
                uint32_t index=group*32+lane,z=index<count?get_z(index):0,nonzero_mask=__ballot_sync(full_warp_mask,z!=0);
                uint32_t len=min(32u,count-group*32),k=item&15u,sub_num=rice_subgroup_num(len,subgroup_size);
                uint64_t base=stream_bit+offsets[group];
                if(lane==0)
                {
                    rice_or_bits(words,base,k,4);
                    rice_or_bits(words,base+4,rice_subgroup_flags(nonzero_mask,len,subgroup_size),sub_num);
                }
                rice_write_section(words,base+4+sub_num,z,k,(rice_coded_mask(nonzero_mask,len,subgroup_size)>>lane)&1u,lane);
            }
        }

        // 一个warp从第bit位起解一串count个码，set_z(i,z)写出第i个码（全0的位置也写0）。码流不对时返回false
        template<typename T_set>
        __device__ bool rice_decode_sequence(const uint32_t*words,uint64_t end_bit,uint64_t&bit,uint32_t count,const T_set&set_z,uint32_t lane,bool binary=false)
        {
            uint32_t mode=min((uint32_t)__ffs(~(rice_window(words,bit)&15u))-1,rice_mode_num-1);
            bit+=rice_mode_header_bits(mode);
            bool error=false;
            if(mode==0)
            {
                uint32_t nonzero_num=rice_get_gamma(words,bit,error)-1;
                if(error||nonzero_num>count)
                    return false;
                for(uint32_t index=lane;index<count;index+=32)
                    set_z(index,0u);
                __syncwarp();
                uint64_t position_begin=0;
                for(uint32_t batch_begin=0;batch_begin<nonzero_num;batch_begin+=32)
                {
                    uint32_t len=min(32u,nonzero_num-batch_begin),mask=len>=32?0xffffffffu:((1u<<len)-1);
                    uint32_t run_k=rice_get_bits(words,bit,4),value_k=binary?0:rice_get_bits(words,bit,4);
                    uint32_t run=rice_read_section(words,bit,run_k,mask,lane,error);
                    uint32_t value=binary?0:rice_read_section(words,bit,value_k,mask,lane,error);
                    bool valid=lane<len;
                    uint32_t step=valid?run+1:0,prefix=step;
                    for(uint32_t offset=1;offset<32;offset<<=1)
                    {
                        uint32_t other=__shfl_up_sync(full_warp_mask,prefix,offset);
                        if(lane>=offset)
                            prefix+=other;
                    }
                    uint64_t position=position_begin+prefix-1;
                    if(__any_sync(full_warp_mask,valid&&(position>=count||value==0xffffffffu))||error||bit>end_bit)
                        return false;
                    if(valid)
                        set_z((uint32_t)position,value+1);
                    position_begin+=__shfl_sync(full_warp_mask,prefix,31);
                }
                __syncwarp();
                return true;
            }
            uint32_t subgroup_size=rice_mode_subgroup_size(mode),group_num=(count+31)/32;
            for(uint32_t group=0;group<group_num;)
            {
                uint32_t run=rice_get_gamma(words,bit,error)-1;
                if(error||run>group_num-group)
                    return false;
                for(uint32_t zero_group=group;zero_group<group+run;zero_group++)
                    if(zero_group*32+lane<count)
                        set_z(zero_group*32+lane,0u);
                group+=run;
                if(group==group_num)
                    break;
                uint32_t len=min(32u,count-group*32),k=rice_get_bits(words,bit,4);
                uint32_t flags=rice_get_bits(words,bit,rice_subgroup_num(len,subgroup_size));
                bool coded=lane<len&&(subgroup_size>=32||((flags>>(lane/subgroup_size))&1u));
                uint32_t z=rice_read_section(words,bit,k,__ballot_sync(full_warp_mask,coded),lane,error);
                if(error||bit>end_bit)
                    return false;
                if(lane<len)
                    set_z(group*32+lane,z);
                group++;
            }
            return true;
        }

        // 按有效层数分标签，和classify_structural_label相同
        __device__ inline uint32_t classify_structural_label_value(float value,uint32_t active_level_count,int64_t height_limit)
        {
            return (int64_t)active_level_count>height_limit&&isfinite(value)&&value!=-99999.0f?0:1;
        }

        __device__ inline uint32_t classify_label_value(float value,uint8_t comparison,double threshold)
        {
            double number=value;
            bool matches=false;
            switch((gpu_label_comparison_e)comparison)
            {
                case gpu_label_comparison_e::less:matches=number<threshold;break;
                case gpu_label_comparison_e::less_equal:matches=number<=threshold;break;
                case gpu_label_comparison_e::greater:matches=number>threshold;break;
                case gpu_label_comparison_e::greater_equal:matches=number>=threshold;break;
                case gpu_label_comparison_e::equal:matches=number==threshold;break;
                case gpu_label_comparison_e::not_equal:matches=number!=threshold;break;
            }
            return matches?0:1;
        }

        // 不可预测的码（int32的最小值）按下标的先后写原值和下标：原值从第value_bit位开始各32比特，接着是各index_bits比特的下标
        template<typename T_value>
        __device__ void rice_write_unpredictables(uint32_t*words,uint64_t value_bit,uint32_t index_bits,uint32_t unpredictable_num,const int32_t*codes,uint32_t code_num,const T_value&value_of,uint32_t*warp_counts,uint32_t thread)
        {
            uint32_t lane=thread&31,warp=thread>>5,rank_begin=0;
            uint64_t index_bit=value_bit+32ull*unpredictable_num;
            for(uint32_t round_begin=0;round_begin<code_num;round_begin+=rice_thread_num)
            {
                uint32_t index=round_begin+thread;
                bool unpredictable=index<code_num&&codes[index]==INT32_MIN;
                uint32_t mask=__ballot_sync(full_warp_mask,unpredictable);
                if(lane==0)
                    warp_counts[warp]=__popc(mask);
                __syncthreads();
                uint32_t rank=rank_begin+__popc(mask&((1u<<lane)-1)),round_count=0;
                for(uint32_t other=0;other<rice_warp_num;other++)
                {
                    if(other<warp)
                        rank+=warp_counts[other];
                    round_count+=warp_counts[other];
                }
                if(unpredictable)
                {
                    rice_or_bits(words,value_bit+32ull*rank,__float_as_uint(value_of(index)),32);
                    rice_or_bits(words,index_bit+(uint64_t)rank*index_bits,index,index_bits);
                }
                rank_begin+=round_count;
                __syncthreads();
            }
        }

        // 领号：编号小的partition一定已经开始，decoupled look-back不会死等。最后一个领号的block把计数清零，下次启动从0开始
        __device__ inline uint32_t rice_take_ticket(uint32_t*ticket,uint32_t partition_num)
        {
            uint32_t value=atomicAdd(ticket,1u);
            if(value==partition_num-1)
                atomicExch(ticket,0u);
            return value;
        }

        // 0号线程：用look-back取得第stream个码流在输出里的起点（字节）
        __device__ inline uint64_t rice_place_stream(const rice_arguments_c&rice,uint32_t stream,uint64_t byte_num)
        {
            return rice_lookback(rice.lookback_states,rice.epoch,stream,byte_num);
        }

        // 压缩kernel排好原值以后，前stream_num个block各压一个partition：起点要等前面的partition都报出字节数才知道，
        // 为了不等，码流先写进自己的临时位置scratch（每个点4字节），报出字节数就结束。再后面的stream_num个block
        // 领到号时它们都已经开始，各搬一个码流。码流比临时位置长时照旧等到起点，直接写进输出。slice分组时
        // 前面的码流可能还没有block在做，不能等，就当作空码流，留下标志让主机把这一批不分组重做，返回空指针。
        // 否则返回写到哪里，stream_bit是码流从那里的第几位开始。stream_byte_offset在共享内存里
        __device__ inline uint32_t*rice_open_stream(const rice_arguments_c&rice,uint32_t stream,uint32_t*scratch,
            uint32_t point_count,uint64_t bit_num,uint32_t partition_num,unsigned long long&stream_byte_offset,
            uint32_t thread,uint64_t&stream_bit)
        {
            uint64_t byte_num=(bit_num+7)/8;
            stream_bit=0;
            if(byte_num<=4ull*point_count)
            {
                for(uint32_t word=thread;word<(byte_num+3)/4;word+=rice_thread_num)
                    scratch[word]=0;
                __syncthreads();
                return scratch;
            }
            __threadfence();
            __syncthreads();
            if(rice.slices[stream/partition_num].group_num>1)
            {
                if(thread==0)
                {
                    atomicExch(rice.done_flags+(uint64_t)rice.slice_num*partition_num,1u);
                    atomicExch(rice.lookback_states+stream,rice_lookback_state(rice.epoch,3,0));
                }
                return nullptr;
            }
            if(thread==0)
            {
                atomicExch(rice.lookback_states+stream,rice_lookback_state(rice.epoch,1,byte_num));
                stream_byte_offset=rice_place_stream(rice,stream,byte_num);
            }
            __syncthreads();
            stream_bit=stream_byte_offset*8;
            return rice.words;
        }

        // 码流写完以后：在临时位置的，报出字节数
        __device__ inline void rice_close_stream(const rice_arguments_c&rice,uint32_t stream,uint32_t point_count,
            uint64_t bit_num,uint32_t thread)
        {
            uint64_t byte_num=(bit_num+7)/8;
            if(byte_num>4ull*point_count)
                return;
            __threadfence();
            __syncthreads();
            if(thread==0)
                atomicExch(rice.lookback_states+stream,rice_lookback_state(rice.epoch,3,byte_num));
        }

        // 把第stream个码流从临时位置搬到输出。scratches是各slice的临时位置，第一个slice的开头
        __device__ inline void rice_move_stream(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            const uint32_t*scratches,uint32_t stream,uint32_t partition_num,unsigned long long&shared_byte_offset,
            unsigned long long&shared_byte_num,uint32_t thread)
        {
            if(thread==0)
            {
                unsigned long long state;
                uint32_t flag;
                while(true)
                {
                    state=atomicAdd(rice.lookback_states+stream,0ull);
                    flag=(state>>46)&3u;
                    if((uint32_t)(state>>48)==rice.epoch&&flag>=2)
                        break;
                    __nanosleep(64);
                }
                __threadfence();
                shared_byte_num=flag==3?state&((1ull<<46)-1):0;
                if(flag==3)
                    shared_byte_offset=rice_place_stream(rice,stream,shared_byte_num);
            }
            __syncthreads();
            uint64_t byte_num=shared_byte_num,byte_offset=shared_byte_offset;
            if(byte_num==0)
                return;
            const volatile uint32_t*scratch=scratches+(uint64_t)(stream/partition_num)*rice.point_num+
                arguments.point_offsets[stream%partition_num];
            uint32_t*output=rice.words+byte_offset/4;
            uint32_t shift=byte_offset%4*8,source_num=(byte_num+3)/4,output_num=(byte_offset%4+byte_num+3)/4;
            for(uint32_t word=thread;word<output_num;word+=rice_thread_num)
            {
                uint32_t value=word<source_num?scratch[word]<<shift:0;
                if(shift>0&&word>0)
                    value|=scratch[word-1]>>(32-shift);
                // 头尾两个字可能和相邻的码流共用
                if(word==0||word==output_num-1)
                    atomicOr(output+word,value);
                else
                    output[word]=value;
            }
        }

        // 全block一起调用，values是共享内存里的rice_thread_num个数：每个线程得到编号不大于自己的线程的数合起来的结果
        template<typename T,typename T_combine>
        __device__ inline void rice_block_scan(T*values,uint32_t thread,const T_combine&combine)
        {
            for(uint32_t stride=1;stride<rice_thread_num;stride*=2)
            {
                __syncthreads();
                T value=values[thread],other=thread>=stride?values[thread-stride]:value;
                __syncthreads();
                values[thread]=thread>=stride?combine(value,other):value;
            }
            __syncthreads();
        }

        // 编两张表要用的共享内存（字数）：扫描用的数，两张表的计划和各warp的计数，两张表各组的条目和起点
        __host__ __device__ inline uint32_t rice_table_shared_word_num(uint32_t partition_num)
        {
            return rice_thread_num+2*sizeof(rice_sequence_plan_c)/4+rice_warp_num+4+4*((partition_num+31)/32);
        }

        // 编好的两张表最多占几个字：每项最多97比特加上它的低k位，每组再加k和gamma
        inline uint64_t rice_table_word_bound(uint64_t partition_num)
        {
            return (2*(partition_num*(97+15)+(partition_num+31)/32*40+64)+31)/32+2;
        }

        // 第slice个slice的码流都放好以后，把各partition的字节数和第0个码编成两张表，
        // 和CPU上的rice_encode_tables逐位相同。
        // 压缩kernel最后的几个block各编一个slice的，领到号时前面的block都已经开始
        __device__ void rice_encode_slice_tables(const rice_arguments_c&rice,uint32_t slice,uint32_t partition_num,
            uint32_t*shared,uint32_t thread)
        {
            uint32_t group_num=(partition_num+31)/32;
            int32_t*scan=(int32_t*)shared;
            rice_sequence_plan_c*plans=(rice_sequence_plan_c*)(shared+rice_thread_num);
            uint32_t*warp_counts=(uint32_t*)(plans+2),*ends=warp_counts+rice_warp_num,*items=ends+4;
            uint32_t&label_one_num=ends[2];
            uint64_t first_stream=(uint64_t)slice*partition_num;
            uint32_t*values=rice.table_values+2*first_stream;
            if(thread==0)
                label_one_num=0;
            __syncthreads();
            // 码流放好以后，look-back状态里是包含自己的前缀和，也就是这个码流的终点
            auto stream_end=[&](uint64_t stream)
            {
                while(true)
                {
                    unsigned long long state=atomicAdd(rice.lookback_states+stream,0ull);
                    if((uint32_t)(state>>48)==rice.epoch&&((state>>46)&3u)==2)
                        return state&((1ull<<46)-1);
                    __nanosleep(64);
                }
            };
            uint32_t one_num=0;
            for(uint32_t partition_id=thread;partition_id<partition_num;partition_id+=rice_thread_num)
            {
                uint64_t stream=first_stream+partition_id,end=stream_end(stream),begin=stream>0?stream_end(stream-1):0;
                __threadfence();
                values[partition_id]=end-begin;
                if(rice.label_one_counts)
                    one_num+=__ldcg(rice.label_one_counts+stream);
            }
            if(one_num>0)
                atomicAdd(&label_one_num,one_num);
            // 第0个码和前面最近一个记了码的partition之差
            int32_t carried=-1;
            for(uint32_t round_begin=0;round_begin<partition_num;round_begin+=rice_thread_num)
            {
                uint32_t partition_id=round_begin+thread;
                int32_t code=partition_id<partition_num?__ldcg(rice.first_codes+first_stream+partition_id):INT32_MIN;
                scan[thread]=code!=INT32_MIN?(int32_t)partition_id:-1;
                rice_block_scan(scan,thread,[](int32_t a,int32_t b){return max(a,b);});
                int32_t previous=max(carried,thread>0?scan[thread-1]:-1);
                if(partition_id<partition_num)
                    values[partition_num+partition_id]=code==INT32_MIN?0:rice_zigzag((int32_t)((uint32_t)code-
                        (previous>=0?(uint32_t)__ldcg(rice.first_codes+first_stream+previous):0u)));
                carried=max(carried,scan[rice_thread_num-1]);
                __syncthreads();
            }
            uint64_t run_begin=2*(uint64_t)slice*rice.point_num;
            for(uint32_t table=0;table<2;table++)
            {
                const uint32_t*z=values+table*partition_num;
                rice_plan_sequence(partition_num,[&](uint32_t index){return z[index];},items+2*table*group_num,
                    rice.run_positions+run_begin+table*partition_num,rice.run_values+run_begin+table*partition_num,
                    plans[table],warp_counts,thread);
            }
            if(thread==0)
            {
                ends[0]=rice_place_sequence(0,partition_num,plans[0],items,items+group_num);
                ends[1]=rice_place_sequence(ends[0],partition_num,plans[1],items+2*group_num,items+3*group_num);
            }
            __syncthreads();
            uint32_t*words=rice.table_words+slice*rice.table_word_bound;
            for(uint32_t word=thread;word<(ends[1]+31)/32;word+=rice_thread_num)
                words[word]=0;
            __syncthreads();
            for(uint32_t table=0;table<2;table++)
            {
                const uint32_t*z=values+table*partition_num,*table_items=items+2*table*group_num;
                rice_write_sequence(words,0,table==0?0:ends[0],partition_num,[&](uint32_t index){return z[index];},
                    plans[table],table_items,table_items+group_num,rice.run_positions+run_begin+table*partition_num,
                    rice.run_values+run_begin+table*partition_num,thread);
            }
            if(thread==0)
            {
                uint64_t begin=first_stream>0?stream_end(first_stream-1):0;
                rice.slice_results[slice]={begin,stream_end(first_stream+partition_num-1)-begin,(ends[1]+7)/8,
                    label_one_num};
            }
        }

        // 领到的号换成码流编号（第几个slice乘partition数再加第几个partition）。一组slice互不等待，所以先做完各slice的
        // 第0个partition，再做第1个：参考点编号和权重是各slice共用的，挨着用就还在L2里，不用每个slice都从显存读一遍
        __device__ inline uint32_t rice_ticket_stream(const rice_arguments_c&rice,uint32_t ticket,
            uint32_t partition_num)
        {
            const rice_slice_c&slice=rice.slices[ticket/partition_num];
            uint32_t offset=ticket-slice.group_begin*partition_num;
            return (slice.group_begin+offset%slice.group_num)*partition_num+offset/slice.group_num;
        }

        // 第ticket个码流是第ticket/partition_num个slice的第ticket%partition_num个partition：
        // 按slice存放的数组挪到这个slice，换上这个slice的误差界和跨slice参数，返回partition编号。
        // 之后用rice_wait_references等同一批里参考slice的同一个partition重建完：跨slice预测只用参考slice里同一个点，
        // 所以只等同一个partition。参考的slice都在前面的组里，等的block领号都更小、已经在跑，不会死等
        __device__ inline uint32_t rice_enter_slice(codec_arguments_c&arguments,rice_arguments_c&rice,uint32_t ticket,uint32_t partition_num,uint32_t thread)
        {
            uint32_t slice=ticket/partition_num,partition_id=ticket%partition_num;
            const rice_slice_c&parameters=rice.slices[slice];
            for(uint32_t label_id=0;label_id<2;label_id++)
            {
                arguments.label_abs_eb[label_id]=parameters.label_abs_eb[label_id];
                arguments.label_inverse_double_abs_eb[label_id]=parameters.label_inverse_double_abs_eb[label_id];
                arguments.label_constant_values[label_id]=parameters.label_constant_values[label_id];
                arguments.label_is_constant[label_id]=parameters.label_is_constant[label_id];
            }
            rice.cross_mode=parameters.cross_mode;
            rice.label_cross_mode=parameters.label_cross_mode;
            rice.spatial_residual=parameters.spatial_residual;
            rice.cross_weights[0]=parameters.cross_weights[0];
            rice.cross_weights[1]=parameters.cross_weights[1];
            rice.cross_left=parameters.cross_left;
            rice.cross_right=parameters.cross_mode==1?parameters.cross_left:parameters.cross_right;
            rice.cross_left_labels=parameters.cross_left_labels;
            rice.cross_right_labels=parameters.cross_mode==1?parameters.cross_left_labels:parameters.cross_right_labels;
            rice.label_cross_left=parameters.label_cross_left;
            rice.label_cross_right=parameters.label_cross_mode==1?parameters.label_cross_left:
                parameters.label_cross_right;
            rice.structural_labels=parameters.structural_labels;
            rice.structural_height_limit=parameters.structural_height_limit;
            uint64_t value_offset=(uint64_t)slice*rice.point_num,stream_offset=(uint64_t)slice*partition_num;
            if(arguments.values)
                arguments.values+=value_offset;
            arguments.reconstructed_values=parameters.reconstructed_values;
            rice.codes+=value_offset;
            rice.compact_codes+=value_offset;
            rice.code_positions+=value_offset;
            if(rice.run_positions)
            {
                rice.run_positions+=2*value_offset;
                rice.run_values+=2*value_offset;
            }
            if(rice.point_order_values)
                rice.point_order_values+=value_offset;
            rice.prediction_order_labels=parameters.labels;
            rice.first_codes+=stream_offset;
            if(rice.label_one_counts)
                rice.label_one_counts+=stream_offset;
            if(rice.error_flags)
                rice.error_flags+=stream_offset;
            if(rice.partition_byte_begins)
                rice.partition_byte_begins+=stream_offset;
            return partition_id;
        }

        // 等同一批里参考slice的同一个partition重建完。读原值、解码码流不用等，放在这之前，和等待重叠
        __device__ inline void rice_wait_references(const rice_arguments_c&rice,uint32_t ticket,uint32_t partition_num,uint32_t thread)
        {
            const rice_slice_c&parameters=rice.slices[ticket/partition_num];
            if(thread==0)
                for(uint32_t wait=0;wait<4;wait++)
                    if(parameters.wait_slices[wait]>=0)
                    {
                        volatile uint32_t*flag=rice.done_flags+(uint64_t)parameters.wait_slices[wait]*partition_num+ticket%partition_num;
                        while(*flag<rice_reconstructed)
                            __nanosleep(64);
                    }
            __threadfence();
            __syncthreads();
        }

        // 这个(slice,partition)的重建值和标签都写完了：所有线程的写先对其他SM可见，再由0号线程置标志
        __device__ inline void rice_leave_slice(const rice_arguments_c&rice,uint32_t ticket,uint32_t thread)
        {
            __threadfence();
            __syncthreads();
            if(thread==0)
                atomicExch(rice.done_flags+ticket,rice_reconstructed);
        }

        // 原始数据是按点编号存的，在显存里要跳着读。分组以后几个slice混着做，相邻点的读不能在L2里拼到一起，
        // 所以另用一批block先把原值按层的顺序排好，一个slice做完再做下一个。
        // 排好的原值借用零游程的草稿区，编码时才用到它
        __device__ inline void rice_gather_values(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            uint32_t stream,uint32_t partition_num,uint32_t thread)
        {
            uint64_t value_offset=(uint64_t)(stream/partition_num)*rice.point_num;
            uint64_t point_begin=arguments.point_offsets[stream%partition_num];
            uint32_t point_count=arguments.point_offsets[stream%partition_num+1]-point_begin;
            const float*values=arguments.values+value_offset;
            float*level_values=(float*)(rice.run_values+2*(value_offset+point_begin));
            for(uint32_t first=thread;first<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                int point_ids[rice_load_ahead_num];
                float loaded[rice_load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    point_ids[ahead]=rice.level_point_ids[point_begin+min(first+ahead*rice_thread_num,point_count-1)];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    loaded[ahead]=values[point_ids[ahead]];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    if(first+ahead*rice_thread_num<point_count)
                        level_values[first+ahead*rice_thread_num]=loaded[ahead];
            }
            __threadfence();
            __syncthreads();
            if(thread==0)
                atomicExch(rice.done_flags+stream,rice_values_ready);
        }

        constexpr uint32_t rice_column_slice_num=8;//数据按列放时，一个block一起搬几个slice

        // 搬数据的block有几个
        __host__ __device__ inline uint32_t rice_data_block_num(uint32_t slice_num,uint32_t partition_num,
            uint32_t column_height)
        {
            if(column_height>1)
                slice_num=(slice_num+rice_column_slice_num-1)/rice_column_slice_num;
            return slice_num*partition_num;
        }

        // 数据按列放时，这个block搬哪个partition的哪几个slice。按partition依次做，相邻的block读写的是同一批列
        struct rice_column_block_c
        {
            uint32_t partition_id,first_slice,slice_num;
            uint64_t point_begin;
            uint32_t point_count;

            __device__ rice_column_block_c(const codec_arguments_c&arguments,const rice_arguments_c&rice,
                uint32_t ticket)
            {
                uint32_t block_num=(rice.slice_num+rice_column_slice_num-1)/rice_column_slice_num;
                partition_id=ticket/block_num;
                first_slice=ticket%block_num*rice_column_slice_num;
                slice_num=min(rice_column_slice_num,rice.slice_num-first_slice);
                point_begin=arguments.point_offsets[partition_id];
                point_count=arguments.point_offsets[partition_id+1]-point_begin;
            }
        };

        // 把各slice的时间和层号放进共享内存，每个slice两个数
        __device__ inline void rice_load_column_places(const rice_arguments_c&rice,const rice_column_block_c&block,
            uint32_t*places,uint32_t thread)
        {
            if(thread<rice_column_slice_num)
            {
                const rice_slice_c&slice=rice.slices[block.first_slice+min(thread,block.slice_num-1)];
                places[2*thread]=slice.time_index;
                places[2*thread+1]=slice.height_index;
            }
            __syncthreads();
        }

        __device__ inline float*rice_column_value(const rice_arguments_c&rice,uint32_t time_index,uint32_t height_index,
            uint32_t point_id)
        {
            return rice.columns+(time_index*rice.point_num+point_id)*rice.column_height+height_index;
        }

        // 数据按列放时排原值：一次读同一个点的几层，它们在显存里挨着
        __device__ inline void rice_gather_columns(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            uint32_t ticket,uint32_t partition_num,uint32_t*places,uint32_t thread)
        {
            rice_column_block_c block(arguments,rice,ticket);
            rice_load_column_places(rice,block,places,thread);
            for(uint32_t index=thread;index<block.point_count;index+=rice_thread_num)
            {
                uint32_t point_id=rice.level_point_ids[block.point_begin+index];
                float loaded[rice_column_slice_num];
#pragma unroll
                for(uint32_t member=0;member<rice_column_slice_num;member++)
                    loaded[member]=*rice_column_value(rice,places[2*member],places[2*member+1],point_id);
#pragma unroll
                for(uint32_t member=0;member<rice_column_slice_num;member++)
                    if(member<block.slice_num)
                        ((float*)(rice.run_values+2*((block.first_slice+member)*rice.point_num+block.point_begin)))
                            [index]=loaded[member];
            }
            __threadfence();
            __syncthreads();
            if(thread<block.slice_num)
                atomicExch(rice.done_flags+(uint64_t)(block.first_slice+thread)*partition_num+block.partition_id,
                    rice_values_ready);
        }

        constexpr uint32_t rice_column_tile_level_num=16;//写列时一个warp一次转置32个点、这么多层
        // 写列时一个warp用几个字的共享内存：转置用的一块，各层的重建值在哪里（指针，两个字），32个点的编号
        constexpr uint32_t rice_column_tile_word_num=(32+2)*rice_column_tile_level_num+32;

        // 数据按列放时写解压结果：一个时间的各层全都重建完以后，一次写完整列。一批slice的层号可能隔得远，
        // 每批各写各的话，同一小段显存要反复读出来、改一个数、再写回去。一个block写一个时间的一个partition
        template<bool two_labels>
        __device__ inline void rice_write_columns(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            uint32_t ticket,uint32_t partition_num,uint32_t*tiles,uint32_t thread)
        {
            uint32_t time=ticket/partition_num,partition_id=ticket%partition_num,height=rice.column_height;
            const int32_t*wait_slices=rice.column_wait_slices+(uint64_t)time*height;
            for(uint32_t level=thread;level<height;level+=rice_thread_num)
                if(wait_slices[level]>=0)
                {
                    volatile uint32_t*flag=rice.done_flags+(uint64_t)wait_slices[level]*partition_num+partition_id;
                    while(*flag<rice_reconstructed)
                        __nanosleep(64);
                }
            __threadfence();
            __syncthreads();
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin;
            const int*sequence=(two_labels?arguments.prediction_sequences:rice.level_point_ids)+point_begin;
            const float*const*sources=rice.column_sources+(uint64_t)time*height;
            float*columns=rice.columns+rice.column_times[time]*rice.point_num*height;
            uint32_t warp=thread>>5,lane=thread&31;
            uint32_t*tile=tiles+warp*rice_column_tile_word_num,*places=tile+32*rice_column_tile_level_num;
            uint32_t*point_ids=places+2*rice_column_tile_level_num;
            for(uint32_t first_level=0;first_level<height;first_level+=rice_column_tile_level_num)
            {
                uint32_t level_num=min(rice_column_tile_level_num,height-first_level);
                if(lane<rice_column_tile_level_num)
                {
                    uint64_t source=(uint64_t)(sources[first_level+min(lane,level_num-1)]+point_begin);
                    places[2*lane]=(uint32_t)source;
                    places[2*lane+1]=(uint32_t)(source>>32);
                }
                __syncwarp();
                for(uint32_t first=warp*32;first<point_count;first+=rice_thread_num)
                {
                    uint32_t index=min(first+lane,point_count-1);
                    float loaded[rice_column_tile_level_num];
#pragma unroll
                    for(uint32_t level=0;level<rice_column_tile_level_num;level++)
                        loaded[level]=((const float*)(places[2*level]|(uint64_t)places[2*level+1]<<32))[index];
                    point_ids[lane]=sequence[index];
#pragma unroll
                    for(uint32_t level=0;level<rice_column_tile_level_num;level++)
                        tile[level*32+lane]=__float_as_uint(loaded[level]);
                    __syncwarp();
                    // 一次写两个点，各写连续的几层
                    uint32_t level=lane%rice_column_tile_level_num;
                    for(uint32_t point=lane/rice_column_tile_level_num;point<32;point+=32/rice_column_tile_level_num)
                        if(first+point<point_count&&level<level_num)
                            columns[(uint64_t)point_ids[point]*height+first_level+level]=
                                __uint_as_float(tile[level*32+point]);
                    __syncwarp();
                }
            }
        }

        // 读一个slice的一个原值，slice_values是数据不按列放时这个slice的
        __device__ inline float rice_original_value(const rice_arguments_c&rice,const float*slice_values,uint32_t slice,
            uint32_t point_id)
        {
            if(rice.column_height==1)
                return slice_values[point_id];
            return *rice_column_value(rice,rice.slices[slice].time_index,rice.slices[slice].height_index,point_id);
        }

        // 等排原值（解压时是解码流）的block做完。它领号更早，已经在跑
        __device__ inline void rice_wait_values(const rice_arguments_c&rice,uint32_t stream,uint32_t thread)
        {
            if(thread==0)
            {
                volatile uint32_t*flag=rice.done_flags+stream;
                while(*flag<rice_values_ready)
                    __nanosleep(64);
            }
            __threadfence();
            __syncthreads();
        }

        // 解压时反过来：重建值先按计算的顺序写（见rice_slice_c），另一批block再一个slice一个slice地按点编号放回去
        template<bool two_labels>
        __device__ inline void rice_scatter_values(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            uint32_t stream,uint32_t partition_num,uint32_t thread)
        {
            if(thread==0)
            {
                volatile uint32_t*flag=rice.done_flags+stream;
                while(*flag<rice_reconstructed)
                    __nanosleep(64);
            }
            __threadfence();
            __syncthreads();
            uint64_t point_begin=arguments.point_offsets[stream%partition_num];
            uint32_t point_count=arguments.point_offsets[stream%partition_num+1]-point_begin;
            const float*values=rice.slices[stream/partition_num].reconstructed_values;
            const int*sequence=two_labels?arguments.prediction_sequences:rice.level_point_ids;
            float*point_order_values=rice.point_order_values+(uint64_t)(stream/partition_num)*rice.point_num;
            for(uint32_t first=thread;first<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                int point_ids[rice_load_ahead_num];
                float loaded[rice_load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint64_t index=point_begin+min(first+ahead*rice_thread_num,point_count-1);
                    point_ids[ahead]=sequence[index];
                    loaded[ahead]=__ldcg(values+index);
                }
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    if(first+ahead*rice_thread_num<point_count)
                        point_order_values[point_ids[ahead]]=loaded[ahead];
            }
        }

        // 单标签按层预测时一个点要读的数据：参考点、权重、误差界倍数、参考slice同一点的重建值，压缩时还有原值。
        // 它们在显存里都按层排好，在哪里事先就知道，所以一次全部读出来，等待叠在一起
        constexpr uint32_t rice_max_reference_num=10;
        struct rice_level_point_c
        {
            uint32_t position,ref_num;
            uint16_t refs[rice_max_reference_num];
            float weights[rice_max_reference_num];
            float eb_multiplier,inverse_eb_multiplier,value;
            float cross_left,cross_right;
        };

        // index是在这个partition里按层排的下标，level_values是压缩时按层排好的原值
        template<bool compresses>
        __device__ inline void rice_load_level_point(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            const uint16_t*level_order,uint64_t point_begin,uint32_t point_count,uint32_t index,
            const float*level_values,rice_level_point_c&point)
        {
            uint32_t reference_num=arguments.reference_num;
            uint64_t level_index=point_begin+index;
            const uint16_t*refs=rice.level_references+point_begin*reference_num+index;
            const float*weights=rice.level_weights+point_begin*reference_num+index;
            // 中间不夹判断，等待才能叠在一起。参考点不够数时多读的不用
            point.position=level_order[level_index];
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
            {
                uint64_t offset=ref<reference_num?(uint64_t)ref*point_count:0;
                point.refs[ref]=refs[offset];
                point.weights[ref]=weights[offset];
            }
            point.eb_multiplier=rice.level_multipliers[level_index];
            if constexpr(compresses)
            {
                point.inverse_eb_multiplier=rice.level_inverse_multipliers[level_index];
                point.value=level_values[index];
            }
            // 同一批里的参考slice是别的SM刚写的，绕过L1读。只有一个参考slice时right和left指向同一个
            if(rice.cross_mode)
            {
                point.cross_left=__ldcg(rice.cross_left+level_index);
                point.cross_right=__ldcg(rice.cross_right+level_index);
            }
            point.ref_num=min(point.position,reference_num);
        }

        // 用提前读好的参考slice数据算跨slice预测，和predict_tensor_value相同
        __device__ inline float rice_point_cross_prediction(const rice_arguments_c&rice,const rice_level_point_c&point)
        {
            if(rice.cross_mode==1)
                return point.cross_left;
            return rice.cross_weights[0]*point.cross_left+rice.cross_weights[1]*point.cross_right;
        }

        // 单标签的预测值，和spatial_codec_kernel、CPU版本逐位相同
        __device__ inline float rice_predict_level_point(const rice_level_point_c&point,const float*reconstructed)
        {
            auto term=[&](uint32_t ref){return point.weights[ref]*reconstructed[point.refs[ref]];};
            if(point.ref_num==10)
            {
                float pair0=term(0)+term(1),pair1=term(2)+term(3),pair2=term(4)+term(5),pair3=term(6)+term(7),pair4=term(8)+term(9);
                return (pair0+pair1)+(pair2+pair3)+pair4;
            }
            float prediction=0;
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                if(ref<point.ref_num)
                    prediction+=term(ref);
            return prediction;
        }

        // 两种标签时每个点的几个标志各占共享内存里的1位。不同线程可能写同一个字，所以单独置位要用原子或
        __device__ inline uint32_t rice_bit(const uint32_t*bits,uint32_t index)
        {
            return (bits[index>>5]>>(index&31))&1u;
        }

        __device__ inline void rice_set_bit(uint32_t*bits,uint32_t index)
        {
            atomicOr(bits+(index>>5),1u<<(index&31));
        }

        // 单标签的跨slice预测值，index是全局的预测顺序下标，和get_single_label_tensor_predictor逐位相同
        __device__ inline float rice_cross_prediction(const rice_arguments_c&rice,uint64_t index)
        {
            // 同一批里的参考slice是别的SM刚写的，绕过L1读
            if(rice.cross_mode==1)
                return __ldcg(rice.cross_left+index);
            return rice.cross_weights[0]*__ldcg(rice.cross_left+index)+
                rice.cross_weights[1]*__ldcg(rice.cross_right+index);
        }

        // 两种标签时要预测的那个标签（两个都是常量时是2）、它的误差界，和两个标签的常量值。
        // 单独取出来，不按标签编号去查数组：编译器会把按变量编号访问的数组放进显存里的栈
        struct rice_two_label_parameters_c
        {
            uint32_t predicted_label;
            float abs_eb,inverse_double_abs_eb,constant_value_0,constant_value_1;

            __device__ inline float constant_value(uint32_t label) const
            {
                return label?constant_value_1:constant_value_0;
            }
        };

        __device__ inline rice_two_label_parameters_c rice_two_label_parameters(const codec_arguments_c&arguments)
        {
            bool predicts_one=arguments.label_is_constant[0];
            return {!predicts_one?0u:!arguments.label_is_constant[1]?1u:2u,
                predicts_one?arguments.label_abs_eb[1]:arguments.label_abs_eb[0],
                predicts_one?arguments.label_inverse_double_abs_eb[1]:arguments.label_inverse_double_abs_eb[0],
                arguments.label_constant_values[0],arguments.label_constant_values[1]};
        }

        // 两种标签时的共享内存：每32个预测位置一组，先是每组一个字的几段，再是每个点一个数的values，按这个顺序放。
        // values先放能用跨slice预测的点的跨slice预测值，别的点放rice_unusable_value_bits；一个点处理完以后，
        // 加残差补偿时换成残差（没有残差的点不变），否则换成重建值。
        // 加残差补偿时少数点不能用跨slice预测，要用参考点的重建值，从显存里读
        struct rice_two_label_shared_c
        {
            uint32_t*code_bits;//这个点要不要预测数值（有没有码）。标签全部定下来以前放标签是不是1
            uint32_t*symbol_bits;//压缩时：标签猜错没有。解压时：标签是不是1
            uint32_t*undecided_bits;//参考slice定不出预测标签的点
            uint32_t*cross_bits;//要预测数值、又能用跨slice预测的点
            uint32_t*code_ranks;//每组的第一个点前面一共有几个码
            float*values;
        };
        constexpr uint32_t rice_two_label_bit_array_num=5;
        // values里这个比特模式（一种NaN）表示这个点不能当参考点：另一个标签的点，或者加残差补偿时没有残差的点
        constexpr uint32_t rice_unusable_value_bits=0xffffffff;

        __device__ inline rice_two_label_shared_c rice_two_label_shared(uint32_t*memory,uint32_t group_num)
        {
            return {memory,memory+group_num,memory+2*group_num,memory+3*group_num,memory+4*group_num,
                (float*)(memory+rice_two_label_bit_array_num*group_num)};
        }

        // 标签全部定下来以后：把标签位换成“有没有码”，算出每组前面的码数，返回码的总数。前后都要对齐
        __device__ inline uint32_t rice_rank_codes(const rice_two_label_shared_c&shared,uint32_t predicted_label,
            uint32_t point_count,uint32_t group_num,uint32_t thread)
        {
            for(uint32_t group=thread;group<group_num;group+=rice_thread_num)
            {
                uint32_t bits=predicted_label==1?shared.code_bits[group]:predicted_label==0?~shared.code_bits[group]:0;
                if(group==group_num-1&&(point_count&31))
                    bits&=(1u<<(point_count&31))-1;
                shared.code_bits[group]=bits;
            }
            __syncthreads();
            uint32_t rank=0,counted_num=0;
            for(uint32_t group=thread;group<group_num;group+=rice_thread_num)
            {
                for(;counted_num<group;counted_num++)
                    rank+=__popc(shared.code_bits[counted_num]);
                shared.code_ranks[group]=rank;
            }
            __syncthreads();
            return shared.code_ranks[group_num-1]+__popc(shared.code_bits[group_num-1]);
        }

        // 第position个预测位置的码是这个partition的第几个码
        __device__ inline uint32_t rice_code_rank(const rice_two_label_shared_c&shared,uint32_t position)
        {
            return shared.code_ranks[position>>5]+__popc(shared.code_bits[position>>5]&((1u<<(position&31))-1));
        }

        // 参考slice同一点的标签和值。预测标签和预测数值用的参考slice可以不同。同一批里的参考slice是别的SM刚写的，
        // 绕过L1读。load只读不判断：GPU按顺序执行，读完马上用就要停下来等，后面的读就不能和它一起等了。
        // 只有一个参考slice时right和left指向同一个slice。没有参考slice时不能调用load
        struct rice_cross_labels_c
        {
            uint32_t left,right;

            __device__ inline void load(const rice_arguments_c&rice,uint64_t index)
            {
                left=__ldcg(rice.label_cross_left+index);
                right=__ldcg(rice.label_cross_right+index);
            }
            __device__ inline uint32_t label() const{return left!=0;}
            // 参考slice定不出预测标签时返回false
            __device__ inline bool decided(const rice_arguments_c&rice) const
            {
                return rice.label_cross_mode!=0&&(left!=0)==(right!=0);
            }
        };

        struct rice_cross_values_c
        {
            uint32_t left_label,right_label;
            float left,right;

            __device__ inline void load(const rice_arguments_c&rice,uint64_t index)
            {
                left_label=__ldcg(rice.cross_left_labels+index);
                left=__ldcg(rice.cross_left+index);
                right_label=__ldcg(rice.cross_right_labels+index);
                right=__ldcg(rice.cross_right+index);
            }
            // 参考slice同一点的标签都和这个点相同，才能用跨slice预测数值
            __device__ inline bool usable(const rice_arguments_c&rice,uint32_t label) const
            {
                return rice.cross_mode!=0&&left_label==label&&right_label==label;
            }
            __device__ inline float prediction(const rice_arguments_c&rice) const
            {
                return rice.cross_mode==1?left:rice.cross_weights[0]*left+rice.cross_weights[1]*right;
            }
        };

        // 用slice内参考点的标签预测：加权和大于0.5时预测为标签1，和predict_fused_spatial_rbf相同。index是按层排列的下标
        __device__ inline uint32_t rice_predict_label(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            uint64_t point_begin,uint32_t point_count,uint32_t index,uint32_t position,const uint32_t*label_bits)
        {
            const uint16_t*refs=rice.level_references+point_begin*arguments.reference_num+index;
            const float*weights=rice.level_weights+point_begin*arguments.reference_num+index;
            uint32_t ref_num=min(position,arguments.reference_num),ids[rice_max_reference_num];
            float ref_weights[rice_max_reference_num],label_prediction=0;
            // 一次全部读出来，等待叠在一起。多读的不用
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
            {
                uint64_t offset=ref<arguments.reference_num?(uint64_t)ref*point_count:0;
                ids[ref]=refs[offset];
                ref_weights[ref]=weights[offset];
            }
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                if(ref<ref_num)
                    label_prediction+=ref_weights[ref]*(float)rice_bit(label_bits,ids[ref]);
            return label_prediction>0.5f;
        }

        // 两种标签时数值那一遍要从显存读的东西，处理一个点之前一次全部读出来，等待叠在一起。index是按层排列的下标
        struct rice_two_label_point_c
        {
            uint32_t reference_num;//0表示不用参考点：能跨slice预测，又不加残差补偿
            bool uses_cross;
            float signed_eb_multiplier;//没有RBF权重时是负的
            uint32_t ids[rice_max_reference_num];
            float weights[rice_max_reference_num];
        };

        __device__ inline void rice_load_two_label_point(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            const rice_two_label_shared_c&shared,uint64_t point_begin,uint32_t point_count,uint32_t index,
            uint32_t position,rice_two_label_point_c&point)
        {
            point.uses_cross=rice_bit(shared.cross_bits,position);
            point.reference_num=point.uses_cross&&!rice.spatial_residual?0:min(position,arguments.reference_num);
            point.signed_eb_multiplier=rice.level_multipliers[point_begin+index];
            if(point.reference_num==0)
                return;
            // 不管有几个参考点都读，多读的不用，省掉每次读之前的判断
            const uint16_t*refs=rice.level_references+point_begin*arguments.reference_num+index;
            const float*weights=rice.level_weights+point_begin*arguments.reference_num+index;
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
            {
                uint64_t offset=ref<arguments.reference_num?(uint64_t)ref*point_count:0;
                point.ids[ref]=refs[offset];
                point.weights[ref]=weights[offset];
            }
        }

        // 能用的值恰好是“不能用”那种NaN时换成另一种NaN，预测结果不变
        __device__ inline float rice_usable_value(float value)
        {
            return __float_as_uint(value)==rice_unusable_value_bits?__uint_as_float(0x7fffffff):value;
        }

        // 预测一个点的数值，和compress_labels_and_values逐位相同：能跨slice预测时用它，
        // 加残差补偿时再加有残差的参考点的残差预测；不能时用同标签参考点的重建值预测
        __device__ inline float rice_predict_two_label_value(const codec_arguments_c&arguments,
            const rice_arguments_c&rice,const rice_two_label_shared_c&shared,uint64_t point_begin,uint32_t position,
            const rice_two_label_point_c&point,float&cross_prediction)
        {
            cross_prediction=point.uses_cross?shared.values[position]:0;
            // 参考点的值先全部读出来，不能用的是rice_unusable_value_bits这种NaN
            float values[rice_max_reference_num],nearest_value=0;
            if(!rice.spatial_residual||point.uses_cross)
#pragma unroll
                for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                    values[ref]=shared.values[ref<point.reference_num?point.ids[ref]:0];
            else
            {
#pragma unroll
                for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                    values[ref]=arguments.reconstructed_values[point_begin+
                        (ref<point.reference_num?point.ids[ref]:0)];
#pragma unroll
                for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                    if(ref<point.reference_num)
                        values[ref]=rice_bit(shared.code_bits,point.ids[ref])?rice_usable_value(values[ref]):
                            __uint_as_float(rice_unusable_value_bits);
            }
            // 绝大多数点的参考点全部能用：先直接加起来，和正常说明里面没有不能用的，就是预测值
            bool has_rbf_weights=point.reference_num==arguments.reference_num&&point.signed_eb_multiplier>0;
            bool summed=false;
            if(has_rbf_weights&&point.reference_num==rice_max_reference_num)
            {
                float sum=0;
#pragma unroll
                for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                    sum+=point.weights[ref]*values[ref];
                summed=sum-sum==0;
                nearest_value=sum;
            }
            if(!summed)
            {
                bool all_usable=true,has_nearest=false;
                usable_reference_sum_c<float> sum;
                nearest_value=0;
                // 按变量编号取ids、weights会让编译器把它们放进显存里的栈，所以也要展开
#pragma unroll
                for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                    if(ref<point.reference_num)
                    {
                        if(__float_as_uint(values[ref])==rice_unusable_value_bits)
                        {
                            all_usable=false;
                            continue;
                        }
                        if(!has_nearest)
                            nearest_value=values[ref];
                        has_nearest=true;
                        sum.add(point.weights[ref],values[ref]);
                    }
                // 没有RBF权重或者参考点不够数时，直接用最近的能用的参考点
                if(has_nearest&&has_rbf_weights)
                    nearest_value=sum.predict(all_usable,nearest_value);
            }
            // 不能写成cross_prediction+0：-0会变成0
            return !point.uses_cross?nearest_value:rice.spatial_residual?cross_prediction+nearest_value:
                cross_prediction;
        }

        // 一个点处理完以后把重建值或残差放进values，给后面的层当参考
        __device__ inline void rice_store_two_label_value(const rice_arguments_c&rice,
            const rice_two_label_shared_c&shared,uint32_t position,bool uses_cross,float reconstructed_value,
            float cross_prediction)
        {
            if(rice.spatial_residual&&!uses_cross)
                return;
            float value=rice.spatial_residual?reconstructed_value-cross_prediction:reconstructed_value;
            shared.values[position]=rice_usable_value(value);
        }

        // 两种标签时数值按层走一遍，只处理有码的点。每层第一轮的预测位置在上一层对齐之前就读好。
        // load(position,index)读这个点别的东西，visit(position,point,prediction,cross_prediction,loaded)处理
        template<typename T_load,typename T_visit>
        __device__ inline void rice_for_each_two_label_value(const codec_arguments_c&arguments,
            const rice_arguments_c&rice,const rice_two_label_shared_c&shared,const uint16_t*level_order,
            const uint32_t*level_begins,uint32_t level_num,uint64_t point_begin,uint32_t point_count,uint32_t thread,
            const T_load&load,const T_visit&visit)
        {
            uint32_t index=thread,level_end=level_begins[0],position=0;
            for(uint32_t level=0;level<level_num;level++)
            {
                index=level_end+thread;
                level_end=level_begins[level+1];
                if(index<level_end)
                    position=level_order[point_begin+index];
                __syncthreads();
                while(index<level_end)
                {
                    if(rice_bit(shared.code_bits,position))
                    {
                        rice_two_label_point_c point;
                        rice_load_two_label_point(arguments,rice,shared,point_begin,point_count,index,position,point);
                        auto loaded=load(position,index);
                        float cross_prediction;
                        float prediction=rice_predict_two_label_value(arguments,rice,shared,point_begin,position,point,
                            cross_prediction);
                        visit(position,point,prediction,cross_prediction,loaded);
                    }
                    index+=rice_thread_num;
                    if(index<level_end)
                        position=level_order[point_begin+index];
                }
            }
            __syncthreads();
        }

        // 有的partition里，每个点的跨slice预测值都在误差界以内，量化码全是0。这时残差也全是0，
        // slice内预测的残差补偿是0，所以不用按层算：重建值就是跨slice预测值。
        // 加残差补偿时要加上这个0，-0才会和按层算的一样变成0。
        // 没有参考slice、数值都在0附近时也一样：第一个点预测为0，后面的点用它预测还是0，所以把跨slice预测值当作0
        __device__ inline float rice_quiet_prediction(float cross_prediction,bool spatial_residual)
        {
            return spatial_residual?cross_prediction+0.0f:cross_prediction;
        }

        // 压缩时检查是不是这样的partition，是的话写好重建值。全block一起调用，前后都对齐。
        // read(index,cross_prediction,position)给出按层排的第index个点的跨slice预测值和位置，返回这个点有没有码；
        // store(position,index,value)写重建值。大多数partition前几个点就能看出不是，后面的不再看
        template<typename T_read,typename T_store>
        __device__ inline bool rice_try_quiet(const rice_arguments_c&rice,const float*level_values,uint64_t point_begin,
            uint32_t point_count,float abs_eb,float inverse_double_abs_eb,volatile uint32_t&shared_loud,uint32_t thread,
            const T_read&read,const T_store&store)
        {
            if(thread==0)
                shared_loud=0;
            __syncthreads();
            for(uint32_t first=thread;first<point_count&&!shared_loud;first+=rice_load_ahead_num*rice_thread_num)
            {
                float values[rice_load_ahead_num],multipliers[rice_load_ahead_num],inverses[rice_load_ahead_num];
                float cross_predictions[rice_load_ahead_num];
                uint32_t positions[rice_load_ahead_num];
                bool coded[rice_load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint32_t index=min(first+ahead*rice_thread_num,point_count-1);
                    values[ahead]=level_values[index];
                    multipliers[ahead]=rice.level_multipliers[point_begin+index];
                    inverses[ahead]=rice.level_inverse_multipliers[point_begin+index];
                    coded[ahead]=read(index,cross_predictions[ahead],positions[ahead]);
                }
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint32_t index=first+ahead*rice_thread_num;
                    if(index>=point_count||!coded[ahead])
                        continue;
                    float reconstructed_value;
                    if(quantize_value(values[ahead],cross_predictions[ahead],abs_eb*fabsf(multipliers[ahead]),
                        inverse_double_abs_eb*inverses[ahead],reconstructed_value)!=0)
                        shared_loud=1;
                    store(positions[ahead],index,reconstructed_value);
                }
            }
            __syncthreads();
            bool quiet=!shared_loud;
            __syncthreads();
            return quiet;
        }

        // 两种标签时，要预测数值的点是不是都能用跨slice预测。前后都要对齐
        __device__ inline bool rice_all_cross(const rice_two_label_shared_c&shared,uint32_t group_num,
            volatile uint32_t&shared_loud,uint32_t thread)
        {
            if(thread==0)
                shared_loud=0;
            __syncthreads();
            for(uint32_t group=thread;group<group_num;group+=rice_thread_num)
                if(shared.code_bits[group]!=shared.cross_bits[group])
                    shared_loud=1;
            __syncthreads();
            bool all_cross=!shared_loud;
            __syncthreads();
            return all_cross;
        }

        // 单标签按层走一遍，visit(point,index)处理一个点
        template<bool compresses,typename T_visit>
        __device__ inline void rice_for_each_level(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            const uint16_t*level_order,const uint32_t*level_begins,uint32_t level_num,uint64_t point_begin,
            uint32_t point_count,const float*level_values,uint32_t thread,const T_visit&visit)
        {
            for(uint32_t level=0;level<level_num;level++)
            {
                for(uint32_t index=level_begins[level]+thread;index<level_begins[level+1];index+=rice_thread_num)
                {
                    rice_level_point_c point;
                    rice_load_level_point<compresses>(arguments,rice,level_order,point_begin,point_count,index,
                        level_values,point);
                    visit(point,index);
                }
                __syncthreads();
            }
        }

        // 每个SM至少放6个block，编译器就最多用80个寄存器。不限制时它用111个，只放得下4个，在A100上慢15%
        __global__ void __launch_bounds__(rice_thread_num,6) rice_compress_kernel(codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t shared_ticket,unpredictable_num,sequence_end,shared_loud,warp_counts[rice_warp_num];
            __shared__ unsigned long long stream_byte_offset,stream_bit_num;
            __shared__ rice_sequence_plan_c plan;
            codec_arguments_c arguments=batch_arguments;
            rice_arguments_c rice=batch_rice;
            uint32_t thread=threadIdx.x;
            if(thread==0)
            {
                shared_ticket=rice_take_ticket(rice.ticket,gridDim.x);
                unpredictable_num=0;
            }
            __syncthreads();
            uint32_t ticket=shared_ticket,stream_num=rice.slice_num*partition_num;
            uint32_t data_block_num=rice_data_block_num(rice.slice_num,partition_num,rice.column_height);
            if(ticket<data_block_num)
            {
                if(rice.column_height>1)
                    rice_gather_columns(arguments,rice,ticket,partition_num,rice_shared,thread);
                else
                    rice_gather_values(arguments,rice,ticket,partition_num,thread);
                return;
            }
            ticket-=data_block_num;
            if(ticket>=2*stream_num)
            {
                rice_encode_slice_tables(rice,ticket-2*stream_num,partition_num,rice_shared,thread);
                return;
            }
            if(ticket>=stream_num)
            {
                rice_move_stream(arguments,rice,(const uint32_t*)rice.compact_codes,ticket-stream_num,partition_num,
                    stream_byte_offset,stream_bit_num,thread);
                return;
            }
            ticket=rice_ticket_stream(rice,ticket,partition_num);
            uint32_t partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,group_num=(point_count+31)/32;
            float*reconstructed=(float*)rice_shared;
            int32_t*codes=rice.codes+point_begin;
            uint32_t*items=rice_shared+point_count,*offsets=items+group_num;
            uint32_t*run_positions=rice.run_positions+2*point_begin,*run_values=rice.run_values+2*point_begin;
            float label_abs_eb=arguments.label_abs_eb[0],inverse_double_abs_eb=arguments.label_inverse_double_abs_eb[0];
            // 按层预测和量化
            const uint32_t*level_begins=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            uint32_t level_num=level_nums[partition_id];
            const float*level_values=(const float*)(rice.run_values+2*point_begin);
            rice_wait_values(rice,ticket,thread);
            if(rice.cross_mode!=0&&!rice.spatial_residual)
            {
                // 只用跨slice预测：各点只依赖参考slice，不分层，误差界不收紧
                rice_wait_references(rice,ticket,partition_num,thread);
                for(uint32_t index=thread;index<point_count;index+=rice_thread_num)
                {
                    float value=level_values[index],reconstructed_value;
                    uint32_t position=level_order[point_begin+index];
                    float prediction=rice_cross_prediction(rice,point_begin+index);
                    int32_t code=quantize_value(value,prediction,label_abs_eb,inverse_double_abs_eb,reconstructed_value);
                    codes[position]=code;
                    if(code==INT32_MIN)
                        atomicAdd(&unpredictable_num,1u);
                    if(arguments.reconstructed_values)
                        arguments.reconstructed_values[point_begin+index]=reconstructed_value;
                }
                __syncthreads();
            }
            else
            {
                rice_wait_references(rice,ticket,partition_num,thread);
                bool quiet=rice_try_quiet(rice,level_values,point_begin,point_count,label_abs_eb,
                    inverse_double_abs_eb,shared_loud,thread,
                    [&](uint32_t index,float&cross_prediction,uint32_t&position)
                    {
                        position=0;
                        cross_prediction=rice.cross_mode==0?0.0f:
                            rice_quiet_prediction(rice_cross_prediction(rice,point_begin+index),true);
                        return true;
                    },
                    [&](uint32_t,uint32_t index,float value)
                    {
                        if(arguments.reconstructed_values)
                            arguments.reconstructed_values[point_begin+index]=value;
                    });
                if(quiet)
                    for(uint32_t position=thread;position<point_count;position+=rice_thread_num)
                        codes[position]=0;
                // 跨slice预测加残差补偿时，共享内存里放的是残差（重建值减跨slice预测值），slice内预测的是残差
                else
                rice_for_each_level<true>(arguments,rice,level_order,level_begins,level_num,
                    point_begin,point_count,level_values,thread,[&](const rice_level_point_c&point,uint32_t index)
                {
                    float cross_prediction=rice.cross_mode?rice_point_cross_prediction(rice,point):0.0f;
                    float prediction=rice_predict_level_point(point,reconstructed),reconstructed_value;
                    if(rice.cross_mode)
                        prediction=cross_prediction+prediction;
                    int32_t code=quantize_value(point.value,prediction,label_abs_eb*fabsf(point.eb_multiplier),
                        inverse_double_abs_eb*point.inverse_eb_multiplier,reconstructed_value);
                    codes[point.position]=code;
                    if(code==INT32_MIN)
                        atomicAdd(&unpredictable_num,1u);
                    reconstructed[point.position]=rice.cross_mode?reconstructed_value-cross_prediction:reconstructed_value;
                    if(arguments.reconstructed_values)
                        arguments.reconstructed_values[point_begin+index]=reconstructed_value;
                });
            }
            // 第0个码写进第0个码的表，码流里那个位置当作0
            auto load_z=[&](uint32_t index)
            {
                int32_t code=codes[index];
                return code==INT32_MIN||index==0?0u:rice_zigzag(code);
            };
            rice_leave_slice(rice,ticket,thread);
            uint16_t*code_cache=(uint16_t*)rice_shared;
            rice_cache_codes(point_count,load_z,code_cache,thread);
            auto code_z=[&](uint32_t index)
            {
                uint32_t z=code_cache[index];
                return z==65535?load_z(index):z;
            };
            if(thread==0)
                rice.first_codes[partition_id]=point_count>0?codes[0]:INT32_MIN;
            rice_plan_sequence(point_count,code_z,items,run_positions,run_values,plan,warp_counts,thread);
            uint32_t index_bits=rice_index_bits(point_count);
            if(thread==0)
            {
                // 全0又没有不可预测点时码流为空
                uint64_t bit_num=0;
                if(plan.nonzero_num>0||unpredictable_num>0)
                {
                    sequence_end=rice_place_sequence(rice_gamma_bits(unpredictable_num+1),point_count,plan,items,offsets);
                    bit_num=(sequence_end+7)/8*8+(32ull+index_bits)*unpredictable_num;
                }
                stream_bit_num=bit_num;
            }
            __syncthreads();
            uint64_t bit_num=stream_bit_num,stream_bit;
            // 单标签时compact_codes没有别的用处，当临时位置
            uint32_t*words=rice_open_stream(rice,ticket,(uint32_t*)rice.compact_codes+point_begin,point_count,bit_num,
                partition_num,stream_byte_offset,thread,stream_bit);
            if(!words)
                return;
            if(bit_num==0)
            {
                rice_close_stream(rice,ticket,point_count,bit_num,thread);
                return;
            }
            if(thread==0)
                rice_write_gamma(words,stream_bit,unpredictable_num+1);
            rice_write_sequence(words,stream_bit,rice_gamma_bits(unpredictable_num+1),point_count,code_z,plan,items,
                offsets,run_positions,run_values,thread);
            rice_write_unpredictables(words,stream_bit+(sequence_end+7)/8*8,index_bits,unpredictable_num,codes,
                point_count,[&](uint32_t position)
                {
                    return rice_original_value(rice,arguments.values,ticket/partition_num,
                        arguments.prediction_sequences[point_begin+position]);
                },warp_counts,thread);
            rice_close_stream(rice,ticket,point_count,bit_num,thread);
        }

        // 两种标签、最多一个标签要预测。原值全都已知，所以标签不用分层：先分好所有点的标签，再预测标签；
        // 然后按层预测数值、量化，码按预测位置的先后直接放到拼紧后的位置。
        // 最后编码“标签猜错了”的0/1和拼紧的码，写法同rice_compress_kernel。
        // 寄存器限制在每个SM放得下8个block，在A100上定的
        __global__ void __launch_bounds__(rice_thread_num,8) rice_compress_two_labels_kernel(
            codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,
            const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t shared_ticket,unpredictable_num,code_num,label_one_num,any_undecided,symbol_end,
                code_end;
            __shared__ uint32_t warp_counts[rice_warp_num];
            __shared__ uint32_t shared_loud;
            __shared__ unsigned long long stream_byte_offset,stream_bit_num;
            __shared__ rice_sequence_plan_c symbol_plan,code_plan;
            codec_arguments_c arguments=batch_arguments;
            rice_arguments_c rice=batch_rice;
            uint32_t thread=threadIdx.x,lane=thread&31;
            if(thread==0)
            {
                shared_ticket=rice_take_ticket(rice.ticket,gridDim.x);
                unpredictable_num=0;
                label_one_num=0;
                any_undecided=0;
            }
            __syncthreads();
            uint32_t ticket=shared_ticket,stream_num=rice.slice_num*partition_num;
            uint32_t data_block_num=rice_data_block_num(rice.slice_num,partition_num,rice.column_height);
            if(ticket<data_block_num)
            {
                if(rice.column_height>1)
                    rice_gather_columns(arguments,rice,ticket,partition_num,rice_shared,thread);
                else
                    rice_gather_values(arguments,rice,ticket,partition_num,thread);
                return;
            }
            ticket-=data_block_num;
            if(ticket>=2*stream_num)
            {
                rice_encode_slice_tables(rice,ticket-2*stream_num,partition_num,rice_shared,thread);
                return;
            }
            if(ticket>=stream_num)
            {
                rice_move_stream(arguments,rice,(const uint32_t*)rice.codes,ticket-stream_num,partition_num,
                    stream_byte_offset,stream_bit_num,thread);
                return;
            }
            ticket=rice_ticket_stream(rice,ticket,partition_num);
            uint32_t partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,group_num=(point_count+31)/32;
            // 拼码时不再用shared.values，它的位置改放各组的条目和起点
            rice_two_label_shared_c shared=rice_two_label_shared(rice_shared,group_num);
            uint32_t*symbol_items=(uint32_t*)shared.values,*code_items=symbol_items+group_num;
            uint32_t*symbol_offsets=code_items+group_num,*code_offsets=symbol_offsets+group_num;
            rice_two_label_parameters_c label_parameters=rice_two_label_parameters(arguments);
            int32_t*compact_codes=rice.compact_codes+point_begin;
            int*code_positions=rice.code_positions+point_begin;
            uint32_t*symbol_run_positions=rice.run_positions+2*point_begin,*symbol_run_values=rice.run_values+2*point_begin;
            uint32_t*code_run_positions=symbol_run_positions+point_count,*code_run_values=symbol_run_values+point_count;
            const uint32_t*level_begins=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            uint32_t level_num=level_nums[partition_id];
            for(uint32_t word=thread;word<group_num;word+=rice_thread_num)
                shared.code_bits[word]=0;
            __syncthreads();
            // 读按层排好的原值，分标签
            const float*level_values=(const float*)(rice.run_values+2*point_begin);
            rice_wait_values(rice,ticket,thread);
            uint32_t thread_one_num=0;
            for(uint32_t first=thread;first<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                uint32_t positions[rice_load_ahead_num];
                float values[rice_load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint32_t index=min(first+ahead*rice_thread_num,point_count-1);
                    positions[ahead]=level_order[point_begin+index];
                    values[ahead]=level_values[index];
                }
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint32_t index=first+ahead*rice_thread_num;
                    if(index>=point_count)
                        break;
                    uint32_t label=rice.structural_labels?classify_structural_label_value(values[ahead],
                        rice.active_level_counts[rice.level_point_ids[point_begin+index]],rice.structural_height_limit):
                        classify_label_value(values[ahead],rice.label_comparison,rice.label_threshold);
                    if(label)
                    {
                        rice_set_bit(shared.code_bits,positions[ahead]);
                        thread_one_num++;
                    }
                }
            }
            if(thread_one_num>0)
                atomicAdd(&label_one_num,thread_one_num);
            rice_wait_references(rice,ticket,partition_num,thread);
            // 标签全都已知，不用分层。先按预测位置做：参考slice能定出预测标签的点，和各点的跨slice预测值
            for(uint32_t first=thread;first-thread<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                rice_cross_labels_c cross_labels[rice_load_ahead_num];
                rice_cross_values_c cross_values[rice_load_ahead_num];
                if(rice.label_cross_mode)
#pragma unroll
                    for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                        cross_labels[ahead].load(rice,point_begin+min(first+ahead*rice_thread_num,point_count-1));
                if(rice.cross_mode)
#pragma unroll
                    for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                        cross_values[ahead].load(rice,point_begin+min(first+ahead*rice_thread_num,point_count-1));
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint32_t position=first+ahead*rice_thread_num,word=position>>5;
                    bool wrong=false,undecided=false,uses_cross=false;
                    if(position<point_count)
                    {
                        uint64_t index=point_begin+position;
                        uint32_t label=rice_bit(shared.code_bits,position);
                        undecided=!cross_labels[ahead].decided(rice);
                        wrong=!undecided&&cross_labels[ahead].label()!=label;
                        uses_cross=label==label_parameters.predicted_label&&cross_values[ahead].usable(rice,label);
                        shared.values[position]=uses_cross?cross_values[ahead].prediction(rice):
                            __uint_as_float(rice_unusable_value_bits);
                        rice.prediction_order_labels[index]=label;
                        if(arguments.reconstructed_values&&label!=label_parameters.predicted_label)
                            arguments.reconstructed_values[index]=label_parameters.constant_value(label);
                    }
                    uint32_t wrong_mask=__ballot_sync(full_warp_mask,wrong);
                    uint32_t cross_mask=__ballot_sync(full_warp_mask,uses_cross);
                    uint32_t undecided_mask=__ballot_sync(full_warp_mask,undecided);
                    if(lane==0&&word<group_num)
                    {
                        shared.symbol_bits[word]=wrong_mask;
                        shared.undecided_bits[word]=undecided_mask;
                        shared.cross_bits[word]=cross_mask;
                        if(undecided_mask)
                            any_undecided=1;
                    }
                }
            }
            __syncthreads();
            // 参考slice定不出预测标签的点，用slice内参考点的标签预测
            if(any_undecided)
                for(uint32_t index=thread;index<point_count;index+=rice_thread_num)
                {
                    uint32_t position=level_order[point_begin+index];
                    if(rice_bit(shared.undecided_bits,position)&&rice_predict_label(arguments,rice,point_begin,
                        point_count,index,position,shared.code_bits)!=rice_bit(shared.code_bits,position))
                        rice_set_bit(shared.symbol_bits,position);
                }
            __syncthreads();
            // 数值按层预测，只处理要预测的那个标签的点
            uint32_t total_code_num=rice_rank_codes(shared,label_parameters.predicted_label,point_count,group_num,
                thread);
            struct loaded_c{float value,inverse_eb_multiplier;};
            bool quiet=total_code_num>0&&
                (rice.cross_mode==0||rice_all_cross(shared,group_num,shared_loud,thread))&&
                rice_try_quiet(rice,level_values,point_begin,point_count,label_parameters.abs_eb,
                    label_parameters.inverse_double_abs_eb,shared_loud,thread,
                    [&](uint32_t index,float&cross_prediction,uint32_t&position)
                    {
                        position=level_order[point_begin+index];
                        cross_prediction=rice.cross_mode==0?0.0f:
                            rice_quiet_prediction(shared.values[position],rice.spatial_residual);
                        return rice_bit(shared.code_bits,position)!=0;
                    },
                    [&](uint32_t position,uint32_t,float value)
                    {
                        if(arguments.reconstructed_values)
                            arguments.reconstructed_values[point_begin+position]=value;
                    });
            if(quiet)
                for(uint32_t rank=thread;rank<total_code_num;rank+=rice_thread_num)
                    compact_codes[rank]=0;
            else if(total_code_num>0)
                rice_for_each_two_label_value(arguments,rice,shared,level_order,level_begins,level_num,point_begin,
                    point_count,thread,
                    [&](uint32_t position,uint32_t index)
                    {
                        return loaded_c{level_values[index],rice.level_inverse_multipliers[point_begin+index]};
                    },
                    [&](uint32_t position,const rice_two_label_point_c&point,float prediction,float cross_prediction,
                        const loaded_c&loaded)
                    {
                        float reconstructed_value;
                        int32_t code=quantize_value(loaded.value,prediction,
                            label_parameters.abs_eb*fabsf(point.signed_eb_multiplier),
                            label_parameters.inverse_double_abs_eb*loaded.inverse_eb_multiplier,reconstructed_value);
                        uint32_t rank=rice_code_rank(shared,position);
                        compact_codes[rank]=code;
                        if(code==INT32_MIN)
                        {
                            code_positions[rank]=position;
                            atomicAdd(&unpredictable_num,1u);
                        }
                        rice_store_two_label_value(rice,shared,position,point.uses_cross,reconstructed_value,
                            cross_prediction);
                        if(arguments.reconstructed_values)
                            arguments.reconstructed_values[point_begin+position]=reconstructed_value;
                    });
            rice_leave_slice(rice,ticket,thread);
            if(thread==0)
                code_num=total_code_num;
            __syncthreads();
            auto symbol_z=[&](uint32_t index){return rice_bit(shared.symbol_bits,index);};
            auto load_z=[&](uint32_t index)
            {
                int32_t code=compact_codes[index];
                return code==INT32_MIN||index==0?0u:rice_zigzag(code);
            };
            uint16_t*code_cache=(uint16_t*)(code_offsets+group_num);
            rice_cache_codes(code_num,load_z,code_cache,thread);
            auto code_z=[&](uint32_t index)
            {
                uint32_t z=code_cache[index];
                return z==65535?load_z(index):z;
            };
            if(thread==0)
                rice.first_codes[partition_id]=code_num>0?compact_codes[0]:INT32_MIN;
            rice_plan_sequence(point_count,symbol_z,symbol_items,symbol_run_positions,symbol_run_values,symbol_plan,warp_counts,thread,true);
            rice_plan_sequence(code_num,code_z,code_items,code_run_positions,code_run_values,code_plan,warp_counts,thread);
            // 全部码都是0、没有不可预测点、标签全猜对时码流为空，解压时码的个数由标签数出来
            uint32_t constant_num=point_count-code_num,index_bits=rice_index_bits(code_num);
            uint32_t symbol_begin=rice_gamma_bits(unpredictable_num+1)+rice_gamma_bits(constant_num+1);
            bool empty_stream=symbol_plan.nonzero_num==0&&code_plan.nonzero_num==0&&unpredictable_num==0;
            if(thread==0)
            {
                uint64_t bit_num=0;
                if(!empty_stream)
                {
                    symbol_end=rice_place_sequence(symbol_begin,point_count,symbol_plan,symbol_items,symbol_offsets);
                    code_end=rice_place_sequence(symbol_end,code_num,code_plan,code_items,code_offsets);
                    bit_num=(code_end+7)/8*8+(32ull+index_bits)*unpredictable_num;
                }
                stream_bit_num=bit_num;
                rice.label_one_counts[partition_id]=label_one_num;
            }
            __syncthreads();
            uint64_t bit_num=stream_bit_num,stream_bit;
            // 两种标签时压缩用不到codes，当临时位置
            uint32_t*words=rice_open_stream(rice,ticket,(uint32_t*)rice.codes+point_begin,point_count,bit_num,
                partition_num,stream_byte_offset,thread,stream_bit);
            if(!words)
                return;
            if(empty_stream)
            {
                rice_close_stream(rice,ticket,point_count,bit_num,thread);
                return;
            }
            if(thread==0)
            {
                rice_write_gamma(words,stream_bit,unpredictable_num+1);
                rice_write_gamma(words,stream_bit+rice_gamma_bits(unpredictable_num+1),constant_num+1);
            }
            rice_write_sequence(words,stream_bit,symbol_begin,point_count,symbol_z,symbol_plan,symbol_items,
                symbol_offsets,symbol_run_positions,symbol_run_values,thread,true);
            rice_write_sequence(words,stream_bit,symbol_end,code_num,code_z,code_plan,code_items,code_offsets,
                code_run_positions,code_run_values,thread);
            rice_write_unpredictables(words,stream_bit+(code_end+7)/8*8,index_bits,unpredictable_num,compact_codes,
                code_num,[&](uint32_t index)
                {
                    return rice_original_value(rice,arguments.values,ticket/partition_num,
                        arguments.prediction_sequences[point_begin+code_positions[index]]);
                },warp_counts,thread);
            rice_close_stream(rice,ticket,point_count,bit_num,thread);
        }

        // 0号warp读完一串串码以后：检查码流长度，记下不可预测点的个数和原值的起点
        __device__ inline bool rice_check_stream_end(uint64_t bit,uint64_t end_bit,uint32_t unpredictable_num,uint32_t index_bits,uint64_t&value_bit)
        {
            value_bit=(bit+7)/8*8;
            return (value_bit+(32ull+index_bits)*unpredictable_num+7)/8*8==end_bit;
        }

        __host__ __device__ inline uint32_t rice_decode_block_num(uint32_t stream_num)
        {
            return (stream_num+rice_warp_num-1)/rice_warp_num;
        }

        // 码流只能顺着解，一个码流只用得上一个warp，所以一个block同时解编号连续的rice_warp_num个码流，每个warp一个。
        // 量化码写到codes（两种标签时是compact_codes，“标签猜错了”的0/1先放在标签的位置），重建的block再来读
        template<bool two_labels>
        __device__ inline void rice_decode_streams(const codec_arguments_c&arguments,const rice_arguments_c&rice,
            uint32_t first_stream,uint32_t partition_num,uint32_t thread)
        {
            uint32_t lane=thread&31,stream=first_stream+(thread>>5);
            if(stream>=rice.slice_num*partition_num)
                return;
            uint32_t slice=stream/partition_num,partition_id=stream%partition_num;
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin;
            int32_t*codes=(two_labels?rice.compact_codes:rice.codes)+(uint64_t)slice*rice.point_num+point_begin;
            uint8_t*symbols=two_labels?rice.slices[slice].labels+point_begin:nullptr;
            uint64_t bit=rice.partition_byte_begins[stream]*8,end_bit=rice.partition_byte_begins[stream+1]*8;
            uint64_t value_bit=bit;
            uint32_t unpredictable_num=0,code_num=point_count;
            bool error=false;
            uint32_t nonzero=0;
            if(bit==end_bit)
                // 空码流：码全是0，标签全猜对。两种标签时码的个数等标签解出来才知道，先当作每个点都有
                for(uint32_t index=lane;index<point_count;index+=32)
                {
                    codes[index]=0;
                    if constexpr(two_labels)
                        symbols[index]=0;
                }
            else
            {
                unpredictable_num=rice_get_gamma(rice.words,bit,error)-1;
                if constexpr(two_labels)
                {
                    uint32_t constant_num=rice_get_gamma(rice.words,bit,error)-1;
                    code_num=point_count-min(constant_num,point_count);
                    error|=constant_num>point_count||unpredictable_num>code_num;
                    error=error||!rice_decode_sequence(rice.words,end_bit,bit,point_count,
                        [&](uint32_t index,uint32_t z){symbols[index]=z!=0;},lane,true);
                }
                error=error||!rice_decode_sequence(rice.words,end_bit,bit,code_num,
                    [&](uint32_t index,uint32_t z)
                    {
                        codes[index]=rice_unzigzag(z);
                        nonzero|=z;
                    },lane);
                error=error||!rice_check_stream_end(bit,end_bit,unpredictable_num,rice_index_bits(code_num),value_bit);
            }
            bool quiet=!__any_sync(full_warp_mask,nonzero!=0)&&!error&&unpredictable_num==0;
            if(lane==0)
            {
                if(error)
                    rice.error_flags[stream]=1;
                quiet=quiet&&(code_num==0||rice.first_codes[stream]==0);
                rice.decoded_streams[stream]={value_bit,error?0:unpredictable_num,error?0:code_num,quiet};
                // 第0个码从表里填回，后面不可预测点的标记会覆盖它
                if(!error&&code_num>0)
                    codes[0]=rice.first_codes[stream];
            }
            __threadfence();
            __syncwarp();
            if(lane==0)
                atomicExch(rice.done_flags+stream,rice_values_ready);
        }

        __global__ void __launch_bounds__(rice_thread_num) rice_decompress_kernel(codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t shared_ticket;
            codec_arguments_c arguments=batch_arguments;
            rice_arguments_c rice=batch_rice;
            uint32_t thread=threadIdx.x;
            if(thread==0)
                shared_ticket=rice_take_ticket(rice.ticket,gridDim.x);
            __syncthreads();
            uint32_t stream_num=rice.slice_num*partition_num,decode_num=rice_decode_block_num(stream_num);
            uint32_t ticket=shared_ticket;
            if(ticket<decode_num)
            {
                rice_decode_streams<false>(arguments,rice,ticket*rice_warp_num,partition_num,thread);
                return;
            }
            ticket-=decode_num;
            if(ticket>=stream_num)
            {
                if(rice.column_height>1)
                    rice_write_columns<false>(arguments,rice,ticket-stream_num,partition_num,rice_shared,thread);
                else
                    rice_scatter_values<false>(arguments,rice,ticket-stream_num,partition_num,thread);
                return;
            }
            ticket=rice_ticket_stream(rice,ticket,partition_num);
            uint32_t partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,index_bits=rice_index_bits(point_count);
            // 每个位置还没重建时放量化码，重建以后放重建值（加残差补偿时是残差）。不可预测点先放原值，另用一位标出来
            float*reconstructed=(float*)rice_shared;
            uint32_t*unpredictable_bits=rice_shared+point_count;
            const int32_t*codes=rice.codes+point_begin;
            float label_abs_eb=arguments.label_abs_eb[0];
            rice_wait_values(rice,ticket,thread);
            rice_decoded_stream_c decoded=rice.decoded_streams[ticket];
            // 码全是0时不用按层算，见rice_quiet_prediction
            if(decoded.quiet)
            {
                rice_wait_references(rice,ticket,partition_num,thread);
                for(uint32_t index=thread;index<point_count;index+=rice_thread_num)
                    arguments.reconstructed_values[point_begin+index]=rice.cross_mode==0?0.0f:
                        rice_quiet_prediction(rice_cross_prediction(rice,point_begin+index),rice.spatial_residual);
                rice_leave_slice(rice,ticket,thread);
                return;
            }
            for(uint32_t word=thread;word<(point_count+31)/32;word+=rice_thread_num)
                unpredictable_bits[word]=0;
            for(uint32_t first=thread;first<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                int32_t loaded[rice_load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    loaded[ahead]=__ldcg(codes+min(first+ahead*rice_thread_num,point_count-1));
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    if(first+ahead*rice_thread_num<point_count)
                        reconstructed[first+ahead*rice_thread_num]=__int_as_float(loaded[ahead]);
            }
            __syncthreads();
            for(uint32_t rank=thread;rank<decoded.unpredictable_num;rank+=rice_thread_num)
            {
                uint64_t index_bit=decoded.value_bit+32ull*decoded.unpredictable_num+(uint64_t)rank*index_bits;
                uint32_t position=index_bits?rice_window(rice.words,index_bit)&
                    (index_bits==32?0xffffffffu:((1u<<index_bits)-1)):0;
                if(position>=point_count)
                {
                    rice.error_flags[partition_id]=1;
                    continue;
                }
                reconstructed[position]=__uint_as_float(rice_window(rice.words,decoded.value_bit+32ull*rank));
                rice_set_bit(unpredictable_bits,position);
            }
            rice_wait_references(rice,ticket,partition_num,thread);
            // prediction要不要用由调用者决定，这里只看这个位置放的是码还是原值
            auto reconstruct=[&](uint32_t position,float prediction,float abs_eb)
            {
                float stored=reconstructed[position];
                return rice_bit(unpredictable_bits,position)?stored:
                    prediction+(float)__float_as_int(stored)*(2.0f*abs_eb);
            };
            const uint32_t*level_begins=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            if(rice.cross_mode!=0&&!rice.spatial_residual)
                // 只用跨slice预测：不分层，误差界不收紧
                for(uint32_t index=thread;index<point_count;index+=rice_thread_num)
                {
                    uint32_t position=level_order[point_begin+index];
                    float prediction=rice_cross_prediction(rice,point_begin+index);
                    arguments.reconstructed_values[point_begin+index]=reconstruct(position,prediction,label_abs_eb);
                }
            else
                rice_for_each_level<false>(arguments,rice,level_order,level_begins,level_nums[partition_id],point_begin,
                    point_count,nullptr,thread,[&](const rice_level_point_c&point,uint32_t index)
                {
                    float cross_prediction=rice.cross_mode?rice_point_cross_prediction(rice,point):0.0f;
                    float prediction=rice_predict_level_point(point,reconstructed);
                    if(rice.cross_mode)
                        prediction=cross_prediction+prediction;
                    float reconstructed_value=reconstruct(point.position,prediction,
                        label_abs_eb*fabsf(point.eb_multiplier));
                    // 跨slice预测加残差补偿时共享内存里放残差，见rice_compress_kernel
                    reconstructed[point.position]=rice.cross_mode?reconstructed_value-cross_prediction:
                        reconstructed_value;
                    arguments.reconstructed_values[point_begin+index]=reconstructed_value;
                });
            rice_leave_slice(rice,ticket,thread);
        }

        // 两种标签：码流里是“标签猜错了”的0/1和拼紧的码；参考slice能定出预测标签的点直接解出标签，其余的点按层解；
        // 最后按层重建数值，各点直接到拼紧的码里取自己的码。寄存器限制在每个SM放得下8个block，在A100上定的
        __global__ void __launch_bounds__(rice_thread_num,8) rice_decompress_two_labels_kernel(
            codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,
            const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t shared_ticket,any_undecided,shared_loud;
            __shared__ uint32_t level_flags[max_codec_level_num/32];//哪些层里有参考slice定不出预测标签的点
            codec_arguments_c arguments=batch_arguments;
            rice_arguments_c rice=batch_rice;
            uint32_t thread=threadIdx.x,lane=thread&31;
            if(thread==0)
            {
                shared_ticket=rice_take_ticket(rice.ticket,gridDim.x);
                any_undecided=0;
            }
            __syncthreads();
            uint32_t stream_num=rice.slice_num*partition_num,decode_num=rice_decode_block_num(stream_num);
            uint32_t ticket=shared_ticket;
            if(ticket<decode_num)
            {
                rice_decode_streams<true>(arguments,rice,ticket*rice_warp_num,partition_num,thread);
                return;
            }
            ticket-=decode_num;
            if(ticket>=stream_num)
            {
                if(rice.column_height>1)
                    rice_write_columns<true>(arguments,rice,ticket-stream_num,partition_num,rice_shared,thread);
                else
                    rice_scatter_values<true>(arguments,rice,ticket-stream_num,partition_num,thread);
                return;
            }
            ticket=rice_ticket_stream(rice,ticket,partition_num);
            uint32_t partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,group_num=(point_count+31)/32;
            // 标签解完以前，shared.values的位置先放“标签猜错了”的0/1
            rice_two_label_shared_c shared=rice_two_label_shared(rice_shared,group_num);
            uint8_t*symbols=(uint8_t*)shared.values;
            rice_two_label_parameters_c label_parameters=rice_two_label_parameters(arguments);
            int32_t*unpredictable_bits=rice.codes+point_begin,*compact_codes=rice.compact_codes+point_begin;
            rice_wait_values(rice,ticket,thread);
            rice_decoded_stream_c decoded=rice.decoded_streams[ticket];
            uint64_t value_bit=decoded.value_bit;
            uint32_t unpredictable_num=decoded.unpredictable_num,code_num=decoded.code_num;
            for(uint32_t first=thread;first<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                uint32_t loaded[rice_load_ahead_num];
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    loaded[ahead]=__ldcg(rice.prediction_order_labels+point_begin+
                        min(first+ahead*rice_thread_num,point_count-1));
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                    if(first+ahead*rice_thread_num<point_count)
                        symbols[first+ahead*rice_thread_num]=loaded[ahead];
            }
            uint32_t index_bits=rice_index_bits(code_num);
            auto unpredictable_index=[&](uint32_t rank)
            {
                uint64_t index_bit=value_bit+32ull*unpredictable_num+(uint64_t)rank*index_bits;
                return index_bits?rice_window(rice.words,index_bit)&(index_bits==32?0xffffffffu:((1u<<index_bits)-1)):0u;
            };
            for(uint32_t rank=thread;rank<unpredictable_num;rank+=rice_thread_num)
            {
                uint32_t index=unpredictable_index(rank);
                if(index<code_num)
                    compact_codes[index]=INT32_MIN;
                else
                    rice.error_flags[partition_id]=1;
            }
            const uint32_t*level_begins=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            uint32_t level_num=level_nums[partition_id];
            rice_wait_references(rice,ticket,partition_num,thread);
            // 参考slice能定出预测标签的点不用分层，先按预测位置解出标签
            for(uint32_t first=thread;first-thread<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                rice_cross_labels_c cross_labels[rice_load_ahead_num];
                if(rice.label_cross_mode)
#pragma unroll
                    for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                        cross_labels[ahead].load(rice,point_begin+min(first+ahead*rice_thread_num,point_count-1));
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint32_t position=first+ahead*rice_thread_num,word=position>>5;
                    bool is_one=false,undecided=false;
                    if(position<point_count)
                    {
                        undecided=!cross_labels[ahead].decided(rice);
                        is_one=!undecided&&(cross_labels[ahead].label()^symbols[position])!=0;
                    }
                    uint32_t mask=__ballot_sync(full_warp_mask,is_one);
                    uint32_t undecided_mask=__ballot_sync(full_warp_mask,undecided);
                    if(lane==0&&word<group_num)
                    {
                        shared.code_bits[word]=mask;
                        shared.undecided_bits[word]=undecided_mask;
                        if(undecided_mask)
                            any_undecided=1;
                    }
                }
            }
            __syncthreads();
            // 其余的点用slice内参考点的标签预测，要按层做。先找出哪些层里有这样的点，别的层不用走
            if(any_undecided)
            {
                for(uint32_t word=thread;word<max_codec_level_num/32;word+=rice_thread_num)
                    level_flags[word]=0;
                __syncthreads();
                for(uint32_t level=0;level<level_num;level++)
                {
                    bool found=false;
                    for(uint32_t index=level_begins[level]+thread;index<level_begins[level+1];index+=rice_thread_num)
                        found|=rice_bit(shared.undecided_bits,level_order[point_begin+index])!=0;
                    if(found)
                        rice_set_bit(level_flags,level);
                }
                __syncthreads();
                for(uint32_t level=0;level<level_num;level++)
                {
                    if(!rice_bit(level_flags,level))
                        continue;
                    for(uint32_t index=level_begins[level]+thread;index<level_begins[level+1];index+=rice_thread_num)
                    {
                        uint32_t position=level_order[point_begin+index];
                        if(rice_bit(shared.undecided_bits,position)&&(symbols[position]^
                            rice_predict_label(arguments,rice,point_begin,point_count,index,position,shared.code_bits)))
                            rice_set_bit(shared.code_bits,position);
                    }
                    __syncthreads();
                }
            }
            __syncthreads();
            // 写出标签和常量标签的值，算好能用跨slice预测的点的跨slice预测值。标签先留一份在symbol_bits
            for(uint32_t group=thread;group<group_num;group+=rice_thread_num)
                shared.symbol_bits[group]=shared.code_bits[group];
            __syncthreads();
            uint32_t total_code_num=rice_rank_codes(shared,label_parameters.predicted_label,point_count,group_num,
                thread);
            for(uint32_t first=thread;first-thread<point_count;first+=rice_load_ahead_num*rice_thread_num)
            {
                rice_cross_values_c cross_values[rice_load_ahead_num];
                if(rice.cross_mode)
#pragma unroll
                    for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                        cross_values[ahead].load(rice,point_begin+min(first+ahead*rice_thread_num,point_count-1));
#pragma unroll
                for(uint32_t ahead=0;ahead<rice_load_ahead_num;ahead++)
                {
                    uint32_t position=first+ahead*rice_thread_num,word=position>>5;
                    bool uses_cross=false;
                    if(position<point_count)
                    {
                        uint64_t index=point_begin+position;
                        bool has_code=rice_bit(shared.code_bits,position);
                        uint32_t label=rice_bit(shared.symbol_bits,position);
                        uses_cross=has_code&&cross_values[ahead].usable(rice,label);
                        shared.values[position]=uses_cross?cross_values[ahead].prediction(rice):
                            __uint_as_float(rice_unusable_value_bits);
                        rice.prediction_order_labels[index]=label;
                        if(!has_code)
                            arguments.reconstructed_values[index]=label_parameters.constant_value(label);
                    }
                    uint32_t cross_mask=__ballot_sync(full_warp_mask,uses_cross);
                    if(lane==0&&word<group_num)
                        shared.cross_bits[word]=cross_mask;
                }
            }
            if(thread==0&&rice.partition_byte_begins[partition_id]!=rice.partition_byte_begins[partition_id+1]&&
                total_code_num!=code_num)
                rice.error_flags[partition_id]=1;
            // 不可预测点的原值放在它是第几个码的位置
            for(uint32_t rank=thread;rank<unpredictable_num;rank+=rice_thread_num)
            {
                uint32_t index=unpredictable_index(rank);
                if(index<total_code_num)
                    unpredictable_bits[index]=(int32_t)rice_window(rice.words,value_bit+32ull*rank);
            }
            __syncthreads();
            // 数值按层重建，只处理要预测的那个标签的点
            struct loaded_c{uint32_t rank;int32_t code;};
            // 码全是0，又都能用跨slice预测或者没有参考slice时，不用按层算，见rice_quiet_prediction
            if(decoded.quiet&&total_code_num>0&&
                (rice.cross_mode==0||rice_all_cross(shared,group_num,shared_loud,thread)))
            {
                for(uint32_t position=thread;position<point_count;position+=rice_thread_num)
                    if(rice_bit(shared.code_bits,position))
                        arguments.reconstructed_values[point_begin+position]=rice.cross_mode==0?0.0f:
                            rice_quiet_prediction(shared.values[position],rice.spatial_residual);
            }
            else if(total_code_num>0)
                rice_for_each_two_label_value(arguments,rice,shared,level_order,level_begins,level_num,point_begin,
                    point_count,thread,
                    [&](uint32_t position,uint32_t index)
                    {
                        uint32_t rank=rice_code_rank(shared,position);
                        return loaded_c{rank,compact_codes[rank]};
                    },
                    [&](uint32_t position,const rice_two_label_point_c&point,float prediction,float cross_prediction,
                        const loaded_c&loaded)
                    {
                        float reconstructed_value=loaded.code==INT32_MIN?
                            __int_as_float(unpredictable_bits[loaded.rank]):
                            prediction+(float)loaded.code*
                                (2.0f*(label_parameters.abs_eb*fabsf(point.signed_eb_multiplier)));
                        rice_store_two_label_value(rice,shared,position,point.uses_cross,reconstructed_value,
                            cross_prediction);
                        arguments.reconstructed_values[point_begin+position]=reconstructed_value;
                    });
            rice_leave_slice(rice,ticket,thread);
        }

        // 每个block把一个partition的重建值在预测顺序和按层的顺序之间转换，见convert_level_order
        __global__ void level_order_values_kernel(const uint64_t*point_offsets,const uint16_t*level_order,
            const float*source,float*destination,bool to_levels)
        {
            uint64_t point_begin=point_offsets[blockIdx.x],end=point_offsets[blockIdx.x+1];
            for(uint64_t index=point_begin+threadIdx.x;index<end;index+=blockDim.x)
            {
                uint64_t position=point_begin+level_order[index];
                if(to_levels)
                    destination[index]=source[position];
                else
                    destination[position]=source[index];
            }
        }

        // 误差统计（只为验证）：第b个block统计第b/partition_num个slice的第b%partition_num个partition。各线程按位置间隔rice_thread_num累加，
        // 再按固定的顺序两两合并，结果和运行次数无关。误差除以误差界一样大时取预测位置靠前的点，和CPU上逐点统计的结果相同
        __global__ void __launch_bounds__(rice_thread_num) rice_error_statistics_kernel(
            const uint64_t*point_offsets,const int*prediction_sequences,const float*values,bool two_labels,
            const rice_slice_c*slices,uint64_t point_num,uint32_t partition_num,gpu_error_statistics_c*statistics)
        {
            __shared__ gpu_error_statistics_c partial[rice_thread_num];
            __shared__ uint32_t partial_position[rice_thread_num];
            uint32_t thread=threadIdx.x,slice=blockIdx.x/partition_num,partition_id=blockIdx.x%partition_num;
            uint64_t point_begin=point_offsets[partition_id],value_offset=(uint64_t)slice*point_num;
            uint32_t point_count=point_offsets[partition_id+1]-point_begin;
            const rice_slice_c&parameters=slices[slice];
            gpu_error_statistics_c result;
            result.label_minimum[0]=result.label_minimum[1]=INFINITY;
            result.label_maximum[0]=result.label_maximum[1]=-INFINITY;
            uint32_t max_position=UINT32_MAX;
            for(uint32_t position=thread;position<point_count;position+=rice_thread_num)
            {
                uint32_t point_id=prediction_sequences[point_begin+position];
                float value=values[value_offset+point_id];
                double error=(double)value-(double)parameters.reconstructed_values[point_begin+position];
                uint32_t label_id=two_labels?parameters.labels[point_begin+position]:0;
                double abs_eb=parameters.label_abs_eb[label_id];
                double error_ratio=abs_eb>0?fabs(error)/abs_eb:(error==0?0:INFINITY);
                result.squared_error+=error*error;
                result.label_squared_error[label_id]+=error*error;
                result.label_point_num[label_id]++;
                result.label_minimum[label_id]=fminf(result.label_minimum[label_id],value);
                result.label_maximum[label_id]=fmaxf(result.label_maximum[label_id],value);
                if(error_ratio>result.max_error_ratio)
                {
                    result.max_error_ratio=error_ratio;
                    result.max_error=error;
                    result.max_error_abs_eb=abs_eb;
                    result.max_error_point_id=point_id;
                    result.max_error_label_id=label_id;
                    max_position=position;
                }
            }
            partial[thread]=result;
            partial_position[thread]=max_position;
            __syncthreads();
            for(uint32_t stride=rice_thread_num/2;stride>0;stride/=2)
            {
                if(thread<stride)
                {
                    gpu_error_statistics_c&a=partial[thread];
                    const gpu_error_statistics_c&b=partial[thread+stride];
                    a.squared_error+=b.squared_error;
                    for(uint32_t label_id=0;label_id<2;label_id++)
                    {
                        a.label_squared_error[label_id]+=b.label_squared_error[label_id];
                        a.label_point_num[label_id]+=b.label_point_num[label_id];
                        a.label_minimum[label_id]=fminf(a.label_minimum[label_id],b.label_minimum[label_id]);
                        a.label_maximum[label_id]=fmaxf(a.label_maximum[label_id],b.label_maximum[label_id]);
                    }
                    uint32_t b_position=partial_position[thread+stride];
                    if(b.max_error_ratio>a.max_error_ratio||(b.max_error_ratio==a.max_error_ratio&&b_position<partial_position[thread]))
                    {
                        a.max_error_ratio=b.max_error_ratio;
                        a.max_error=b.max_error;
                        a.max_error_abs_eb=b.max_error_abs_eb;
                        a.max_error_point_id=b.max_error_point_id;
                        a.max_error_label_id=b.max_error_label_id;
                        partial_position[thread]=b_position;
                    }
                }
                __syncthreads();
            }
            if(thread==0)
                statistics[blockIdx.x]=partial[0];
        }

        // 每个block的共享内存。单标签：每个点的重建值（或残差），每组（每批）的比特数和起点。编长度表的block也用这么多
        size_t rice_shared_byte_num(uint32_t maximum_point_count,bool two_labels,uint32_t partition_num)
        {
            size_t group_num=(maximum_point_count+31)/32,table_byte_num=4*rice_table_shared_word_num(partition_num);
            // 两种标签：见rice_two_label_shared_c，拼码时values的位置改放四组条目和起点
            if(two_labels)
                return max(table_byte_num,
                    4*(max<size_t>(maximum_point_count,4*group_num)+rice_two_label_bit_array_num*group_num));
            return max(table_byte_num,maximum_point_count*sizeof(float)+2*group_num*sizeof(uint32_t));
        }

        // 第i个结果是source里第positions[i]个
        template<typename T>
        __global__ void gather_kernel(const uint64_t*positions,const T*source,T*destination,uint64_t num)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<num)
                destination[index]=source[positions[index]];
        }

        // 把按预测顺序的值放回点编号顺序：第i个预测位置的点编号是prediction_sequences[i]
        template<typename T>
        __global__ void restore_point_order_kernel(const int*prediction_sequences,const T*prediction_order,T*point_order,uint64_t point_num)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<point_num)
                point_order[prediction_sequences[index]]=prediction_order[index];
        }

        // 把一个slice放进按列放的数据。只为准备数据，不计时
        __global__ void copy_column_slice_kernel(float*columns,uint32_t column_height,const float*values,
            uint64_t point_num)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<point_num)
                columns[index*column_height]=values[index];
        }

        // 数出按列放的一个slice和按sequence的顺序放的重建值有几个不同
        __global__ void check_column_slice_kernel(const float*columns,uint32_t column_height,const float*values,
            const int*sequence,uint64_t point_num,uint32_t*difference_num)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<point_num&&__float_as_uint(columns[(uint64_t)sequence[index]*column_height])!=
                __float_as_uint(values[index]))
                atomicAdd(difference_num,1u);
        }

        // 两种标签时按数值分标签，和compress.tpp里的classify_current_labels相同：数值换成double和阈值比较，满足条件的是标签0。
        // 结果按预测顺序，每个block数出标签1的点数加到label_one_num上
        __global__ void classify_labels_kernel(uint64_t point_num,const float*values,const int*prediction_sequences,gpu_label_comparison_e comparison,double threshold,uint8_t*labels,unsigned long long*label_one_num)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            uint8_t label=0;
            if(index<point_num)
            {
                double value=values[prediction_sequences[index]];
                bool matches=false;
                switch(comparison)
                {
                    case gpu_label_comparison_e::less:matches=value<threshold;break;
                    case gpu_label_comparison_e::less_equal:matches=value<=threshold;break;
                    case gpu_label_comparison_e::greater:matches=value>threshold;break;
                    case gpu_label_comparison_e::greater_equal:matches=value>=threshold;break;
                    case gpu_label_comparison_e::equal:matches=value==threshold;break;
                    case gpu_label_comparison_e::not_equal:matches=value!=threshold;break;
                }
                label=matches?0:1;
                labels[index]=label;
            }
            uint32_t block_count=__syncthreads_count(label==1);
            if(threadIdx.x==0&&block_count>0)
                atomicAdd(label_one_num,(unsigned long long)block_count);
        }

        // 解压时把标签预测错了的位置标成1，其余位置事先清零
        __global__ void mark_label_errors_kernel(const uint32_t*positions,uint64_t error_num,uint64_t point_num,uint8_t*label_symbols)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<error_num&&positions[index]<point_num)
                label_symbols[positions[index]]=1;
        }

        // 标签符号里是1的预测位置，从小到大
        void find_label_errors(const uint8_t*label_symbols,uint64_t point_num,vector<uint32_t>&positions)
        {
            device_buffer_c<uint32_t> device_positions(point_num),device_error_num(1);
            size_t byte_num=0;
            thrust::counting_iterator<uint32_t> indices(0);
            check_cuda(cub::DeviceSelect::Flagged(nullptr,byte_num,indices,label_symbols,device_positions.data,device_error_num.data,point_num),"cub::DeviceSelect::Flagged");
            device_buffer_c<unsigned char> temporary(byte_num);
            check_cuda(cub::DeviceSelect::Flagged(temporary.data,byte_num,indices,label_symbols,device_positions.data,device_error_num.data,point_num),"cub::DeviceSelect::Flagged");
            uint32_t error_num=0;
            copy_between_host_and_device(&error_num,device_error_num.data,sizeof(error_num),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            positions.resize(error_num);
            if(error_num>0)
                copy_between_host_and_device(positions.data(),device_positions.data,error_num*sizeof(uint32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        }

        // 把各partition写在自己区间开头的source[point_offsets[p]...]拼紧成destination[offsets[p]...]
        template<typename T>
        __global__ void compact_partitions_kernel(const uint64_t*point_offsets,const uint64_t*offsets,const T*source,T*destination)
        {
            uint32_t partition_id=blockIdx.x;
            uint64_t count=offsets[partition_id+1]-offsets[partition_id];
            for(uint64_t index=threadIdx.x;index<count;index+=blockDim.x)
                destination[offsets[partition_id]+index]=source[point_offsets[partition_id]+index];
        }

        // GPU上的Huffman编码。量化码按组、标签分成若干个流，每个流依次是组内各partition这个标签的量化码，见compression_format.tpp。
        // 每个线程处理一段里最多huffman_chunk_size个连续的量化码，这些量化码在流里的比特也是连续的
        constexpr uint32_t huffman_chunk_size=32;

        struct huffman_segment_c
        {
            uint64_t source_begin=0;//在按标签拼接的量化码里的起点
            uint32_t count=0,stream=0,chunk_begin=0;//量化码个数、所属的流、第一个线程的编号
        };

        // 第chunk个线程处理的段：chunk_begin不大于chunk的最后一段。段按流的顺序排列，没有空段
        __device__ inline const huffman_segment_c&find_huffman_segment(const huffman_segment_c*segments,uint32_t segment_num,uint32_t chunk)
        {
            uint32_t low=0,high=segment_num;
            while(high-low>1)
            {
                uint32_t middle=(low+high)/2;
                if(segments[middle].chunk_begin<=chunk)
                    low=middle;
                else
                    high=middle;
            }
            return segments[low];
        }

        // 按(流,量化码)排序用的键。量化码异或最高位以后，无符号的大小顺序和原来有符号的相同
        __device__ inline uint64_t huffman_key(uint32_t stream,int32_t code){return ((uint64_t)stream<<32)|((uint32_t)code^0x80000000u);}

        __global__ void huffman_key_kernel(const huffman_segment_c*segments,uint32_t segment_num,uint32_t chunk_num,const int32_t*codes,uint64_t*keys)
        {
            uint32_t chunk=blockIdx.x*blockDim.x+threadIdx.x;
            if(chunk>=chunk_num)
                return;
            const huffman_segment_c&segment=find_huffman_segment(segments,segment_num,chunk);
            uint32_t begin=(chunk-segment.chunk_begin)*huffman_chunk_size,end=min(begin+huffman_chunk_size,segment.count);
            for(uint32_t index=begin;index<end;index++)
                keys[segment.source_begin+index]=huffman_key(segment.stream,codes[segment.source_begin+index]);
        }

        // 每个量化码在排好序、去了重的键里二分找到自己，取出码字（低32位）和码长（高32位），每个线程把自己这些码长加起来，再加到所属的流上
        __global__ void huffman_length_kernel(const huffman_segment_c*segments,uint32_t segment_num,uint32_t chunk_num,const int32_t*codes,const uint64_t*run_keys,const uint64_t*run_codes,uint32_t run_num,uint64_t*element_codes,uint64_t*chunk_bits,unsigned long long*stream_bits)
        {
            uint32_t chunk=blockIdx.x*blockDim.x+threadIdx.x;
            if(chunk>=chunk_num)
                return;
            const huffman_segment_c&segment=find_huffman_segment(segments,segment_num,chunk);
            uint32_t begin=(chunk-segment.chunk_begin)*huffman_chunk_size,end=min(begin+huffman_chunk_size,segment.count);
            uint64_t bit_num=0;
            for(uint32_t index=begin;index<end;index++)
            {
                uint64_t key=huffman_key(segment.stream,codes[segment.source_begin+index]);
                uint32_t low=0,high=run_num;
                while(low<high)
                {
                    uint32_t middle=(low+high)/2;
                    if(run_keys[middle]<key)
                        low=middle+1;
                    else
                        high=middle;
                }
                element_codes[segment.source_begin+index]=run_codes[low];
                bit_num+=run_codes[low]>>32;
            }
            chunk_bits[chunk]=bit_num;
            atomicAdd(&stream_bits[segment.stream],(unsigned long long)bit_num);
        }

        // 把码字按比特位置写进64位字。流从第stream_word_begins[流]个字开始，比特在字里从低位往高位排，和CPU上逐字节从低位往高位写的顺序相同。
        // 一个线程的比特是连续的，只在换字时用atomicOr写出，和相邻线程共用的字也不会冲突
        __global__ void huffman_write_kernel(const huffman_segment_c*segments,uint32_t segment_num,uint32_t chunk_num,const uint64_t*element_codes,const uint64_t*chunk_bit_offsets,const uint64_t*stream_word_begins,const uint32_t*stream_first_chunks,unsigned long long*words)
        {
            uint32_t chunk=blockIdx.x*blockDim.x+threadIdx.x;
            if(chunk>=chunk_num)
                return;
            const huffman_segment_c&segment=find_huffman_segment(segments,segment_num,chunk);
            uint32_t begin=(chunk-segment.chunk_begin)*huffman_chunk_size,end=min(begin+huffman_chunk_size,segment.count);
            uint64_t position=stream_word_begins[segment.stream]*64+chunk_bit_offsets[chunk]-chunk_bit_offsets[stream_first_chunks[segment.stream]];
            uint64_t word=position>>6;
            unsigned long long buffer=0;
            for(uint32_t index=begin;index<end;index++)
            {
                uint64_t packed=element_codes[segment.source_begin+index];
                uint32_t length=packed>>32;
                if(length==0)
                    continue;
                unsigned long long code=(uint32_t)packed;
                uint32_t shift=position&63;
                if((position>>6)!=word)
                {
                    if(buffer)
                        atomicOr(&words[word],buffer);
                    word=position>>6;
                    buffer=0;
                }
                buffer|=code<<shift;
                if(shift+length>64)
                {
                    atomicOr(&words[word],buffer);
                    word++;
                    buffer=code>>(64-shift);
                }
                position+=length;
            }
            if(buffer)
                atomicOr(&words[word],buffer);
        }

        // 两个CUDA事件之间的秒数
        class gpu_timer_c
        {
            public:
                cudaEvent_t start_event=nullptr,end_event=nullptr;

                gpu_timer_c()
                {
                    check_cuda(cudaEventCreate(&start_event),"cudaEventCreate");
                    check_cuda(cudaEventCreate(&end_event),"cudaEventCreate");
                }
                ~gpu_timer_c()
                {
                    cudaEventDestroy(start_event);
                    cudaEventDestroy(end_event);
                }
                void start(){check_cuda(cudaEventRecord(start_event),"cudaEventRecord");}
                double stop(const char*operation)
                {
                    check_cuda(cudaGetLastError(),operation);
                    check_cuda(cudaEventRecord(end_event),"cudaEventRecord");
                    check_cuda(cudaEventSynchronize(end_event),operation);
                    float milliseconds=0;
                    check_cuda(cudaEventElapsedTime(&milliseconds,start_event,end_event),"cudaEventElapsedTime");
                    return milliseconds/1000;
                }
        };

        double seconds_since(chrono::steady_clock::time_point start_time){return chrono::duration<double>(gpu_timing_now()-start_time).count();}

        // 把量化码编成各个流的Huffman字节，和CPU上对每个流的量化码调用huffman_encode逐字节相同。codes里各标签的量化码依次拼接，
        // 第l个标签第p个partition的量化码从label_code_begins[l]+code_offsets[l][p]开始。分三步：
        // GPU给每个量化码算出键(流,量化码)，排序去重，数出每个流里每种量化码出现几次；CPU按这些频次给每个流建树，和huffman_encoder_class对原数组建的树相同；
        // GPU查出每个量化码的码字和码长，按码长的前缀和得到它在流里的比特位置，把码字写进去。最后CPU给每个流拼上树和比特数
        void encode_huffman_streams(const int32_t*codes,uint64_t code_num,const vector<uint64_t>*code_offsets,const uint64_t*label_code_begins,const gpu_value_quantization_input_c&input,uint32_t partition_num,uint32_t thread_num,gpu_value_quantization_output_c&output)
        {
            uint32_t label_num=input.label_num,group_structure_num=input.huffman_group_structure_num;
            uint32_t group_num=(partition_num+group_structure_num-1)/group_structure_num,stream_num=group_num*label_num;
            output.huffman_streams.assign(stream_num,{});
            if(code_num==0)
                return;
            auto count_start_time=gpu_timing_now();
            // 按流的顺序列出各段：每个partition每个标签的量化码是一段，跳过空段
            vector<huffman_segment_c> segments;
            vector<uint32_t> stream_first_chunks(stream_num,0);
            uint32_t chunk_num=0;
            for(uint32_t group=0;group<group_num;group++)
                for(uint32_t label_id=0;label_id<label_num;label_id++)
                {
                    uint32_t stream=group*label_num+label_id;
                    stream_first_chunks[stream]=chunk_num;
                    for(uint32_t partition_id=group*group_structure_num;partition_id<min(partition_num,(group+1)*group_structure_num);partition_id++)
                    {
                        huffman_segment_c segment;
                        segment.source_begin=label_code_begins[label_id]+code_offsets[label_id][partition_id];
                        segment.count=code_offsets[label_id][partition_id+1]-code_offsets[label_id][partition_id];
                        segment.stream=stream;
                        segment.chunk_begin=chunk_num;
                        if(segment.count==0)
                            continue;
                        segments.push_back(segment);
                        chunk_num+=(segment.count+huffman_chunk_size-1)/huffman_chunk_size;
                    }
                }
            uint32_t segment_num=segments.size(),block_num=(chunk_num+255)/256;
            device_buffer_c<huffman_segment_c> device_segments(segment_num);
            device_segments.upload(segments);
            // 两块大小为code_num的缓冲区轮流用：键写在first，排好序的键在second，去重后的键写回first，每个量化码的码字和码长写在second
            device_buffer_c<uint64_t> first(code_num),second(code_num);
            device_buffer_c<uint32_t> run_counts(code_num),device_run_num(1);
            huffman_key_kernel<<<block_num,256>>>(device_segments.data,segment_num,chunk_num,codes,first.data);
            check_cuda(cudaGetLastError(),"启动Huffman键kernel");
            uint32_t key_bit_num=32+bit_num_below(stream_num);
            size_t sort_byte_num=0,run_byte_num=0;
            check_cuda(cub::DeviceRadixSort::SortKeys(nullptr,sort_byte_num,first.data,second.data,code_num,0,key_bit_num),"cub::DeviceRadixSort::SortKeys");
            check_cuda(cub::DeviceRunLengthEncode::Encode(nullptr,run_byte_num,second.data,first.data,run_counts.data,device_run_num.data,code_num),"cub::DeviceRunLengthEncode::Encode");
            device_buffer_c<unsigned char> temporary(max(sort_byte_num,run_byte_num));
            check_cuda(cub::DeviceRadixSort::SortKeys(temporary.data,sort_byte_num,first.data,second.data,code_num,0,key_bit_num),"cub::DeviceRadixSort::SortKeys");
            check_cuda(cub::DeviceRunLengthEncode::Encode(temporary.data,run_byte_num,second.data,first.data,run_counts.data,device_run_num.data,code_num),"cub::DeviceRunLengthEncode::Encode");
            uint32_t run_num=0;
            copy_between_host_and_device(&run_num,device_run_num.data,sizeof(run_num),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            vector<uint64_t> run_keys(run_num);
            vector<uint32_t> run_counts_host(run_num);
            copy_between_host_and_device(run_keys.data(),first.data,run_num*sizeof(uint64_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            copy_between_host_and_device(run_counts_host.data(),run_counts.data,run_num*sizeof(uint32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            output.huffman_count_time=seconds_since(count_start_time);
            // CPU上按频次给每个流建树，得到树的字节和每种量化码的码字
            auto table_start_time=gpu_timing_now();
            vector<uint32_t> stream_run_begins(stream_num+1,0);
            for(uint64_t key:run_keys)
                stream_run_begins[(key>>32)+1]++;
            partial_sum(stream_run_begins.begin(),stream_run_begins.end(),stream_run_begins.begin());
            vector<uint64_t> run_codes(run_num),stream_code_nums(stream_num,0);
            vector<vector<unsigned char>> trees(stream_num);
            bool code_too_long=false;
#pragma omp parallel for schedule(dynamic) num_threads(thread_num) reduction(||:code_too_long)
            for(uint32_t stream=0;stream<stream_num;stream++)
            {
                uint32_t run_begin=stream_run_begins[stream],symbol_num=stream_run_begins[stream+1]-run_begin;
                if(symbol_num==0)
                    continue;
                vector<int32_t> symbols(symbol_num);
                vector<uint64_t> counts(symbol_num);
                for(uint32_t index=0;index<symbol_num;index++)
                {
                    symbols[index]=(int32_t)((uint32_t)run_keys[run_begin+index]^0x80000000u);
                    counts[index]=run_counts_host[run_begin+index];
                    stream_code_nums[stream]+=counts[index];
                }
                huffman_encoder_class<int32_t> encoder;
                encoder.preprocess_encode_from_counts(symbols.data(),counts.data(),symbol_num);
                trees[stream].resize(64+(uint64_t)symbol_num*8);
                unsigned char*cursor=trees[stream].data();
                encoder.save(cursor);
                trees[stream].resize(cursor-trees[stream].data());
                for(uint32_t index=0;index<symbol_num;index++)
                {
                    uint32_t code;
                    unsigned char length;
                    encoder.get_code(symbols[index],code,length);
                    code_too_long=code_too_long||length>31;
                    run_codes[run_begin+index]=((uint64_t)length<<32)|code;
                }
            }
            if(code_too_long)
                throw runtime_error("GPU Huffman编码遇到超过31位的码字");
            output.huffman_table_time=seconds_since(table_start_time);
            // GPU按码长的前缀和得到每个量化码在流里的比特位置，写进码字。每个流从一个新的64位字开始
            auto write_start_time=gpu_timing_now();
            device_buffer_c<uint64_t> device_run_codes(run_num),chunk_bits(chunk_num),chunk_bit_offsets(chunk_num);
            device_run_codes.upload(run_codes);
            device_buffer_c<unsigned long long> stream_bits(stream_num);
            check_cuda(cudaMemset(stream_bits.data,0,stream_num*sizeof(unsigned long long)),"cudaMemset");
            huffman_length_kernel<<<block_num,256>>>(device_segments.data,segment_num,chunk_num,codes,first.data,device_run_codes.data,run_num,second.data,chunk_bits.data,stream_bits.data);
            check_cuda(cudaGetLastError(),"启动Huffman码长kernel");
            size_t scan_byte_num=0;
            check_cuda(cub::DeviceScan::ExclusiveSum(nullptr,scan_byte_num,chunk_bits.data,chunk_bit_offsets.data,chunk_num),"cub::DeviceScan::ExclusiveSum");
            device_buffer_c<unsigned char> scan_temporary(scan_byte_num);
            check_cuda(cub::DeviceScan::ExclusiveSum(scan_temporary.data,scan_byte_num,chunk_bits.data,chunk_bit_offsets.data,chunk_num),"cub::DeviceScan::ExclusiveSum");
            vector<unsigned long long> stream_bit_nums;
            stream_bits.download(stream_bit_nums);
            vector<uint64_t> stream_word_begins(stream_num+1,0);
            for(uint32_t stream=0;stream<stream_num;stream++)
                stream_word_begins[stream+1]=stream_word_begins[stream]+(stream_bit_nums[stream]+63)/64;
            vector<unsigned long long> words;
            if(stream_word_begins.back()>0)
            {
                device_buffer_c<uint64_t> device_word_begins(stream_num+1);
                device_buffer_c<uint32_t> device_first_chunks(stream_num);
                device_word_begins.upload(stream_word_begins);
                device_first_chunks.upload(stream_first_chunks);
                device_buffer_c<unsigned long long> device_words(stream_word_begins.back());
                check_cuda(cudaMemset(device_words.data,0,device_words.size*sizeof(unsigned long long)),"cudaMemset");
                huffman_write_kernel<<<block_num,256>>>(device_segments.data,segment_num,chunk_num,second.data,chunk_bit_offsets.data,device_word_begins.data,device_first_chunks.data,device_words.data);
                check_cuda(cudaGetLastError(),"启动Huffman写码字kernel");
                device_words.download(words);
            }
            // 每个流：树，8字节大端的比特数（只有一种量化码时是量化码个数）异或0x1234abcd，然后是比特
#pragma omp parallel for schedule(dynamic) num_threads(thread_num)
            for(uint32_t stream=0;stream<stream_num;stream++)
            {
                if(stream_code_nums[stream]==0)
                    continue;
                vector<unsigned char>&bytes=output.huffman_streams[stream];
                uint64_t bit_num=stream_bit_nums[stream],byte_num=(bit_num+7)/8;
                uint64_t length_field=(stream_run_begins[stream+1]-stream_run_begins[stream]==1?stream_code_nums[stream]:bit_num)^0x1234abcd;
                bytes.reserve(trees[stream].size()+8+byte_num);
                bytes.insert(bytes.end(),trees[stream].begin(),trees[stream].end());
                for(int shift=56;shift>=0;shift-=8)
                    bytes.push_back((unsigned char)(length_field>>shift));
                const unsigned char*stream_bytes=(const unsigned char*)(words.data()+stream_word_begins[stream]);
                bytes.insert(bytes.end(),stream_bytes,stream_bytes+byte_num);
            }
            output.huffman_write_time=seconds_since(write_start_time);
        }
    }

    double initialize_gpu()
    {
        auto start_time=gpu_timing_now();
        // CUDA默认到每个kernel第一次启动时才把它加载到GPU，要几毫秒。这里一次加载完，和创建上下文一样不计入压缩、解压时间
        setenv("CUDA_MODULE_LOADING","EAGER",0);
        check_cuda(cudaFree(0),"创建CUDA上下文");
        return chrono::duration<double>(gpu_timing_now()-start_time).count();
    }

    uint64_t gpu_transfer_nanoseconds(){return transfer_nanoseconds;}

    gpu_transfer_scope_c::gpu_transfer_scope_c()
    {
        if(transfer_depth==0)
        {
            check_cuda(cudaDeviceSynchronize(),"等GPU做完传输之前的工作");
            start_time=chrono::steady_clock::now();
            outermost=true;
        }
        transfer_depth++;
    }

    gpu_transfer_scope_c::~gpu_transfer_scope_c()
    {
        transfer_depth--;
        if(outermost)
            transfer_nanoseconds+=chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now()-start_time).count();
    }

    struct gpu_spatial_preprocessor_c::implementation_c
    {
        gpu_spatial_preprocessing_input_c input;
        vector<uint64_t> point_offsets,reference_offsets;
        unique_ptr<device_buffer_c<uint64_t>> device_point_offsets,device_reference_offsets;
        void allocate_level_arrays(uint64_t total_reference_num);
        void keep_level_arrays_if_shallow(uint32_t&max_level_num);
        unique_ptr<device_buffer_c<float>> point_coords;//按点编号排列
        unique_ptr<device_buffer_c<float>> columns;//数据按列放时的整个field，见gpu_value_codec_input_c::column_height
        unique_ptr<device_buffer_c<int>> partition_point_ids,prediction_sequences,reference_ids,original_to_prediction_order;
        unique_ptr<device_buffer_c<uint8_t>> fallback_flags;
        unique_ptr<device_buffer_c<float>> weights;
        // 按层预测用的排列，层数超过max_codec_level_num的partition存在时为空，退回按步预测
        unique_ptr<device_buffer_c<uint16_t>> level_order;
        unique_ptr<device_buffer_c<uint32_t>> level_offsets,level_nums;
        unique_ptr<device_buffer_c<uint16_t>> level_references;
        unique_ptr<device_buffer_c<float>> level_weights;
        unique_ptr<device_buffer_c<int>> level_point_ids;
        unique_ptr<device_buffer_c<float>> level_multipliers,level_inverse_multipliers;
        bool rice_two_labels=false;//最近一批是不是两种标签，单标签的重建值按层的顺序存
        bool rice_groups_slices=true;//这个field遇到过太长的码流以后不再分组
        // Rice压缩的decoupled look-back状态和领号计数，分配一次、清零一次，以后每次启动换一个编号
        unique_ptr<device_buffer_c<unsigned long long>> rice_lookback_states;
        unique_ptr<device_buffer_c<uint32_t>> rice_ticket;
        uint32_t rice_epoch=0;
        // Rice压缩、解压用的显存，预处理时分配好，各slice重复使用；误差界倍数只和partition的点数有关，上传一次
        struct rice_workspace_c
        {
            // word_bound：码流缓冲区的字数，slice_word_bound：一个slice的码流最多占的字数，slice_capacity：按点和按partition的缓冲区能放几个slice
            // dirty_byte_num：码流缓冲区开头这么多字节可能不是0，下次压缩前要清零
            uint64_t word_bound=0,slice_word_bound=0,dirty_byte_num=0;
            uint32_t slice_capacity=0;
            unique_ptr<device_buffer_c<rice_slice_c>> slices;
            unique_ptr<device_buffer_c<uint32_t>> done_flags;
            vector<float> host_eb_multipliers;
            vector<uint64_t> host_multiplier_offsets;
            unique_ptr<device_buffer_c<float>> eb_multipliers,inverse_eb_multipliers,values,reconstructed_values,point_order_values;
            unique_ptr<device_buffer_c<uint64_t>> multiplier_offsets;
            unique_ptr<device_buffer_c<uint32_t>> words,error_flags,run_positions,run_values;
            unique_ptr<device_buffer_c<int32_t>> first_codes;
            // 两张长度表，见rice_arguments_c
            uint64_t table_word_bound=0;
            unique_ptr<device_buffer_c<uint32_t>> table_words,table_values;
            unique_ptr<device_buffer_c<rice_slice_result_c>> slice_results;
            unique_ptr<device_buffer_c<int32_t>> codes,compact_codes;
            unique_ptr<device_buffer_c<int>> code_positions;
            unique_ptr<device_buffer_c<unsigned long long>> byte_begins;
            unique_ptr<device_buffer_c<uint32_t>> label_one_counts;
            unique_ptr<device_buffer_c<uint8_t>> prediction_order_labels;
            unique_ptr<device_buffer_c<rice_decoded_stream_c>> decoded_streams;
        };
        unique_ptr<rice_workspace_c> rice_workspace;
        // 跨slice预测的参考slice按预测顺序的重建值，两种标签时还有标签，按slice编号
        struct reference_slice_c
        {
            unique_ptr<device_buffer_c<float>> values;
            unique_ptr<device_buffer_c<uint8_t>> labels;
        };
        map<uint32_t,reference_slice_c> reference_slices;
        unique_ptr<device_buffer_c<uint32_t>> active_level_counts;
        const void*active_level_count_source=nullptr;//上传的是哪一份有效层数
        // 用完的参考slice的显存留着给下一个参考slice用：cudaFree要等GPU上的工作全部做完，每个slice都释放、申请会很慢
        vector<reference_slice_c> free_reference_slices;
        // 预先申请的大块，上面各个slice的缓冲区是其中的一段
        vector<unique_ptr<device_buffer_c<float>>> reference_value_blocks;
        vector<unique_ptr<device_buffer_c<uint8_t>>> reference_label_blocks;

        // 第slice_index个slice的参考数据，显存优先从用完的里面取
        reference_slice_c&new_reference_slice(uint32_t slice_index,bool needs_values,bool needs_labels)
        {
            release_reference_slice(slice_index);
            reference_slice_c slice;
            if(!free_reference_slices.empty())
            {
                slice=move(free_reference_slices.back());
                free_reference_slices.pop_back();
            }
            if(needs_values&&!slice.values)
                slice.values=make_unique<device_buffer_c<float>>(input.point_num);
            if(needs_labels&&!slice.labels)
                slice.labels=make_unique<device_buffer_c<uint8_t>>(input.point_num);
            return reference_slices[slice_index]=move(slice);
        }

        void release_reference_slice(uint32_t slice_index)
        {
            auto found=reference_slices.find(slice_index);
            if(found==reference_slices.end())
                return;
            free_reference_slices.push_back(move(found->second));
            reference_slices.erase(found);
        }

        const reference_slice_c&find_reference_slice(uint32_t slice_index,bool needs_values,bool needs_labels) const
        {
            auto found=reference_slices.find(slice_index);
            if(found==reference_slices.end()||(needs_values&&!found->second.values)||(needs_labels&&!found->second.labels))
                throw runtime_error("跨slice预测的参考slice不在显存里");
            return found->second;
        }

        // 哪些slice要写按预测顺序的重建值：同一批里别的slice要参考的，要留给后面的批的；
        // 两种标签、加残差补偿时kernel自己也要读，见rice_two_label_shared_c
        template<typename T_input>
        vector<uint8_t> slices_writing_values(const vector<const T_input*>&inputs) const
        {
            vector<uint8_t> writes_values(inputs.size(),0);
            map<int64_t,uint32_t> batch_positions;
            for(uint32_t position=0;position<inputs.size();position++)
            {
                const T_input&codec_input=*inputs[position];
                writes_values[position]=codec_input.keep_slice>=0||
                    (codec_input.label_num==2&&codec_input.spatial_residual);
                for(uint32_t source=0;source<codec_input.cross_mode;source++)
                {
                    auto found=batch_positions.find(codec_input.cross_sources[source]);
                    if(found!=batch_positions.end())
                        writes_values[found->second]=1;
                }
                if(codec_input.slice_index>=0)
                    batch_positions[codec_input.slice_index]=position;
            }
            return writes_values;
        }

        // 一批slice各自的参数。参考slice在同一批里时读这一批的重建值和标签，并等它的同一个partition；不在时它必须已经留在显存里
        // writes_values是第几个slice要不要写按预测顺序的重建值
        vector<rice_slice_c> rice_batch_slices(const vector<const gpu_value_codec_input_c*>&inputs,
            const vector<uint8_t>&writes_values)
        {
            rice_workspace_c&workspace=*rice_workspace;
            uint64_t point_num=input.point_num;
            map<int64_t,uint32_t> batch_positions;
            vector<rice_slice_c> slices(inputs.size());
            for(uint32_t position=0;position<inputs.size();position++)
            {
                const gpu_value_codec_input_c&codec_input=*inputs[position];
                rice_slice_c&slice=slices[position];
                bool two_labels=codec_input.label_num==2;
                if(codec_input.cross_mode>2||codec_input.label_cross_mode>2||(!two_labels&&codec_input.label_cross_mode!=0))
                    throw runtime_error("GPU上的跨slice预测只支持外推和插值");
                for(uint32_t label_id=0;label_id<2;label_id++)
                {
                    slice.label_abs_eb[label_id]=codec_input.label_abs_eb[label_id];
                    slice.label_inverse_double_abs_eb[label_id]=codec_input.label_inverse_double_abs_eb[label_id];
                    slice.label_constant_values[label_id]=codec_input.label_constant_values[label_id];
                    slice.label_is_constant[label_id]=codec_input.label_is_constant[label_id];
                }
                slice.cross_mode=codec_input.cross_mode;
                slice.label_cross_mode=codec_input.label_cross_mode;
                slice.structural_labels=codec_input.structural_labels;
                slice.structural_height_limit=codec_input.structural_height_limit;
                if(codec_input.structural_labels&&!active_level_counts)
                    throw runtime_error("按有效层数分标签，但有效层数没有上传");
                slice.time_index=codec_input.time_index;
                slice.height_index=codec_input.height_index;
                slice.spatial_residual=codec_input.spatial_residual;
                slice.cross_weights[0]=codec_input.cross_weights[0];
                slice.cross_weights[1]=codec_input.cross_weights[1];
                slice.cross_left=slice.cross_right=nullptr;
                slice.cross_left_labels=slice.cross_right_labels=slice.label_cross_left=slice.label_cross_right=nullptr;
                uint32_t wait_num=0;
                for(int32_t&wait:slice.wait_slices)
                    wait=-1;
                auto locate=[&](uint32_t slice_index,bool needs_values,bool needs_labels,const float*&values,const uint8_t*&labels)
                {
                    auto found=batch_positions.find(slice_index);
                    if(found!=batch_positions.end())
                    {
                        values=slices[found->second].reconstructed_values;
                        labels=slices[found->second].labels;
                        bool listed=false;
                        for(uint32_t wait=0;wait<wait_num;wait++)
                            listed|=slice.wait_slices[wait]==(int32_t)found->second;
                        if(!listed)
                            slice.wait_slices[wait_num++]=(int32_t)found->second;
                        return;
                    }
                    const reference_slice_c&reference=find_reference_slice(slice_index,needs_values,needs_labels);
                    values=reference.values?reference.values->data:nullptr;
                    labels=reference.labels?reference.labels->data:nullptr;
                };
                const float*label_source_values=nullptr;
                for(uint32_t source=0;source<codec_input.cross_mode;source++)
                    locate(codec_input.cross_sources[source],true,two_labels,source==0?slice.cross_left:slice.cross_right,source==0?slice.cross_left_labels:slice.cross_right_labels);
                for(uint32_t source=0;source<codec_input.label_cross_mode;source++)
                    locate(codec_input.label_cross_sources[source],false,true,label_source_values,source==0?slice.label_cross_left:slice.label_cross_right);
                slice.reconstructed_values=workspace.reconstructed_values->data+position*point_num;
                slice.labels=workspace.prediction_order_labels->data+position*point_num;
                if(codec_input.keep_slice>=0)
                {
                    reference_slice_c&kept=new_reference_slice((uint32_t)codec_input.keep_slice,true,two_labels);
                    slice.reconstructed_values=kept.values->data;
                    if(two_labels)
                        slice.labels=kept.labels->data;
                }
                if(!writes_values[position])
                    slice.reconstructed_values=nullptr;
                if(codec_input.slice_index>=0)
                    batch_positions[codec_input.slice_index]=position;
            }
            for(uint32_t begin=0,end;begin<slices.size();begin=end)
            {
                auto waits_for_group=[&](const rice_slice_c&slice)
                {
                    return any_of(std::begin(slice.wait_slices),std::end(slice.wait_slices),
                        [&](int32_t wait){return wait>=(int32_t)begin;});
                };
                end=begin+1;
                while(rice_groups_slices&&end<slices.size()&&!waits_for_group(slices[end]))
                    end++;
                for(uint32_t position=begin;position<end;position++)
                {
                    slices[position].group_begin=begin;
                    slices[position].group_num=end-begin;
                }
            }
            return slices;
        }

        // 准备好Rice的显存，误差界倍数和上次不同才重新上传；返回压缩、解压共用的参数
        codec_arguments_c rice_codec_arguments(const gpu_value_codec_input_c&codec_input)
        {
            uint32_t partition_num=input.partition_num;
            if(!rice_workspace)
            {
                rice_workspace=make_unique<rice_workspace_c>();
                rice_workspace_c&workspace=*rice_workspace;
                // 一个slice码流字数的上限：每个码最多97比特加上它的低k位，两种标签时每个点还有标签符号，每组、每批再加gamma和头，
                // 不可预测点各64比特
                for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
                {
                    uint64_t count=point_offsets[partition_id+1]-point_offsets[partition_id];
                    workspace.slice_word_bound+=count*(97+15+64+24)/32+(count+31)/32*8+8;
                }
                workspace.eb_multipliers=make_unique<device_buffer_c<float>>(codec_input.eb_multipliers.size());
                workspace.inverse_eb_multipliers=make_unique<device_buffer_c<float>>(codec_input.inverse_eb_multipliers.size());
                workspace.multiplier_offsets=make_unique<device_buffer_c<uint64_t>>(partition_num);
                rice_ticket=make_unique<device_buffer_c<uint32_t>>(1);
                check_cuda(cudaMemset(rice_ticket->data,0,sizeof(uint32_t)),"cudaMemset");
                ensure_rice_capacity(1);
            }
            rice_workspace_c&workspace=*rice_workspace;
            bool multipliers_changed=false;
            // 误差界倍数在预处理时上传，之后每个slice的输入不带倍数（multiplier_offsets为空）
            if(codec_input.multiplier_offsets.empty()&&workspace.host_multiplier_offsets.size()!=partition_num)
                throw runtime_error("Rice的误差界倍数还没有上传");
            if(!codec_input.multiplier_offsets.empty()&&(codec_input.eb_multipliers.size()!=workspace.eb_multipliers->size||codec_input.multiplier_offsets.size()!=partition_num))
                throw runtime_error("Rice的误差界倍数和预处理时的不一致");
            if(!codec_input.multiplier_offsets.empty()&&(workspace.host_eb_multipliers!=codec_input.eb_multipliers||workspace.host_multiplier_offsets!=codec_input.multiplier_offsets))
            {
                multipliers_changed=true;
                workspace.eb_multipliers->upload(codec_input.eb_multipliers);
                workspace.inverse_eb_multipliers->upload(codec_input.inverse_eb_multipliers);
                workspace.multiplier_offsets->upload(codec_input.multiplier_offsets);
                workspace.host_eb_multipliers=codec_input.eb_multipliers;
                workspace.host_multiplier_offsets=codec_input.multiplier_offsets;
            }
            codec_arguments_c arguments{};
            arguments.reference_num=input.reference_num;
            for(uint32_t label_id=0;label_id<2;label_id++)
            {
                arguments.label_abs_eb[label_id]=codec_input.label_abs_eb[label_id];
                arguments.label_inverse_double_abs_eb[label_id]=codec_input.label_inverse_double_abs_eb[label_id];
                arguments.label_constant_values[label_id]=codec_input.label_constant_values[label_id];
                arguments.label_is_constant[label_id]=codec_input.label_is_constant[label_id];
            }
            arguments.fallback_flags=fallback_flags->data;
            arguments.point_offsets=device_point_offsets->data;
            arguments.reference_offsets=device_reference_offsets->data;
            arguments.multiplier_offsets=workspace.multiplier_offsets->data;
            arguments.eb_multipliers=workspace.eb_multipliers->data;
            arguments.inverse_eb_multipliers=workspace.inverse_eb_multipliers->data;
            arguments.prediction_sequences=prediction_sequences->data;
            if(multipliers_changed&&level_order)
                prepare_level_multipliers(arguments);
            return arguments;
        }

        // 误差界倍数按层排好，kernel里和参考点一起连着读
        void prepare_level_multipliers(const codec_arguments_c&arguments)
        {
            level_multipliers=make_unique<device_buffer_c<float>>(input.point_num);
            level_inverse_multipliers=make_unique<device_buffer_c<float>>(input.point_num);
            level_multiplier_kernel<<<input.partition_num,rice_thread_num>>>(arguments,level_order->data,
                level_multipliers->data,level_inverse_multipliers->data);
            check_cuda(cudaGetLastError(),"启动按层排误差界倍数的kernel");
        }

        // 单标签的重建值在显存里按层的顺序存，CPU上按预测顺序。to_levels为真时从预测顺序改成按层的顺序，否则反过来
        void convert_level_order(const float*source,float*destination,bool to_levels)
        {
            level_order_values_kernel<<<input.partition_num,256>>>(device_point_offsets->data,level_order->data,source,
                destination,to_levels);
            check_cuda(cudaGetLastError(),"启动改变重建值顺序的kernel");
            check_cuda(cudaDeviceSynchronize(),"改变重建值的顺序");
        }

        // 按点和按partition的缓冲区放得下slice_num个slice，不够就重新分配（码流缓冲区和look-back状态清零）
        void ensure_rice_capacity(uint32_t slice_num)
        {
            rice_workspace_c&workspace=*rice_workspace;
            if(slice_num<=workspace.slice_capacity)
                return;
            uint64_t point_num=(uint64_t)slice_num*input.point_num,stream_num=(uint64_t)slice_num*input.partition_num;
            workspace.slice_capacity=slice_num;
            workspace.word_bound=slice_num*workspace.slice_word_bound+2+rice_tail_word_num;
            workspace.values=make_unique<device_buffer_c<float>>(point_num);
            workspace.reconstructed_values=make_unique<device_buffer_c<float>>(point_num);
            workspace.point_order_values=make_unique<device_buffer_c<float>>(point_num);
            workspace.words=make_unique<device_buffer_c<uint32_t>>(workspace.word_bound);
            check_cuda(cudaMemset(workspace.words->data,0,workspace.word_bound*sizeof(uint32_t)),"cudaMemset");
            workspace.dirty_byte_num=0;
            workspace.table_word_bound=rice_table_word_bound(input.partition_num);
            workspace.table_words=make_unique<device_buffer_c<uint32_t>>(slice_num*workspace.table_word_bound);
            workspace.table_values=make_unique<device_buffer_c<uint32_t>>(2*stream_num);
            workspace.slice_results=make_unique<device_buffer_c<rice_slice_result_c>>(slice_num);
            workspace.first_codes=make_unique<device_buffer_c<int32_t>>(stream_num);
            workspace.run_positions=make_unique<device_buffer_c<uint32_t>>(2*point_num);
            workspace.run_values=make_unique<device_buffer_c<uint32_t>>(2*point_num);
            workspace.error_flags=make_unique<device_buffer_c<uint32_t>>(stream_num);
            workspace.decoded_streams=make_unique<device_buffer_c<rice_decoded_stream_c>>(stream_num);
            workspace.done_flags=make_unique<device_buffer_c<uint32_t>>(stream_num+1);
            workspace.codes=make_unique<device_buffer_c<int32_t>>(point_num);
            workspace.compact_codes=make_unique<device_buffer_c<int32_t>>(point_num);
            workspace.code_positions=make_unique<device_buffer_c<int>>(point_num);
            workspace.label_one_counts=make_unique<device_buffer_c<uint32_t>>(stream_num);
            workspace.prediction_order_labels=make_unique<device_buffer_c<uint8_t>>(point_num);
            workspace.byte_begins=make_unique<device_buffer_c<unsigned long long>>(stream_num+1);
            workspace.slices=make_unique<device_buffer_c<rice_slice_c>>(slice_num);
            rice_lookback_states=make_unique<device_buffer_c<unsigned long long>>(stream_num);
            check_cuda(cudaMemset(rice_lookback_states->data,0,stream_num*sizeof(unsigned long long)),"cudaMemset");
        }

        // 数据按列放时准备整个field的显存。它是压缩的输入、解压的输出，不计时
        // 解压时各[时间][层]是第几个slice（-1是还没解），各时间解了几层；一个时间写完以前，它的各层都要留在显存里，
        // held_slices是正留着的，slices_to_release是只为写列才留着、写完就能释放的
        vector<int64_t> column_slices;
        vector<uint32_t> column_level_nums;
        set<uint32_t> held_slices,slices_to_release;
        unique_ptr<device_buffer_c<uint32_t>> column_times;
        unique_ptr<device_buffer_c<const float*>> column_sources;
        vector<const float*> host_column_sources;
        unique_ptr<device_buffer_c<int32_t>> column_wait_slices;

        void ensure_columns(const gpu_value_codec_input_c&codec_input)
        {
            if(codec_input.column_height==1)
                return;
            uint64_t value_num=codec_input.column_time_num*input.point_num*codec_input.column_height;
            if(columns&&columns->size==value_num)
                return;
            gpu_transfer_scope_c transfer;
            columns.reset();
            columns=make_unique<device_buffer_c<float>>(value_num);
            uint64_t slice_num=codec_input.column_time_num*codec_input.column_height;
            column_times=make_unique<device_buffer_c<uint32_t>>(codec_input.column_time_num);
            column_sources=make_unique<device_buffer_c<const float*>>(slice_num);
            column_wait_slices=make_unique<device_buffer_c<int32_t>>(slice_num);
        }

        // 数据按列放时，把values里的一批slice（依次放）放进按列放的整个field
        void upload_columns(const vector<rice_slice_c>&slices,const gpu_value_codec_input_c&codec_input,
            const float*values)
        {
            uint64_t point_num=input.point_num,column_height=codec_input.column_height;
            for(uint32_t position=0;position<slices.size();position++)
                copy_column_slice_kernel<<<grid_size(point_num,256),256>>>(columns->data+
                    slices[position].time_index*point_num*column_height+slices[position].height_index,
                    (uint32_t)column_height,values+position*point_num,point_num);
            check_cuda(cudaGetLastError(),"启动搬按列放的数据的kernel");
            check_cuda(cudaDeviceSynchronize(),"搬按列放的数据");
        }

        // 解压时这一批能写完整列的时间：各层的重建值在哪里、要等哪个slice，上传给kernel
        vector<uint32_t> prepare_column_output(const vector<const gpu_rice_decompression_input_c*>&inputs,
            const vector<rice_slice_c>&slices,rice_arguments_c&rice)
        {
            uint32_t height=inputs[0]->column_height;
            vector<uint32_t> times;
            map<int64_t,uint32_t> batch_positions;
            for(uint32_t position=0;position<inputs.size();position++)
            {
                uint32_t time=inputs[position]->time_index;
                batch_positions[inputs[position]->slice_index]=position;
                if(column_level_nums[time]==height&&find(times.begin(),times.end(),time)==times.end())
                    times.push_back(time);
            }
            vector<const float*> sources;
            vector<int32_t> wait_slices;
            for(uint32_t time:times)
                for(uint32_t level=0;level<height;level++)
                {
                    int64_t slice_index=column_slices[(uint64_t)time*height+level];
                    auto found=batch_positions.find(slice_index);
                    bool in_batch=found!=batch_positions.end();
                    wait_slices.push_back(in_batch?(int32_t)found->second:-1);
                    sources.push_back(in_batch?slices[found->second].reconstructed_values:
                        find_reference_slice((uint32_t)slice_index,true,false).values->data);
                }
            if(!times.empty())
            {
                copy_between_host_and_device(column_times->data,times.data(),times.size()*sizeof(uint32_t),
                    cudaMemcpyHostToDevice,"cudaMemcpy上传");
                copy_between_host_and_device(column_sources->data,sources.data(),sources.size()*sizeof(const float*),
                    cudaMemcpyHostToDevice,"cudaMemcpy上传");
                copy_between_host_and_device(column_wait_slices->data,wait_slices.data(),
                    wait_slices.size()*sizeof(int32_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");
            }
            this->host_column_sources=sources;
            rice.column_time_num=(uint32_t)times.size();
            rice.column_times=column_times->data;
            rice.column_sources=column_sources->data;
            rice.column_wait_slices=column_wait_slices->data;
            return times;
        }

        // 写完整列以后：检查写进去的和重建值逐位相同（只为验证，不计时），再释放只为写列才留着的slice
        void finish_column_output(const vector<uint32_t>&times,uint32_t height)
        {
            uint64_t point_num=input.point_num;
            const int*sequence=rice_two_labels?prediction_sequences->data:level_point_ids->data;
            {
                gpu_transfer_scope_c transfer;
                const vector<const float*>&sources=host_column_sources;
                device_buffer_c<uint32_t> difference_num(1);
                check_cuda(cudaMemset(difference_num.data,0,sizeof(uint32_t)),"cudaMemset");
                for(uint32_t index=0;index<sources.size();index++)
                    check_column_slice_kernel<<<grid_size(point_num,256),256>>>(columns->data+
                        times[index/height]*point_num*height+index%height,height,sources[index],sequence,point_num,
                        difference_num.data);
                vector<uint32_t> host_difference_num(1);
                difference_num.download(host_difference_num);
                if(host_difference_num[0]>0)
                    throw runtime_error("按列写的解压结果和重建值不同");
            }
            for(uint32_t time:times)
                for(uint32_t level=0;level<height;level++)
                {
                    uint32_t slice_index=(uint32_t)column_slices[(uint64_t)time*height+level];
                    held_slices.erase(slice_index);
                    if(slices_to_release.erase(slice_index))
                        release_reference_slice(slice_index);
                }
        }

        // 下载按点编号的标签，source是按预测顺序的。压缩和解压kernel只写按预测顺序的：点在原始文件里很分散，
        // 按点编号写1字节，显存要搬32到64字节。按点编号的标签只在CPU接着处理和验证时用，和下载一起不计时
        // 按预测顺序下载一个slice的重建值
        void download_reconstructed_values(vector<float>&values,const float*source)
        {
            uint64_t point_num=input.point_num;
            values.resize(point_num);
            device_buffer_c<float> converted(rice_two_labels?0:point_num);
            if(!rice_two_labels)
            {
                convert_level_order(source,converted.data,false);
                source=converted.data;
            }
            copy_between_host_and_device(values.data(),source,point_num*sizeof(float),cudaMemcpyDeviceToHost,
                "cudaMemcpy下载");
        }

        void download_rice_labels(vector<uint8_t>&labels,const uint8_t*source)
        {
            uint64_t point_num=input.point_num;
            device_buffer_c<uint8_t> point_order_labels(point_num);
            restore_point_order_kernel<<<grid_size(point_num,256),256>>>(prediction_sequences->data,
                source,point_order_labels.data,point_num);
            check_cuda(cudaGetLastError(),"启动还原点编号顺序的kernel");
            labels.resize(point_num);
            copy_between_host_and_device(labels.data(),point_order_labels.data,point_num,cudaMemcpyDeviceToHost,
                "cudaMemcpy下载");
        }

        uint32_t maximum_point_count() const
        {
            uint32_t maximum=0;
            for(uint32_t partition_id=0;partition_id<input.partition_num;partition_id++)
                maximum=max<uint32_t>(maximum,point_offsets[partition_id+1]-point_offsets[partition_id]);
            return maximum;
        }

        // 压缩和解压共用的参数：预处理的结果、各标签的误差界，误差界倍数上传到调用者给的三个缓冲区里
        codec_arguments_c codec_arguments(const gpu_value_codec_input_c&codec_input,device_buffer_c<float>&eb_multipliers,device_buffer_c<float>&inverse_eb_multipliers,device_buffer_c<uint64_t>&multiplier_offsets) const
        {
            if(!weights||!original_to_prediction_order)
                throw runtime_error("GPU上做预测需要预处理时算RBF权重和预测顺序下标");
            if(codec_input.label_num<1||codec_input.label_num>2)
                throw runtime_error("GPU上的预测只支持一种或两种标签");
            if(codec_input.multiplier_offsets.size()!=input.partition_num||codec_input.eb_multipliers.size()!=codec_input.inverse_eb_multipliers.size())
                throw runtime_error("GPU上的误差界倍数不完整");
            eb_multipliers.upload(codec_input.eb_multipliers);
            inverse_eb_multipliers.upload(codec_input.inverse_eb_multipliers);
            multiplier_offsets.upload(codec_input.multiplier_offsets);
            codec_arguments_c arguments{};
            arguments.reference_num=input.reference_num;
            for(uint32_t label_id=0;label_id<2;label_id++)
            {
                arguments.label_abs_eb[label_id]=codec_input.label_abs_eb[label_id];
                arguments.label_inverse_double_abs_eb[label_id]=codec_input.label_inverse_double_abs_eb[label_id];
                arguments.label_constant_values[label_id]=codec_input.label_constant_values[label_id];
                arguments.label_is_constant[label_id]=codec_input.label_is_constant[label_id];
            }
            arguments.point_offsets=device_point_offsets->data;
            arguments.reference_offsets=device_reference_offsets->data;
            arguments.multiplier_offsets=multiplier_offsets.data;
            arguments.reference_ids=reference_ids->data;
            arguments.fallback_flags=fallback_flags->data;
            arguments.weights=weights->data;
            arguments.eb_multipliers=eb_multipliers.data;
            arguments.inverse_eb_multipliers=inverse_eb_multipliers.data;
            arguments.prediction_sequences=prediction_sequences->data;
            return arguments;
        }
    };

    // 单kernel预处理的输出数组
    void gpu_spatial_preprocessor_c::implementation_c::allocate_level_arrays(uint64_t total_reference_num)
    {
        uint64_t point_num=input.point_num,partition_num=input.partition_num;
        weights=make_unique<device_buffer_c<float>>(total_reference_num);
        fallback_flags=make_unique<device_buffer_c<uint8_t>>(point_num);
        original_to_prediction_order=make_unique<device_buffer_c<int>>(point_num);
        level_order=make_unique<device_buffer_c<uint16_t>>(point_num);
        level_offsets=make_unique<device_buffer_c<uint32_t>>(partition_num*(max_codec_level_num+1));
        level_nums=make_unique<device_buffer_c<uint32_t>>(partition_num);
        level_references=make_unique<device_buffer_c<uint16_t>>(point_num*input.reference_num);
        level_weights=make_unique<device_buffer_c<float>>(point_num*input.reference_num);
        level_point_ids=make_unique<device_buffer_c<int>>(point_num);
    }

    // 有partition的层数超过上限时不按层预测，丢掉按层的排列
    void gpu_spatial_preprocessor_c::implementation_c::keep_level_arrays_if_shallow(uint32_t&max_level_num)
    {
        vector<uint32_t> host_level_nums;
        level_nums->download(host_level_nums);
        max_level_num=*max_element(host_level_nums.begin(),host_level_nums.end());
        if(max_level_num<=max_codec_level_num)
            return;
        level_order.reset();
        level_offsets.reset();
        level_nums.reset();
        level_references.reset();
        level_weights.reset();
        level_point_ids.reset();
        level_multipliers.reset();
        level_inverse_multipliers.reset();
    }

    gpu_spatial_preprocessor_c::~gpu_spatial_preprocessor_c()=default;

    gpu_spatial_preprocessor_c::gpu_spatial_preprocessor_c(const gpu_spatial_preprocessing_input_c&input)
    {
        implementation=make_unique<implementation_c>();
        implementation_c&state=*implementation;
        state.input=input;
        if(input.dim==0||input.dim>max_dim)
            throw runtime_error("GPU预处理只支持1到"+to_string(max_dim)+"维坐标");
        if(max(input.candidate_num,input.reference_num)>max_query_num)
            throw runtime_error("GPU反向构造每次最多搜索"+to_string(max_query_num)+"个点");
        if(input.partition_num==0||(input.partition_num&(input.partition_num-1))!=0||input.partition_num>input.point_num)
            throw runtime_error("partition数量必须是不超过点数的2的幂");
        if(!input.point_coords||input.point_num==0||input.point_num>(uint64_t)numeric_limits<int>::max())
            throw runtime_error("GPU预处理的点数必须在1到2^31-1之间");
        if(input.reference_num!=scan_weight_reference_num)
            throw runtime_error("GPU预处理只支持"+to_string(scan_weight_reference_num)+"个参考点");

        // 主机按点数推演每一层的分段，切到partition为止，每个partition里的点正好按点编号从小到大排列
        auto partition_start_time=gpu_timing_now();
        partition_plan_c plan=plan_partitions(input.point_num,input.partition_num,UINT32_MAX);
        uint32_t partition_num=input.partition_num;
        state.point_offsets=plan.point_offsets;
        state.reference_offsets.assign(partition_num+1,0);
        uint64_t largest_point_num=0;
        for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
        {
            uint64_t point_num=plan.point_offsets[partition_id+1]-plan.point_offsets[partition_id];
            largest_point_num=max(largest_point_num,point_num);
            state.reference_offsets[partition_id+1]=state.reference_offsets[partition_id]+standard_reference_offset(point_num,input.reference_num);
        }
        output.point_offsets=state.point_offsets;
        output.reference_offsets=state.reference_offsets;
        output.split_level_num=plan.levels.size()-1;
        output.shared_memory_byte_num=scan_shared_byte_num(largest_point_num);
        double plan_time=chrono::duration<double>(gpu_timing_now()-partition_start_time).count();

        // 第一次调用CUDA时创建上下文，单独计时
        auto initialization_start_time=gpu_timing_now();
        check_cuda(cudaFree(0),"创建CUDA上下文");
        output.initialization_time=chrono::duration<double>(gpu_timing_now()-initialization_start_time).count();
        int device_id=0;
        check_cuda(cudaGetDevice(&device_id),"cudaGetDevice");
        cudaDeviceProp property;
        check_cuda(cudaGetDeviceProperties(&property,device_id),"cudaGetDeviceProperties");
        cudaFuncAttributes attributes;
        auto kernel=largest_point_num<=(1u<<scan_small_index_bits)?scan_preprocessing_kernel<scan_small_index_bits>:
            scan_preprocessing_kernel<scan_max_index_bits>;
        check_cuda(cudaFuncGetAttributes(&attributes,kernel),"cudaFuncGetAttributes");
        // 最大的partition放不进这块GPU时（比如在别的设备上压缩的大partition）不报错，写明原因后返回，由调用方改在CPU上做
        uint64_t shared_byte_num=(uint64_t)output.shared_memory_byte_num+attributes.sharedSizeBytes;
        uint32_t grid_bits=input.grid_bits;
        if(input.dim>3)
            output.limit_reason="坐标有"+to_string(input.dim)+"维，GPU只支持不超过3维";
        else if(largest_point_num>(1u<<scan_max_index_bits))
            output.limit_reason="最大的partition有"+to_string(largest_point_num)+"个点，超过"+
                to_string(1u<<scan_max_index_bits);
        else if(grid_bits!=partition_grid_small_bits(input.dim))
            output.limit_reason="网格每维用"+to_string(grid_bits)+"位，GPU只支持每维"+to_string(partition_grid_small_bits(input.dim))+"位、一个点的坐标打包进一个32位整数";
        else if(shared_byte_num>property.sharedMemPerBlockOptin)
            output.limit_reason="最大的partition需要"+to_string(shared_byte_num)+"字节共享内存，超过了每个thread block最多"+to_string(property.sharedMemPerBlockOptin)+"字节";
        if(!output.limit_reason.empty())
            return;
        check_cuda(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
            output.shared_memory_byte_num),"cudaFuncSetAttribute");
        int active_block_num=0;
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_block_num,kernel,scan_thread_num,
            output.shared_memory_byte_num),"cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        output.active_blocks_per_sm=active_block_num;

        // 分配显存，上传坐标和partition的结构，上传不计时
        auto allocation_start_time=gpu_timing_now();
        uint64_t point_num=input.point_num,dim=input.dim;
        state.point_coords=make_unique<device_buffer_c<float>>(point_num*dim);
        device_buffer_c<float>&coords=*state.point_coords;
        {
            gpu_transfer_scope_c transfer;
            copy_between_host_and_device(coords.data,input.point_coords,point_num*dim*sizeof(float),
                cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        state.device_point_offsets=make_unique<device_buffer_c<uint64_t>>(plan.point_offsets.size());
        state.device_reference_offsets=make_unique<device_buffer_c<uint64_t>>(state.reference_offsets.size());
        device_buffer_c<uint64_t>&point_offsets=*state.device_point_offsets,&reference_offsets=*state.device_reference_offsets;
        point_offsets.upload(plan.point_offsets);
        reference_offsets.upload(state.reference_offsets);
        check_cuda(cudaDeviceSynchronize(),"cudaDeviceSynchronize");
        output.allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();

        partition_start_time=gpu_timing_now();
        state.partition_point_ids=make_unique<device_buffer_c<int>>(point_num);
        device_buffer_c<float> block_bounds(plan.block_offsets.back()*2*dim);
        // 逐层切分，得到partition
        split_into_kd_trees(plan,coords.data,input.dim,point_num,nullptr,state.partition_point_ids->data,
            block_bounds.data);
        device_buffer_c<uint32_t> grid_coords(point_num);
        check_cuda(cudaDeviceSynchronize(),"GPU划分partition");
        output.partition_time=plan_time+chrono::duration<double>(gpu_timing_now()-partition_start_time).count();

        uint64_t total_reference_num=state.reference_offsets.back();
        state.prediction_sequences=make_unique<device_buffer_c<int>>(point_num);
        state.reference_ids=make_unique<device_buffer_c<int>>(total_reference_num);
        state.allocate_level_arrays(total_reference_num);
        scan_arguments_c arguments{};
        arguments.dim=input.dim;
        arguments.candidate_num=input.candidate_num;
        arguments.reference_num=input.reference_num;
        arguments.grid_bits=grid_bits;
        arguments.point_offsets=point_offsets.data;
        arguments.reference_offsets=reference_offsets.data;
        arguments.coords=coords.data;
        arguments.original_ids=state.partition_point_ids->data;
        arguments.grid_coords=grid_coords.data;
        arguments.prediction_sequences=state.prediction_sequences->data;
        arguments.reference_ids=state.reference_ids->data;
        arguments.weight_thread_num=min(scan_warp_num,output.shared_memory_byte_num/(scan_weight_slot_num*4*32))*32;
        arguments.squared_shape=input.rbf_shape*input.rbf_shape;
        arguments.nugget=input.rbf_nugget;
        arguments.tiny=(float)1e-12;
        arguments.weights=state.weights->data;
        arguments.fallback_flags=state.fallback_flags->data;
        arguments.original_to_prediction_order=state.original_to_prediction_order->data;
        arguments.level_order=state.level_order->data;
        arguments.level_offsets=state.level_offsets->data;
        arguments.level_nums=state.level_nums->data;
        arguments.level_references=state.level_references->data;
        arguments.level_weights=state.level_weights->data;
        arguments.level_point_ids=state.level_point_ids->data;
        check_cuda(cudaDeviceSynchronize(),"cudaDeviceSynchronize");
        gpu_timer_c timer;
        timer.start();
        kernel<<<partition_num,scan_thread_num,output.shared_memory_byte_num>>>(arguments);
        output.kernel_time=timer.stop("预处理kernel");
        state.keep_level_arrays_if_shallow(output.max_level_num);
    }

    void gpu_spatial_preprocessor_c::download(const gpu_spatial_preprocessing_destinations_c&destinations)
    {
        implementation_c&state=*implementation;
        uint32_t partition_num=state.input.partition_num;
        auto check_destination_num=[&](size_t destination_num,const char*name)
        {
            if(destination_num!=0&&destination_num!=partition_num)
                throw runtime_error(string("GPU预处理的下载目标")+name+"的段数和partition数不一致");
        };
        check_destination_num(destinations.partition_point_ids.size(),"partition_point_ids");
        check_destination_num(destinations.prediction_sequences.size(),"prediction_sequences");
        check_destination_num(destinations.reference_ids.size(),"reference_ids");
        check_destination_num(destinations.rbf_weights.size(),"rbf_weights");
        check_destination_num(destinations.rbf_fallback_flags.size(),"rbf_fallback_flags");
        if(!state.weights&&(!destinations.rbf_weights.empty()||!destinations.rbf_fallback_flags.empty()))
            throw runtime_error("没有在GPU上算RBF权重，却要下载权重");
        if(!state.original_to_prediction_order&&destinations.original_to_prediction_order)
            throw runtime_error("没有在GPU上算预测顺序下标，却要下载它");
        staged_downloader_c downloader(state.input.thread_num);
        downloader.download(state.partition_point_ids->data,state.point_offsets,destinations.partition_point_ids);
        downloader.download(state.prediction_sequences->data,state.point_offsets,destinations.prediction_sequences);
        downloader.download(state.reference_ids->data,state.reference_offsets,destinations.reference_ids);
        if(state.weights)
        {
            downloader.download(state.weights->data,state.reference_offsets,destinations.rbf_weights);
            downloader.download(state.fallback_flags->data,state.point_offsets,destinations.rbf_fallback_flags);
        }
        if(destinations.original_to_prediction_order)
            downloader.download(state.original_to_prediction_order->data,vector<uint64_t>{0,state.input.point_num},vector<int*>{destinations.original_to_prediction_order});
    }

    vector<int> gpu_spatial_preprocessor_c::prediction_sequence_points(const vector<uint64_t>&positions) const
    {
        device_buffer_c<uint64_t> device_positions(positions.size());
        device_buffer_c<int> device_points(positions.size());
        device_positions.upload(positions);
        gather_kernel<<<grid_size(positions.size(),256),256>>>(device_positions.data,
            implementation->prediction_sequences->data,device_points.data,positions.size());
        check_cuda(cudaGetLastError(),"启动取点编号的kernel");
        vector<int> points;
        device_points.download(points);
        return points;
    }

    void gpu_find_exact_nearest(const float*point_coords,uint64_t point_num,uint32_t dim,const vector<int>&candidate_ids,const vector<int>&query_ids,uint32_t nearest_num,vector<int>&result_ids,gpu_exact_nearest_time_c&time)
    {
        if(dim==0||dim>max_dim)
            throw runtime_error("GPU近邻搜索只支持1到"+to_string(max_dim)+"维坐标");
        if(nearest_num==0||nearest_num>max_exact_nearest_num)
            throw runtime_error("GPU近邻搜索每个查询点最多找"+to_string(max_exact_nearest_num)+"个点");
        if(!is_sorted(candidate_ids.begin(),candidate_ids.end()))
            throw runtime_error("GPU近邻搜索的候选点编号必须从小到大排列");
        result_ids.assign(query_ids.size()*nearest_num,-1);
        if(query_ids.empty()||candidate_ids.empty())
            return;
        auto initialization_start_time=gpu_timing_now();
        check_cuda(cudaFree(0),"创建CUDA上下文");
        time.initialization_time=chrono::duration<double>(gpu_timing_now()-initialization_start_time).count();
        auto allocation_start_time=gpu_timing_now();
        uint64_t candidate_num=candidate_ids.size();
        partition_plan_c plan=plan_partitions(candidate_num,1,nearest_leaf_point_num);
        device_buffer_c<float> coords(point_num*dim);
        {
            gpu_transfer_scope_c transfer;
            copy_between_host_and_device(coords.data,point_coords,point_num*dim*sizeof(float),
                cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        device_buffer_c<int> device_candidate_ids(candidate_num),device_query_ids(query_ids.size()),device_result_ids(result_ids.size()),block_children(plan.block_children.size()),error_code(1);
        device_buffer_c<uint32_t> block_ranges(plan.block_ranges.size());
        device_candidate_ids.upload(candidate_ids);
        device_query_ids.upload(query_ids);
        block_children.upload(plan.block_children);
        block_ranges.upload(plan.block_ranges);
        check_cuda(cudaMemset(error_code.data,0,sizeof(int)),"cudaMemset");
        check_cuda(cudaDeviceSynchronize(),"cudaDeviceSynchronize");
        time.allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();
        gpu_timer_c timer;
        timer.start();
        device_buffer_c<int> tree_ids(candidate_num);
        device_buffer_c<float> block_bounds(plan.block_offsets.back()*2*dim),tree_coords(candidate_num*dim);
        split_into_kd_trees(plan,coords.data,dim,candidate_num,device_candidate_ids.data,tree_ids.data,
            block_bounds.data);
        gather_coords_kernel<<<grid_size(candidate_num,256),256>>>(candidate_num,dim,coords.data,tree_ids.data,tree_coords.data);
        check_cuda(cudaGetLastError(),"启动整理坐标的kernel");
        time.tree_time=timer.stop("建kd树");
        timer.start();
        tree_nearest_kernel<<<grid_size(query_ids.size(),128),128>>>(dim,nearest_num,query_ids.size(),coords.data,device_query_ids.data,tree_coords.data,tree_ids.data,block_bounds.data,block_children.data,block_ranges.data,device_result_ids.data,error_code.data);
        time.kernel_time=timer.stop("近邻搜索kernel");
        vector<int> host_error_code;
        error_code.download(host_error_code);
        if(host_error_code[0]!=0)
            throw runtime_error("GPU近邻搜索的kd树搜索栈溢出");
        device_result_ids.download(result_ids);
    }

    namespace
    {
        struct label_statistics_arguments_c
        {
            uint64_t point_num=0;
            uint32_t chunk_point_num=0,chunk_num=0,label_num=1;
            uint8_t label_comparison=0;
            double label_threshold=0;
            const float*values=nullptr;//[这一批第几个slice][点编号]
            const uint32_t*active_level_counts=nullptr;
            const int64_t*height_limits=nullptr;
            gpu_label_range_c*chunks=nullptr;//[slice][第几段]，不留每一段的结果时是空指针
            uint32_t*slice_minimums=nullptr,*slice_maximums=nullptr;//[slice][标签]，存ordered_float_bits的结果
            uint32_t*slice_label_zero_nums=nullptr;
        };

        // 换成大小次序不变的无符号整数，这样能用原子操作取最小、最大
        inline __host__ __device__ uint32_t ordered_float_bits(float value)
        {
            uint32_t bits;
            memcpy(&bits,&value,sizeof(bits));
            return bits>>31?~bits:bits|0x80000000u;
        }

        inline float float_from_ordered_bits(uint32_t ordered)
        {
            uint32_t bits=ordered>>31?ordered&0x7fffffffu:~ordered;
            float value;
            memcpy(&value,&bits,sizeof(value));
            return value;
        }

        // 每个warp一次统计一段，合到这个slice的结果里，再去做后面的段，直到这一批slice做完。
        // 比较的写法和CPU相同，NaN不影响最小值和最大值
        __global__ void label_statistics_kernel(label_statistics_arguments_c arguments,uint32_t slice_begin,
            uint32_t slice_num)
        {
            constexpr uint32_t load_ahead_num=4;//一次先读好这么多个点，等待叠在一起
            uint32_t lane=threadIdx.x&31;
            uint32_t block_warp_num=blockDim.x>>5;
            uint64_t warp=(uint64_t)blockIdx.x*block_warp_num+(threadIdx.x>>5),warp_num=(uint64_t)gridDim.x*block_warp_num;
            for(uint64_t index=warp;index<(uint64_t)slice_num*arguments.chunk_num;index+=warp_num)
            {
                uint32_t slice=index/arguments.chunk_num,chunk=index%arguments.chunk_num;
                const float*values=arguments.values+slice*arguments.point_num;
                uint64_t begin=(uint64_t)chunk*arguments.chunk_point_num;
                uint64_t end=begin+arguments.chunk_point_num;
                if(end>arguments.point_num)
                    end=arguments.point_num;
                float minimums[2]={INFINITY,INFINITY},maximums[2]={-INFINITY,-INFINITY};
                uint32_t label_zero_num=0;
                for(uint64_t first=begin+lane;first<end;first+=32*load_ahead_num)
                {
                    float loaded[load_ahead_num];
#pragma unroll
                    for(uint32_t ahead=0;ahead<load_ahead_num;ahead++)
                        if(first+32*ahead<end)
                            loaded[ahead]=values[first+32*ahead];
#pragma unroll
                    for(uint32_t ahead=0;ahead<load_ahead_num;ahead++)
                        if(first+32*ahead<end)
                        {
                            float value=loaded[ahead];
                            uint32_t label=0;
                            if(arguments.label_num==2)
                                label=arguments.active_level_counts?classify_structural_label_value(value,
                                    arguments.active_level_counts[first+32*ahead],arguments.height_limits[slice]):
                                    classify_label_value(value,arguments.label_comparison,arguments.label_threshold);
                            if(label==0)
                            {
                                minimums[0]=value<minimums[0]?value:minimums[0];
                                maximums[0]=value>maximums[0]?value:maximums[0];
                                label_zero_num++;
                            }
                            else
                            {
                                minimums[1]=value<minimums[1]?value:minimums[1];
                                maximums[1]=value>maximums[1]?value:maximums[1];
                            }
                        }
                }
#pragma unroll
                for(uint32_t offset=16;offset>0;offset>>=1)
                {
                    label_zero_num+=__shfl_down_sync(0xffffffffu,label_zero_num,offset);
#pragma unroll
                    for(uint32_t label=0;label<2;label++)
                    {
                        float minimum=__shfl_down_sync(0xffffffffu,minimums[label],offset);
                        float maximum=__shfl_down_sync(0xffffffffu,maximums[label],offset);
                        minimums[label]=minimum<minimums[label]?minimum:minimums[label];
                        maximums[label]=maximum>maximums[label]?maximum:maximums[label];
                    }
                }
                if(lane==0)
                {
                    uint64_t field_slice=(uint64_t)slice_begin+slice;
                    if(arguments.chunks)
                        arguments.chunks[field_slice*arguments.chunk_num+chunk]=
                            {{minimums[0],minimums[1]},{maximums[0],maximums[1]},label_zero_num};
#pragma unroll
                    for(uint32_t label=0;label<2;label++)
                        if(label<arguments.label_num)
                        {
                            atomicMin(arguments.slice_minimums+2*field_slice+label,ordered_float_bits(minimums[label]));
                            atomicMax(arguments.slice_maximums+2*field_slice+label,ordered_float_bits(maximums[label]));
                        }
                    atomicAdd(arguments.slice_label_zero_nums+field_slice,label_zero_num);
                }
            }
        }

        // 第slice个block算第slice个slice大约有多难压，见summarize_slice_chunks
        __global__ void slice_difficulty_kernel(label_statistics_arguments_c arguments,const double*abs_ebs,
            double*difficulties)
        {
            constexpr uint32_t thread_num=256;
            __shared__ double sums[thread_num];
            uint32_t slice=blockIdx.x,thread=threadIdx.x;
            double abs_eb=abs_ebs[slice],sum=0;
            const gpu_label_range_c*chunks=arguments.chunks+(uint64_t)slice*arguments.chunk_num;
            for(uint32_t chunk=thread;chunk<arguments.chunk_num;chunk+=thread_num)
            {
                gpu_label_range_c range=chunks[chunk];
                uint64_t remaining_num=arguments.point_num-(uint64_t)chunk*arguments.chunk_point_num;
                uint32_t chunk_point_num=
                    remaining_num<arguments.chunk_point_num?remaining_num:arguments.chunk_point_num;
                if(range.label_zero_num>0&&abs_eb>0)
                    sum+=log2(1+((double)range.maximums[0]-(double)range.minimums[0])/abs_eb);
                sum+=range.label_zero_num>0&&range.label_zero_num<chunk_point_num;
            }
            sums[thread]=sum;
            for(uint32_t stride=thread_num/2;stride>0;stride/=2)
            {
                __syncthreads();
                if(thread<stride)
                    sums[thread]+=sums[thread+stride];
            }
            __syncthreads();
            if(thread==0)
                difficulties[slice]=sums[0];
        }

        // 每个线程看一段点在全部slice里有没有变化，见summarize_slice_chunks
        __global__ void varying_chunk_kernel(label_statistics_arguments_c arguments,uint32_t slice_num,
            float minimum_abs_eb,uint8_t*varying_chunks)
        {
            uint32_t chunk=blockIdx.x*blockDim.x+threadIdx.x;
            if(chunk>=arguments.chunk_num)
                return;
            uint64_t remaining_num=arguments.point_num-(uint64_t)chunk*arguments.chunk_point_num;
            uint32_t chunk_point_num=remaining_num<arguments.chunk_point_num?remaining_num:arguments.chunk_point_num;
            float minimum=INFINITY,maximum=-INFINITY;
            bool has_label[2]={false,false};
            for(uint32_t slice=0;slice<slice_num;slice++)
            {
                gpu_label_range_c range=arguments.chunks[(uint64_t)slice*arguments.chunk_num+chunk];
                minimum=range.minimums[0]<minimum?range.minimums[0]:minimum;
                maximum=range.maximums[0]>maximum?range.maximums[0]:maximum;
                has_label[0]|=range.label_zero_num>0;
                has_label[1]|=range.label_zero_num<chunk_point_num;
            }
            varying_chunks[chunk]=(has_label[0]&&has_label[1])||maximum-minimum>minimum_abs_eb;
        }
    }

    struct gpu_label_statistics_c::implementation_c
    {
        label_statistics_arguments_c arguments;
        unique_ptr<device_buffer_c<float>> values;
        unique_ptr<device_buffer_c<uint32_t>> active_level_counts,slice_results;
        unique_ptr<device_buffer_c<int64_t>> height_limits;
        unique_ptr<device_buffer_c<gpu_label_range_c>> chunks;
        const uint32_t*active_level_count_source=nullptr;//上传的是哪一份有效层数
    };

    gpu_label_statistics_c::gpu_label_statistics_c(uint64_t point_num,uint32_t chunk_point_num,
        uint32_t batch_slice_num,uint32_t slice_num,bool keeps_chunks)
    {
        this->point_num=point_num;
        this->batch_slice_num=batch_slice_num;
        this->slice_num=slice_num;
        this->keeps_chunks=keeps_chunks;
        implementation=make_unique<implementation_c>();
        implementation_c&state=*implementation;
        label_statistics_arguments_c&arguments=state.arguments;
        arguments.point_num=point_num;
        arguments.chunk_point_num=chunk_point_num;
        arguments.chunk_num=(uint32_t)((point_num+chunk_point_num-1)/chunk_point_num);
        state.values=make_unique<device_buffer_c<float>>(point_num*batch_slice_num);
        state.slice_results=make_unique<device_buffer_c<uint32_t>>((size_t)slice_num*5);
        arguments.values=state.values->data;
        arguments.slice_minimums=state.slice_results->data;
        arguments.slice_maximums=arguments.slice_minimums+(size_t)slice_num*2;
        arguments.slice_label_zero_nums=arguments.slice_maximums+(size_t)slice_num*2;
        if(keeps_chunks)
        {
            state.chunks=make_unique<device_buffer_c<gpu_label_range_c>>((size_t)arguments.chunk_num*slice_num);
            arguments.chunks=state.chunks->data;
        }
    }

    gpu_label_statistics_c::~gpu_label_statistics_c()=default;

    void gpu_label_statistics_c::begin_field(const gpu_label_rule_c&rule)
    {
        implementation_c&state=*implementation;
        label_statistics_arguments_c&arguments=state.arguments;
        arguments.label_num=rule.label_num;
        arguments.label_comparison=(uint8_t)rule.comparison;
        arguments.label_threshold=rule.threshold;
        // 最小值从最大的无符号整数开始，其余从0开始
        check_cuda(cudaMemsetAsync(arguments.slice_minimums,0xff,(size_t)slice_num*2*sizeof(uint32_t)),"cudaMemset");
        check_cuda(cudaMemsetAsync(arguments.slice_maximums,0,(size_t)slice_num*3*sizeof(uint32_t)),"cudaMemset");
        arguments.active_level_counts=nullptr;
        if(!rule.active_level_counts)
            return;
        // 有效层数是输入文件里的，上传不计时
        gpu_transfer_scope_c transfer;
        if(!state.active_level_counts)
        {
            state.active_level_counts=make_unique<device_buffer_c<uint32_t>>(point_num);
            state.height_limits=make_unique<device_buffer_c<int64_t>>(batch_slice_num);
        }
        if(state.active_level_count_source!=rule.active_level_counts)
            copy_between_host_and_device(state.active_level_counts->data,rule.active_level_counts,
                point_num*sizeof(uint32_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        state.active_level_count_source=rule.active_level_counts;
        arguments.active_level_counts=state.active_level_counts->data;
        arguments.height_limits=state.height_limits->data;
    }

    void gpu_label_statistics_c::run(const vector<const float*>&values,const vector<int64_t>&height_limits,
        uint32_t slice_begin)
    {
        implementation_c&state=*implementation;
        const label_statistics_arguments_c&arguments=state.arguments;
        if(values.size()>batch_slice_num||slice_begin+values.size()>slice_num)
            throw runtime_error("标签统计一次给的slice太多");
        {
            gpu_transfer_scope_c transfer;
            for(size_t slice=0;slice<values.size();slice++)
                copy_between_host_and_device(state.values->data+slice*arguments.point_num,values[slice],
                    arguments.point_num*sizeof(float),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        if(arguments.active_level_counts)
            copy_between_host_and_device(state.height_limits->data,height_limits.data(),
                values.size()*sizeof(int64_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        size_t chunk_num=values.size()*arguments.chunk_num;
        label_statistics_kernel<<<(uint32_t)min<size_t>(1024,(chunk_num+7)/8),256>>>(arguments,slice_begin,
            (uint32_t)values.size());
        check_cuda(cudaGetLastError(),"启动标签统计kernel");
    }

    vector<gpu_label_range_c> gpu_label_statistics_c::slice_ranges() const
    {
        vector<uint32_t> results;
        implementation->slice_results->download(results);
        vector<gpu_label_range_c> ranges(slice_num);
        for(size_t slice=0;slice<slice_num;slice++)
        {
            for(uint32_t label=0;label<2;label++)
            {
                ranges[slice].minimums[label]=float_from_ordered_bits(results[2*slice+label]);
                ranges[slice].maximums[label]=float_from_ordered_bits(results[2*((size_t)slice_num+slice)+label]);
            }
            ranges[slice].label_zero_num=results[(size_t)slice_num*4+slice];
        }
        return ranges;
    }

    void gpu_label_statistics_c::summarize_chunks(const vector<double>&abs_ebs,float minimum_abs_eb,
        vector<double>&difficulties,vector<uint8_t>&varying_chunks) const
    {
        const label_statistics_arguments_c&arguments=implementation->arguments;
        device_buffer_c<double> device_abs_ebs(slice_num),device_difficulties(slice_num);
        device_buffer_c<uint8_t> device_varying_chunks(arguments.chunk_num);
        device_abs_ebs.upload(abs_ebs);
        slice_difficulty_kernel<<<slice_num,256>>>(arguments,device_abs_ebs.data,device_difficulties.data);
        check_cuda(cudaGetLastError(),"启动统计各slice难度的kernel");
        varying_chunk_kernel<<<(arguments.chunk_num+255)/256,256>>>(arguments,slice_num,minimum_abs_eb,
            device_varying_chunks.data);
        check_cuda(cudaGetLastError(),"启动找有变化的点的kernel");
        device_difficulties.download(difficulties);
        device_varying_chunks.download(varying_chunks);
    }

    void gpu_spatial_preprocessor_c::quantize_values(const gpu_value_quantization_input_c&input,gpu_value_quantization_output_c&output)
    {
        implementation_c&state=*implementation;
        uint32_t partition_num=state.input.partition_num,label_num=input.label_num;
        uint64_t point_num=state.input.point_num;
        bool encodes_huffman=input.huffman_group_structure_num>0;
        // 分配显存，上传数值和误差界倍数，上传不计时
        auto allocation_start_time=gpu_timing_now();
        device_buffer_c<float> eb_multipliers(input.eb_multipliers.size()),inverse_eb_multipliers(input.inverse_eb_multipliers.size());
        device_buffer_c<uint64_t> multiplier_offsets(partition_num);
        codec_arguments_c arguments=state.codec_arguments(input,eb_multipliers,inverse_eb_multipliers,multiplier_offsets);
        device_buffer_c<float> values(point_num);
        device_buffer_c<uint8_t> labels(label_num==2?point_num:0),label_symbols(label_num==2?point_num:0);
        {
            gpu_transfer_scope_c transfer;
            copy_between_host_and_device(values.data,input.values,point_num*sizeof(float),
                cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        device_buffer_c<int32_t> codes_a(point_num),codes_b(label_num==2?point_num:0);
        device_buffer_c<float> reconstructed_values(point_num),unpredictable_values(point_num);
        device_buffer_c<uint32_t> code_counts_a(partition_num),code_counts_b(partition_num),unpredictable_counts(partition_num);
        check_cuda(cudaDeviceSynchronize(),"cudaDeviceSynchronize");
        output.allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();
        // 两种标签时先在GPU上按数值分标签，按预测顺序存放
        if(label_num==2)
        {
            device_buffer_c<unsigned long long> label_one_num(1);
            check_cuda(cudaMemset(label_one_num.data,0,sizeof(unsigned long long)),"cudaMemset");
            classify_labels_kernel<<<grid_size(point_num,256),256>>>(point_num,values.data,state.prediction_sequences->data,input.label_comparison,input.label_threshold,labels.data,label_one_num.data);
            check_cuda(cudaGetLastError(),"启动分标签kernel");
            unsigned long long one_num=0;
            copy_between_host_and_device(&one_num,label_one_num.data,sizeof(one_num),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            output.label_point_nums[0]=point_num-one_num;
            output.label_point_nums[1]=one_num;
        }
        arguments.values=values.data;
        arguments.labels=labels.data;
        arguments.label_codes[0]=codes_a.data;
        arguments.label_codes[1]=codes_b.data;
        arguments.label_symbols=label_symbols.data;
        arguments.reconstructed_values=reconstructed_values.data;
        arguments.unpredictable_values=unpredictable_values.data;
        arguments.label_code_counts[0]=code_counts_a.data;
        arguments.label_code_counts[1]=code_counts_b.data;
        arguments.unpredictable_counts=unpredictable_counts.data;
        gpu_timer_c timer;
        timer.start();
        if(label_num==2)
            launch_spatial_codec_kernel<true,false>(partition_num,state.maximum_point_count(),arguments);
        else if(state.level_order&&!input.label_is_constant[0])
            launch_level_codec_kernel<false>(partition_num,state.maximum_point_count(),arguments,state.level_order->data,state.level_offsets->data,state.level_nums->data);
        else
            launch_spatial_codec_kernel<false,false>(partition_num,state.maximum_point_count(),arguments);
        output.kernel_time=timer.stop("预测和量化kernel");
        // 各partition的量化码和不可预测值写在自己区间的开头，先在GPU上拼紧，再下载CPU上要用的部分，下载不计时
        auto compaction_start_time=gpu_timing_now();
        auto partition_offsets=[&](device_buffer_c<uint32_t>&counts,vector<uint64_t>&offsets)
        {
            vector<uint32_t> host_counts;
            counts.download(host_counts);
            offsets.assign(partition_num+1,0);
            for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
                offsets[partition_id+1]=offsets[partition_id]+host_counts[partition_id];
        };
        auto compact=[&](const vector<uint64_t>&offsets,auto*source,auto*destination)
        {
            if(offsets.back()==0)
                return;
            device_buffer_c<uint64_t> device_offsets(partition_num+1);
            device_offsets.upload(offsets);
            compact_partitions_kernel<<<partition_num,256>>>(state.device_point_offsets->data,device_offsets.data,source,destination);
            check_cuda(cudaGetLastError(),"启动拼接kernel");
        };
        // 各标签的量化码依次拼接在codes里
        device_buffer_c<uint32_t>*code_counts[2]={&code_counts_a,&code_counts_b};
        int32_t*label_codes[2]={codes_a.data,codes_b.data};
        uint64_t label_code_begins[2]={0,0},code_num=0;
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            partition_offsets(*code_counts[label_id],output.label_code_offsets[label_id]);
            label_code_begins[label_id]=code_num;
            code_num+=output.label_code_offsets[label_id].back();
        }
        device_buffer_c<int32_t> codes(code_num);
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            compact(output.label_code_offsets[label_id],label_codes[label_id],codes.data+label_code_begins[label_id]);
            if(input.downloads_codes)
            {
                gpu_transfer_scope_c transfer;
                output.label_codes[label_id].resize(output.label_code_offsets[label_id].back());
                copy_between_host_and_device(output.label_codes[label_id].data(),codes.data+label_code_begins[label_id],output.label_codes[label_id].size()*sizeof(int32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            }
        }
        // 两种标签时只下载标签预测错了的位置，check模式再下载全部标签符号
        if(label_num==2)
        {
            find_label_errors(label_symbols.data,point_num,output.label_error_positions);
            if(input.downloads_codes)
                label_symbols.download(output.label_symbols);
            if(input.downloads_prediction_order_labels)
                labels.download(output.prediction_order_labels);
        }
        partition_offsets(unpredictable_counts,output.unpredictable_offsets);
        device_buffer_c<float> compacted_unpredictable_values(output.unpredictable_offsets.back());
        compact(output.unpredictable_offsets,unpredictable_values.data,compacted_unpredictable_values.data);
        compacted_unpredictable_values.download(output.unpredictable_values);
        output.compaction_time=chrono::duration<double>(gpu_timing_now()-compaction_start_time).count();
        if(encodes_huffman)
            encode_huffman_streams(codes.data,code_num,output.label_code_offsets,label_code_begins,input,partition_num,state.input.thread_num,output);
        // 重建值和按点编号的标签只用来在CPU上统计误差，这一段都算作传输，不计时
        gpu_transfer_scope_c transfer;
        reconstructed_values.download(output.reconstructed_values);
        if(label_num==2)
        {
            device_buffer_c<uint8_t> point_order_labels(point_num);
            restore_point_order_kernel<<<grid_size(point_num,256),256>>>(state.prediction_sequences->data,labels.data,point_order_labels.data,point_num);
            check_cuda(cudaGetLastError(),"启动恢复点编号顺序kernel");
            point_order_labels.download(output.point_order_labels);
        }
    }

    void gpu_spatial_preprocessor_c::reconstruct_values(const gpu_value_reconstruction_input_c&input,gpu_value_reconstruction_output_c&output)
    {
        implementation_c&state=*implementation;
        uint32_t partition_num=state.input.partition_num,label_num=input.label_num;
        uint64_t point_num=state.input.point_num;
        if(input.unpredictable_offsets.size()!=partition_num+1||input.unpredictable_offsets.back()!=input.unpredictable_values.size()||(label_num==2&&input.label_error_num>0&&!input.label_error_positions))
            throw runtime_error("GPU重建的不可预测值或标签符号不完整");
        for(uint32_t label_id=0;label_id<label_num;label_id++)
            if(input.label_code_counts[label_id].size()!=partition_num||(!input.label_codes[label_id]&&!input.label_is_constant[label_id]))
                throw runtime_error("GPU重建缺少标签"+to_string(label_id)+"的量化码");
        // 分配显存，上传量化码、不可预测值和标签预测错了的位置，上传不计时
        auto allocation_start_time=gpu_timing_now();
        device_buffer_c<float> eb_multipliers(input.eb_multipliers.size()),inverse_eb_multipliers(input.inverse_eb_multipliers.size());
        device_buffer_c<uint64_t> multiplier_offsets(partition_num);
        codec_arguments_c arguments=state.codec_arguments(input,eb_multipliers,inverse_eb_multipliers,multiplier_offsets);
        device_buffer_c<int32_t> codes_a(point_num),codes_b(label_num==2?point_num:0);
        int32_t*device_codes[2]={codes_a.data,codes_b.data};
        for(uint32_t label_id=0;label_id<label_num;label_id++)
            if(!input.label_is_constant[label_id])
                copy_between_host_and_device(device_codes[label_id],input.label_codes[label_id],point_num*sizeof(int32_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        device_buffer_c<float> unpredictable_values(input.unpredictable_values.size());
        device_buffer_c<uint64_t> unpredictable_offsets(partition_num+1);
        unpredictable_values.upload(input.unpredictable_values);
        unpredictable_offsets.upload(input.unpredictable_offsets);
        device_buffer_c<uint8_t> label_symbols(label_num==2?point_num:0),decoded_labels(label_num==2?point_num:0);
        // 两种标签时由标签预测错了的位置填出标签符号
        if(label_num==2)
        {
            device_buffer_c<uint32_t> error_positions(input.label_error_num);
            if(input.label_error_num>0)
                copy_between_host_and_device(error_positions.data,input.label_error_positions,input.label_error_num*sizeof(uint32_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");
            check_cuda(cudaMemset(label_symbols.data,0,point_num),"cudaMemset");
            if(input.label_error_num>0)
                mark_label_errors_kernel<<<grid_size(input.label_error_num,256),256>>>(error_positions.data,input.label_error_num,point_num,label_symbols.data);
            check_cuda(cudaGetLastError(),"启动标签符号kernel");
        }
        device_buffer_c<float> reconstructed_values(point_num);
        device_buffer_c<uint32_t> code_counts_a(partition_num),code_counts_b(partition_num),unpredictable_counts(partition_num);
        check_cuda(cudaDeviceSynchronize(),"cudaDeviceSynchronize");
        output.allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();
        arguments.label_codes[0]=codes_a.data;
        arguments.label_codes[1]=codes_b.data;
        arguments.label_symbols=label_symbols.data;
        arguments.unpredictable_values=unpredictable_values.data;
        arguments.unpredictable_offsets=unpredictable_offsets.data;
        arguments.reconstructed_values=reconstructed_values.data;
        arguments.decoded_labels=decoded_labels.data;
        arguments.label_code_counts[0]=code_counts_a.data;
        arguments.label_code_counts[1]=code_counts_b.data;
        arguments.unpredictable_counts=unpredictable_counts.data;
        gpu_timer_c timer;
        timer.start();
        if(label_num==2)
            launch_spatial_codec_kernel<true,true>(partition_num,state.maximum_point_count(),arguments);
        else if(state.level_order&&!input.label_is_constant[0])
            launch_level_codec_kernel<true>(partition_num,state.maximum_point_count(),arguments,state.level_order->data,state.level_offsets->data,state.level_nums->data);
        else
            launch_spatial_codec_kernel<false,true>(partition_num,state.maximum_point_count(),arguments);
        output.kernel_time=timer.stop("重建kernel");
        // 每个partition用掉的量化码和不可预测值必须正好是码流里的数量
        auto restore_start_time=gpu_timing_now();
        device_buffer_c<uint32_t>*code_counts[2]={&code_counts_a,&code_counts_b};
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            vector<uint32_t> used_counts;
            code_counts[label_id]->download(used_counts);
            if(used_counts!=input.label_code_counts[label_id])
                throw runtime_error("GPU重建用掉的标签"+to_string(label_id)+"量化码数和码流里的不一致");
        }
        vector<uint32_t> used_unpredictable_counts;
        unpredictable_counts.download(used_unpredictable_counts);
        for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
            if(used_unpredictable_counts[partition_id]!=input.unpredictable_offsets[partition_id+1]-input.unpredictable_offsets[partition_id])
                throw runtime_error("GPU重建用掉的不可预测值数和码流里的不一致");
        // 在GPU上放回点编号顺序
        device_buffer_c<float> point_order_values(point_num);
        device_buffer_c<uint8_t> point_order_labels(label_num==2?point_num:0);
        uint32_t block_num=(point_num+255)/256;
        restore_point_order_kernel<<<block_num,256>>>(state.prediction_sequences->data,reconstructed_values.data,point_order_values.data,point_num);
        if(label_num==2)
            restore_point_order_kernel<<<block_num,256>>>(state.prediction_sequences->data,decoded_labels.data,point_order_labels.data,point_num);
        check_cuda(cudaGetLastError(),"启动恢复点编号顺序kernel");
        check_cuda(cudaDeviceSynchronize(),"恢复点编号顺序");
        output.restore_time=chrono::duration<double>(gpu_timing_now()-restore_start_time).count();
        // 按预测顺序的结果给CPU上后面的slice用，算进时间。按点编号的解压结果只为写文件和统计误差，不计时
        if(input.downloads_prediction_order)
        {
            reconstructed_values.download(output.prediction_order_values);
            decoded_labels.download(output.prediction_order_labels);
        }
        gpu_transfer_scope_c transfer;
        point_order_values.download(output.point_order_values);
        point_order_labels.download(output.point_order_labels);
    }

    // 计时前每一批先把压缩、解压kernel跑几遍，和别的压缩器测速时的预热一样，只在测速时用
    static uint32_t gpu_warmup_num=0;
    static uint32_t gpu_repeat_num=1;//预热以后计时跑几遍，取中位数

    void set_gpu_repeat_num(uint32_t warmup_num,uint32_t repeat_num)
    {
        gpu_warmup_num=warmup_num;
        gpu_repeat_num=repeat_num;
    }

    // 跑kernel并返回它的时间。预热和前面几遍不算进时间，最后一遍照常计时，再把它和中位数的差从时钟里减掉，
    // 所以包含这个kernel的各段计时也都按中位数算
    template<typename T_launch,typename T_prepare>
    double time_rice_kernel(const char*operation,const T_launch&launch_kernel,const T_prepare&prepare_next_run)
    {
        vector<double> times;
        gpu_timer_c timer;
        if(gpu_warmup_num+gpu_repeat_num>1)
        {
            gpu_transfer_scope_c transfer;
            for(uint32_t run_id=1;run_id<gpu_warmup_num+gpu_repeat_num;run_id++)
            {
                timer.start();
                launch_kernel();
                double time=timer.stop(operation);
                if(run_id>gpu_warmup_num)
                    times.push_back(time);
                prepare_next_run();
            }
            check_cuda(cudaDeviceSynchronize(),operation);
        }
        timer.start();
        launch_kernel();
        double last_time=timer.stop(operation);
        times.push_back(last_time);
        sort(times.begin(),times.end());
        double median=times[times.size()/2];
        transfer_nanoseconds+=(int64_t)((last_time-median)*1e9);
        return median;
    }

    bool gpu_spatial_preprocessor_c::supports_rice_codec() const
    {
        return implementation->level_order!=nullptr;
    }

    void gpu_spatial_preprocessor_c::prepare_rice_workspace(const gpu_value_codec_input_c&input,uint32_t slice_capacity)
    {
        if(!implementation->level_order)
            return;
        implementation->rice_codec_arguments(input);
        implementation->ensure_rice_capacity(slice_capacity);
    }

    void gpu_spatial_preprocessor_c::begin_field(uint32_t slice_capacity)
    {
        implementation_c&state=*implementation;
        while(!state.reference_slices.empty())
            state.release_reference_slice(state.reference_slices.begin()->first);
        state.active_level_count_source=nullptr;
        state.rice_groups_slices=true;
        state.column_slices.clear();
        state.column_level_nums.clear();
        state.held_slices.clear();
        state.slices_to_release.clear();
        if(state.rice_workspace)
            state.ensure_rice_capacity(slice_capacity);
    }

    void gpu_spatial_preprocessor_c::reserve_reference_slices(uint32_t slice_num,bool needs_labels)
    {
        implementation_c&state=*implementation;
        if(!state.rice_workspace)
            return;
        uint32_t missing_num=slice_num-min<uint32_t>(slice_num,(uint32_t)state.free_reference_slices.size());
        if(missing_num==0)
            return;
        // 一次申请一大块，再切成一段一段。每个slice各申请一次时，几百次申请要0.1秒
        uint64_t point_num=state.input.point_num;
        state.reference_value_blocks.push_back(make_unique<device_buffer_c<float>>(missing_num*point_num));
        state.reference_label_blocks.push_back(
            make_unique<device_buffer_c<uint8_t>>(needs_labels?missing_num*point_num:0));
        for(uint32_t index=0;index<missing_num;index++)
        {
            implementation_c::reference_slice_c slice;
            slice.values=make_unique<device_buffer_c<float>>(
                state.reference_value_blocks.back()->data+index*point_num,point_num);
            if(needs_labels)
                slice.labels=make_unique<device_buffer_c<uint8_t>>(
                    state.reference_label_blocks.back()->data+index*point_num,point_num);
            state.free_reference_slices.push_back(move(slice));
        }
    }

    // 单标签、标签不是常量，或者两种标签、最多一个标签要预测
    bool rice_supports_labels(const gpu_value_codec_input_c&input)
    {
        if(input.label_num==1)
            return !input.label_is_constant[0];
        return input.label_num==2&&(input.label_is_constant[0]||input.label_is_constant[1]);
    }

    void gpu_spatial_preprocessor_c::rice_compress(const gpu_value_quantization_input_c&input,gpu_rice_compression_output_c&output)
    {
        rice_compress_batch({&input},{&output});
    }

    // 一批slice在一个kernel里压缩：第b个slice的原值放在b*point_num开始，码流按slice、再按partition依次拼接。
    // slice要按处理顺序给，参考同一批里的slice时参考的必须排在前面
    void gpu_spatial_preprocessor_c::rice_compress_batch(const vector<const gpu_value_quantization_input_c*>&inputs,const vector<gpu_rice_compression_output_c*>&outputs)
    {
        implementation_c&state=*implementation;
        uint32_t partition_num=state.input.partition_num,slice_num=(uint32_t)inputs.size();
        uint64_t point_num=state.input.point_num,stream_num=(uint64_t)slice_num*partition_num;
        if(slice_num==0||outputs.size()!=slice_num)
            throw runtime_error("Rice压缩的输入和输出个数不一致");
        const gpu_value_quantization_input_c&first=*inputs[0];
        bool two_labels=first.label_num==2;
        state.rice_two_labels=two_labels;
        for(const gpu_value_quantization_input_c*input:inputs)
        {
            if(!state.level_order||!rice_supports_labels(*input))
                throw runtime_error("Rice编码只支持单标签、标签不是常量，或者两种标签、最多一个标签要预测的slice，"
                    "还要有按层预测的排列");
            if(input->label_num!=first.label_num)
                throw runtime_error("同一批slice的标签数要相同");
        }
        if(state.input.reference_num>rice_max_reference_num)
            throw runtime_error("Rice编码最多支持"+to_string(rice_max_reference_num)+"个参考点");
        auto allocation_start_time=gpu_timing_now();
        codec_arguments_c arguments=state.rice_codec_arguments(first);
        state.ensure_rice_capacity(slice_num);
        implementation_c::rice_workspace_c&workspace=*state.rice_workspace;
        {
            gpu_transfer_scope_c transfer;
            for(uint32_t position=0;position<slice_num;position++)
                copy_between_host_and_device(workspace.values->data+(uint64_t)position*point_num,
                    inputs[position]->values,point_num*sizeof(float),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        vector<uint8_t> writes_values=state.slices_writing_values(inputs);
        vector<rice_slice_c> slices=state.rice_batch_slices(
            vector<const gpu_value_codec_input_c*>(inputs.begin(),inputs.end()),writes_values);
        state.ensure_columns(first);
        if(first.column_height>1)
        {
            gpu_transfer_scope_c transfer;
            state.upload_columns(slices,first,workspace.values->data);
        }
        copy_between_host_and_device(workspace.slices->data,slices.data(),slice_num*sizeof(rice_slice_c),
            cudaMemcpyHostToDevice,"cudaMemcpy上传");
        state.rice_epoch=state.rice_epoch%65535+1;
        // 码流按位或写进去，上次用过的部分先清零
        check_cuda(cudaMemsetAsync(workspace.words->data,0,workspace.dirty_byte_num),"cudaMemset");
        check_cuda(cudaMemsetAsync(workspace.done_flags->data,0,(stream_num+1)*sizeof(uint32_t)),"cudaMemset");
        double allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();
        arguments.values=workspace.values->data;
        rice_arguments_c rice{};
        rice.column_height=first.column_height;
        rice.columns=first.column_height>1?state.columns->data:nullptr;
        rice.slices=workspace.slices->data;
        rice.done_flags=workspace.done_flags->data;
        rice.point_num=point_num;
        rice.words=workspace.words->data;
        rice.codes=workspace.codes->data;
        rice.compact_codes=workspace.compact_codes->data;
        rice.code_positions=workspace.code_positions->data;
        rice.run_positions=workspace.run_positions->data;
        rice.run_values=workspace.run_values->data;
        rice.slice_num=slice_num;
        rice.table_words=workspace.table_words->data;
        rice.table_word_bound=workspace.table_word_bound;
        rice.table_values=workspace.table_values->data;
        rice.slice_results=workspace.slice_results->data;
        rice.first_codes=workspace.first_codes->data;
        rice.lookback_states=state.rice_lookback_states->data;
        rice.level_references=state.level_references->data;
        rice.level_weights=state.level_weights->data;
        rice.level_point_ids=state.level_point_ids->data;
        rice.level_multipliers=state.level_multipliers->data;
        rice.level_inverse_multipliers=state.level_inverse_multipliers->data;
        rice.ticket=state.rice_ticket->data;
        rice.epoch=state.rice_epoch;
        rice.label_comparison=(uint8_t)first.label_comparison;
        rice.label_threshold=first.label_threshold;
        rice.label_one_counts=two_labels?workspace.label_one_counts->data:nullptr;
        rice.active_level_counts=state.active_level_counts?state.active_level_counts->data:nullptr;
        size_t shared_byte_num=rice_shared_byte_num(state.maximum_point_count(),two_labels,partition_num);
        // 单标签的压缩kernel不预读：少占寄存器，每个SM能多放block，在A100上定的
        auto kernel=two_labels?rice_compress_two_labels_kernel:rice_compress_kernel;
        if(shared_byte_num>48*1024)
            check_cuda(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared_byte_num),
                "cudaFuncSetAttribute");
        // 每个SM能同时放几个block（受共享内存、寄存器和线程数限制），只在第一次打印
        static bool printed_occupancy=false;
        if(!printed_occupancy)
        {
            int block_num=0;
            check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&block_num,kernel,rice_thread_num,shared_byte_num),
                "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
            printf("Rice compress kernel: %zu bytes of shared memory per block, %d blocks per SM\n",shared_byte_num,
                block_num);
            printed_occupancy=true;
        }
        // 先是排原值的block（见rice_data_block_num），再是stream_num个各压一个partition，
        // stream_num个搬运码流（见rice_open_stream），
        // 最后每个slice一个编长度表
        auto launch_kernel=[&]()
        {
            kernel<<<rice_data_block_num(slice_num,partition_num,first.column_height)+
                (uint32_t)(2*stream_num+slice_num),rice_thread_num,shared_byte_num>>>(arguments,
                state.level_order->data,state.level_offsets->data,state.level_nums->data,rice,partition_num);
        };
        // 同一批再压一遍之前要做的：清掉标志，look-back换一个轮次
        auto prepare_next_run=[&]()
        {
            check_cuda(cudaMemsetAsync(workspace.done_flags->data,0,(stream_num+1)*sizeof(uint32_t)),"cudaMemset");
            state.rice_epoch=state.rice_epoch%65535+1;
            rice.epoch=state.rice_epoch;
        };
        double kernel_time=time_rice_kernel("Rice压缩kernel",launch_kernel,prepare_next_run);
        uint32_t has_long_stream=0;
        copy_between_host_and_device(&has_long_stream,workspace.done_flags->data+stream_num,sizeof(uint32_t),
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        if(has_long_stream)
        {
            state.rice_groups_slices=false;
            for(uint32_t position=0;position<slice_num;position++)
            {
                slices[position].group_begin=position;
                slices[position].group_num=1;
            }
            copy_between_host_and_device(workspace.slices->data,slices.data(),slice_num*sizeof(rice_slice_c),
                cudaMemcpyHostToDevice,"cudaMemcpy上传");
            check_cuda(cudaMemsetAsync(workspace.words->data,0,workspace.word_bound*sizeof(uint32_t)),"cudaMemset");
            prepare_next_run();
            gpu_timer_c timer;
            timer.start();
            launch_kernel();
            kernel_time+=timer.stop("Rice压缩kernel");
        }
        for(uint32_t position=0;position<slice_num;position++)
        {
            // 一批的时间都记在第一个slice上
            outputs[position]->allocation_time=position==0?allocation_time:0;
            outputs[position]->kernel_time=position==0?kernel_time:0;
        }
        // 每个slice的码流和长度表在哪里、有多长，拼文件要用，算进时间
        vector<rice_slice_result_c> results(slice_num);
        copy_between_host_and_device(results.data(),workspace.slice_results->data,slice_num*sizeof(rice_slice_result_c),
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        uint64_t total=results.back().stream_byte_begin+results.back().stream_byte_num;
        if(total+rice_tail_word_num*sizeof(uint32_t)>workspace.word_bound*sizeof(uint32_t))
            throw runtime_error("Rice码流超出预留的显存");
        workspace.dirty_byte_num=(total+3)/4*4;
        // 误差统计只为验证，不计时。有的slice没有写重建值时，再压一遍把它们写全，码流和刚才逐位相同
        {
            gpu_transfer_scope_c transfer;
            if(find(writes_values.begin(),writes_values.end(),0)!=writes_values.end())
            {
                for(uint32_t position=0;position<slice_num;position++)
                    if(!slices[position].reconstructed_values)
                        slices[position].reconstructed_values=workspace.reconstructed_values->data+position*point_num;
                copy_between_host_and_device(workspace.slices->data,slices.data(),slice_num*sizeof(rice_slice_c),
                    cudaMemcpyHostToDevice,"cudaMemcpy上传");
                prepare_next_run();
                launch_kernel();
                check_cuda(cudaGetLastError(),"启动写重建值的kernel");
            }
            // 统计误差时按预测顺序累加，和CPU一样，所以单标签的重建值先换成预测顺序，
            // 放在编码以后不再用的code_positions里
            if(!two_labels)
            {
                vector<rice_slice_c> statistics_slices=slices;
                for(uint32_t position=0;position<slice_num;position++)
                {
                    statistics_slices[position].reconstructed_values=
                        (float*)workspace.code_positions->data+position*point_num;
                    state.convert_level_order(slices[position].reconstructed_values,
                        statistics_slices[position].reconstructed_values,false);
                }
                copy_between_host_and_device(workspace.slices->data,statistics_slices.data(),
                    slice_num*sizeof(rice_slice_c),cudaMemcpyHostToDevice,"cudaMemcpy上传");
            }
            vector<gpu_error_statistics_c> host_statistics(stream_num);
            device_buffer_c<gpu_error_statistics_c> statistics(stream_num);
            gpu_timer_c statistics_timer;
            statistics_timer.start();
            rice_error_statistics_kernel<<<(uint32_t)stream_num,rice_thread_num>>>(arguments.point_offsets,
                arguments.prediction_sequences,workspace.values->data,two_labels,workspace.slices->data,
                point_num,partition_num,statistics.data);
            check_cuda(cudaGetLastError(),"启动误差统计kernel");
            printf("GPU error statistics kernel time (excluded from reported time)= %f s\n",statistics_timer.stop("误差统计kernel"));
            copy_between_host_and_device(host_statistics.data(),statistics.data,stream_num*sizeof(gpu_error_statistics_c),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            for(uint32_t position=0;position<slice_num;position++)
            {
                auto begin=host_statistics.begin()+(uint64_t)position*partition_num;
                outputs[position]->partition_statistics.assign(begin,begin+partition_num);
            }
        }
        for(uint32_t position=0;position<slice_num;position++)
        {
            gpu_rice_compression_output_c&output=*outputs[position];
            const rice_slice_result_c&result=results[position];
            output.batch_position=position;
            output.table_byte_num=result.table_byte_num;
            output.stream_byte_begin=result.stream_byte_begin;
            output.stream_byte_num=result.stream_byte_num;
            if(two_labels)
            {
                output.label_point_nums[0]=point_num-result.label_one_num;
                output.label_point_nums[1]=result.label_one_num;
            }
            // 不要求下载时留在显存里，写文件时用rice_download_stream
            if(output.downloads_stream)
            {
                gpu_transfer_scope_c transfer;
                output.table_bytes.resize(output.table_byte_num);
                copy_between_host_and_device(output.table_bytes.data(),
                    workspace.table_words->data+position*workspace.table_word_bound,output.table_byte_num,
                    cudaMemcpyDeviceToHost,"cudaMemcpy下载");
                output.bytes.resize(output.stream_byte_num);
                copy_between_host_and_device(output.bytes.data(),
                    (const uint8_t*)workspace.words->data+output.stream_byte_begin,output.stream_byte_num,
                    cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            }
            if(!output.downloads_reconstruction)
                continue;
            // CPU接着统计误差用，不计时
            gpu_transfer_scope_c transfer;
            state.download_reconstructed_values(output.reconstructed_values,slices[position].reconstructed_values);
            if(two_labels)
            {
                state.download_rice_labels(output.point_order_labels,slices[position].labels);
                output.prediction_order_labels.resize(point_num);
                copy_between_host_and_device(output.prediction_order_labels.data(),slices[position].labels,point_num,
                    cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            }
        }
    }

    void gpu_spatial_preprocessor_c::rice_set_active_level_counts(const std::vector<uint32_t>&counts)
    {
        implementation_c&state=*implementation;
        if(state.active_level_count_source==counts.data()&&state.active_level_counts)
            return;
        if(counts.size()!=state.input.point_num)
            throw runtime_error("有效层数的个数和点数不一致");
        gpu_transfer_scope_c transfer;
        state.active_level_counts=make_unique<device_buffer_c<uint32_t>>(counts.size());
        state.active_level_counts->upload(counts);
        state.active_level_count_source=counts.data();
    }

    bool gpu_spatial_preprocessor_c::rice_has_reconstruction(uint32_t slice_index) const
    {
        return implementation->reference_slices.count(slice_index)>0;
    }

    // 上传CPU上的参考slice：重建值和标签按预测顺序，CPU已经释放的那一项是空的
    void gpu_spatial_preprocessor_c::rice_upload_reconstruction(uint32_t slice_index,const std::vector<float>&values,
        const std::vector<uint8_t>&labels,bool two_labels)
    {
        implementation_c&state=*implementation;
        if((!values.empty()&&values.size()!=state.input.point_num)||(!labels.empty()&&labels.size()!=state.input.point_num))
            throw runtime_error("上传的参考slice点数不对");
        implementation_c::reference_slice_c&slice=state.new_reference_slice(slice_index,!values.empty(),!labels.empty());
        if(values.empty())
            slice.values.reset();
        else if(two_labels)
            slice.values->upload(values);
        else
        {
            device_buffer_c<float> prediction_order_values(values.size());
            prediction_order_values.upload(values);
            state.convert_level_order(prediction_order_values.data,slice.values->data,true);
        }
        if(!labels.empty())
            slice.labels->upload(labels);
        else
            slice.labels.reset();
    }

    bool gpu_spatial_preprocessor_c::rice_download_reconstruction(uint32_t slice_index,std::vector<float>&values,std::vector<uint8_t>&labels)
    {
        implementation_c&state=*implementation;
        auto found=state.reference_slices.find(slice_index);
        if(found==state.reference_slices.end())
            return false;
        if(found->second.values)
        {
            values.resize(state.input.point_num);
            state.download_reconstructed_values(values,found->second.values->data);
        }
        if(found->second.labels)
            found->second.labels->download(labels);
        return true;
    }

    void gpu_spatial_preprocessor_c::rice_release_reconstruction(uint32_t slice_index)
    {
        if(implementation->held_slices.count(slice_index))
            implementation->slices_to_release.insert(slice_index);
        else
            implementation->release_reference_slice(slice_index);
    }

    void gpu_spatial_preprocessor_c::hold_column_slices(vector<gpu_rice_decompression_input_c>&inputs)
    {
        implementation_c&state=*implementation;
        uint32_t height=inputs[0].column_height;
        if(height==1)
            return;
        state.column_slices.resize((uint64_t)inputs[0].column_time_num*height,-1);
        state.column_level_nums.resize(inputs[0].column_time_num,0);
        for(const gpu_rice_decompression_input_c&input:inputs)
        {
            state.column_slices[(uint64_t)input.time_index*height+input.height_index]=input.slice_index;
            state.column_level_nums[input.time_index]++;
        }
        for(gpu_rice_decompression_input_c&input:inputs)
        {
            if(state.column_level_nums[input.time_index]==height)
                continue;
            state.held_slices.insert((uint32_t)input.slice_index);
            if(input.keep_slice<0)
            {
                input.keep_slice=input.slice_index;
                state.slices_to_release.insert((uint32_t)input.slice_index);
            }
        }
    }

    void gpu_spatial_preprocessor_c::rice_download_stream(const gpu_rice_compression_output_c&output,
        std::vector<uint8_t>&destination)
    {
        implementation_c&state=*implementation;
        if(!state.rice_workspace)
            throw runtime_error("还没有在GPU上做过Rice压缩");
        const implementation_c::rice_workspace_c&workspace=*state.rice_workspace;
        gpu_transfer_scope_c transfer;
        uint64_t offset=destination.size();
        destination.resize(offset+output.table_byte_num+output.stream_byte_num);
        copy_between_host_and_device(destination.data()+offset,
            workspace.table_words->data+output.batch_position*workspace.table_word_bound,output.table_byte_num,
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        copy_between_host_and_device(destination.data()+offset+output.table_byte_num,
            (const uint8_t*)workspace.words->data+output.stream_byte_begin,output.stream_byte_num,
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
    }

    void gpu_spatial_preprocessor_c::rice_decompress(const gpu_rice_decompression_input_c&input,gpu_value_reconstruction_output_c&output)
    {
        rice_decompress_batch({&input},{&output});
    }

    // 一批slice在一个kernel里解压：各slice的码流依次拼接后上传，slice要按处理顺序给
    void gpu_spatial_preprocessor_c::rice_decompress_batch(const vector<const gpu_rice_decompression_input_c*>&inputs,const vector<gpu_value_reconstruction_output_c*>&outputs)
    {
        implementation_c&state=*implementation;
        uint32_t partition_num=state.input.partition_num,slice_num=(uint32_t)inputs.size();
        uint64_t point_num=state.input.point_num,stream_num=(uint64_t)slice_num*partition_num;
        if(slice_num==0||outputs.size()!=slice_num)
            throw runtime_error("Rice解压的输入和输出个数不一致");
        const gpu_rice_decompression_input_c&first=*inputs[0];
        bool two_labels=first.label_num==2;
        state.rice_two_labels=two_labels;
        vector<uint8_t> writes_values=state.slices_writing_values(inputs);
        for(uint32_t position=0;position<slice_num;position++)
            writes_values[position]|=inputs[position]->downloads_prediction_order;
        for(const gpu_rice_decompression_input_c*input:inputs)
        {
            if(!state.level_order||!rice_supports_labels(*input))
                throw runtime_error("Rice解码只支持单标签、标签不是常量，或者两种标签、最多一个标签要预测的slice，"
                    "还要有按层预测的排列");
            if(input->label_num!=first.label_num)
                throw runtime_error("同一批slice的标签数要相同");
        }
        if(state.input.reference_num>rice_max_reference_num)
            throw runtime_error("Rice编码最多支持"+to_string(rice_max_reference_num)+"个参考点");
        auto allocation_start_time=gpu_timing_now();
        codec_arguments_c arguments=state.rice_codec_arguments(first);
        state.ensure_rice_capacity(slice_num);
        implementation_c::rice_workspace_c&workspace=*state.rice_workspace;
        // 解出各slice的长度表。码流依次放好
        vector<unsigned long long> begins(stream_num+1);
        vector<int32_t> first_codes(stream_num);
        vector<uint64_t> slice_byte_begins(slice_num);
        uint64_t byte_num=0;
        for(uint32_t position=0;position<slice_num;position++)
        {
            const gpu_rice_decompression_input_c&input=*inputs[position];
            slice_byte_begins[position]=byte_num;
            rice_decode_tables(input.table_bytes,input.table_byte_num,partition_num,byte_num,
                begins.data()+position*partition_num,first_codes.data()+position*partition_num);
            byte_num+=input.byte_num;
            if(begins[(position+1)*partition_num]!=byte_num)
                throw runtime_error("Rice码流的长度和各partition的字节数之和不一致");
        }
        uint64_t word_num=(byte_num+3)/4;
        if(word_num+rice_tail_word_num>workspace.word_bound)
            throw runtime_error("Rice码流比预留的显存长");
        // 码流后面清零，解码时可能多读
        check_cuda(cudaMemset(workspace.words->data+byte_num/4,0,
            (word_num-byte_num/4+rice_tail_word_num)*sizeof(uint32_t)),"cudaMemset");
        {
            // 上传压缩文件里的码流
            gpu_transfer_scope_c transfer;
            for(uint32_t position=0;position<slice_num;position++)
                copy_between_host_and_device((uint8_t*)workspace.words->data+slice_byte_begins[position],
                    inputs[position]->bytes,inputs[position]->byte_num,cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        workspace.dirty_byte_num=max<uint64_t>(workspace.dirty_byte_num,word_num*4);
        copy_between_host_and_device(workspace.byte_begins->data,begins.data(),begins.size()*sizeof(unsigned long long),
            cudaMemcpyHostToDevice,"cudaMemcpy上传");
        copy_between_host_and_device(workspace.first_codes->data,first_codes.data(),first_codes.size()*sizeof(int32_t),
            cudaMemcpyHostToDevice,"cudaMemcpy上传");
        vector<rice_slice_c> slices=state.rice_batch_slices(
            vector<const gpu_value_codec_input_c*>(inputs.begin(),inputs.end()),writes_values);
        // 没有别的slice参考的，重建值先写到code_positions，它解压时没有别的用处
        for(uint32_t position=0;position<slice_num;position++)
            if(!slices[position].reconstructed_values)
                slices[position].reconstructed_values=(float*)workspace.code_positions->data+position*point_num;
        copy_between_host_and_device(workspace.slices->data,slices.data(),slice_num*sizeof(rice_slice_c),
            cudaMemcpyHostToDevice,"cudaMemcpy上传");
        check_cuda(cudaMemsetAsync(workspace.error_flags->data,0,stream_num*sizeof(uint32_t)),"cudaMemset");
        check_cuda(cudaMemsetAsync(workspace.done_flags->data,0,(stream_num+1)*sizeof(uint32_t)),"cudaMemset");
        double allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();
        rice_arguments_c rice{};
        rice.slice_num=slice_num;
        rice.slices=workspace.slices->data;
        rice.done_flags=workspace.done_flags->data;
        rice.point_num=point_num;
        rice.ticket=state.rice_ticket->data;
        rice.words=workspace.words->data;
        rice.codes=workspace.codes->data;
        rice.compact_codes=workspace.compact_codes->data;
        rice.code_positions=workspace.code_positions->data;
        rice.partition_byte_begins=workspace.byte_begins->data;
        rice.first_codes=workspace.first_codes->data;
        rice.error_flags=workspace.error_flags->data;
        rice.decoded_streams=workspace.decoded_streams->data;
        rice.point_order_values=workspace.point_order_values->data;
        state.ensure_columns(first);
        rice.column_height=first.column_height;
        rice.columns=first.column_height>1?state.columns->data:nullptr;
        vector<uint32_t> column_times;
        if(first.column_height>1)
            column_times=state.prepare_column_output(inputs,slices,rice);
        uint32_t column_time_num=(uint32_t)column_times.size();
        rice.level_references=state.level_references->data;
        rice.level_weights=state.level_weights->data;
        rice.level_point_ids=state.level_point_ids->data;
        rice.level_multipliers=state.level_multipliers->data;
        rice.level_inverse_multipliers=state.level_inverse_multipliers->data;
        size_t shared_byte_num=rice_shared_byte_num(state.maximum_point_count(),two_labels,partition_num);
        if(first.column_height>1)
            shared_byte_num=max(shared_byte_num,rice_warp_num*rice_column_tile_word_num*sizeof(uint32_t));
        auto kernel=two_labels?rice_decompress_two_labels_kernel:rice_decompress_kernel;
        if(shared_byte_num>48*1024)
            check_cuda(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared_byte_num),"cudaFuncSetAttribute");
        // 每个SM能同时放几个block（受共享内存、寄存器和线程数限制），只在第一次打印
        static bool printed_occupancy=false;
        if(!printed_occupancy)
        {
            int block_num=0;
            check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&block_num,kernel,rice_thread_num,shared_byte_num),"cudaOccupancyMaxActiveBlocksPerMultiprocessor");
            printf("Rice decompress kernel: %zu bytes of shared memory per block, %d blocks per SM\n",shared_byte_num,block_num);
            printed_occupancy=true;
        }
        auto launch_kernel=[&]()
        {
            kernel<<<rice_decode_block_num((uint32_t)stream_num)+(uint32_t)stream_num+
                (first.column_height>1?column_time_num:slice_num)*partition_num,rice_thread_num,
                shared_byte_num>>>(arguments,state.level_order->data,
                state.level_offsets->data,state.level_nums->data,rice,partition_num);
        };
        auto prepare_next_run=[&]()
        {
            check_cuda(cudaMemsetAsync(workspace.done_flags->data,0,(stream_num+1)*sizeof(uint32_t)),"cudaMemset");
        };
        double kernel_time=time_rice_kernel("Rice解压kernel",launch_kernel,prepare_next_run);
        for(uint32_t position=0;position<slice_num;position++)
        {
            outputs[position]->allocation_time=position==0?allocation_time:0;
            outputs[position]->kernel_time=position==0?kernel_time:0;
        }
        vector<uint32_t> host_error_flags(stream_num);
        copy_between_host_and_device(host_error_flags.data(),workspace.error_flags->data,stream_num*sizeof(uint32_t),
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        for(uint64_t stream=0;stream<stream_num;stream++)
            if(host_error_flags[stream])
                throw runtime_error("第"+to_string(stream/partition_num)+"个slice第"+to_string(stream%partition_num)+
                    "个partition的Rice码流有误");
        if(first.column_height>1)
            state.finish_column_output(column_times,first.column_height);
        // 下载解压结果。标签只为验证
        gpu_transfer_scope_c transfer;
        if(first.column_height>1)
            for(uint32_t position=0;position<slice_num;position++)
            {
                restore_point_order_kernel<<<grid_size(point_num,256),256>>>(
                    two_labels?state.prediction_sequences->data:state.level_point_ids->data,
                    (const float*)slices[position].reconstructed_values,
                    workspace.point_order_values->data+position*point_num,point_num);
                check_cuda(cudaGetLastError(),"启动还原点编号顺序的kernel");
            }
        for(uint32_t position=0;position<slice_num;position++)
        {
            gpu_value_reconstruction_output_c&output=*outputs[position];
            auto download=[&](auto&destination,const auto*source)
            {
                destination.resize(point_num);
                copy_between_host_and_device(destination.data(),source,point_num*sizeof(destination[0]),
                    cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            };
            download(output.point_order_values,workspace.point_order_values->data+position*point_num);
            if(two_labels)
                state.download_rice_labels(output.point_order_labels,slices[position].labels);
            if(inputs[position]->downloads_prediction_order)
            {
                state.download_reconstructed_values(output.prediction_order_values,
                    slices[position].reconstructed_values);
                if(two_labels)
                    download(output.prediction_order_labels,slices[position].labels);
            }
        }
    }

    namespace
    {
        // 一个要试压的DAG
        struct slice_dag_plan_arguments_c
        {
            uint32_t slice_begin=0,slice_num=0,level_begin=0,level_num=0,evaluated_begin=0,evaluated_num=0;
            uint64_t work_begin=0;//重建值从哪里开始放
            bool use_spatial_residual=false;
        };

        struct slice_dag_trial_arguments_c
        {
            uint32_t patch_num=0,sample_num=0,structure_num=0,pool_code_num=0,piece_num=0,point_num=0;
            double varying_fraction=1;
            const slice_dag_patch_c*patches=nullptr;
            slice_dag_patch_references_c<float> references;
            const float*eb_multipliers=nullptr,*inverse_eb_multipliers=nullptr;
            // 各中心点的预测目标按层排好，只参考更低的层，同一层的可以一起压。level_targets是[中心点][第几个]，
            // 第i层从target_level_offsets里[中心点][i]开始，层数以后的都等于预测目标数
            const uint8_t*level_targets=nullptr,*target_level_offsets=nullptr;
            uint32_t maximum_patch_point_num=0;//一个中心点最多有几个样本点
            const uint32_t*structure_point_nums=nullptr,*structure_patch_begins=nullptr;
            const uint32_t*code_order=nullptr,*piece_offsets=nullptr;
            const float*values=nullptr;//刚上传的几个slice，[第几个][点编号]
            const uint32_t*point_ids=nullptr;//各样本点的原始编号
            float*sample_values=nullptr;//[slice][样本点]，由slice_dag_gather_kernel从values里取出
            uint8_t*sample_labels=nullptr;//同上
            bool two_labels=false;
            uint8_t label_comparison=0;
            double label_threshold=0;
            const uint32_t*active_level_counts=nullptr;//按有效层数分标签时用，不是空指针时不看数值的比较
            const int64_t*height_limits=nullptr;
            const slice_dag_plan_arguments_c*plans=nullptr;
            const slice_dag_trial_slice_c<float,float>*slices=nullptr;
            const uint32_t*level_offsets=nullptr;
            float*reconstructed=nullptr;//各DAG依次放，里面依次是各中心点的[试压的slice][样本点]
            int32_t*codes=nullptr;//[评估slice][中心点][第几个核心点]，各DAG的评估slice依次放
            slice_dag_patch_result_c*results=nullptr;//[评估slice][中心点]
            slice_dag_trial_total_c*totals=nullptr;//[评估slice]
        };

        // 取样本块要用的数组，后面几个是输出
        struct slice_dag_patch_arguments_c
        {
            uint32_t dim=0,reference_num=0,maximum_point_num=0;
            const uint32_t*centers=nullptr;//每个中心点两个数：partition，在预测序列里的位置
            const uint64_t*point_offsets=nullptr,*reference_offsets=nullptr,*multiplier_offsets=nullptr;
            const float*point_coords=nullptr;
            const int*prediction_sequences=nullptr,*prediction_references=nullptr;
            const float*prediction_weights=nullptr;
            const float*partition_eb_multipliers=nullptr,*partition_inverse_multipliers=nullptr;
            const uint8_t*fallback_flags=nullptr;
            slice_dag_patch_c*patches=nullptr;
            uint8_t*reference_counts=nullptr;
            uint16_t*reference_ids=nullptr;
            float*reference_weights=nullptr,*eb_multipliers=nullptr,*inverse_eb_multipliers=nullptr;
            uint32_t*point_ids=nullptr,*core_positions=nullptr,*sample_num=nullptr;
            uint8_t*level_targets=nullptr,*target_level_offsets=nullptr;
        };

        // 全block一起调用：在count个下标里按从小到大的顺序找出满足条件的，对第rank个调用emit(rank,下标)，返回一共几个
        template<typename T_select,typename T_emit>
        __device__ uint32_t select_in_order(uint32_t count,const T_select&selects,const T_emit&emit,
            uint32_t*warp_counts)
        {
            uint32_t thread=threadIdx.x,lane=thread&31,warp=thread>>5,rank_begin=0;
            for(uint32_t round_begin=0;round_begin<count;round_begin+=rice_thread_num)
            {
                uint32_t index=round_begin+thread;
                bool selected=index<count&&selects(index);
                uint32_t mask=__ballot_sync(full_warp_mask,selected);
                if(lane==0)
                    warp_counts[warp]=__popc(mask);
                __syncthreads();
                uint32_t rank=rank_begin+__popc(mask&((1u<<lane)-1));
                for(uint32_t other=0;other<rice_warp_num;other++)
                {
                    if(other<warp)
                        rank+=warp_counts[other];
                    rank_begin+=warp_counts[other];
                }
                if(selected)
                    emit(rank,index);
                __syncthreads();
            }
            return rank_begin;
        }

        // 取样本块：一个block做一个中心点，结果和CPU上的collect_slice_dag_patches相同，只是各中心点的样本放的先后不固定
        __global__ void slice_dag_patch_kernel(slice_dag_patch_arguments_c arguments)
        {
            extern __shared__ char shared_memory[];
            __shared__ uint32_t warp_counts[rice_warp_num],histogram[256],near_num,sample_begin;
            __shared__ unsigned long long threshold,core_mask,rbf_mask;
            __shared__ double target_distances[slice_dag_patch_target_num];
            __shared__ uint32_t target_positions[slice_dag_patch_target_num];
            constexpr uint16_t no_id=0xffff,marked_id=0xfffe;
            double*distances=(double*)shared_memory;
            uint16_t*ids=(uint16_t*)(shared_memory+arguments.maximum_point_num*sizeof(double));//各位置在样本里的编号
            uint16_t*target_references=ids+arguments.maximum_point_num;//[预测目标][第几个参考点]在样本里的编号
            uint32_t thread=threadIdx.x;
            uint32_t structure_id=arguments.centers[2*blockIdx.x],center=arguments.centers[2*blockIdx.x+1];
            uint64_t point_begin=arguments.point_offsets[structure_id];
            uint64_t reference_begin=arguments.reference_offsets[structure_id];
            uint32_t point_num=(uint32_t)(arguments.point_offsets[structure_id+1]-point_begin);
            uint32_t target_num=min(slice_dag_patch_target_num,point_num);
            uint32_t core_num=min(slice_dag_patch_core_num,target_num);
            const int*point_ids=arguments.prediction_sequences+point_begin;
            const float*center_coords=arguments.point_coords+(uint64_t)point_ids[center]*arguments.dim;
            for(uint32_t position=thread;position<point_num;position+=rice_thread_num)
            {
                const float*coords=arguments.point_coords+(uint64_t)point_ids[position]*arguments.dim;
                double distance=0;
                for(uint32_t d=0;d<arguments.dim;d++)
                {
                    double difference=(double)coords[d]-(double)center_coords[d];
                    distance+=difference*difference;
                }
                distances[position]=distance;
                ids[position]=no_id;
            }
            if(thread==0)
            {
                threshold=core_mask=rbf_mask=0;
                near_num=0;
            }
            __syncthreads();
            // 第target_num小的距离：距离不是负数，按二进制位比大小和按数值比相同，从高位起每次定8位。
            // near_num是比它近的点数
            for(int shift=56;shift>=0;shift-=8)
            {
                for(uint32_t bin=thread;bin<256;bin+=rice_thread_num)
                    histogram[bin]=0;
                __syncthreads();
                for(uint32_t position=thread;position<point_num;position+=rice_thread_num)
                {
                    unsigned long long key=(unsigned long long)__double_as_longlong(distances[position]);
                    if(shift==56||key>>(shift+8)==threshold>>(shift+8))
                        atomicAdd(&histogram[key>>shift&255],1u);
                }
                __syncthreads();
                if(thread==0)
                {
                    uint32_t bin=0;
                    while(near_num+histogram[bin]<target_num)
                        near_num+=histogram[bin++];
                    threshold|=(unsigned long long)bin<<shift;
                }
                __syncthreads();
            }
            // 和它一样远的点取预测序列里靠前的
            double limit=__longlong_as_double((long long)threshold);
            uint32_t tie_num=target_num-near_num;
            select_in_order(point_num,[&](uint32_t position){return distances[position]==limit;},
                [&](uint32_t rank,uint32_t position){if(rank<tie_num)ids[position]=marked_id;},warp_counts);
            select_in_order(point_num,
                [&](uint32_t position){return distances[position]<limit||ids[position]==marked_id;},
                [&](uint32_t rank,uint32_t position)
                {
                    target_positions[rank]=position;
                    target_distances[rank]=distances[position];
                    ids[position]=(uint16_t)rank;
                },warp_counts);
            if(thread<target_num)
            {
                uint32_t position=target_positions[thread],closer_num=0;
                for(uint32_t other=0;other<target_num;other++)
                    closer_num+=target_distances[other]<target_distances[thread]||
                        (target_distances[other]==target_distances[thread]&&other<thread);
                if(closer_num<core_num)
                    atomicOr(&core_mask,1ull<<thread);
                if(!arguments.fallback_flags[point_begin+position])
                    atomicOr(&rbf_mask,1ull<<thread);
            }
            __syncthreads();
            // 要试压的点以外的参考点排在它们后面，按位置从小到大
            auto for_each_reference=[&](const auto&visit)
            {
                for(uint32_t index=thread;index<target_num*arguments.reference_num;index+=rice_thread_num)
                {
                    uint32_t target=index/arguments.reference_num,reference=index%arguments.reference_num;
                    uint32_t position=target_positions[target];
                    if(reference>=min(position,arguments.reference_num))
                        continue;
                    uint64_t source=reference_begin+reference+
                        standard_reference_offset(position,arguments.reference_num);
                    visit(index,source,(uint32_t)(arguments.prediction_references[source]-(int64_t)point_begin));
                }
            };
            for_each_reference([&](uint32_t,uint64_t,uint32_t position)
            {
                if(ids[position]==no_id)
                    ids[position]=marked_id;
            });
            __syncthreads();
            uint32_t sample_point_num=target_num+select_in_order(point_num,
                [&](uint32_t position){return ids[position]==marked_id;},
                [&](uint32_t rank,uint32_t position){ids[position]=(uint16_t)(target_num+rank);},warp_counts);
            if(thread==0)
                sample_begin=atomicAdd(arguments.sample_num,sample_point_num);
            __syncthreads();
            uint64_t target_begin=(uint64_t)blockIdx.x*slice_dag_patch_target_num;
            for_each_reference([&](uint32_t index,uint64_t source,uint32_t position)
            {
                uint64_t output=target_begin*arguments.reference_num+index;
                target_references[index]=ids[position];
                arguments.reference_ids[output]=ids[position];
                arguments.reference_weights[output]=arguments.prediction_weights[source];
            });
            uint64_t multiplier_begin=arguments.multiplier_offsets[structure_id];
            for(uint32_t position=thread;position<point_num;position+=rice_thread_num)
                if(ids[position]!=no_id)
                {
                    uint32_t output=sample_begin+ids[position];
                    arguments.point_ids[output]=(uint32_t)point_ids[position];
                    arguments.eb_multipliers[output]=arguments.partition_eb_multipliers[multiplier_begin+position];
                    arguments.inverse_eb_multipliers[output]=
                        arguments.partition_inverse_multipliers[multiplier_begin+position];
                }
            uint32_t*core_positions=arguments.core_positions+(uint64_t)blockIdx.x*slice_dag_patch_core_num;
            if(thread<slice_dag_patch_core_num)
                core_positions[thread]=0xffffffffu;
            __syncthreads();
            if(thread<target_num)
            {
                arguments.reference_counts[target_begin+thread]=
                    (uint8_t)min(target_positions[thread],arguments.reference_num);
                if(core_mask>>thread&1)
                    core_positions[__popcll(core_mask&((1ull<<thread)-1))]=target_positions[thread];
            }
            if(thread==0)
            {
                // 预测目标的层：比它参考的预测目标里最高的高一层
                uint8_t levels[slice_dag_patch_target_num];
                for(uint32_t target=0;target<target_num;target++)
                {
                    levels[target]=0;
                    for(uint32_t index=0;index<min(target_positions[target],arguments.reference_num);index++)
                    {
                        uint32_t reference=target_references[target*arguments.reference_num+index];
                        if(reference<target_num)
                            levels[target]=max((uint32_t)levels[target],levels[reference]+1u);
                    }
                }
                uint8_t*level_targets=arguments.level_targets+target_begin;
                uint8_t*level_offsets=arguments.target_level_offsets+blockIdx.x*(slice_dag_patch_target_num+1);
                uint32_t ordered_num=0;
                for(uint32_t level=0;level<=slice_dag_patch_target_num;level++)
                {
                    level_offsets[level]=(uint8_t)ordered_num;
                    for(uint32_t target=0;ordered_num<target_num&&target<target_num;target++)
                        if(levels[target]==level)
                            level_targets[ordered_num++]=(uint8_t)target;
                }
                slice_dag_patch_c patch;
                patch.structure_id=structure_id;
                patch.sample_begin=sample_begin;
                patch.point_num=sample_point_num;
                patch.target_num=target_num;
                patch.core_mask=core_mask;
                patch.rbf_mask=rbf_mask;
                arguments.patches[blockIdx.x]=patch;
            }
        }

        // 从刚上传的slice里取出样本点的值，分出标签，后面每次试压都用
        __global__ void slice_dag_gather_kernel(slice_dag_trial_arguments_c arguments,const uint32_t*new_slices,
            uint32_t new_slice_num)
        {
            uint64_t begin=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x,step=(uint64_t)gridDim.x*blockDim.x;
            for(uint64_t index=begin;index<(uint64_t)new_slice_num*arguments.sample_num;index+=step)
            {
                uint64_t upload_index=index/arguments.sample_num;
                uint32_t slice_index=new_slices[upload_index],position=index%arguments.sample_num;
                uint32_t point_id=arguments.point_ids[position];
                float value=arguments.values[upload_index*arguments.point_num+point_id];
                uint64_t output=(uint64_t)slice_index*arguments.sample_num+position;
                arguments.sample_values[output]=value;
                if(!arguments.two_labels)
                    continue;
                if(arguments.active_level_counts)
                    arguments.sample_labels[output]=classify_structural_label_value(value,
                        arguments.active_level_counts[point_id],arguments.height_limits[slice_index]);
                else
                    arguments.sample_labels[output]=classify_label_value(value,arguments.label_comparison,
                        arguments.label_threshold);
            }
        }

        constexpr uint32_t slice_dag_trial_thread_num=128,slice_dag_trial_warp_num=slice_dag_trial_thread_num/32;
        constexpr uint32_t slice_dag_trial_slice_num=16;//一个block同时做几个slice

        // slice_dag_trial_kernel的共享内存：几个slice共用的参考点编号和权重，每个slice各一份的重建值、残差、标记等
        struct slice_dag_trial_layout_c
        {
            uint32_t reference_ids=0,slices=0,slice_byte_num=0,byte_num=0;
            uint32_t current=0,residual=0,value_bits=0,baseline_bits=0,originals=0,codes=0;

            __host__ __device__ slice_dag_trial_layout_c(uint32_t point_num,uint32_t reference_num)
            {
                uint32_t word_num=(point_num+31)/32;
                reference_ids=slice_dag_patch_target_num*reference_num*sizeof(float);
                slices=(reference_ids+slice_dag_patch_target_num*reference_num*sizeof(uint16_t)+7)/8*8;
                current=slice_dag_patch_core_num*sizeof(double);
                residual=current+point_num*sizeof(float);
                value_bits=residual+point_num*sizeof(float);
                baseline_bits=value_bits+word_num*sizeof(uint32_t);
                originals=baseline_bits+word_num*sizeof(uint32_t);
                codes=originals+slice_dag_patch_target_num*sizeof(float);
                slice_byte_num=(codes+slice_dag_patch_core_num*sizeof(int32_t)+7)/8*8;
                byte_num=slices+slice_dag_trial_slice_num*slice_byte_num;
            }
        };

        // 一个slice在共享内存里的各数组
        struct slice_dag_trial_memory_c
        {
            double*errors;//各核心点的平方误差
            float*current,*residual,*originals;
            uint32_t*value_bits,*baseline_bits;//第几位是1，就表示第几个点的标签是0、能用跨slice预测
            int32_t*codes;

            __device__ slice_dag_trial_memory_c(char*memory,const slice_dag_trial_layout_c&layout)
            {
                errors=(double*)memory;
                current=(float*)(memory+layout.current);
                residual=(float*)(memory+layout.residual);
                value_bits=(uint32_t*)(memory+layout.value_bits);
                baseline_bits=(uint32_t*)(memory+layout.baseline_bits);
                originals=(float*)(memory+layout.originals);
                codes=(int32_t*)(memory+layout.codes);
            }
        };

        // 试压：一个block做一个DAG的一个中心点，步骤和CPU上的try_slice_dag_patch相同。同一层的slice互不参考，
        // 每次一起做slice_dag_trial_slice_num个，做完一层再做下一层。这些slice的样本点分给各线程同时读入，
        // 预测目标也是互不参考的一起压
        __global__ void slice_dag_trial_kernel(slice_dag_trial_arguments_c arguments)
        {
            extern __shared__ char shared_memory[];
            __shared__ slice_dag_trial_slice_c<float,float> slices[slice_dag_trial_slice_num];
            __shared__ uint32_t counters[slice_dag_trial_slice_num][4];//码数、不可预测的点数、标签数、预测错的标签数
            __shared__ uint8_t core_targets[slice_dag_patch_core_num],level_targets[slice_dag_patch_target_num];
            __shared__ uint8_t reference_counts[slice_dag_patch_target_num],level_ends[slice_dag_patch_target_num];
            constexpr uint32_t thread_num=slice_dag_trial_thread_num;
            const slice_dag_plan_arguments_c plan=arguments.plans[blockIdx.x/arguments.patch_num];
            uint32_t patch_index=blockIdx.x%arguments.patch_num,thread=threadIdx.x,lane=thread&31,warp=thread>>5;
            uint32_t reference_num=arguments.references.reference_num;
            bool two_labels=arguments.two_labels;
            const slice_dag_patch_c patch=arguments.patches[patch_index];
            uint32_t point_num=patch.point_num,word_num=(point_num+31)/32,core_num=__popcll(patch.core_mask);
            slice_dag_trial_layout_c layout(arguments.maximum_patch_point_num,reference_num);
            float*reference_weights=(float*)shared_memory;
            uint16_t*reference_ids=(uint16_t*)(shared_memory+layout.reference_ids);
            auto memory_of=[&](uint32_t index)
            {
                return slice_dag_trial_memory_c(shared_memory+layout.slices+index*layout.slice_byte_num,layout);
            };
            auto has_bit=[](const uint32_t*bits,uint32_t id){return bits[id>>5]>>(id&31)&1u;};
            uint64_t target_begin=(uint64_t)patch_index*slice_dag_patch_target_num;
            for(uint32_t index=thread;index<patch.target_num*reference_num;index+=thread_num)
            {
                reference_weights[index]=arguments.references.weights[target_begin*reference_num+index];
                reference_ids[index]=arguments.references.ids[target_begin*reference_num+index];
            }
            if(thread<patch.target_num)
            {
                reference_counts[thread]=arguments.references.counts[target_begin+thread];
                level_targets[thread]=arguments.level_targets[target_begin+thread];
                level_ends[thread]=
                    arguments.target_level_offsets[patch_index*(slice_dag_patch_target_num+1)+thread+1];
                if(patch.core_mask>>thread&1)
                    core_targets[__popcll(patch.core_mask&((1ull<<thread)-1))]=(uint8_t)thread;
            }
            const float*eb_multipliers=arguments.eb_multipliers+patch.sample_begin;
            const float*inverse_eb_multipliers=arguments.inverse_eb_multipliers+patch.sample_begin;
            // 单标签时，只用跨slice预测、不加残差补偿的点不收紧误差界
            auto quantize=[&](const slice_dag_trial_slice_c<float,float>&slice,uint32_t id,bool has_baseline,
                float original,float prediction,float&reconstructed)
            {
                float abs_eb=slice.abs_eb,inverse_double_abs_eb=slice.inverse_double_abs_eb;
                if(two_labels||!has_baseline||plan.use_spatial_residual)
                {
                    abs_eb*=eb_multipliers[id];
                    inverse_double_abs_eb*=inverse_eb_multipliers[id];
                }
                return quantize_slice_dag_value(original,prediction,abs_eb,inverse_double_abs_eb,reconstructed);
            };
            float*reconstructed_values=arguments.reconstructed+plan.work_begin+
                (uint64_t)patch.sample_begin*plan.slice_num;
            auto sample_begin_of=[&](uint32_t slice_index)
            {
                return (uint64_t)slice_index*arguments.sample_num+patch.sample_begin;
            };
            const uint32_t*level_offsets=arguments.level_offsets+plan.level_begin;
            uint32_t slot_end=0;
            for(uint32_t level=0,slot_begin=level_offsets[0];slot_begin<plan.slice_num;slot_begin=slot_end)
            {
                while(slot_begin>=level_offsets[level+1])
                    level++;
                slot_end=min(level_offsets[level+1],slot_begin+slice_dag_trial_slice_num);
                uint32_t slice_num=slot_end-slot_begin;
                __syncthreads();
                if(thread<slice_num)
                {
                    slices[thread]=arguments.slices[plan.slice_begin+slot_begin+thread];
                    for(uint32_t index=0;index<4;index++)
                        counters[thread][index]=0;
                }
                for(uint32_t index=thread;index<slice_num*slice_dag_patch_core_num;index+=thread_num)
                {
                    slice_dag_trial_memory_c memory=memory_of(index/slice_dag_patch_core_num);
                    memory.codes[index%slice_dag_patch_core_num]=slice_dag_no_code;
                    memory.errors[index%slice_dag_patch_core_num]=0;
                }
                __syncthreads();
                // 读入各样本点，算跨slice预测值，先放在residual里。只当参考点的点马上量化，不做slice内预测，
                // 但也要带上误差。每个warp做一个slice的连续32个点，一次得到标记的一个字
                for(uint32_t word=warp;word<slice_num*word_num;word+=slice_dag_trial_warp_num)
                {
                    const slice_dag_trial_slice_c<float,float>&slice=slices[word/word_num];
                    slice_dag_trial_memory_c memory=memory_of(word/word_num);
                    uint32_t id=word%word_num*32+lane;
                    bool is_value=false,has_baseline=false;
                    if(id<point_num)
                    {
                        uint64_t position=sample_begin_of(slice.slice_index)+id;
                        float original=arguments.sample_values[position],reconstructed=original,baseline=0;
                        is_value=!two_labels||arguments.sample_labels[position]==0;
                        has_baseline=slice.source_num>0&&is_value;
                        for(uint32_t source=0;has_baseline&&source<2;source++)
                        {
                            uint64_t source_position=sample_begin_of(slice.source_indices[source])+id;
                            if(two_labels&&arguments.sample_labels[source_position]!=0)
                            {
                                has_baseline=false;
                                baseline=0;
                                break;
                            }
                            int32_t source_slot=slice.source_slots[source];
                            float value=source_slot<0?arguments.sample_values[source_position]:
                                reconstructed_values[(uint64_t)source_slot*point_num+id];
                            float product=slice.source_weights[source]*value;
                            baseline=source==0?product:baseline+product;
                        }
                        if(id>=patch.target_num&&is_value&&!slice.is_constant)
                        {
                            quantize(slice,id,has_baseline,original,baseline,reconstructed);
                            baseline=reconstructed-baseline;
                        }
                        memory.current[id]=reconstructed;
                        memory.residual[id]=baseline;
                        if(id<patch.target_num)
                            memory.originals[id]=original;
                    }
                    uint32_t value_word=__ballot_sync(full_warp_mask,is_value);
                    uint32_t baseline_word=__ballot_sync(full_warp_mask,has_baseline);
                    if(lane==0)
                    {
                        memory.value_bits[word%word_num]=value_word;
                        memory.baseline_bits[word%word_num]=baseline_word;
                    }
                }
                __syncthreads();
                // 标签：参考slice一致时沿用它们的标签，不一致或者没有参考slice时用slice内预测
                for(uint32_t index=thread;two_labels&&index<slice_num*core_num;index+=thread_num)
                {
                    uint32_t slice_id=index/core_num,target=core_targets[index%core_num];
                    const slice_dag_trial_slice_c<float,float>&slice=slices[slice_id];
                    if(slice.evaluated_index<0)
                        continue;
                    slice_dag_trial_memory_c memory=memory_of(slice_id);
                    uint32_t predicted_label=0;
                    bool is_predicted=false;
                    if(slice.source_num>0)
                    {
                        predicted_label=arguments.sample_labels[sample_begin_of(slice.source_indices[0])+target];
                        is_predicted=predicted_label==
                            arguments.sample_labels[sample_begin_of(slice.source_indices[1])+target];
                    }
                    if(!is_predicted)
                    {
                        float prediction=0;
                        uint32_t reference_begin=target*reference_num;
                        for(uint32_t reference=reference_begin;reference<reference_begin+reference_counts[target];
                            reference++)
                            prediction+=reference_weights[reference]*
                                (has_bit(memory.value_bits,reference_ids[reference])?0.0f:1.0f);
                        predicted_label=prediction>0.5f;
                    }
                    atomicAdd(&counters[slice_id][2],1u);
                    if(predicted_label!=(has_bit(memory.value_bits,target)?0u:1u))
                        atomicAdd(&counters[slice_id][3],1u);
                }
                // 单标签、这几个slice都只用跨slice预测、不加残差补偿时，各预测目标用不到周围的点，不用分层
                bool only_cross=!two_labels&&!plan.use_spatial_residual;
                for(uint32_t slice_id=0;slice_id<slice_num;slice_id++)
                    only_cross=only_cross&&slices[slice_id].source_num>0;
                for(uint32_t target_level=0,begin=0;begin<patch.target_num;target_level++)
                {
                    uint32_t end=only_cross?patch.target_num:level_ends[target_level],target_num=end-begin;
                    for(uint32_t index=thread;index<slice_num*target_num;index+=thread_num)
                    {
                        uint32_t slice_id=index/target_num,target=level_targets[begin+index%target_num];
                        const slice_dag_trial_slice_c<float,float>&slice=slices[slice_id];
                        slice_dag_trial_memory_c memory=memory_of(slice_id);
                        if(slice.is_constant||!has_bit(memory.value_bits,target))
                            continue;
                        bool has_baseline=has_bit(memory.baseline_bits,target);
                        float baseline=has_baseline?memory.residual[target]:0.0f,prediction=baseline,reconstructed;
                        if(!has_baseline||plan.use_spatial_residual)
                        {
                            const uint32_t*valid_bits=has_baseline?memory.baseline_bits:memory.value_bits;
                            prediction+=predict_slice_dag_value((patch.rbf_mask>>target&1)!=0,reference_counts[target],
                                reference_num,reference_ids+target*reference_num,
                                reference_weights+target*reference_num,has_baseline?memory.residual:memory.current,
                                [&](uint32_t id){return has_bit(valid_bits,id);});
                        }
                        float original=memory.originals[target];
                        int32_t code=quantize(slice,target,has_baseline,original,prediction,reconstructed);
                        memory.current[target]=reconstructed;
                        if(has_baseline)
                            memory.residual[target]=reconstructed-baseline;
                        if(slice.evaluated_index<0||!(patch.core_mask>>target&1))
                            continue;
                        uint32_t core_index=__popcll(patch.core_mask&((1ull<<target)-1));
                        double error=(double)original-(double)reconstructed;
                        memory.codes[core_index]=code;
                        memory.errors[core_index]=error*error;
                        atomicAdd(&counters[slice_id][0],1u);
                        if(code==slice_dag_unpredictable_code)
                            atomicAdd(&counters[slice_id][1],1u);
                    }
                    begin=end;
                    __syncthreads();
                }
                auto output_of=[&](uint32_t slice_id)
                {
                    return (uint64_t)(plan.evaluated_begin+slices[slice_id].evaluated_index)*arguments.patch_num+
                        patch_index;
                };
                for(uint32_t index=thread;index<slice_num*slice_dag_patch_core_num;index+=thread_num)
                {
                    uint32_t slice_id=index/slice_dag_patch_core_num,core_index=index%slice_dag_patch_core_num;
                    if(slices[slice_id].evaluated_index>=0)
                        arguments.codes[output_of(slice_id)*slice_dag_patch_core_num+core_index]=
                            memory_of(slice_id).codes[core_index];
                }
                if(thread<slice_num&&slices[thread].evaluated_index>=0)
                {
                    slice_dag_patch_result_c result;
                    for(uint32_t index=0;index<core_num;index++)
                        result.squared_error+=memory_of(thread).errors[index];
                    result.code_num=counters[thread][0];
                    result.unpredictable_num=counters[thread][1];
                    result.label_num=counters[thread][2];
                    result.label_error_num=counters[thread][3];
                    arguments.results[output_of(thread)]=result;
                }
                if(level+1<plan.level_num)
                    for(uint32_t index=thread;index<slice_num*point_num;index+=thread_num)
                        reconstructed_values[(uint64_t)slot_begin*point_num+index]=
                            memory_of(index/point_num).current[index%point_num];
            }
        }

        // slice_dag_total_kernel的共享内存：排序用的键（开始时借来放各中心点的平方误差）、各片在这一段里的起点、
        // 一段样本的码，和rice_plan_sequence要用的数组
        struct slice_dag_total_layout_c
        {
            uint32_t sort_num=1,pool_capacity=0,byte_num=0;
            uint32_t label_bits=0,offsets=0,symbols=0,items=0,run_positions=0,run_values=0;

            __host__ __device__ slice_dag_total_layout_c(uint32_t patch_num,uint32_t piece_num,uint32_t pool_code_num)
            {
                while(sort_num<piece_num||sort_num<patch_num)
                    sort_num*=2;
                pool_capacity=pool_code_num+slice_dag_piece_code_num;
                label_bits=sort_num*sizeof(uint64_t);
                offsets=label_bits+rice_thread_num*sizeof(double);
                symbols=offsets+piece_num*sizeof(uint32_t);
                items=symbols+pool_capacity*sizeof(uint32_t);
                run_positions=items+(pool_capacity/32+1)*sizeof(uint32_t);
                run_values=run_positions+pool_capacity*sizeof(uint32_t);
                byte_num=run_values+pool_capacity*sizeof(uint32_t);
            }
        };

        // 汇总：一个block做一个评估slice，步骤和CPU上的total_slice_dag_trial相同
        __global__ void slice_dag_total_kernel(slice_dag_trial_arguments_c arguments)
        {
            extern __shared__ char shared_memory[];
            __shared__ slice_dag_trial_total_c total;
            __shared__ rice_sequence_plan_c plan;
            __shared__ uint32_t warp_counts[rice_warp_num],pool_end,pool_count;
            uint32_t thread=threadIdx.x,patch_num=arguments.patch_num,piece_num=arguments.piece_num;
            slice_dag_total_layout_c layout(patch_num,piece_num,arguments.pool_code_num);
            uint64_t*keys=(uint64_t*)shared_memory;
            double*squared_errors=(double*)shared_memory,*label_bits=(double*)(shared_memory+layout.label_bits);
            uint32_t*offsets=(uint32_t*)(shared_memory+layout.offsets);
            uint32_t*symbols=(uint32_t*)(shared_memory+layout.symbols);
            uint32_t*items=(uint32_t*)(shared_memory+layout.items);
            uint32_t*run_positions=(uint32_t*)(shared_memory+layout.run_positions);
            uint32_t*run_values=(uint32_t*)(shared_memory+layout.run_values);
            const slice_dag_patch_result_c*results=arguments.results+(uint64_t)blockIdx.x*patch_num;
            const int32_t*codes=arguments.codes+(uint64_t)blockIdx.x*patch_num*slice_dag_patch_core_num;
            if(thread==0)
            {
                total.squared_error=total.label_bits=0;
                total.rice_bit_num=0;
                total.code_num=total.unpredictable_num=total.label_num=total.label_error_num=0;
            }
            __syncthreads();
            for(uint32_t patch_index=thread;patch_index<patch_num;patch_index+=rice_thread_num)
            {
                const slice_dag_patch_result_c&result=results[patch_index];
                squared_errors[patch_index]=result.squared_error;
                atomicAdd(&total.code_num,result.code_num);
                atomicAdd(&total.unpredictable_num,result.unpredictable_num);
                atomicAdd(&total.label_num,result.label_num);
                atomicAdd(&total.label_error_num,result.label_error_num);
            }
            __syncthreads();
            if(thread==0)
                for(uint32_t patch_index=0;patch_index<patch_num;patch_index++)
                    total.squared_error+=squared_errors[patch_index];
            if(total.label_num>0)
            {
                double bits=0;
                for(uint32_t structure_id=thread;structure_id<arguments.structure_num;structure_id+=rice_thread_num)
                {
                    uint32_t label_error_num=0,label_num=0;
                    for(uint32_t patch_index=arguments.structure_patch_begins[structure_id];
                        patch_index<arguments.structure_patch_begins[structure_id+1];patch_index++)
                    {
                        label_error_num+=results[patch_index].label_error_num;
                        label_num+=results[patch_index].label_num;
                    }
                    bits+=slice_dag_label_bits(label_num>0?label_error_num:total.label_error_num,
                        label_num>0?label_num:total.label_num,arguments.varying_fraction,
                        arguments.structure_point_nums[structure_id]);
                }
                label_bits[thread]=bits;
                __syncthreads();
                if(thread==0)
                    for(uint32_t index=0;index<rice_thread_num;index++)
                        total.label_bits+=label_bits[index];
            }
            __syncthreads();
            if(total.code_num>0)
            {
                // 各片按码的总和从小到大排，一样大时编号小的在前。键是(码的总和<<21)|(第几片<<5)|这一片的码数
                for(uint32_t piece=thread;piece<layout.sort_num;piece+=rice_thread_num)
                {
                    uint64_t sum=0;
                    uint32_t code_num=0;
                    for(uint32_t index=piece<piece_num?arguments.piece_offsets[piece]:0;
                        piece<piece_num&&index<arguments.piece_offsets[piece+1];index++)
                    {
                        int32_t code=codes[arguments.code_order[index]];
                        code_num+=code!=slice_dag_no_code;
                        if(code!=slice_dag_no_code&&code!=slice_dag_unpredictable_code)
                            sum+=rice_zigzag(code);
                    }
                    keys[piece]=piece<piece_num?sum<<21|piece<<5|code_num:~(uint64_t)0;
                }
                __syncthreads();
                for(uint32_t span=2;span<=layout.sort_num;span*=2)
                    for(uint32_t distance=span/2;distance>0;distance/=2)
                    {
                        for(uint32_t pair_index=thread;pair_index<layout.sort_num/2;pair_index+=rice_thread_num)
                        {
                            uint32_t left=pair_index/distance*distance*2+pair_index%distance,right=left+distance;
                            bool ascending=(left&span)==0;
                            uint64_t left_key=keys[left],right_key=keys[right];
                            if((left_key>right_key)==ascending)
                            {
                                keys[left]=right_key;
                                keys[right]=left_key;
                            }
                        }
                        __syncthreads();
                    }
                // 依次接成一个partition那么长，数每一段的比特
                for(uint32_t rank_begin=0;rank_begin<piece_num;rank_begin=pool_end)
                {
                    __syncthreads();
                    if(thread==0)
                    {
                        uint32_t rank=rank_begin,count=0;
                        while(rank<piece_num&&(count==0||count<arguments.pool_code_num))
                        {
                            offsets[rank]=count;
                            count+=keys[rank]&31u;
                            rank++;
                        }
                        pool_end=rank;
                        pool_count=count;
                    }
                    __syncthreads();
                    if(pool_count==0)
                        break;
                    for(uint32_t rank=rank_begin+thread;rank<pool_end;rank+=rice_thread_num)
                    {
                        uint32_t piece=(uint32_t)(keys[rank]>>5)&0xffffu,position=offsets[rank];
                        uint32_t piece_end=arguments.piece_offsets[piece+1];
                        for(uint32_t index=arguments.piece_offsets[piece];index<piece_end;index++)
                        {
                            int32_t code=codes[arguments.code_order[index]];
                            if(code!=slice_dag_no_code)
                                symbols[position++]=code==slice_dag_unpredictable_code?0:rice_zigzag(code);
                        }
                    }
                    __syncthreads();
                    rice_plan_sequence(pool_count,[&](uint32_t index){return symbols[index];},items,run_positions,
                        run_values,plan,warp_counts,thread);
                    __syncthreads();
                    if(thread==0)
                        total.rice_bit_num+=plan.mode_bits[plan.mode];
                    __syncthreads();
                }
            }
            __syncthreads();
            if(thread==0)
                arguments.totals[blockIdx.x]=total;
        }
    }

    // 几个数组依次放进同一块显存时，各自从第几个字节开始
    struct device_layout_c
    {
        uint64_t byte_num=0;

        uint64_t reserve(uint64_t size)
        {
            uint64_t begin=byte_num;
            byte_num=(byte_num+size+255)/256*256;
            return begin;
        }
    };

    struct gpu_slice_dag_trial_c::implementation_c
    {
        slice_dag_trial_arguments_c arguments;
        unique_ptr<device_buffer_c<char>> patch_memory;//各中心点的样本
        unique_ptr<device_buffer_c<char>> value_memory;//刚上传的几个slice，和各slice的样本点的值、标签
        uint32_t*new_slices=nullptr;//显存里，刚上传的是哪几个slice
        unique_ptr<device_buffer_c<char>> order_memory;//去掉重复的核心点以后的中心点，和码的顺序
        unique_ptr<device_buffer_c<char>> work_memory;//每次试压要用的各数组，不够大时重新分配
    };

    bool gpu_slice_dag_trial_c::supports(const gpu_spatial_preprocessor_c&preprocessor)
    {
        const auto&state=*preprocessor.implementation;
        return state.rice_workspace&&state.rice_workspace->eb_multipliers;
    }

    gpu_slice_dag_trial_c::gpu_slice_dag_trial_c(const gpu_spatial_preprocessor_c&preprocessor,
        const gpu_slice_dag_sample_c&sample,vector<slice_dag_patch_c>&patches,vector<uint32_t>&core_positions)
    {
        implementation=make_unique<implementation_c>();
        const auto&state=*preprocessor.implementation;
        slice_dag_trial_arguments_c&arguments=implementation->arguments;
        uint32_t structure_num=(uint32_t)state.point_offsets.size()-1,reference_num=state.input.reference_num;
        uint32_t maximum_point_num=0;
        vector<uint32_t> centers,point_nums,patch_begins(structure_num+1,0);
        for(const auto&center:sample.centers)
        {
            centers.push_back(center.first);
            centers.push_back(center.second);
            patch_begins[center.first+1]++;
        }
        partial_sum(patch_begins.begin(),patch_begins.end(),patch_begins.begin());
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
        {
            point_nums.push_back((uint32_t)(state.point_offsets[structure_id+1]-state.point_offsets[structure_id]));
            maximum_point_num=max(maximum_point_num,point_nums.back());
        }
        // 一个中心点最多有slice_dag_patch_target_num*(reference_num+1)个样本点
        uint64_t patch_num=sample.centers.size(),target_num=patch_num*slice_dag_patch_target_num;
        uint64_t sample_capacity=target_num*(reference_num+1);
        device_layout_c layout;
        uint64_t centers_begin=layout.reserve(centers.size()*sizeof(uint32_t));
        uint64_t point_nums_begin=layout.reserve(structure_num*sizeof(uint32_t));
        uint64_t patch_begins_begin=layout.reserve((structure_num+1)*sizeof(uint32_t));
        uint64_t level_counts_begin=layout.reserve(sample.active_level_counts?sample.point_num*sizeof(uint32_t):0);
        uint64_t limits_begin=layout.reserve(sample.height_limits.size()*sizeof(int64_t));
        uint64_t patches_begin=layout.reserve(patch_num*sizeof(slice_dag_patch_c));
        uint64_t counts_begin=layout.reserve(target_num);
        uint64_t ids_begin=layout.reserve(target_num*reference_num*sizeof(uint16_t));
        uint64_t weights_begin=layout.reserve(target_num*reference_num*sizeof(float));
        uint64_t multipliers_begin=layout.reserve(sample_capacity*sizeof(float));
        uint64_t inverse_begin=layout.reserve(sample_capacity*sizeof(float));
        uint64_t point_ids_begin=layout.reserve(sample_capacity*sizeof(uint32_t));
        uint64_t cores_begin=layout.reserve(patch_num*slice_dag_patch_core_num*sizeof(uint32_t));
        uint64_t sample_num_begin=layout.reserve(sizeof(uint32_t));
        uint64_t level_targets_begin=layout.reserve(target_num);
        uint64_t level_offsets_begin=layout.reserve(patch_num*(slice_dag_patch_target_num+1));
        implementation->patch_memory=make_unique<device_buffer_c<char>>(layout.byte_num);
        char*memory=implementation->patch_memory->data;
        auto upload=[&](uint64_t begin,const auto*source,uint64_t num)
        {
            if(num>0)
                copy_between_host_and_device(memory+begin,source,num*sizeof(*source),cudaMemcpyHostToDevice,
                    "cudaMemcpy上传");
        };
        upload(centers_begin,centers.data(),centers.size());
        upload(point_nums_begin,point_nums.data(),structure_num);
        upload(patch_begins_begin,patch_begins.data(),structure_num+1);
        upload(level_counts_begin,sample.active_level_counts,sample.active_level_counts?sample.point_num:0);
        upload(limits_begin,sample.height_limits.data(),sample.height_limits.size());
        slice_dag_patch_arguments_c patch_arguments;
        patch_arguments.dim=state.input.dim;
        patch_arguments.reference_num=reference_num;
        patch_arguments.maximum_point_num=maximum_point_num;
        patch_arguments.centers=(const uint32_t*)(memory+centers_begin);
        patch_arguments.point_offsets=state.device_point_offsets->data;
        patch_arguments.reference_offsets=state.device_reference_offsets->data;
        patch_arguments.multiplier_offsets=state.rice_workspace->multiplier_offsets->data;
        patch_arguments.point_coords=state.point_coords->data;
        patch_arguments.prediction_sequences=state.prediction_sequences->data;
        patch_arguments.prediction_references=state.reference_ids->data;
        patch_arguments.prediction_weights=state.weights->data;
        patch_arguments.partition_eb_multipliers=state.rice_workspace->eb_multipliers->data;
        patch_arguments.partition_inverse_multipliers=state.rice_workspace->inverse_eb_multipliers->data;
        patch_arguments.fallback_flags=state.fallback_flags->data;
        patch_arguments.patches=(slice_dag_patch_c*)(memory+patches_begin);
        patch_arguments.reference_counts=(uint8_t*)(memory+counts_begin);
        patch_arguments.reference_ids=(uint16_t*)(memory+ids_begin);
        patch_arguments.reference_weights=(float*)(memory+weights_begin);
        patch_arguments.eb_multipliers=(float*)(memory+multipliers_begin);
        patch_arguments.inverse_eb_multipliers=(float*)(memory+inverse_begin);
        patch_arguments.point_ids=(uint32_t*)(memory+point_ids_begin);
        patch_arguments.core_positions=(uint32_t*)(memory+cores_begin);
        patch_arguments.sample_num=(uint32_t*)(memory+sample_num_begin);
        patch_arguments.level_targets=(uint8_t*)(memory+level_targets_begin);
        patch_arguments.target_level_offsets=(uint8_t*)(memory+level_offsets_begin);
        auto start_time=gpu_timing_now();
        check_cuda(cudaMemset(patch_arguments.sample_num,0,sizeof(uint32_t)),"cudaMemset");
        uint32_t shared_byte_num=maximum_point_num*(sizeof(double)+sizeof(uint16_t))+
            slice_dag_patch_target_num*reference_num*sizeof(uint16_t);
        check_cuda(cudaFuncSetAttribute(slice_dag_patch_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)shared_byte_num),"cudaFuncSetAttribute");
        slice_dag_patch_kernel<<<(uint32_t)patch_num,rice_thread_num,shared_byte_num>>>(patch_arguments);
        check_cuda(cudaGetLastError(),"启动取样本块的kernel");
        check_cuda(cudaDeviceSynchronize(),"取样本块的kernel");
        kernel_time+=chrono::duration<double>(gpu_timing_now()-start_time).count();
        copy_between_host_and_device(&sample_point_num,patch_arguments.sample_num,sizeof(uint32_t),
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        patches.resize(patch_num);
        core_positions.resize(patch_num*slice_dag_patch_core_num);
        copy_between_host_and_device(patches.data(),patch_arguments.patches,patch_num*sizeof(slice_dag_patch_c),
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        copy_between_host_and_device(core_positions.data(),patch_arguments.core_positions,
            core_positions.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        uint64_t sample_value_num=(uint64_t)sample.slice_num*sample_point_num;
        device_layout_c value_layout;
        uint64_t values_begin=value_layout.reserve((uint64_t)sample.upload_slice_num*sample.point_num*sizeof(float));
        uint64_t new_slices_begin=value_layout.reserve(sample.upload_slice_num*sizeof(uint32_t));
        uint64_t sample_values_begin=value_layout.reserve(sample_value_num*sizeof(float));
        uint64_t sample_labels_begin=value_layout.reserve(sample.label_num==2?sample_value_num:0);
        implementation->value_memory=make_unique<device_buffer_c<char>>(value_layout.byte_num);
        char*value_memory=implementation->value_memory->data;
        arguments.patch_num=(uint32_t)patch_num;
        arguments.sample_num=sample_point_num;
        arguments.point_num=sample.point_num;
        arguments.structure_num=structure_num;
        arguments.pool_code_num=sample.pool_code_num;
        arguments.varying_fraction=sample.varying_fraction;
        arguments.references={reference_num,patch_arguments.reference_counts,patch_arguments.reference_ids,
            patch_arguments.reference_weights};
        arguments.eb_multipliers=patch_arguments.eb_multipliers;
        arguments.inverse_eb_multipliers=patch_arguments.inverse_eb_multipliers;
        arguments.structure_point_nums=(const uint32_t*)(memory+point_nums_begin);
        arguments.structure_patch_begins=(const uint32_t*)(memory+patch_begins_begin);
        arguments.point_ids=patch_arguments.point_ids;
        arguments.level_targets=patch_arguments.level_targets;
        arguments.target_level_offsets=patch_arguments.target_level_offsets;
        for(const slice_dag_patch_c&patch:patches)
            arguments.maximum_patch_point_num=max(arguments.maximum_patch_point_num,patch.point_num);
        arguments.values=(const float*)(value_memory+values_begin);
        implementation->new_slices=(uint32_t*)(value_memory+new_slices_begin);
        arguments.sample_values=(float*)(value_memory+sample_values_begin);
        arguments.sample_labels=(uint8_t*)(value_memory+sample_labels_begin);
        arguments.two_labels=sample.label_num==2;
        arguments.label_comparison=(uint8_t)sample.label_comparison;
        arguments.label_threshold=sample.label_threshold;
        if(sample.active_level_counts)
        {
            arguments.active_level_counts=(const uint32_t*)(memory+level_counts_begin);
            arguments.height_limits=(const int64_t*)(memory+limits_begin);
        }
    }

    void gpu_slice_dag_trial_c::set_code_order(const vector<slice_dag_patch_c>&patches,
        const vector<uint32_t>&code_order,const vector<uint32_t>&piece_offsets)
    {
        device_layout_c layout;
        uint64_t patches_begin=layout.reserve(patches.size()*sizeof(slice_dag_patch_c));
        uint64_t order_begin=layout.reserve(code_order.size()*sizeof(uint32_t));
        uint64_t pieces_begin=layout.reserve(piece_offsets.size()*sizeof(uint32_t));
        implementation->order_memory=make_unique<device_buffer_c<char>>(layout.byte_num);
        char*memory=implementation->order_memory->data;
        copy_between_host_and_device(memory+patches_begin,patches.data(),patches.size()*sizeof(slice_dag_patch_c),
            cudaMemcpyHostToDevice,"cudaMemcpy上传");
        copy_between_host_and_device(memory+order_begin,code_order.data(),code_order.size()*sizeof(uint32_t),
            cudaMemcpyHostToDevice,"cudaMemcpy上传");
        copy_between_host_and_device(memory+pieces_begin,piece_offsets.data(),piece_offsets.size()*sizeof(uint32_t),
            cudaMemcpyHostToDevice,"cudaMemcpy上传");
        slice_dag_trial_arguments_c&arguments=implementation->arguments;
        arguments.patches=(const slice_dag_patch_c*)(memory+patches_begin);
        arguments.code_order=(const uint32_t*)(memory+order_begin);
        arguments.piece_offsets=(const uint32_t*)(memory+pieces_begin);
        arguments.piece_num=(uint32_t)piece_offsets.size()-1;
    }

    gpu_slice_dag_trial_c::~gpu_slice_dag_trial_c()=default;

    void gpu_slice_dag_trial_c::take_samples(const vector<uint32_t>&slices,const vector<vector<float>>&values)
    {
        const slice_dag_trial_arguments_c&arguments=implementation->arguments;
        {
            gpu_transfer_scope_c transfer;
            for(size_t index=0;index<slices.size();index++)
                copy_between_host_and_device((float*)arguments.values+index*arguments.point_num,values[index].data(),
                    arguments.point_num*sizeof(float),cudaMemcpyHostToDevice,"cudaMemcpy上传");
            copy_between_host_and_device(implementation->new_slices,slices.data(),slices.size()*sizeof(uint32_t),
                cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        auto start_time=gpu_timing_now();
        uint64_t block_num=min<uint64_t>(4096,((uint64_t)slices.size()*arguments.sample_num+255)/256);
        slice_dag_gather_kernel<<<(uint32_t)block_num,256>>>(arguments,implementation->new_slices,
            (uint32_t)slices.size());
        check_cuda(cudaGetLastError(),"启动取样本点的kernel");
        check_cuda(cudaDeviceSynchronize(),"取样本点的kernel");
        kernel_time+=chrono::duration<double>(gpu_timing_now()-start_time).count();
    }

    void gpu_slice_dag_trial_c::run(const vector<gpu_slice_dag_plan_c>&plans)
    {
        slice_dag_trial_arguments_c arguments=implementation->arguments;
        vector<slice_dag_plan_arguments_c> plan_arguments;
        vector<slice_dag_trial_slice_c<float,float>> slices;
        vector<uint32_t> level_offsets;
        uint64_t work_num=0;
        uint32_t evaluated_num=0;
        for(const gpu_slice_dag_plan_c&plan:plans)
        {
            slice_dag_plan_arguments_c current;
            current.slice_begin=(uint32_t)slices.size();
            current.slice_num=(uint32_t)plan.slices->size();
            current.level_begin=(uint32_t)level_offsets.size();
            current.level_num=(uint32_t)plan.level_offsets->size()-1;
            current.evaluated_begin=evaluated_num;
            current.evaluated_num=plan.evaluated_num;
            current.work_begin=work_num;
            current.use_spatial_residual=plan.use_spatial_residual;
            plan_arguments.push_back(current);
            slices.insert(slices.end(),plan.slices->begin(),plan.slices->end());
            level_offsets.insert(level_offsets.end(),plan.level_offsets->begin(),plan.level_offsets->end());
            work_num+=(uint64_t)current.slice_num*arguments.sample_num;
            evaluated_num+=plan.evaluated_num;
        }
        device_layout_c layout;
        uint64_t result_num=(uint64_t)evaluated_num*arguments.patch_num;
        uint64_t plans_begin=layout.reserve(plan_arguments.size()*sizeof(plan_arguments[0]));
        uint64_t slices_begin=layout.reserve(slices.size()*sizeof(slices[0]));
        uint64_t levels_begin=layout.reserve(level_offsets.size()*sizeof(uint32_t));
        uint64_t reconstructed_begin=layout.reserve(work_num*sizeof(float));
        uint64_t codes_begin=layout.reserve(result_num*slice_dag_patch_core_num*sizeof(int32_t));
        uint64_t results_begin=layout.reserve(result_num*sizeof(slice_dag_patch_result_c));
        uint64_t totals_begin=layout.reserve(evaluated_num*sizeof(slice_dag_trial_total_c));
        unique_ptr<device_buffer_c<char>>&work_memory=implementation->work_memory;
        if(!work_memory||work_memory->size<layout.byte_num)
        {
            work_memory.reset();
            work_memory=make_unique<device_buffer_c<char>>(layout.byte_num);
        }
        char*work=work_memory->data;
        auto upload=[&](uint64_t begin,const auto&source)
        {
            copy_between_host_and_device(work+begin,source.data(),source.size()*sizeof(source[0]),
                cudaMemcpyHostToDevice,"cudaMemcpy上传");
        };
        upload(plans_begin,plan_arguments);
        upload(slices_begin,slices);
        upload(levels_begin,level_offsets);
        arguments.plans=(const slice_dag_plan_arguments_c*)(work+plans_begin);
        arguments.slices=(const slice_dag_trial_slice_c<float,float>*)(work+slices_begin);
        arguments.level_offsets=(const uint32_t*)(work+levels_begin);
        arguments.reconstructed=(float*)(work+reconstructed_begin);
        arguments.codes=(int32_t*)(work+codes_begin);
        arguments.results=(slice_dag_patch_result_c*)(work+results_begin);
        arguments.totals=(slice_dag_trial_total_c*)(work+totals_begin);
        slice_dag_trial_layout_c trial_layout(arguments.maximum_patch_point_num,arguments.references.reference_num);
        check_cuda(cudaFuncSetAttribute(slice_dag_trial_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)trial_layout.byte_num),"cudaFuncSetAttribute");
        slice_dag_total_layout_c total_layout(arguments.patch_num,arguments.piece_num,arguments.pool_code_num);
        check_cuda(cudaFuncSetAttribute(slice_dag_total_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)total_layout.byte_num),"cudaFuncSetAttribute");
        auto start_time=gpu_timing_now();
        uint32_t trial_block_num=(uint32_t)plans.size()*arguments.patch_num;
        slice_dag_trial_kernel<<<trial_block_num,slice_dag_trial_thread_num,trial_layout.byte_num>>>(arguments);
        check_cuda(cudaGetLastError(),"启动跨slice DAG试压kernel");
        slice_dag_total_kernel<<<evaluated_num,rice_thread_num,total_layout.byte_num>>>(arguments);
        check_cuda(cudaGetLastError(),"启动跨slice DAG汇总kernel");
        check_cuda(cudaDeviceSynchronize(),"跨slice DAG试压kernel");
        kernel_time+=chrono::duration<double>(gpu_timing_now()-start_time).count();
        vector<slice_dag_trial_total_c> totals(evaluated_num);
        copy_between_host_and_device(totals.data(),arguments.totals,evaluated_num*sizeof(totals[0]),
            cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        for(size_t plan_id=0;plan_id<plans.size();plan_id++)
            copy_n(totals.begin()+plan_arguments[plan_id].evaluated_begin,plans[plan_id].evaluated_num,
                plans[plan_id].totals);
    }
}
