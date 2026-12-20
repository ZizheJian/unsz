// 单slice空间预测的GPU预处理。先在GPU上逐层切分，得到partition和每个partition的kd树，切分规则和CPU上的build_partitions、block_tree_c相同。
// 生成预测序列和找参考点时，每个partition的点换成它自己的整数网格坐标（见canonical_math.hpp），每个点打包成一个32位整数放在共享内存里，RBF权重仍用原坐标。
// 多头反向构造：一个thread block处理一个partition，partition的kd树和反向构造的状态都放在共享内存里。点编号留在全局内存里，只在距离正好相等时和写输出时读。
// 每一步的计算和multi_head_reverse_construction.tpp一一对应。距离用canonical_math.hpp里两边共用的函数，编译时用-fmad=false不让编译器合并乘加，所以结果和CPU版本逐位相同。
// 线程分工：每个头一个warp（32个线程）。搜索时整个warp一起沿kd树往下走，到了叶节点每个线程算一个点的距离。打分时每个候选点用1个线程查缓存（每个点记最近的两个已压缩点）、用三角不等式确认，
// 确认不了的集中起来分给各个warp，一个warp一起搜一个。选点时各头的warp同时选出自己最好的候选点，没有和编号更小的头选中同一个点时同时标记，否则由0号线程按头的编号依次选。
// 反向构造之后可以接着在GPU上算RBF权重（每个预测位置一个线程），再把参考点编号换成预测顺序下标，最后通过锁页中转区直接写进调用者给的各partition数组。
// 量化之后还可以接着在GPU上做Huffman编码：GPU统计频次，CPU建树，GPU写码字，结果和CPU版本逐字节相同。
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
#include <numeric>
#include <stdexcept>
#include <string>

using namespace std;

namespace unsz
{
    namespace
    {
        constexpr uint32_t max_dim=4;
        constexpr uint32_t max_head_num=16;
        constexpr uint32_t max_query_num=16;//每个头的候选点和参考点都来自同一次搜索，最多搜索这么多个点
        constexpr uint32_t threads_per_head=32;//每个头一个warp
        constexpr unsigned full_warp_mask=0xffffffffu;
        constexpr uint32_t search_stack_capacity=64;

        enum gpu_reverse_construction_error_e:int
        {
            no_error=0,
            search_stack_overflow=1,
            tree_too_shallow=2,
            missing_start_point=3,
            reference_num_mismatch=4,
            no_selectable_candidate=5
        };

        const char*error_text(int error_code)
        {
            switch(error_code)
            {
                case search_stack_overflow:return "kd树搜索栈溢出";
                case tree_too_shallow:return "kd树层数不够，无法给每个头分配起点";
                case missing_start_point:return "起点所在的kd树节点里没有点";
                case reference_num_mismatch:return "参考点数量与标准布局不一致";
                case no_selectable_candidate:return "有头没有可选的候选点";
            }
            return "未知错误";
        }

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

        // 主机和GPU之间的拷贝，算作传输
        void copy_between_host_and_device(void*destination,const void*source,size_t byte_num,cudaMemcpyKind kind,const char*operation)
        {
            gpu_transfer_scope_c transfer;
            check_cuda(cudaMemcpy(destination,source,byte_num,kind),operation);
        }

        template<typename T>
        class device_buffer_c
        {
            public:
                T*data=nullptr;
                size_t size=0;

                device_buffer_c(size_t size)
                {
                    this->size=size;
                    if(size>0)
                        check_cuda(cudaMalloc(&data,size*sizeof(T)),"cudaMalloc");
                }
                ~device_buffer_c()
                {
                    if(data)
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
                    gpu_transfer_scope_c transfer;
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

        // 一个partition在共享内存里的布局，以4字节为单位，各数组依次排列
        struct shared_layout_c
        {
            uint32_t coords,block_bounds,block_children,block_ranges,valid_num,compressed_bits,cached_nearest,word_num;

            UNSZ_HOST_DEVICE shared_layout_c(uint32_t dim,uint32_t point_num,uint32_t block_num)
            {
                word_num=0;
                coords=word_num;
                word_num+=point_num;//每个点的网格坐标打包成一个32位整数
                block_bounds=word_num;
                word_num+=block_num*2*dim;
                block_children=word_num;
                word_num+=block_num*2;
                block_ranges=word_num;
                word_num+=block_num*2;
                valid_num=word_num;
                word_num+=block_num;
                compressed_bits=word_num;
                word_num+=(point_num+31)/32;
                cached_nearest=word_num;
                word_num+=point_num;
            }
        };

        struct kernel_arguments_c
        {
            uint32_t dim,head_num,candidate_num,reference_num;
            const uint64_t*point_offsets,*block_offsets,*reference_offsets;
            uint32_t grid_bits;
            const uint32_t*grid_coords;//按kd树顺序，每个点的网格坐标打包成一个32位整数
            const int*original_ids;
            const float*block_bounds;//网格坐标
            const int*block_children;
            const uint32_t*block_ranges;
            int*prediction_sequences;
            uint8_t*head_ids;
            int*reference_ids;
            int*error_codes;
            uint32_t*reverse_layers;//每个点的反向层号（见canonical_math.hpp），全局内存，按partition起点加kd树下标存放，开始时都是0
        };

        // 一个partition的数据，除了点编号都在共享内存里。点用partition内的kd树顺序下标表示，只有距离正好相等和输出时才换成点编号
        struct partition_view_c
        {
            uint32_t dim,point_num,block_num,grid_bits;
            uint32_t*grid_coords;//每个点的网格坐标打包成一个32位整数，第d维在第d*grid_bits位开始
            const int*original_ids;//全局内存里本partition的点编号，按kd树顺序
            float*block_bounds;//每个block dim个最小坐标、dim个最大坐标，都是网格坐标
            int*block_children;
            uint32_t*block_ranges;
            int*valid_num;//每个block里已压缩点的个数
            uint32_t*compressed_bits;//每个点是否是已压缩点
            // 每个点最近的两个已压缩点，kd树编号加1以后各占16位，低16位是最近的，0表示没有。已压缩点只会变少，所以第一个被标记以后，第二个如果还是已压缩点，就是现在最近的
            uint32_t*cached_nearest;
        };

        // 拆出一个点的网格坐标
        __device__ inline void grid_coord(const partition_view_c&view,int tree_id,float*coord)
        {
            uint32_t word=view.grid_coords[tree_id],mask=(1u<<view.grid_bits)-1;
            for(uint32_t d=0;d<view.dim;d++)
                coord[d]=(float)((word>>(d*view.grid_bits))&mask);
        }

        // 两个格点之间的距离平方，用整数算。结果不超过2^24，转成float是精确的，和先转float再算的结果相同
        __device__ inline float grid_squared_distance(const partition_view_c&view,uint32_t word1,uint32_t word2)
        {
            uint32_t mask=(1u<<view.grid_bits)-1;
            int sum=0;
            for(uint32_t d=0;d<view.dim;d++)
            {
                int difference=(int)((word1>>(d*view.grid_bits))&mask)-(int)((word2>>(d*view.grid_bits))&mask);
                sum+=difference*difference;
            }
            return (float)sum;
        }

        __device__ inline bool is_compressed(const partition_view_c&view,int tree_id)
        {
            return (view.compressed_bits[tree_id>>5]>>(tree_id&31))&1u;
        }

        __device__ inline float squared_distance(const float*coord1,const float*coord2,uint32_t dim){return canonical_squared_distance(coord1,coord2,dim);}
        __device__ inline float squared_distance_to_block(const float*coord,const float*min_coord,const float*max_coord,uint32_t dim){return canonical_squared_distance_to_block(coord,min_coord,max_coord,dim);}

        // 按(距离平方,点编号)比较两个点。点编号在全局内存里，只有距离正好相等时才读
        __device__ inline bool nearest_less(const partition_view_c&view,float dist1,int tree_id1,float dist2,int tree_id2)
        {
            if(dist1!=dist2)
                return dist1<dist2;
            return view.original_ids[tree_id1]<view.original_ids[tree_id2];
        }

        // 和find_canonical_nearest相同：从start_block_id这棵子树里找离query_coord最近的nearest_num个已压缩点，结果按(距离平方,点编号)从小到大排列
        __device__ uint32_t find_nearest(const partition_view_c&view,uint32_t nearest_num,int start_block_id,const float*query_coord,float*result_distances,int*result_ids,int&error_code)
        {
            uint32_t result_num=0;
            if(nearest_num==0)
                return 0;
            uint32_t dim=view.dim;
            auto block_distance=[&](int block_id){return squared_distance_to_block(query_coord,view.block_bounds+block_id*2*dim,view.block_bounds+block_id*2*dim+dim,dim);};
            int block_stack[search_stack_capacity];
            uint32_t stack_size=0;
            block_stack[stack_size++]=start_block_id;
            while(stack_size>0)
            {
                int block_id=block_stack[--stack_size];
                if(view.valid_num[block_id]==0)
                    continue;
                if(result_num==nearest_num&&block_distance(block_id)>result_distances[result_num-1])
                    continue;
                int left_child_id=view.block_children[2*block_id],right_child_id=view.block_children[2*block_id+1];
                if(left_child_id==-1&&right_child_id==-1)
                {
                    for(uint32_t tree_id=view.block_ranges[2*block_id];tree_id<view.block_ranges[2*block_id+1];tree_id++)
                    {
                        if(!is_compressed(view,tree_id))
                            continue;
                        float point[max_dim];
                        grid_coord(view,tree_id,point);
                        float dist=squared_distance(query_coord,point,dim);
                        if(result_num==nearest_num)
                        {
                            if(!nearest_less(view,dist,tree_id,result_distances[result_num-1],result_ids[result_num-1]))
                                continue;
                            result_num--;
                        }
                        uint32_t position=result_num;
                        while(position>0&&nearest_less(view,dist,tree_id,result_distances[position-1],result_ids[position-1]))
                        {
                            result_distances[position]=result_distances[position-1];
                            result_ids[position]=result_ids[position-1];
                            position--;
                        }
                        result_distances[position]=dist;
                        result_ids[position]=tree_id;
                        result_num++;
                    }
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
                    error_code=search_stack_overflow;
                    return result_num;
                }
                if(far_child_id!=-1)
                    block_stack[stack_size++]=far_child_id;
                if(near_child_id!=-1)
                    block_stack[stack_size++]=near_child_id;
            }
            return result_num;
        }

        // 一个warp一起搜索，找到的点和顺序都和find_nearest相同。32个线程一起沿kd树往下走，走法相同。到了叶节点，每个线程算一个点的距离，用__ballot_sync找出比当前第nearest_num名近的点，再一个一个插进名单。
        // 名单放在寄存器里，返回时第j名在j号线程的list_dist和list_id里
        __device__ uint32_t find_nearest_warp(const partition_view_c&view,uint32_t nearest_num,const float*query_coord,uint32_t query_word,float&list_dist,int&list_id,int&error_code)
        {
            uint32_t lane=threadIdx.x&31,result_num=0;
            list_dist=INFINITY;
            list_id=-1;
            if(nearest_num==0)
                return 0;
            uint32_t dim=view.dim;
            float kth_dist=INFINITY;
            int kth_id=-1;
            auto block_distance=[&](int block_id){return squared_distance_to_block(query_coord,view.block_bounds+block_id*2*dim,view.block_bounds+block_id*2*dim+dim,dim);};
            // 子节点的包围盒距离在压栈时算一次，和节点编号一起存在栈里。出栈时第nearest_num名可能已经变近，再比一次
            int block_stack[search_stack_capacity];
            float distance_stack[search_stack_capacity];
            uint32_t stack_size=1;
            block_stack[0]=0;
            distance_stack[0]=0;//根节点出栈时名单还是空的，用不到距离
            while(stack_size>0)
            {
                stack_size--;
                int block_id=block_stack[stack_size];
                if(result_num==nearest_num&&distance_stack[stack_size]>kth_dist)
                    continue;
                int left_child_id=view.block_children[2*block_id],right_child_id=view.block_children[2*block_id+1];
                if(left_child_id==-1&&right_child_id==-1)
                {
                    uint32_t range_end=view.block_ranges[2*block_id+1];
                    for(uint32_t range_begin=view.block_ranges[2*block_id];range_begin<range_end;range_begin+=32)
                    {
                        int tree_id=range_begin+lane;
                        bool valid=(uint32_t)tree_id<range_end&&is_compressed(view,tree_id);
                        float dist=valid?grid_squared_distance(view,query_word,view.grid_coords[tree_id]):INFINITY;
                        bool better=valid&&(result_num<nearest_num||nearest_less(view,dist,tree_id,kth_dist,kth_id));
                        uint32_t better_mask=__ballot_sync(full_warp_mask,better);
                        while(better_mask!=0)
                        {
                            int source_lane=__ffs(better_mask)-1;
                            better_mask&=better_mask-1;
                            float candidate_dist=__shfl_sync(full_warp_mask,dist,source_lane);
                            int candidate_id=__shfl_sync(full_warp_mask,tree_id,source_lane);
                            // 名单里比它近的点数就是它的名次，名次及以后的往后挪一位
                            bool ahead=lane<result_num&&nearest_less(view,list_dist,list_id,candidate_dist,candidate_id);
                            uint32_t rank=__popc(__ballot_sync(full_warp_mask,ahead));
                            if(rank>=nearest_num)
                                continue;
                            float shifted_dist=__shfl_up_sync(full_warp_mask,list_dist,1);
                            int shifted_id=__shfl_up_sync(full_warp_mask,list_id,1);
                            if(lane==rank)
                            {
                                list_dist=candidate_dist;
                                list_id=candidate_id;
                            }
                            else if(lane>rank)
                            {
                                list_dist=shifted_dist;
                                list_id=shifted_id;
                            }
                            result_num=min(result_num+1,nearest_num);
                        }
                        if(result_num==nearest_num)
                        {
                            kth_dist=__shfl_sync(full_warp_mask,list_dist,nearest_num-1);
                            kth_id=__shfl_sync(full_warp_mask,list_id,nearest_num-1);
                        }
                    }
                    continue;
                }
                // 没有已压缩点的子节点，以及名单已满时包围盒比第nearest_num名远的子节点，都不压栈。第nearest_num名只会变近，这些子节点出栈时也会被跳过
                auto usable_child=[&](int child_id,float&distance)
                {
                    if(child_id==-1||view.valid_num[child_id]==0)
                        return -1;
                    distance=block_distance(child_id);
                    return result_num==nearest_num&&distance>kth_dist?-1:child_id;
                };
                float near_distance=0,far_distance=0;
                int near_child_id=usable_child(left_child_id,near_distance),far_child_id=usable_child(right_child_id,far_distance);
                // 先压远的子节点，再压近的，近的先出栈
                if(near_child_id!=-1&&far_child_id!=-1&&near_distance>far_distance)
                {
                    int swapped_id=near_child_id;
                    near_child_id=far_child_id;
                    far_child_id=swapped_id;
                    float swapped_distance=near_distance;
                    near_distance=far_distance;
                    far_distance=swapped_distance;
                }
                if(stack_size+2>search_stack_capacity)
                {
                    error_code=search_stack_overflow;
                    break;
                }
                if(far_child_id!=-1)
                {
                    block_stack[stack_size]=far_child_id;
                    distance_stack[stack_size++]=far_distance;
                }
                if(near_child_id!=-1)
                {
                    block_stack[stack_size]=near_child_id;
                    distance_stack[stack_size++]=near_distance;
                }
            }
            return result_num;
        }

        // 把一个点标记为未压缩：从根节点往下走到它所在的叶节点，路上每个block的已压缩点数减1。几个头可能同时标记，所以用原子操作
        __device__ void mark_uncompressed(partition_view_c&view,int tree_id)
        {
            atomicAnd(&view.compressed_bits[tree_id>>5],~(1u<<(tree_id&31)));
            int block_id=0;
            while(true)
            {
                atomicSub(&view.valid_num[block_id],1);
                int left_child_id=view.block_children[2*block_id],right_child_id=view.block_children[2*block_id+1];
                if(left_child_id==-1&&right_child_id==-1)
                    return;
                block_id=left_child_id!=-1&&(uint32_t)tree_id<view.block_ranges[2*left_child_id+1]?left_child_id:right_child_id;
            }
        }

        // 按每个block最多max_thread_num个线程、每个SM至少放4个block来限制每个线程的寄存器数，见主机端选kernel处的说明
        template<uint32_t max_thread_num>
        __global__ void __launch_bounds__(max_thread_num,4) multi_head_reverse_construction_kernel(kernel_arguments_c arguments)
        {
            extern __shared__ uint32_t shared_words[];
            __shared__ float group_distances[max_head_num][max_query_num];
            __shared__ int group_ids[max_head_num][max_query_num];
            __shared__ float candidate_scores[max_head_num][max_query_num];
            __shared__ uint32_t group_sizes[max_head_num];
            __shared__ int current_targets[max_head_num];
            __shared__ uint32_t current_positions[max_head_num];
            __shared__ uint32_t compressed_num,head_num;
            __shared__ uint32_t search_masks[max_head_num];//打分时每个头要搜的候选点
            uint32_t partition_id=blockIdx.x,thread_id=threadIdx.x,thread_num=blockDim.x;
            uint32_t dim=arguments.dim,reference_num=arguments.reference_num,candidate_num=arguments.candidate_num;
            uint32_t query_num=max(candidate_num,reference_num);
            uint64_t point_begin=arguments.point_offsets[partition_id],block_begin=arguments.block_offsets[partition_id];
            uint64_t reference_begin=arguments.reference_offsets[partition_id];
            partition_view_c view;
            view.dim=dim;
            view.point_num=arguments.point_offsets[partition_id+1]-point_begin;
            view.block_num=arguments.block_offsets[partition_id+1]-block_begin;
            shared_layout_c layout(dim,view.point_num,view.block_num);
            view.grid_bits=arguments.grid_bits;
            view.grid_coords=shared_words+layout.coords;
            view.original_ids=arguments.original_ids+point_begin;
            view.block_bounds=(float*)(shared_words+layout.block_bounds);
            view.block_children=(int*)(shared_words+layout.block_children);
            view.block_ranges=shared_words+layout.block_ranges;
            view.valid_num=(int*)(shared_words+layout.valid_num);
            view.compressed_bits=shared_words+layout.compressed_bits;
            view.cached_nearest=shared_words+layout.cached_nearest;
            // 载入kd树，开始时所有点都是已压缩点
            for(uint32_t index=thread_id;index<view.point_num;index+=thread_num)
                view.grid_coords[index]=arguments.grid_coords[point_begin+index];
            for(uint32_t index=thread_id;index<view.point_num;index+=thread_num)
                view.cached_nearest[index]=0;
            for(uint32_t index=thread_id;index<max_head_num;index+=thread_num)
                search_masks[index]=0;
            for(uint32_t index=thread_id;index<view.block_num*2*dim;index+=thread_num)
                view.block_bounds[index]=arguments.block_bounds[block_begin*2*dim+index];
            for(uint32_t index=thread_id;index<view.block_num*2;index+=thread_num)
            {
                view.block_children[index]=arguments.block_children[block_begin*2+index];
                view.block_ranges[index]=arguments.block_ranges[block_begin*2+index];
            }
            for(uint32_t block_id=thread_id;block_id<view.block_num;block_id+=thread_num)
                view.valid_num[block_id]=arguments.block_ranges[(block_begin+block_id)*2+1]-arguments.block_ranges[(block_begin+block_id)*2];
            for(uint32_t word_id=thread_id;word_id<(view.point_num+31)/32;word_id+=thread_num)
            {
                uint32_t bit_num=min(32u,view.point_num-word_id*32);
                view.compressed_bits[word_id]=bit_num==32?0xffffffffu:(1u<<bit_num)-1;
            }
            int error_code=no_error;
            auto mark=[&](uint32_t head_id,int tree_id)
            {
                uint32_t position=compressed_num-1;
                arguments.prediction_sequences[point_begin+position]=view.original_ids[tree_id];
                arguments.head_ids[point_begin+position]=head_id;
                mark_uncompressed(view,tree_id);
                compressed_num--;
                current_targets[head_id]=tree_id;
                current_positions[head_id]=position;
            };
            __syncthreads();
            // 起点：kd树第log2(H)层的H个节点，每个头取对应节点里离节点包围盒中心最近的点
            if(thread_id==0)
            {
                compressed_num=view.point_num;
                head_num=arguments.head_num;
                if(head_num>1&&view.point_num<head_num+query_num)
                    head_num=1;
                int start_block_ids[max_head_num];
                uint32_t start_block_num=1;
                start_block_ids[0]=0;
                while(start_block_num<head_num&&error_code==no_error)
                {
                    // 从后往前原地展开成[左0,右0,左1,右1,...]
                    for(int index=start_block_num-1;index>=0;index--)
                    {
                        int block_id=start_block_ids[index];
                        int left_child_id=view.block_children[2*block_id],right_child_id=view.block_children[2*block_id+1];
                        if(left_child_id==-1||right_child_id==-1)
                        {
                            error_code=tree_too_shallow;
                            break;
                        }
                        start_block_ids[2*index]=left_child_id;
                        start_block_ids[2*index+1]=right_child_id;
                    }
                    start_block_num*=2;
                }
                for(uint32_t head_id=0;head_id<head_num&&error_code==no_error;head_id++)
                {
                    int block_id=start_block_ids[head_id];
                    float center_coord[max_dim];
                    for(uint32_t d=0;d<dim;d++)
                        center_coord[d]=__fdiv_rn(__fadd_rn(view.block_bounds[block_id*2*dim+d],view.block_bounds[block_id*2*dim+dim+d]),2.0f);
                    float nearest_distance;
                    int nearest_id;
                    if(find_nearest(view,1,block_id,center_coord,&nearest_distance,&nearest_id,error_code)==0)
                    {
                        if(error_code==no_error)
                            error_code=missing_start_point;
                        break;
                    }
                    mark(head_id,nearest_id);
                }
                if(error_code!=no_error)
                    arguments.error_codes[partition_id]=error_code;
            }
            if(__syncthreads_or(error_code!=no_error))
                return;
            uint32_t active_head_num=head_num;
            uint32_t head_id=thread_id/threads_per_head,candidate_index=thread_id%threads_per_head;
            while(true)
            {
                // 1. 搜索：每个头从当前预测目标出发，搜索最近的已压缩点，最近的reference_num个是当前预测目标的参考点。每个头的warp一起搜索，再由它的0号线程写出参考点
                if(head_id<active_head_num)
                {
                    float target_coord[max_dim];
                    grid_coord(view,current_targets[head_id],target_coord);
                    float found_distance;
                    int found_id;
                    uint32_t found_num=find_nearest_warp(view,min(query_num,compressed_num),target_coord,view.grid_coords[current_targets[head_id]],found_distance,found_id,error_code);
                    if(candidate_index<found_num)
                    {
                        group_distances[head_id][candidate_index]=found_distance;
                        group_ids[head_id][candidate_index]=found_id;
                    }
                    __syncwarp();
                    if(candidate_index==0)
                    {
                        uint32_t keep_num=min(reference_num,found_num);
                        uint32_t position=current_positions[head_id];
                        if(min(position,reference_num)!=keep_num)
                        {
                            if(error_code==no_error)
                                error_code=reference_num_mismatch;
                        }
                        else
                        {
                            uint64_t reference_offset=reference_begin+standard_reference_offset(position,reference_num);
                            // 参考点的反向层号至少是当前预测目标的层号加1。不同头的参考点可能相同，用atomicMax，结果和CPU按头依次更新相同
                            uint32_t reference_layer=min(__ldcg(&arguments.reverse_layers[point_begin+current_targets[head_id]])+1u,255u);
                            for(uint32_t reference_index=0;reference_index<keep_num;reference_index++)
                            {
                                arguments.reference_ids[reference_offset+reference_index]=view.original_ids[group_ids[head_id][reference_index]];
                                atomicMax(&arguments.reverse_layers[point_begin+group_ids[head_id][reference_index]],reference_layer);
                            }
                        }
                        group_sizes[head_id]=min(found_num,candidate_num);
                        if(error_code!=no_error)
                            arguments.error_codes[partition_id]=error_code;
                    }
                }
                if(__syncthreads_or(error_code!=no_error)||compressed_num==0)
                    break;
                if(active_head_num>1&&compressed_num<active_head_num+reference_num)
                    active_head_num=1;
                // 2. 打分：求每个候选点到最近的另一个已压缩点的距离。缓存只读上一步结束时的内容，同一步里各头算出的距离相同，所以和CPU版本按头依次读写缓存的结果一样。
                // 每个候选点一个线程，先查缓存，再用三角不等式确认；都不行的记在这个头的掩码里，等所有线程查完以后，平均分给各个warp，一个warp一起搜一个
                bool writes_cache=false;
                int candidate_id=-1;
                uint32_t new_cache=0;
                if(head_id<active_head_num&&candidate_index<group_sizes[head_id])
                {
                    const float*distances=group_distances[head_id];
                    const int*ids=group_ids[head_id];
                    uint32_t group_size=group_sizes[head_id];
                    candidate_id=ids[candidate_index];
                    uint32_t cached=view.cached_nearest[candidate_id];
                    int cached_first=(int)(cached&0xffffu)-1,cached_second=(int)(cached>>16)-1;
                    int cached_id=cached_first>=0&&is_compressed(view,cached_first)?cached_first:(cached_second>=0&&is_compressed(view,cached_second)?cached_second:-1);
                    if(cached_id>=0)
                    {
                        //缓存只存点，距离按当初的算法重算，结果逐位相同
                        candidate_scores[head_id][candidate_index]=grid_squared_distance(view,view.grid_coords[candidate_id],view.grid_coords[cached_id]);
                    }
                    else
                    {
                        // 三角不等式：搜索结果以外的已压缩点到候选点的距离不小于R-r，搜索结果里离候选点最近的点比它近时，就是候选点最近的已压缩点。第二近的点也比它近时一起记进缓存
                        bool certified=false;
                        if(group_size>1)
                        {
                            float guaranteed_radius=__fmul_rn(__fsub_rn(sqrtf(distances[group_size-1]),sqrtf(distances[candidate_index])),0.999f);
                            if(group_size==compressed_num)
                                guaranteed_radius=INFINITY;
                            if(guaranteed_radius>0)
                            {
                                float nearest_distance=INFINITY,second_distance=INFINITY;
                                int nearest_id=-1,second_id=-1;
                                for(uint32_t peer_index=0;peer_index<group_size;peer_index++)
                                {
                                    int peer_id=ids[peer_index];
                                    if(peer_id==candidate_id)
                                        continue;
                                    float dist=grid_squared_distance(view,view.grid_coords[candidate_id],view.grid_coords[peer_id]);
                                    if(nearest_id<0||nearest_less(view,dist,peer_id,nearest_distance,nearest_id))
                                    {
                                        second_distance=nearest_distance;
                                        second_id=nearest_id;
                                        nearest_distance=dist;
                                        nearest_id=peer_id;
                                    }
                                    else if(second_id<0||nearest_less(view,dist,peer_id,second_distance,second_id))
                                    {
                                        second_distance=dist;
                                        second_id=peer_id;
                                    }
                                }
                                float guaranteed_squared_radius=__fmul_rn(guaranteed_radius,guaranteed_radius);
                                certified=nearest_id>=0&&nearest_distance<guaranteed_squared_radius;
                                if(certified)
                                {
                                    candidate_scores[head_id][candidate_index]=nearest_distance;
                                    writes_cache=true;
                                    new_cache=(uint32_t)(nearest_id+1)|(second_id>=0&&second_distance<guaranteed_squared_radius?(uint32_t)(second_id+1)<<16:0u);
                                }
                            }
                        }
                        if(!certified)
                            atomicOr(&search_masks[head_id],1u<<candidate_index);
                    }
                }
                __syncthreads();
                // 要搜的候选点按头、按候选点编号依次编号，第k个由第k%warp数个warp搜：搜最近的3个已压缩点，其中一个通常是候选点自己
                uint32_t warp_id=thread_id/32,warp_num=thread_num/32,search_index=0;
                for(uint32_t search_head_id=0;search_head_id<active_head_num;search_head_id++)
                    for(uint32_t mask=search_masks[search_head_id];mask!=0;mask&=mask-1,search_index++)
                    {
                        if(search_index%warp_num!=warp_id)
                            continue;
                        uint32_t search_candidate_index=__ffs(mask)-1;
                        int search_id=group_ids[search_head_id][search_candidate_index];
                        float search_coord[max_dim];
                        grid_coord(view,search_id,search_coord);
                        float found_distance;
                        int found_id;
                        uint32_t found_num=find_nearest_warp(view,min(3u,compressed_num),search_coord,view.grid_coords[search_id],found_distance,found_id,error_code);
                        // 前两个不是候选点自己的点就是最近和第二近的
                        bool other=candidate_index<found_num&&found_id!=search_id;
                        uint32_t other_mask=__ballot_sync(full_warp_mask,other);
                        int first_lane=other_mask?__ffs(other_mask)-1:-1;
                        uint32_t rest_mask=other_mask&(other_mask-1);
                        int second_lane=rest_mask?__ffs(rest_mask)-1:-1;
                        float nearest_distance=__shfl_sync(full_warp_mask,found_distance,first_lane<0?0:first_lane);
                        int nearest_id=__shfl_sync(full_warp_mask,found_id,first_lane<0?0:first_lane);
                        int second_id=__shfl_sync(full_warp_mask,found_id,second_lane<0?0:second_lane);
                        if(candidate_index==0)
                        {
                            candidate_scores[search_head_id][search_candidate_index]=first_lane<0?INFINITY:nearest_distance;
                            // 这一步里各线程查缓存都在上面的同步之前，现在写不影响这一步的结果
                            view.cached_nearest[search_id]=first_lane<0?0u:((uint32_t)(nearest_id+1)|(second_lane<0?0u:(uint32_t)(second_id+1)<<16));
                        }
                    }
                if(error_code!=no_error)
                    arguments.error_codes[partition_id]=error_code;
                if(__syncthreads_or(error_code!=no_error))
                    break;
                if(writes_cache)
                    view.cached_nearest[candidate_id]=new_cache;
                if(thread_id<active_head_num)
                    search_masks[thread_id]=0;
                // 3. 选点：先比反向层号，再比乘了随机数的分数（见canonical_math.hpp），再比原分数，一样时离当前预测目标近的优先，再一样时点编号小的优先。
                // 按头的编号依次选，选中后立即标记为未压缩，后面的头就会跳过它。层号用__ldcg从L2读，不读L1里可能过时的副本
                // 先让每个头的warp同时选出自己最好的候选点，再检查有没有编号更小的头选了同一个点：都不同时，按顺序选的结果也是这样，各头同时标记；
                // 有相同的，或者有头没有可选的点时，由0号线程按头的编号依次重选
                auto better_candidate=[&](uint32_t select_head_id,uint32_t index,uint32_t best_index)
                {
                    const float*scores=candidate_scores[select_head_id],*distances=group_distances[select_head_id];
                    const int*ids=group_ids[select_head_id];
                    uint32_t layer_key=reverse_construction_layer_key((uint8_t)__ldcg(&arguments.reverse_layers[point_begin+ids[index]]));
                    uint32_t best_layer_key=reverse_construction_layer_key((uint8_t)__ldcg(&arguments.reverse_layers[point_begin+ids[best_index]]));
                    if(layer_key!=best_layer_key)
                        return layer_key<best_layer_key;
                    uint64_t score=reverse_construction_score((double)scores[index],view.original_ids[ids[index]]);
                    uint64_t best_score=reverse_construction_score((double)scores[best_index],view.original_ids[ids[best_index]]);
                    if(score!=best_score)
                        return score<best_score;
                    if(scores[index]!=scores[best_index])
                        return scores[index]<scores[best_index];
                    if(distances[index]!=distances[best_index])
                        return distances[index]<distances[best_index];
                    return view.original_ids[ids[index]]<view.original_ids[ids[best_index]];
                };
                if(head_id<active_head_num)
                {
                    bool best_valid=candidate_index<group_sizes[head_id]&&is_compressed(view,group_ids[head_id][candidate_index]);
                    uint32_t best_index=candidate_index;
                    for(uint32_t offset=16;offset>0;offset/=2)
                    {
                        uint32_t other_index=__shfl_down_sync(full_warp_mask,best_index,offset);
                        bool other_valid=__shfl_down_sync(full_warp_mask,best_valid,offset);
                        if(other_valid&&(!best_valid||better_candidate(head_id,other_index,best_index)))
                        {
                            best_index=other_index;
                            best_valid=true;
                        }
                    }
                    if(candidate_index==0)
                        current_targets[head_id]=best_valid?group_ids[head_id][best_index]:-1;
                }
                uint32_t step_compressed_num=compressed_num;
                __syncthreads();
                bool conflict=false;
                if(thread_id<active_head_num)
                {
                    conflict=current_targets[thread_id]<0;
                    for(uint32_t lower_head_id=0;lower_head_id<thread_id&&!conflict;lower_head_id++)
                        conflict=current_targets[lower_head_id]==current_targets[thread_id];
                }
                if(!__syncthreads_or(conflict))
                {
                    if(thread_id<active_head_num)
                    {
                        uint32_t position=step_compressed_num-1-thread_id;
                        int tree_id=current_targets[thread_id];
                        arguments.prediction_sequences[point_begin+position]=view.original_ids[tree_id];
                        arguments.head_ids[point_begin+position]=thread_id;
                        mark_uncompressed(view,tree_id);
                        current_positions[thread_id]=position;
                    }
                    if(thread_id==0)
                        compressed_num=step_compressed_num-active_head_num;
                }
                else if(thread_id==0)
                    for(uint32_t select_head_id=0;select_head_id<active_head_num;select_head_id++)
                    {
                        const int*ids=group_ids[select_head_id];
                        int best_index=-1;
                        for(uint32_t index=0;index<group_sizes[select_head_id];index++)
                            if(is_compressed(view,ids[index])&&(best_index<0||better_candidate(select_head_id,index,best_index)))
                                best_index=index;
                        if(best_index<0)
                        {
                            error_code=no_selectable_candidate;
                            arguments.error_codes[partition_id]=error_code;
                            break;
                        }
                        mark(select_head_id,ids[best_index]);
                    }
                if(__syncthreads_or(error_code!=no_error))
                    break;
            }
        }
    }

    namespace
    {
        struct rbf_arguments_c
        {
            uint32_t dim,reference_num,partition_num;
            uint64_t total_point_num;
            float squared_shape,nugget,tiny;
            const uint64_t*point_offsets,*reference_offsets;
            const float*point_coords;
            const int*prediction_sequences,*reference_ids;
            float*weights;
            uint8_t*fallback_flags;
        };

        __device__ inline float evaluate_rbf_kernel(float normalized_squared_distance,float squared_shape)
        {
            float scaled_squared_distance=squared_shape*normalized_squared_distance;
            float scaled_distance=sqrtf(scaled_squared_distance);
            return canonical_expf(-scaled_distance);
        }

        // 每个预测位置一个线程，计算和prediction_weights.tpp里generate_batched_rbf_weights对一个lane做的完全相同，每一步的运算顺序也相同，所以权重逐位相同。
        // 矩阵只用到下三角和对角线。fixed_reference_num不为0时参考点数在编译时确定，循环可以完全展开，矩阵放在寄存器里
        template<uint32_t fixed_reference_num>
        __global__ void rbf_weight_kernel(rbf_arguments_c arguments)
        {
            constexpr uint32_t capacity=fixed_reference_num?fixed_reference_num:max_query_num;
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position>=arguments.total_point_num)
                return;
            const uint32_t reference_num=fixed_reference_num?fixed_reference_num:arguments.reference_num,dim=arguments.dim;
            uint32_t low=0,high=arguments.partition_num;
            while(high-low>1)
            {
                uint32_t middle=(low+high)/2;
                if(arguments.point_offsets[middle]<=position)
                    low=middle;
                else
                    high=middle;
            }
            uint64_t prediction_index=position-arguments.point_offsets[low];
            uint64_t reference_begin=arguments.reference_offsets[low]+standard_reference_offset(prediction_index,reference_num);
            float*weights=arguments.weights+reference_begin;
            // 预测序列最前面的点参考点不足reference_num个，权重全给最近的参考点
            if(prediction_index<reference_num)
            {
                for(uint32_t row=0;row<prediction_index;row++)
                    weights[row]=row==0?1.0f:0.0f;
                arguments.fallback_flags[position]=1;
                return;
            }
            const int*reference_ids=arguments.reference_ids+reference_begin;
            const float*target_coord=arguments.point_coords+(uint64_t)arguments.prediction_sequences[position]*dim;
            auto coord_of=[&](uint32_t row){return arguments.point_coords+(uint64_t)reference_ids[row]*dim;};
            // 第1步：目标到各参考点的平方距离和归一化系数h。和某个参考点重合时直接复制它
            float target_squared_distance[capacity];
            float distance_sum=0;
            #pragma unroll
            for(uint32_t row=0;row<capacity;row++)
            {
                if(row>=reference_num)
                    break;
                float squared_distance=canonical_squared_distance(coord_of(row),target_coord,dim);
                target_squared_distance[row]=squared_distance;
                distance_sum+=squared_distance;
                if(squared_distance==0)
                {
                    for(uint32_t index=0;index<reference_num;index++)
                        weights[index]=index==row?1.0f:0.0f;
                    arguments.fallback_flags[position]=0;
                    return;
                }
            }
            float distance_normalizer=distance_sum/(float)reference_num;
            bool valid=distance_normalizer>0&&isfinite(distance_normalizer);
            // 第2步：对称矩阵A存在下三角matrix[行][列]（行>=列），右端向量k
            float matrix[capacity][capacity],target_kernel[capacity];
            #pragma unroll
            for(uint32_t row=0;row<capacity;row++)
            {
                if(row>=reference_num)
                    break;
                #pragma unroll
                for(uint32_t column=0;column<capacity;column++)
                {
                    if(column<row||column>=reference_num)
                        continue;
                    float squared_distance=canonical_squared_distance(coord_of(row),coord_of(column),dim);
                    matrix[column][row]=valid?evaluate_rbf_kernel(squared_distance/distance_normalizer,arguments.squared_shape):(row==column?1.0f:0.0f);
                }
                matrix[row][row]+=arguments.nugget;
                target_kernel[row]=valid?evaluate_rbf_kernel(target_squared_distance[row]/distance_normalizer,arguments.squared_shape):0.0f;
            }
            // 第3步：LDLᵀ分解，对角线存D，下三角存L
            #pragma unroll
            for(uint32_t row=0;row<capacity;row++)
            {
                if(row>=reference_num)
                    break;
                float work_value=matrix[row][row];
                #pragma unroll
                for(uint32_t column=0;column<row;column++)
                    work_value-=matrix[row][column]*matrix[row][column]*matrix[column][column];
                if(!(work_value>arguments.tiny)||!isfinite(work_value))
                    valid=false;
                matrix[row][row]=valid?work_value:1.0f;
                #pragma unroll
                for(uint32_t next_row=row+1;next_row<capacity;next_row++)
                {
                    if(next_row>=reference_num)
                        break;
                    float next_value=matrix[next_row][row];
                    #pragma unroll
                    for(uint32_t column=0;column<row;column++)
                        next_value-=matrix[next_row][column]*matrix[row][column]*matrix[column][column];
                    matrix[next_row][row]=valid?next_value/matrix[row][row]:0.0f;
                }
            }
            // 第4步：同时解A u=k和A v=1，前代、除以D、回代
            float target_solution[capacity],constant_solution[capacity];
            #pragma unroll
            for(uint32_t row=0;row<capacity;row++)
            {
                if(row>=reference_num)
                    break;
                target_solution[row]=target_kernel[row];
                constant_solution[row]=1;
                #pragma unroll
                for(uint32_t column=0;column<row;column++)
                {
                    target_solution[row]-=matrix[row][column]*target_solution[column];
                    constant_solution[row]-=matrix[row][column]*constant_solution[column];
                }
            }
            #pragma unroll
            for(uint32_t row=0;row<capacity;row++)
            {
                if(row>=reference_num)
                    break;
                target_solution[row]/=matrix[row][row];
                constant_solution[row]/=matrix[row][row];
            }
            #pragma unroll
            for(uint32_t reverse_row=capacity;reverse_row>0;reverse_row--)
            {
                uint32_t row=reverse_row-1;
                if(row>=reference_num)
                    continue;
                #pragma unroll
                for(uint32_t next_row=row+1;next_row<capacity;next_row++)
                {
                    if(next_row>=reference_num)
                        break;
                    target_solution[row]-=matrix[next_row][row]*target_solution[next_row];
                    constant_solution[row]-=matrix[next_row][row]*constant_solution[next_row];
                }
            }
            // 第5步：μ=(1ᵀu-1)/(1ᵀv)，w=u-μv。退化时退回最近参考点
            float target_sum=0,constant_sum=0;
            #pragma unroll
            for(uint32_t row=0;row<capacity;row++)
            {
                if(row>=reference_num)
                    break;
                target_sum+=target_solution[row];
                constant_sum+=constant_solution[row];
            }
            if(fabsf(constant_sum)<arguments.tiny||!isfinite(constant_sum))
                valid=false;
            float lagrange_multiplier=valid?(target_sum-1)/constant_sum:0.0f;
            #pragma unroll
            for(uint32_t row=0;row<capacity;row++)
            {
                if(row>=reference_num)
                    break;
                float weight=target_solution[row]-constant_solution[row]*lagrange_multiplier;
                if(!isfinite(weight))
                    valid=false;
                weights[row]=weight;
            }
            if(!valid)
                for(uint32_t row=0;row<reference_num;row++)
                    weights[row]=row==0?1.0f:0.0f;
            arguments.fallback_flags[position]=!valid;
        }

        // 第g个预测位置的目标点记成预测顺序下标g
        __global__ void scatter_prediction_order_kernel(const int*prediction_sequences,uint64_t total_point_num,int*original_to_prediction_order)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position<total_point_num)
                original_to_prediction_order[prediction_sequences[position]]=(int)position;
        }

        __global__ void count_negative_kernel(const int*values,uint64_t value_num,unsigned long long*negative_num)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<value_num&&values[index]<0)
                atomicAdd(negative_num,1ull);
        }

        __global__ void remap_references_kernel(int*reference_ids,uint64_t reference_num,const int*original_to_prediction_order)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<reference_num)
                reference_ids[index]=original_to_prediction_order[reference_ids[index]];
        }

        uint32_t grid_size(uint64_t thread_num,uint32_t block_size){return (uint32_t)((thread_num+block_size-1)/block_size);}

        // 数一下values里有几个负数
        uint64_t count_negative(const int*values,uint64_t value_num)
        {
            if(value_num==0)
                return 0;
            device_buffer_c<unsigned long long> negative_num(1);
            check_cuda(cudaMemset(negative_num.data,0,sizeof(unsigned long long)),"cudaMemset");
            count_negative_kernel<<<grid_size(value_num,256),256>>>(values,value_num,negative_num.data);
            check_cuda(cudaGetLastError(),"启动计数kernel");
            unsigned long long host_negative_num=0;
            copy_between_host_and_device(&host_negative_num,negative_num.data,sizeof(host_negative_num),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            return host_negative_num;
        }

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

        // 按(下一层的段,点编号)排序的键，排完每段又按点编号从小到大
        __global__ void id_key_kernel(uint64_t point_num,const int*ids,const uint64_t*offsets,uint64_t segment_num,uint32_t id_bit_num,uint64_t*keys)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position<point_num)
                keys[position]=(find_segment(offsets,segment_num,position)<<id_bit_num)|(uint64_t)ids[position];
        }

        __global__ void extract_ids_kernel(uint64_t point_num,const uint64_t*keys,uint64_t id_mask,int*ids)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position<point_num)
                ids[position]=(int)(keys[position]&id_mask);
        }

        // 按plan逐层切分coords里的point_num个点，得到partition和每个partition的kd树。initial_ids给出参与切分的点编号，必须从小到大排列，为空指针时是0到point_num-1。
        // 点编号都小于id_limit。结果是kd树顺序的点编号tree_ids，以及每个kd树节点的紧包围盒block_bounds（节点下标见plan）。
        // ids是当前的点编号排列，每层先按(段,坐标)排序切开，再按(下一层的段,点编号)排序，使每段又按点编号从小到大
        void split_into_kd_trees(const partition_plan_c&plan,const float*coords,uint32_t dim,uint64_t point_num,const int*initial_ids,uint64_t id_limit,int*tree_ids,float*block_bounds)
        {
            device_buffer_c<uint64_t> key_buffer_a(point_num),key_buffer_b(point_num);
            device_buffer_c<int> id_buffer_b(point_num);
            cub::DoubleBuffer<uint64_t> keys(key_buffer_a.data,key_buffer_b.data);
            cub::DoubleBuffer<int> ids(tree_ids,id_buffer_b.data);
            if(initial_ids)
                check_cuda(cudaMemcpy(tree_ids,initial_ids,point_num*sizeof(int),cudaMemcpyDeviceToDevice),"cudaMemcpy");
            else
            {
                iota_kernel<<<grid_size(point_num,256),256>>>(point_num,tree_ids);
                check_cuda(cudaGetLastError(),"启动iota kernel");
            }
            size_t pair_sort_byte_num=0,key_sort_byte_num=0,reduce_byte_num=0;
            check_cuda(cub::DeviceRadixSort::SortPairs(nullptr,pair_sort_byte_num,keys,ids,point_num,0,64),"cub::DeviceRadixSort::SortPairs");
            check_cuda(cub::DeviceRadixSort::SortKeys(nullptr,key_sort_byte_num,keys,point_num,0,64),"cub::DeviceRadixSort::SortKeys");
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
            auto box_input=[&](){return thrust::make_transform_iterator(thrust::make_counting_iterator<uint64_t>(0),point_bounding_box_c{coords,ids.Current(),dim});};
            check_cuda(cub::DeviceSegmentedReduce::Reduce(nullptr,reduce_byte_num,box_input(),boxes.data,(int64_t)maximum_segment_num,segment_offsets.data,segment_offsets.data+1,bounding_box_union_c(),empty_box),"cub::DeviceSegmentedReduce::Reduce");
            device_buffer_c<char> temporary(max({pair_sort_byte_num,key_sort_byte_num,reduce_byte_num}));
            uint32_t id_bit_num=bit_num_below(id_limit);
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
                split_key_kernel<<<grid_size(point_num,256),256>>>(point_num,dim,coords,ids.Current(),segment_offsets.data,segment_num,split_dims.data,keys.Current());
                check_cuda(cudaGetLastError(),"启动切分键kernel");
                byte_num=temporary.size;
                check_cuda(cub::DeviceRadixSort::SortPairs(temporary.data,byte_num,keys,ids,point_num,0,32+bit_num_below(segment_num)),"cub::DeviceRadixSort::SortPairs");
                const vector<uint64_t>&next_offsets=plan.levels[level+1].offsets;
                upload_offsets(next_segment_offsets,next_offsets);
                id_key_kernel<<<grid_size(point_num,256),256>>>(point_num,ids.Current(),next_segment_offsets.data,next_offsets.size()-1,id_bit_num,keys.Current());
                check_cuda(cudaGetLastError(),"启动点编号键kernel");
                byte_num=temporary.size;
                check_cuda(cub::DeviceRadixSort::SortKeys(temporary.data,byte_num,keys,point_num,0,id_bit_num+bit_num_below(next_offsets.size()-1)),"cub::DeviceRadixSort::SortKeys");
                extract_ids_kernel<<<grid_size(point_num,256),256>>>(point_num,keys.Current(),(1ull<<id_bit_num)-1,ids.Current());
                check_cuda(cudaGetLastError(),"启动取点编号kernel");
                swap(segment_offsets.data,next_segment_offsets.data);
            }
            if(ids.Current()!=tree_ids)
                check_cuda(cudaMemcpy(tree_ids,ids.Current(),point_num*sizeof(int),cudaMemcpyDeviceToDevice),"cudaMemcpy");
        }

        // 每个partition网格的起点（包围盒最小角）和间距，见canonical_math.hpp
        __global__ void partition_grid_kernel(uint32_t partition_num,uint32_t dim,uint32_t grid_bits,const uint64_t*block_offsets,const float*block_bounds,float*grid_lower,double*grid_spacing)
        {
            uint32_t partition_id=blockIdx.x*blockDim.x+threadIdx.x;
            if(partition_id>=partition_num)
                return;
            const float*root_bounds=block_bounds+block_offsets[partition_id]*2*dim;
            for(uint32_t d=0;d<dim;d++)
                grid_lower[partition_id*dim+d]=root_bounds[d];
            grid_spacing[partition_id]=partition_grid_spacing(root_bounds,root_bounds+dim,dim,grid_bits);
        }

        // 按kd树顺序把每个点的网格坐标打包成一个32位整数，反向构造kernel按partition整段读进共享内存
        __global__ void grid_coords_kernel(uint64_t point_num,uint32_t dim,uint32_t grid_bits,uint32_t partition_num,const uint64_t*point_offsets,const float*coords,const int*ids,const float*grid_lower,const double*grid_spacing,uint32_t*grid_coords)
        {
            uint64_t position=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(position>=point_num)
                return;
            uint32_t partition_id=(uint32_t)find_segment(point_offsets,partition_num,position);
            uint32_t word=0;
            for(uint32_t d=0;d<dim;d++)
                word|=partition_grid_cell(coords[(uint64_t)ids[position]*dim+d],grid_lower[partition_id*dim+d],grid_spacing[partition_id],grid_bits)<<(d*grid_bits);
            grid_coords[position]=word;
        }

        // kd树节点的包围盒换成网格坐标。网格坐标随原坐标单调变化，所以换完仍包住节点里的点
        __global__ void grid_bounds_kernel(uint64_t block_num,uint32_t dim,uint32_t grid_bits,uint32_t partition_num,const uint64_t*block_offsets,const float*grid_lower,const double*grid_spacing,float*block_bounds)
        {
            uint64_t block_id=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(block_id>=block_num)
                return;
            uint32_t partition_id=(uint32_t)find_segment(block_offsets,partition_num,block_id);
            for(uint32_t index=0;index<2*dim;index++)
                block_bounds[block_id*2*dim+index]=(float)partition_grid_cell(block_bounds[block_id*2*dim+index],grid_lower[partition_id*dim+index%dim],grid_spacing[partition_id],grid_bits);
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
            const uint8_t*head_ids,*fallback_flags;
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
                // 这一步到头编号不再递减为止
                uint32_t position=step_begin+lane;
                bool breaks=lane>0&&(position>=point_count||arguments.head_ids[point_begin+position]>=arguments.head_ids[point_begin+position-1]);
                uint32_t break_mask=__ballot_sync(full_warp_mask,breaks);
                uint32_t step_size=break_mask?__ffs(break_mask)-1:min(32u,point_count-step_begin);
                bool active=lane<step_size;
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
                            float value_weight_sum=0,weighted_value_sum=0;
                            uint32_t value_ref_num=0;
                            int nearest_ref=-1;
                            for(uint32_t index=0;index<ref_num;index++)
                            {
                                if(labels[refs[index]-point_begin]!=actual_label)
                                    all_refs_match=false;
                                else
                                {
                                    if(nearest_ref<0)
                                        nearest_ref=index;
                                    value_ref_num++;
                                    if(has_rbf_weights)
                                    {
                                        value_weight_sum+=weights[index];
                                        weighted_value_sum+=weights[index]*reference_value(index);
                                    }
                                }
                            }
                            if(nearest_ref>=0)
                            {
                                if(!has_rbf_weights||value_ref_num<reference_num||!isfinite(weighted_value_sum))
                                    prediction=reference_value(nearest_ref);
                                else if(all_refs_match)
                                    prediction=weighted_value_sum;
                                else if(isfinite(value_weight_sum)&&value_weight_sum!=0)
                                {
                                    float ratio=weighted_value_sum/value_weight_sum;
                                    if(isfinite(ratio))
                                        prediction=ratio;
                                }
                            }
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

        // 每个partition一个warp：按预测顺序算出各位置的层号，再按层号把预测位置排好（同一层内的先后不影响结果），
        // 各层在level_order里的起点写进level_offsets，第p个partition的从p*(max_codec_level_num+1)开始
        __global__ void level_order_kernel(const uint64_t*point_offsets,const uint64_t*reference_offsets,uint32_t reference_num,const int*reference_ids,uint16_t*level_order,uint32_t*level_offsets,uint32_t*level_nums)
        {
            extern __shared__ uint16_t levels[];
            __shared__ uint32_t counts[max_codec_level_num];
            uint32_t partition_id=blockIdx.x,lane=threadIdx.x;
            uint64_t point_begin=point_offsets[partition_id],reference_begin=reference_offsets[partition_id];
            uint32_t point_count=point_offsets[partition_id+1]-point_begin,max_level=0;
            for(uint32_t position=0;position<point_count;position++)
            {
                uint32_t ref_num=min(position,reference_num),level=0;
                if(lane<ref_num)
                    level=levels[reference_ids[reference_begin+standard_reference_offset(position,reference_num)+lane]-point_begin]+1u;
                for(uint32_t offset=16;offset>0;offset>>=1)
                    level=max(level,__shfl_xor_sync(full_warp_mask,level,offset));
                if(lane==0)
                    levels[position]=(uint16_t)min(level,65535u);
                max_level=max(max_level,level);
                __syncwarp();
            }
            uint32_t level_num=max_level+1;
            if(lane==0)
                level_nums[partition_id]=level_num;
            if(level_num>max_codec_level_num)
                return;
            for(uint32_t level=lane;level<max_codec_level_num;level+=32)
                counts[level]=0;
            __syncwarp();
            for(uint32_t position=lane;position<point_count;position+=32)
                atomicAdd(&counts[levels[position]],1u);
            __syncwarp();
            if(lane==0)
            {
                uint32_t*offsets=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1),sum=0;
                for(uint32_t level=0;level<level_num;level++)
                {
                    uint32_t count=counts[level];
                    offsets[level]=sum;
                    counts[level]=sum;
                    sum+=count;
                }
                offsets[level_num]=sum;
            }
            __syncwarp();
            for(uint32_t position=lane;position<point_count;position+=32)
                level_order[point_begin+atomicAdd(&counts[levels[position]],1u)]=(uint16_t)position;
        }

        // 按层的顺序重排预测要读的数据：第p个partition层序里第i个预测位置的第j个参考点，是这个partition里的预测位置（16位），
        // 放在level_references[point_begin*reference_num+j*point_count+i]，权重放在level_weights的同一位置，
        // 同一层里排在一起的点由相邻的线程处理，读的是连续的显存。level_point_ids[point_begin+i]是这个位置的点编号
        __global__ void level_layout_kernel(const uint64_t*point_offsets,const uint64_t*reference_offsets,uint32_t reference_num,const int*reference_ids,const float*weights,const int*prediction_sequences,const uint16_t*level_order,uint16_t*level_references,float*level_weights,int*level_point_ids)
        {
            uint32_t partition_id=blockIdx.x;
            uint64_t point_begin=point_offsets[partition_id],reference_begin=reference_offsets[partition_id];
            uint32_t point_count=point_offsets[partition_id+1]-point_begin;
            for(uint32_t index=threadIdx.x;index<point_count;index+=blockDim.x)
            {
                uint32_t position=level_order[point_begin+index],ref_num=min(position,reference_num);
                uint64_t ref_begin=reference_begin+standard_reference_offset(position,reference_num);
                for(uint32_t ref=0;ref<reference_num;ref++)
                {
                    uint64_t slot=point_begin*reference_num+(uint64_t)ref*point_count+index;
                    level_references[slot]=ref<ref_num?(uint16_t)(reference_ids[ref_begin+ref]-point_begin):0;
                    level_weights[slot]=ref<ref_num?weights[ref_begin+ref]:0;
                }
                level_point_ids[point_begin+index]=prediction_sequences[point_begin+position];
            }
        }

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
        // 单标签、标签不是常量，或者两种标签、只有一个标签要预测时可用，要有按层预测的排列，码流格式见rice_codec.hpp。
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
        };

        struct rice_arguments_c
        {
            // 一批slice：第b个slice的按点数组从b*point_num开始，按partition的数组从b*partition_num开始；
            // done_flags在(slice,partition)重建完以后写1，后面参考它的block等到1再开始
            const rice_slice_c*slices;
            uint32_t*done_flags;
            uint64_t point_num;
            // 按有效层数分标签时：各点的有效层数（按点编号），这个slice的层号减偏移，见gpu_value_codec_input_c
            const uint32_t*active_level_counts;
            bool structural_labels;
            int64_t structural_height_limit;
            uint32_t*words;//码流，各partition按编号依次按字节拼接，末尾多留一些清零的字；压缩前要清零
            unsigned long long*partition_byte_offsets;//压缩时写各partition码流的起点和字节数
            uint32_t*partition_byte_nums;
            const unsigned long long*partition_byte_begins;//解压时各partition码流的起点（字节），partition_num+1个
            unsigned long long*lookback_states;
            uint32_t*ticket;
            uint32_t epoch;
            uint32_t*error_flags;//解压时码流和内容对不上的partition记成1
            float*point_order_values;//解压时按点编号写
            const uint16_t*level_references;//按层排好的参考点、权重和点编号，见level_layout_kernel
            const float*level_weights;
            const int*level_point_ids;
            // 跨slice预测，见gpu_value_codec_input_c：参考slice按预测顺序的重建值
            const float*cross_left,*cross_right;
            const uint8_t*cross_left_labels,*cross_right_labels;//两种标签时数值参考slice同一点的标签
            const uint8_t*label_cross_left,*label_cross_right;//两种标签时标签参考slice同一点的标签
            float cross_weights[2];
            uint32_t cross_mode,label_cross_mode;
            bool spatial_residual;
            int32_t*first_codes;//各partition的第0个码：压缩时写（int32的最小值表示不记），解压时读，见rice_encode_first_codes
            uint32_t*run_positions,*run_values;//零游程写法时非0码的位置和z-1，各partition从2*point_begin开始，两串码各占point_count个
            int32_t*codes;//量化码按预测位置放在显存里，各partition从point_begin开始；放在共享内存里会让一个SM能放的block变少
            // 两种标签时：拼紧的码、每个码所在的预测位置，按数值分标签的规则，各partition标签1的点数，解压时按点编号和按预测顺序的标签
            int32_t*compact_codes;
            int*code_positions;
            uint8_t label_comparison;
            double label_threshold;
            uint32_t*label_one_counts;
            uint8_t*point_order_labels,*prediction_order_labels;
        };

        // 单标签的预测值，和spatial_codec_kernel、CPU版本逐位相同
        __device__ inline float predict_single_label(const codec_arguments_c&arguments,const float*reconstructed,uint64_t point_begin,uint64_t reference_begin,uint32_t position)
        {
            uint32_t reference_num=arguments.reference_num,ref_num=min(position,reference_num);
            uint64_t ref_begin=reference_begin+standard_reference_offset(position,reference_num);
            const int*refs=arguments.reference_ids+ref_begin;
            const float*weights=arguments.weights+ref_begin;
            auto reference_value=[&](uint32_t index){return reconstructed[refs[index]-point_begin];};
            if(ref_num==10)
            {
                float pair0=weights[0]*reference_value(0)+weights[1]*reference_value(1),pair1=weights[2]*reference_value(2)+weights[3]*reference_value(3),pair2=weights[4]*reference_value(4)+weights[5]*reference_value(5),pair3=weights[6]*reference_value(6)+weights[7]*reference_value(7),pair4=weights[8]*reference_value(8)+weights[9]*reference_value(9);
                return (pair0+pair1)+(pair2+pair3)+pair4;
            }
            float prediction=0;
            for(uint32_t index=0;index<ref_num;index++)
                prediction+=weights[index]*reference_value(index);
            return prediction;
        }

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

        // decoupled look-back的状态：高16位是这次启动的编号（旧启动留下的不算数），中间2位是状态（1只有自己的字节数，2是包含自己的前缀和），低46位是字节数
        __device__ inline unsigned long long rice_lookback_state(uint32_t epoch,uint32_t flag,uint64_t value)
        {
            return ((unsigned long long)epoch<<48)|((unsigned long long)flag<<46)|value;
        }

        // 返回编号更小的各partition的字节数之和
        __device__ inline uint64_t rice_lookback(unsigned long long*states,uint32_t epoch,uint32_t partition_id,uint64_t word_num)
        {
            if(partition_id==0)
            {
                atomicExch(states,rice_lookback_state(epoch,2,word_num));
                return 0;
            }
            atomicExch(states+partition_id,rice_lookback_state(epoch,1,word_num));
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
            atomicExch(states+partition_id,rice_lookback_state(epoch,2,prefix+word_num));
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

        // 0号warp从第bit位起解一串count个码，set_z(i,z)写出第i个码（全0的位置也写0）。码流不对时返回false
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

        // 0号线程：码流总长（比特）定了以后，用look-back取得这个partition在输出里的起点（字节），记下起点和字节数
        __device__ inline uint64_t rice_publish_stream(const rice_arguments_c&rice,uint32_t partition_id,uint64_t bit_num)
        {
            uint64_t byte_num=(bit_num+7)/8,byte_offset=rice_lookback(rice.lookback_states,rice.epoch,partition_id,byte_num);
            rice.partition_byte_offsets[partition_id]=byte_offset;
            rice.partition_byte_nums[partition_id]=byte_num;
            return byte_offset;
        }

        // 第ticket个block做第ticket/partition_num个slice的第ticket%partition_num个partition：按slice存放的数组挪到这个slice，
        // 换上这个slice的误差界和跨slice参数，返回partition编号。之后用rice_wait_references等同一批里参考slice的同一个partition重建完：
        // 跨slice预测只用参考slice里同一个点，所以只等同一个partition。领号的顺序就是slice的处理顺序，等的block领号都更小、已经在跑，不会死等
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
            rice.cross_right=parameters.cross_right;
            rice.cross_left_labels=parameters.cross_left_labels;
            rice.cross_right_labels=parameters.cross_right_labels;
            rice.label_cross_left=parameters.label_cross_left;
            rice.label_cross_right=parameters.label_cross_right;
            rice.structural_labels=parameters.structural_labels;
            rice.structural_height_limit=parameters.structural_height_limit;
            uint64_t value_offset=(uint64_t)slice*rice.point_num,stream_offset=(uint64_t)slice*partition_num;
            if(arguments.values)
                arguments.values+=value_offset;
            if(arguments.reconstructed_values)
                arguments.reconstructed_values+=value_offset;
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
            rice.point_order_labels+=value_offset;
            rice.prediction_order_labels+=value_offset;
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
                        while(*flag==0)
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
                atomicExch(rice.done_flags+ticket,1u);
        }

        // 按层预测时一个点要读的数据：参考点、权重、点编号、误差界倍数，压缩时还有原值，解压时还有量化码。
        // 这些都不依赖上一层算出的重建值，所以在等上一层的block对齐之前就读下一层的，读显存的时间和等待重叠
        constexpr uint32_t rice_max_reference_num=10;
        struct rice_level_point_c
        {
            uint32_t position,ref_num;
            uint16_t refs[rice_max_reference_num];
            float weights[rice_max_reference_num];
            int point_id;
            float eb_multiplier,inverse_eb_multiplier,value;
            int32_t code;
            bool has_rbf_weights;
            // 跨slice预测用的参考slice同一点的重建值和标签、标签参考slice同一点的标签，按有效层数分标签时这个点的有效层数
            float cross_left,cross_right;
            uint8_t cross_left_label,cross_right_label,label_cross_left,label_cross_right;
            uint32_t active_level_count;
        };
        // 按层走一遍时要读哪些数据
        enum class rice_level_pass_e:uint32_t{compress_one_label,compress_two_labels,decompress_values,decompress_labels,decompress_two_label_values};

        // 压缩时level_values是这个partition按层的顺序排好的原值
        template<rice_level_pass_e pass>
        __device__ inline void rice_load_level_point(const codec_arguments_c&arguments,const rice_arguments_c&rice,const uint16_t*level_order,uint64_t point_begin,uint32_t point_count,uint32_t index,const float*eb_multipliers,const float*inverse_eb_multipliers,const float*level_values,rice_level_point_c&point)
        {
            uint32_t reference_num=arguments.reference_num;
            point.position=level_order[point_begin+index];
            point.ref_num=min(point.position,reference_num);
            const uint16_t*refs=rice.level_references+point_begin*reference_num+index;
            const float*weights=rice.level_weights+point_begin*reference_num+index;
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                if(ref<point.ref_num)
                {
                    point.refs[ref]=refs[(uint64_t)ref*point_count];
                    point.weights[ref]=weights[(uint64_t)ref*point_count];
                }
            // 参考slice的数据不依赖这一层之前的结果，和参考点一起提前读；同一批里的参考slice是别的SM刚写的，绕过L1读
            uint64_t global_position=point_begin+point.position;
            if constexpr(pass==rice_level_pass_e::compress_two_labels||pass==rice_level_pass_e::decompress_labels)
                if(rice.label_cross_mode)
                {
                    point.label_cross_left=__ldcg(rice.label_cross_left+global_position);
                    if(rice.label_cross_mode==2)
                        point.label_cross_right=__ldcg(rice.label_cross_right+global_position);
                }
            if constexpr(pass==rice_level_pass_e::decompress_labels)
                return;
            if(rice.cross_mode)
            {
                point.cross_left=__ldcg(rice.cross_left+global_position);
                if(rice.cross_mode==2)
                    point.cross_right=__ldcg(rice.cross_right+global_position);
                if constexpr(pass==rice_level_pass_e::compress_two_labels||pass==rice_level_pass_e::decompress_two_label_values)
                {
                    point.cross_left_label=__ldcg(rice.cross_left_labels+global_position);
                    if(rice.cross_mode==2)
                        point.cross_right_label=__ldcg(rice.cross_right_labels+global_position);
                }
            }
            point.eb_multiplier=eb_multipliers[point.position];
            if constexpr(pass==rice_level_pass_e::compress_one_label||pass==rice_level_pass_e::compress_two_labels)
            {
                point.inverse_eb_multiplier=inverse_eb_multipliers[point.position];
                point.value=level_values[index];
            }
            else
                point.code=rice.codes[point_begin+point.position];
            if constexpr(pass!=rice_level_pass_e::compress_one_label)
                point.point_id=rice.level_point_ids[point_begin+index];
            if constexpr(pass==rice_level_pass_e::compress_two_labels||pass==rice_level_pass_e::decompress_two_label_values)
                point.has_rbf_weights=!arguments.fallback_flags[point_begin+point.position];
            if constexpr(pass==rice_level_pass_e::compress_two_labels)
                if(rice.structural_labels)
                    point.active_level_count=rice.active_level_counts[point.point_id];
        }

        // 用提前读好的参考slice数据算跨slice预测，和predict_tensor_value、predict_tensor_label相同：
        // 两种标签时参考slice同一点的标签都和这个点相同才用跨slice预测数值；标签外推用参考slice同一点的标签，插值时左右两个标签相同才用
        __device__ inline float rice_point_cross_prediction(const rice_arguments_c&rice,const rice_level_point_c&point)
        {
            if(rice.cross_mode==1)
                return point.cross_left;
            return rice.cross_weights[0]*point.cross_left+rice.cross_weights[1]*point.cross_right;
        }

        __device__ inline bool rice_point_cross_label_value(const rice_arguments_c&rice,const rice_level_point_c&point,uint32_t label,float&prediction)
        {
            if(rice.cross_mode==0||point.cross_left_label!=label||(rice.cross_mode==2&&point.cross_right_label!=label))
                return false;
            prediction=rice_point_cross_prediction(rice,point);
            return true;
        }

        __device__ inline bool rice_point_cross_label(const rice_arguments_c&rice,const rice_level_point_c&point,uint32_t&prediction)
        {
            if(rice.label_cross_mode==0)
                return false;
            prediction=point.label_cross_left!=0;
            return rice.label_cross_mode==1||prediction==(uint32_t)(point.label_cross_right!=0);
        }

        // 单标签的预测值，和predict_single_label、CPU版本逐位相同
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

        // 压缩两种标签时标签和标签猜错没有每个点各占共享内存里的1位，“有残差”几乎每个点都要写，仍占1字节、免得原子操作太多。
        // 每个位置只写一次，写之前整块清零，不同线程可能写同一个字，所以用原子或。解压时三个标志都用字节，见rice_shared_byte_num
        __device__ inline uint32_t rice_bit(const uint32_t*bits,uint32_t index)
        {
            return (bits[index>>5]>>(index&31))&1u;
        }

        __device__ inline void rice_set_bit(uint32_t*bits,uint32_t index)
        {
            atomicOr(bits+(index>>5),1u<<(index&31));
        }

        __device__ inline uint32_t rice_flag(const uint32_t*bits,uint32_t index)
        {
            return rice_bit(bits,index);
        }

        __device__ inline uint32_t rice_flag(const uint8_t*flags,uint32_t index)
        {
            return flags[index];
        }

        // 两种标签时的标签预测：参考点标签的加权和大于0.5时预测为标签1，和predict_fused_spatial_rbf相同
        template<typename T_flags>
        __device__ inline uint32_t rice_predict_label_point(const rice_level_point_c&point,const T_flags*labels)
        {
            float label_prediction=0;
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                if(ref<point.ref_num)
                    label_prediction+=point.weights[ref]*(float)rice_flag(labels,point.refs[ref]);
            return label_prediction>0.5f;
        }

        // 两种标签时的数值预测：只用同标签的参考点，和spatial_codec_kernel、predict_fused_spatial_rbf逐位相同
        // valid不为空时只用标志为1的参考点（跨slice预测加残差补偿时，只有用了跨slice预测的点有残差），和predict_value_with_labels_rbf的valid_ref_mask相同
        template<typename T_flags>
        __device__ inline float rice_predict_two_label_value_point(const rice_level_point_c&point,
            uint32_t reference_num,const T_flags*labels,const float*reconstructed,uint32_t actual_label,
            const uint8_t*valid=nullptr)
        {
            bool all_refs_match=point.ref_num>0;
            float value_weight_sum=0,weighted_value_sum=0,prediction=0;
            uint32_t value_ref_num=0;
            int nearest_ref=-1;
#pragma unroll
            for(uint32_t ref=0;ref<rice_max_reference_num;ref++)
                if(ref<point.ref_num)
                {
                    uint32_t reference=point.refs[ref];
                    if(rice_flag(labels,reference)!=actual_label||(valid&&!valid[reference]))
                        all_refs_match=false;
                    else
                    {
                        if(nearest_ref<0)
                            nearest_ref=reference;
                        value_ref_num++;
                        if(point.has_rbf_weights)
                        {
                            value_weight_sum+=point.weights[ref];
                            weighted_value_sum+=point.weights[ref]*reconstructed[reference];
                        }
                    }
                }
            if(nearest_ref>=0)
            {
                if(!point.has_rbf_weights||value_ref_num<reference_num||!isfinite(weighted_value_sum))
                    prediction=reconstructed[nearest_ref];
                else if(all_refs_match)
                    prediction=weighted_value_sum;
                else if(isfinite(value_weight_sum)&&value_weight_sum!=0)
                {
                    float ratio=weighted_value_sum/value_weight_sum;
                    if(isfinite(ratio))
                        prediction=ratio;
                }
            }
            return prediction;
        }

        // 单标签的跨slice预测值，index是全局的预测顺序下标，和get_single_label_tensor_predictor逐位相同
        __device__ inline float rice_cross_prediction(const rice_arguments_c&rice,uint64_t index)
        {
            // 同一批里的参考slice是别的SM刚写的，绕过L1读
            if(rice.cross_mode==1)
                return __ldcg(rice.cross_left+index);
            return rice.cross_weights[0]*__ldcg(rice.cross_left+index)+rice.cross_weights[1]*__ldcg(rice.cross_right+index);
        }

        // 两种标签时一个点的数值预测，和compress_labels_and_values相同：能跨slice预测时用它，加残差补偿时再加同标签、有残差的参考点的残差预测；
        // 不能时用同标签参考点的重建值预测
        template<typename T_flags>
        __device__ inline float rice_two_label_prediction(const rice_level_point_c&point,uint32_t reference_num,
            const rice_arguments_c&rice,const T_flags*labels,const float*reconstructed,const float*residuals,
            const uint8_t*residual_valid,uint32_t label,bool uses_cross,float cross_prediction)
        {
            if(!uses_cross)
                return rice_predict_two_label_value_point(point,reference_num,labels,reconstructed,label);
            if(!rice.spatial_residual)
                return cross_prediction;
            return cross_prediction+
                rice_predict_two_label_value_point(point,reference_num,labels,residuals,label,residual_valid);
        }

        // 两种标签时共享内存里残差的起点（以4字节计）。压缩：在重建值、两组码的条目和起点、标签和标签猜错没有的位之后；
        // 解压：在重建值、标签和标签猜错没有的字节之后，解压不用码的条目和起点
        __host__ __device__ inline uint32_t rice_two_label_residual_offset(uint32_t point_count,uint32_t group_num)
        {
            return point_count+6*group_num;
        }

        __host__ __device__ inline uint32_t rice_two_label_decompression_residual_offset(uint32_t point_count)
        {
            return point_count+(2*point_count+3)/4;
        }

        // 按层走一遍，visit(point)处理一个点。prefetch时每层第一轮的点在上一层对齐之前就读好，读和对齐的等待叠在一起；
        // 不预读时每层对齐之后再读，少占寄存器，每个SM能多放block
        template<rice_level_pass_e pass,bool prefetch,typename T_visit>
        __device__ inline void rice_for_each_level(const codec_arguments_c&arguments,const rice_arguments_c&rice,const uint16_t*level_order,const uint32_t*level_begins,uint32_t level_num,uint64_t point_begin,uint32_t point_count,const float*eb_multipliers,const float*inverse_eb_multipliers,const float*level_values,uint32_t thread,const T_visit&visit)
        {
            if constexpr(!prefetch)
            {
                for(uint32_t level=0;level<level_num;level++)
                {
                    for(uint32_t index=level_begins[level]+thread;index<level_begins[level+1];index+=rice_thread_num)
                    {
                        rice_level_point_c point;
                        rice_load_level_point<pass>(arguments,rice,level_order,point_begin,point_count,index,eb_multipliers,
                            inverse_eb_multipliers,level_values,point);
                        visit(point);
                    }
                    __syncthreads();
                }
                return;
            }
            rice_level_point_c next;
            if(level_num>0&&thread<level_begins[1]-level_begins[0])
                rice_load_level_point<pass>(arguments,rice,level_order,point_begin,point_count,level_begins[0]+thread,eb_multipliers,inverse_eb_multipliers,level_values,next);
            for(uint32_t level=0;level<level_num;level++)
            {
                uint32_t begin=level_begins[level],end=level_begins[level+1];
                if(begin+thread<end)
                    visit(next);
                for(uint32_t index=begin+thread+rice_thread_num;index<end;index+=rice_thread_num)
                {
                    rice_level_point_c point;
                    rice_load_level_point<pass>(arguments,rice,level_order,point_begin,point_count,index,eb_multipliers,inverse_eb_multipliers,level_values,point);
                    visit(point);
                }
                if(level+1<level_num&&level_begins[level+1]+thread<level_begins[level+2])
                    rice_load_level_point<pass>(arguments,rice,level_order,point_begin,point_count,level_begins[level+1]+thread,eb_multipliers,inverse_eb_multipliers,level_values,next);
                __syncthreads();
            }
        }

        __global__ void __launch_bounds__(rice_thread_num) rice_compress_kernel(codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t shared_ticket,unpredictable_num,sequence_end,warp_counts[rice_warp_num];
            __shared__ unsigned long long stream_byte_offset;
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
            uint32_t ticket=shared_ticket,partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,group_num=(point_count+31)/32;
            float*reconstructed=(float*)rice_shared;
            int32_t*codes=rice.codes+point_begin;
            uint32_t*items=rice_shared+point_count,*offsets=items+group_num;
            uint32_t*run_positions=rice.run_positions+2*point_begin,*run_values=rice.run_values+2*point_begin;
            const float*eb_multipliers=arguments.eb_multipliers+arguments.multiplier_offsets[partition_id];
            const float*inverse_eb_multipliers=arguments.inverse_eb_multipliers+arguments.multiplier_offsets[partition_id];
            float label_abs_eb=arguments.label_abs_eb[0],inverse_double_abs_eb=arguments.label_inverse_double_abs_eb[0];
            // 按层预测和量化
            const uint32_t*level_begins=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            uint32_t level_num=level_nums[partition_id];
            if(rice.cross_mode!=0&&!rice.spatial_residual)
            {
                // 只用跨slice预测：各点只依赖参考slice，不分层，误差界不收紧
                rice_wait_references(rice,ticket,partition_num,thread);
                for(uint32_t position=thread;position<point_count;position+=rice_thread_num)
                {
                    float prediction=rice_cross_prediction(rice,point_begin+position),reconstructed_value;
                    float value=arguments.values[arguments.prediction_sequences[point_begin+position]];
                    int32_t code=quantize_value(value,prediction,label_abs_eb,inverse_double_abs_eb,reconstructed_value);
                    codes[position]=code;
                    if(code==INT32_MIN)
                        atomicAdd(&unpredictable_num,1u);
                    arguments.reconstructed_values[point_begin+position]=reconstructed_value;
                }
                __syncthreads();
            }
            else
            {
                // 先把这个partition的原值按层的顺序搬到一块连续的显存里（借用零游程的草稿区，编码时才用到它），按层走时顺着读，不用先查点编号
                float*level_values=(float*)(rice.run_values+2*point_begin);
                for(uint32_t index=thread;index<point_count;index+=rice_thread_num)
                    level_values[index]=arguments.values[rice.level_point_ids[point_begin+index]];
                rice_wait_references(rice,ticket,partition_num,thread);
                // 跨slice预测加残差补偿时，共享内存里放的是残差（重建值减跨slice预测值），slice内预测的是残差
                rice_for_each_level<rice_level_pass_e::compress_one_label,false>(arguments,rice,level_order,level_begins,level_num,
                    point_begin,point_count,eb_multipliers,inverse_eb_multipliers,level_values,thread,[&](const rice_level_point_c&point)
                {
                    float cross_prediction=rice.cross_mode?rice_point_cross_prediction(rice,point):0.0f;
                    float prediction=rice_predict_level_point(point,reconstructed),reconstructed_value;
                    if(rice.cross_mode)
                        prediction=cross_prediction+prediction;
                    int32_t code=quantize_value(point.value,prediction,label_abs_eb*point.eb_multiplier,inverse_double_abs_eb*point.inverse_eb_multiplier,reconstructed_value);
                    codes[point.position]=code;
                    if(code==INT32_MIN)
                        atomicAdd(&unpredictable_num,1u);
                    reconstructed[point.position]=rice.cross_mode?reconstructed_value-cross_prediction:reconstructed_value;
                    arguments.reconstructed_values[point_begin+point.position]=reconstructed_value;
                });
            }
            // 第0个码写进第0个码的表，码流里那个位置当作0
            auto code_z=[&](uint32_t index){int32_t code=codes[index];return code==INT32_MIN||index==0?0u:rice_zigzag(code);};
            rice_leave_slice(rice,ticket,thread);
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
                stream_byte_offset=rice_publish_stream(rice,ticket,bit_num);
            }
            __syncthreads();
            if(plan.nonzero_num==0&&unpredictable_num==0)
                return;
            uint64_t stream_bit=stream_byte_offset*8;
            if(thread==0)
                rice_write_gamma(rice.words,stream_bit,unpredictable_num+1);
            rice_write_sequence(rice.words,stream_bit,rice_gamma_bits(unpredictable_num+1),point_count,code_z,plan,items,offsets,run_positions,run_values,thread);
            rice_write_unpredictables(rice.words,stream_bit+(sequence_end+7)/8*8,index_bits,unpredictable_num,codes,point_count,[&](uint32_t position){return arguments.values[arguments.prediction_sequences[point_begin+position]];},warp_counts,thread);
        }

        // 两种标签、只有一个标签要预测：按层分标签、预测标签和数值、量化，再把要预测的点的码按预测位置的先后拼紧，
        // 编码“标签猜错了”的0/1和拼紧的码，写法同rice_compress_kernel
        __global__ void __launch_bounds__(rice_thread_num) rice_compress_two_labels_kernel(codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t shared_ticket,unpredictable_num,code_num,label_one_num,symbol_end,code_end,warp_counts[rice_warp_num];
            __shared__ unsigned long long stream_byte_offset;
            __shared__ rice_sequence_plan_c symbol_plan,code_plan;
            codec_arguments_c arguments=batch_arguments;
            rice_arguments_c rice=batch_rice;
            uint32_t thread=threadIdx.x,lane=thread&31,warp=thread>>5;
            if(thread==0)
            {
                shared_ticket=rice_take_ticket(rice.ticket,gridDim.x);
                unpredictable_num=0;
                label_one_num=0;
            }
            __syncthreads();
            uint32_t ticket=shared_ticket,partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,group_num=(point_count+31)/32;
            float*reconstructed=(float*)rice_shared;
            uint32_t*symbol_items=rice_shared+point_count,*code_items=symbol_items+group_num;
            uint32_t*symbol_offsets=code_items+group_num,*code_offsets=symbol_offsets+group_num;
            uint32_t*label_bits=code_offsets+group_num,*symbol_bits=label_bits+group_num;
            // 跨slice预测加残差补偿时，再放各点的残差和“有残差”标志
            float*residuals=(float*)(rice_shared+rice_two_label_residual_offset(point_count,group_num));
            uint8_t*residual_valid=(uint8_t*)(residuals+point_count);
            int32_t*codes=rice.codes+point_begin,*compact_codes=rice.compact_codes+point_begin;
            int*code_positions=rice.code_positions+point_begin;
            uint32_t*symbol_run_positions=rice.run_positions+2*point_begin,*symbol_run_values=rice.run_values+2*point_begin;
            uint32_t*code_run_positions=symbol_run_positions+point_count,*code_run_values=symbol_run_values+point_count;
            const float*eb_multipliers=arguments.eb_multipliers+arguments.multiplier_offsets[partition_id];
            const float*inverse_eb_multipliers=arguments.inverse_eb_multipliers+arguments.multiplier_offsets[partition_id];
            const uint32_t*level_begins=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            uint32_t level_num=level_nums[partition_id];
            // 原值先按层的顺序搬到连续的显存里，见rice_compress_kernel
            float*level_values=(float*)(rice.run_values+2*point_begin);
            for(uint32_t index=thread;index<point_count;index+=rice_thread_num)
            {
                level_values[index]=arguments.values[rice.level_point_ids[point_begin+index]];
                if(rice.spatial_residual)
                    residual_valid[index]=0;
            }
            for(uint32_t word=thread;word<group_num;word+=rice_thread_num)
            {
                label_bits[word]=0;
                symbol_bits[word]=0;
            }
            rice_wait_references(rice,ticket,partition_num,thread);
            rice_for_each_level<rice_level_pass_e::compress_two_labels,false>(arguments,rice,level_order,level_begins,level_num,
                point_begin,point_count,eb_multipliers,inverse_eb_multipliers,level_values,thread,[&](const rice_level_point_c&point)
            {
                uint32_t position=point.position;
                uint32_t actual_label=rice.structural_labels?classify_structural_label_value(point.value,point.active_level_count,rice.structural_height_limit):classify_label_value(point.value,rice.label_comparison,rice.label_threshold);
                uint32_t predicted_label;
                if(!rice_point_cross_label(rice,point,predicted_label))
                    predicted_label=rice_predict_label_point(point,label_bits);
                if(actual_label)
                    rice_set_bit(label_bits,position);
                if(predicted_label!=actual_label)
                    rice_set_bit(symbol_bits,position);
                rice.point_order_labels[point.point_id]=actual_label;
                rice.prediction_order_labels[point_begin+position]=actual_label;
                if(actual_label==1)
                    atomicAdd(&label_one_num,1u);
                float reconstructed_value=arguments.label_constant_values[actual_label];
                if(!arguments.label_is_constant[actual_label])
                {
                    float cross_prediction=0;
                    bool uses_cross=rice_point_cross_label_value(rice,point,actual_label,cross_prediction);
                    float prediction=rice_two_label_prediction(point,arguments.reference_num,rice,label_bits,
                        reconstructed,residuals,residual_valid,actual_label,uses_cross,cross_prediction);
                    int32_t code=quantize_value(point.value,prediction,arguments.label_abs_eb[actual_label]*point.eb_multiplier,arguments.label_inverse_double_abs_eb[actual_label]*point.inverse_eb_multiplier,reconstructed_value);
                    codes[position]=code;
                    if(code==INT32_MIN)
                        atomicAdd(&unpredictable_num,1u);
                    if(rice.spatial_residual&&uses_cross)
                    {
                        residuals[position]=reconstructed_value-cross_prediction;
                        residual_valid[position]=1;
                    }
                }
                reconstructed[position]=reconstructed_value;
                arguments.reconstructed_values[point_begin+position]=reconstructed_value;
            });
            rice_leave_slice(rice,ticket,thread);
            // 要预测的点的码按预测位置的先后拼紧
            uint32_t rank_begin=0;
            for(uint32_t round_begin=0;round_begin<point_count;round_begin+=rice_thread_num)
            {
                uint32_t position=round_begin+thread;
                bool has_code=position<point_count&&!arguments.label_is_constant[rice_bit(label_bits,position)];
                uint32_t mask=__ballot_sync(full_warp_mask,has_code);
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
                if(has_code)
                {
                    compact_codes[rank]=codes[position];
                    code_positions[rank]=position;
                }
                rank_begin+=round_count;
                __syncthreads();
            }
            if(thread==0)
                code_num=rank_begin;
            __syncthreads();
            auto symbol_z=[&](uint32_t index){return rice_bit(symbol_bits,index);};
            auto code_z=[&](uint32_t index){int32_t code=compact_codes[index];return code==INT32_MIN||index==0?0u:rice_zigzag(code);};
            if(thread==0)
                rice.first_codes[partition_id]=code_num>0?compact_codes[0]:INT32_MIN;
            rice_plan_sequence(point_count,symbol_z,symbol_items,symbol_run_positions,symbol_run_values,symbol_plan,warp_counts,thread,true);
            rice_plan_sequence(code_num,code_z,code_items,code_run_positions,code_run_values,code_plan,warp_counts,thread);
            // 全部码都是0、没有不可预测点、标签全猜对、没有常量标签的点时码流为空
            uint32_t constant_num=point_count-code_num,index_bits=rice_index_bits(code_num);
            uint32_t symbol_begin=rice_gamma_bits(unpredictable_num+1)+rice_gamma_bits(constant_num+1);
            bool empty_stream=symbol_plan.nonzero_num==0&&code_plan.nonzero_num==0&&unpredictable_num==0&&constant_num==0;
            if(thread==0)
            {
                uint64_t bit_num=0;
                if(!empty_stream)
                {
                    symbol_end=rice_place_sequence(symbol_begin,point_count,symbol_plan,symbol_items,symbol_offsets);
                    code_end=rice_place_sequence(symbol_end,code_num,code_plan,code_items,code_offsets);
                    bit_num=(code_end+7)/8*8+(32ull+index_bits)*unpredictable_num;
                }
                stream_byte_offset=rice_publish_stream(rice,ticket,bit_num);
                rice.label_one_counts[partition_id]=label_one_num;
            }
            __syncthreads();
            if(empty_stream)
                return;
            uint64_t stream_bit=stream_byte_offset*8;
            if(thread==0)
            {
                rice_write_gamma(rice.words,stream_bit,unpredictable_num+1);
                rice_write_gamma(rice.words,stream_bit+rice_gamma_bits(unpredictable_num+1),constant_num+1);
            }
            rice_write_sequence(rice.words,stream_bit,symbol_begin,point_count,symbol_z,symbol_plan,symbol_items,symbol_offsets,symbol_run_positions,symbol_run_values,thread,true);
            rice_write_sequence(rice.words,stream_bit,symbol_end,code_num,code_z,code_plan,code_items,code_offsets,code_run_positions,code_run_values,thread);
            rice_write_unpredictables(rice.words,stream_bit+(code_end+7)/8*8,index_bits,unpredictable_num,compact_codes,code_num,[&](uint32_t index){return arguments.values[arguments.prediction_sequences[point_begin+code_positions[index]]];},warp_counts,thread);
        }

        // 0号warp读完一串串码以后：检查码流长度，记下不可预测点的个数和原值的起点
        __device__ inline bool rice_check_stream_end(uint64_t bit,uint64_t end_bit,uint32_t unpredictable_num,uint32_t index_bits,uint64_t&value_bit)
        {
            value_bit=(bit+7)/8*8;
            return (value_bit+(32ull+index_bits)*unpredictable_num+7)/8*8==end_bit;
        }

        __global__ void __launch_bounds__(rice_thread_num) rice_decompress_kernel(codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t unpredictable_num,shared_ticket;
            __shared__ unsigned long long value_bit;
            codec_arguments_c arguments=batch_arguments;
            rice_arguments_c rice=batch_rice;
            uint32_t thread=threadIdx.x,warp=thread>>5;
            if(thread==0)
                shared_ticket=rice_take_ticket(rice.ticket,gridDim.x);
            __syncthreads();
            uint32_t ticket=shared_ticket,partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin,index_bits=rice_index_bits(point_count);
            float*reconstructed=(float*)rice_shared;
            int32_t*codes=rice.codes+point_begin;
            uint64_t begin_bit=rice.partition_byte_begins[partition_id]*8,end_bit=rice.partition_byte_begins[partition_id+1]*8;
            const float*eb_multipliers=arguments.eb_multipliers+arguments.multiplier_offsets[partition_id];
            float label_abs_eb=arguments.label_abs_eb[0];
            if(warp==0)
            {
                if(begin_bit==end_bit)
                {
                    // 空码流：全部码都是0
                    for(uint32_t index=thread;index<point_count;index+=32)
                        codes[index]=0;
                    __syncwarp();
                    if(thread==0)
                        unpredictable_num=0;
                }
                else
                {
                    uint64_t bit=begin_bit,check_bit=0;
                    bool error=false;
                    uint32_t unpredictable=rice_get_gamma(rice.words,bit,error)-1;
                    if(!error&&!rice_decode_sequence(rice.words,end_bit,bit,point_count,[&](uint32_t index,uint32_t z){codes[index]=rice_unzigzag(z);},thread))
                        error=true;
                    if(!error&&!rice_check_stream_end(bit,end_bit,unpredictable,index_bits,check_bit))
                        error=true;
                    if(thread==0)
                    {
                        unpredictable_num=error?0:unpredictable;
                        value_bit=check_bit;
                        if(error)
                            rice.error_flags[partition_id]=1;
                    }
                }
                // 第0个码从表里填回，下面不可预测点的标记会覆盖它
                if(thread==0&&point_count>0)
                    codes[0]=rice.first_codes[partition_id];
            }
            __syncthreads();
            for(uint32_t rank=thread;rank<unpredictable_num;rank+=rice_thread_num)
            {
                uint64_t index_bit=value_bit+32ull*unpredictable_num+(uint64_t)rank*index_bits;
                uint32_t position=index_bits?rice_window(rice.words,index_bit)&(index_bits==32?0xffffffffu:((1u<<index_bits)-1)):0;
                if(position>=point_count)
                {
                    rice.error_flags[partition_id]=1;
                    continue;
                }
                codes[position]=INT32_MIN;
                reconstructed[position]=__uint_as_float(rice_window(rice.words,value_bit+32ull*rank));
            }
            // 码流解完了，再等参考slice
            rice_wait_references(rice,ticket,partition_num,thread);
            const uint32_t*level_begins=level_offsets+(uint64_t)partition_id*(max_codec_level_num+1);
            uint32_t level_num=level_nums[partition_id];
            if(rice.cross_mode!=0&&!rice.spatial_residual)
            {
                // 只用跨slice预测：不分层，误差界不收紧
                for(uint32_t position=thread;position<point_count;position+=rice_thread_num)
                {
                    int32_t code=codes[position];
                    float reconstructed_value=reconstructed[position];
                    if(code!=INT32_MIN)
                        reconstructed_value=rice_cross_prediction(rice,point_begin+position)+(float)code*(2.0f*label_abs_eb);
                    rice.point_order_values[arguments.prediction_sequences[point_begin+position]]=reconstructed_value;
                    if(arguments.reconstructed_values)
                        arguments.reconstructed_values[point_begin+position]=reconstructed_value;
                }
                rice_leave_slice(rice,ticket,thread);
                return;
            }
            rice_for_each_level<rice_level_pass_e::decompress_values,true>(arguments,rice,level_order,level_begins,level_num,point_begin,point_count,eb_multipliers,nullptr,nullptr,thread,[&](const rice_level_point_c&point)
            {
                float reconstructed_value=reconstructed[point.position],cross_prediction=0.0f;
                if(rice.cross_mode)
                    cross_prediction=rice_point_cross_prediction(rice,point);
                if(point.code!=INT32_MIN)
                {
                    float prediction=rice_predict_level_point(point,reconstructed);
                    if(rice.cross_mode)
                        prediction=cross_prediction+prediction;
                    reconstructed_value=prediction+(float)point.code*(2.0f*(label_abs_eb*point.eb_multiplier));
                }
                // 跨slice预测加残差补偿时共享内存里放残差，见rice_compress_kernel
                reconstructed[point.position]=rice.cross_mode?reconstructed_value-cross_prediction:reconstructed_value;
                rice.point_order_values[point.point_id]=reconstructed_value;
                if(arguments.reconstructed_values)
                    arguments.reconstructed_values[point_begin+point.position]=reconstructed_value;
            });
            rice_leave_slice(rice,ticket,thread);
        }

        // 两种标签：0号warp解出“标签猜错了”的0/1和拼紧的码；先按层重建标签，再按预测位置的先后把码放回各位置，最后按层重建数值
        __global__ void __launch_bounds__(rice_thread_num) rice_decompress_two_labels_kernel(codec_arguments_c batch_arguments,const uint16_t*level_order,const uint32_t*level_offsets,const uint32_t*level_nums,rice_arguments_c batch_rice,uint32_t partition_num)
        {
            extern __shared__ uint32_t rice_shared[];
            __shared__ uint32_t unpredictable_num,code_num,warp_counts[rice_warp_num],shared_ticket;
            __shared__ unsigned long long value_bit;
            codec_arguments_c arguments=batch_arguments;
            rice_arguments_c rice=batch_rice;
            uint32_t thread=threadIdx.x,lane=thread&31,warp=thread>>5;
            if(thread==0)
                shared_ticket=rice_take_ticket(rice.ticket,gridDim.x);
            __syncthreads();
            uint32_t ticket=shared_ticket,partition_id=rice_enter_slice(arguments,rice,ticket,partition_num,thread);
            uint64_t point_begin=arguments.point_offsets[partition_id];
            uint32_t point_count=arguments.point_offsets[partition_id+1]-point_begin;
            float*reconstructed=(float*)rice_shared;
            uint8_t*labels=(uint8_t*)(rice_shared+point_count),*symbols=labels+point_count;
            // 跨slice预测加残差补偿时的残差和“有残差”标志，见rice_compress_two_labels_kernel；这里标志都用字节
            float*residuals=(float*)(rice_shared+rice_two_label_decompression_residual_offset(point_count));
            uint8_t*residual_valid=(uint8_t*)(residuals+point_count);
            int32_t*codes=rice.codes+point_begin,*compact_codes=rice.compact_codes+point_begin;
            int*code_positions=rice.code_positions+point_begin;
            uint64_t begin_bit=rice.partition_byte_begins[partition_id]*8,end_bit=rice.partition_byte_begins[partition_id+1]*8;
            const float*eb_multipliers=arguments.eb_multipliers+arguments.multiplier_offsets[partition_id];
            if(warp==0&&begin_bit==end_bit)
            {
                // 空码流：标签全猜对，没有常量标签的点，码全是0
                for(uint32_t index=thread;index<point_count;index+=32)
                {
                    symbols[index]=0;
                    compact_codes[index]=0;
                }
                __syncwarp();
                if(thread==0)
                {
                    unpredictable_num=0;
                    code_num=point_count;
                    value_bit=begin_bit;
                    if(point_count>0)
                        compact_codes[0]=rice.first_codes[partition_id];
                }
            }
            else if(warp==0)
            {
                uint64_t bit=begin_bit,check_bit=0;
                bool error=false;
                uint32_t unpredictable=rice_get_gamma(rice.words,bit,error)-1,constant_num=rice_get_gamma(rice.words,bit,error)-1;
                uint32_t codes_in_stream=point_count-min(constant_num,point_count);
                if(constant_num>point_count||unpredictable>codes_in_stream)
                    error=true;
                if(!error&&!rice_decode_sequence(rice.words,end_bit,bit,point_count,[&](uint32_t index,uint32_t z){symbols[index]=z!=0;},thread,true))
                    error=true;
                if(!error&&!rice_decode_sequence(rice.words,end_bit,bit,codes_in_stream,[&](uint32_t index,uint32_t z){compact_codes[index]=rice_unzigzag(z);},thread))
                    error=true;
                if(!error&&!rice_check_stream_end(bit,end_bit,unpredictable,rice_index_bits(codes_in_stream),check_bit))
                    error=true;
                if(thread==0)
                {
                    unpredictable_num=error?0:unpredictable;
                    code_num=error?0:codes_in_stream;
                    value_bit=check_bit;
                    if(error)
                        rice.error_flags[partition_id]=1;
                    if(code_num>0)
                        compact_codes[0]=rice.first_codes[partition_id];
                }
            }
            __syncthreads();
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
            // 码流解完了，再等参考slice
            rice_wait_references(rice,ticket,partition_num,thread);
            if(rice.spatial_residual)
                for(uint32_t index=thread;index<point_count;index+=rice_thread_num)
                    residual_valid[index]=0;
            rice_for_each_level<rice_level_pass_e::decompress_labels,true>(arguments,rice,level_order,level_begins,level_num,point_begin,point_count,eb_multipliers,nullptr,nullptr,thread,[&](const rice_level_point_c&point)
            {
                uint32_t predicted_label;
                if(!rice_point_cross_label(rice,point,predicted_label))
                    predicted_label=rice_predict_label_point(point,labels);
                labels[point.position]=predicted_label^symbols[point.position];
            });
            // 要预测的点按预测位置的先后取拼紧的码
            uint32_t rank_begin=0;
            for(uint32_t round_begin=0;round_begin<point_count;round_begin+=rice_thread_num)
            {
                uint32_t position=round_begin+thread;
                bool has_code=position<point_count&&!arguments.label_is_constant[labels[position]];
                uint32_t mask=__ballot_sync(full_warp_mask,has_code);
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
                if(has_code&&rank<code_num)
                {
                    codes[position]=compact_codes[rank];
                    code_positions[rank]=position;
                }
                rank_begin+=round_count;
                __syncthreads();
            }
            if(thread==0&&rank_begin!=code_num)
                rice.error_flags[partition_id]=1;
            for(uint32_t rank=thread;rank<unpredictable_num;rank+=rice_thread_num)
            {
                uint32_t index=unpredictable_index(rank);
                if(index<code_num&&index<rank_begin)
                    reconstructed[code_positions[index]]=__uint_as_float(rice_window(rice.words,value_bit+32ull*rank));
            }
            __syncthreads();
            rice_for_each_level<rice_level_pass_e::decompress_two_label_values,true>(arguments,rice,level_order,level_begins,level_num,point_begin,point_count,eb_multipliers,nullptr,nullptr,thread,[&](const rice_level_point_c&point)
            {
                uint32_t position=point.position,actual_label=labels[position];
                float reconstructed_value=arguments.label_constant_values[actual_label];
                if(!arguments.label_is_constant[actual_label])
                {
                    float cross_prediction=0;
                    bool uses_cross=rice_point_cross_label_value(rice,point,actual_label,cross_prediction);
                    if(point.code==INT32_MIN)
                        reconstructed_value=reconstructed[position];
                    else
                    {
                        float prediction=rice_two_label_prediction(point,arguments.reference_num,rice,labels,reconstructed,residuals,residual_valid,actual_label,uses_cross,cross_prediction);
                        reconstructed_value=prediction+(float)point.code*(2.0f*(arguments.label_abs_eb[actual_label]*point.eb_multiplier));
                    }
                    if(rice.spatial_residual&&uses_cross)
                    {
                        residuals[position]=reconstructed_value-cross_prediction;
                        residual_valid[position]=1;
                    }
                }
                reconstructed[position]=reconstructed_value;
                rice.point_order_values[point.point_id]=reconstructed_value;
                rice.point_order_labels[point.point_id]=actual_label;
                if(arguments.reconstructed_values)
                {
                    arguments.reconstructed_values[point_begin+position]=reconstructed_value;
                    rice.prediction_order_labels[point_begin+position]=actual_label;
                }
            });
            rice_leave_slice(rice,ticket,thread);
        }

        // 误差统计（只为验证）：第b个block统计第b/partition_num个slice的第b%partition_num个partition。各线程按位置间隔rice_thread_num累加，
        // 再按固定的顺序两两合并，结果和运行次数无关。误差除以误差界一样大时取预测位置靠前的点，和CPU上逐点统计的结果相同
        __global__ void __launch_bounds__(rice_thread_num) rice_error_statistics_kernel(const uint64_t*point_offsets,const int*prediction_sequences,const float*values,const float*reconstructed_values,const uint8_t*labels,const rice_slice_c*slices,uint64_t point_num,uint32_t partition_num,gpu_error_statistics_c*statistics)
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
                double error=(double)value-(double)reconstructed_values[value_offset+point_begin+position];
                uint32_t label_id=labels?labels[value_offset+point_begin+position]:0;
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

        // 共享内存：重建值，每组（每批）的比特数和起点；两种标签时有两串码，再加各点的标签和标签符号，
        // 跨slice预测加残差补偿时再加各点的残差和“有残差”标志。两种标签解压时不放码的条目和起点，标志都用字节
        size_t rice_shared_byte_num(uint32_t maximum_point_count,bool two_labels,bool spatial_residual,
            bool decompression)
        {
            uint32_t group_num=(maximum_point_count+31)/32;
            if(two_labels&&decompression)
                return 4*((size_t)rice_two_label_decompression_residual_offset(maximum_point_count)+
                    (spatial_residual?maximum_point_count:0))+(spatial_residual?maximum_point_count:0);
            if(two_labels&&spatial_residual)
                return 4*((size_t)rice_two_label_residual_offset(maximum_point_count,group_num)+maximum_point_count)+
                    maximum_point_count;
            if(two_labels)
                return 4*(size_t)rice_two_label_residual_offset(maximum_point_count,group_num);
            return (size_t)maximum_point_count*sizeof(float)+2*(size_t)group_num*sizeof(uint32_t);
        }

        // 把按预测顺序的值放回点编号顺序：第i个预测位置的点编号是prediction_sequences[i]
        template<typename T>
        __global__ void restore_point_order_kernel(const int*prediction_sequences,const T*prediction_order,T*point_order,uint64_t point_num)
        {
            uint64_t index=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
            if(index<point_num)
                point_order[prediction_sequences[index]]=prediction_order[index];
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
        unique_ptr<device_buffer_c<int>> partition_point_ids,prediction_sequences,reference_ids,original_to_prediction_order;
        unique_ptr<device_buffer_c<uint8_t>> head_ids,fallback_flags;
        unique_ptr<device_buffer_c<float>> weights;
        // 按层预测用的排列，层数超过max_codec_level_num的partition存在时为空，退回按步预测
        unique_ptr<device_buffer_c<uint16_t>> level_order;
        unique_ptr<device_buffer_c<uint32_t>> level_offsets,level_nums;
        unique_ptr<device_buffer_c<uint16_t>> level_references;
        unique_ptr<device_buffer_c<float>> level_weights;
        unique_ptr<device_buffer_c<int>> level_point_ids;
        // Rice压缩的decoupled look-back状态和领号计数，分配一次、清零一次，以后每次启动换一个编号
        unique_ptr<device_buffer_c<unsigned long long>> rice_lookback_states;
        unique_ptr<device_buffer_c<uint32_t>> rice_ticket;
        uint32_t rice_epoch=0;
        // Rice压缩、解压用的显存，预处理时分配好，各slice重复使用；误差界倍数只和partition的点数有关，上传一次
        struct rice_workspace_c
        {
            // word_bound：码流缓冲区的字数，slice_word_bound：一个slice的码流最多占的字数，slice_capacity：按点和按partition的缓冲区能放几个slice
            // stream_byte_num：上一次压缩的码流字节数，dirty_byte_num：码流缓冲区开头这么多字节可能不是0，下次压缩前要清零
            uint64_t word_bound=0,slice_word_bound=0,dirty_byte_num=0,stream_byte_num=0;
            uint32_t slice_capacity=0;
            unique_ptr<device_buffer_c<rice_slice_c>> slices;
            unique_ptr<device_buffer_c<uint32_t>> done_flags;
            vector<float> host_eb_multipliers;
            vector<uint64_t> host_multiplier_offsets;
            unique_ptr<device_buffer_c<float>> eb_multipliers,inverse_eb_multipliers,values,reconstructed_values,point_order_values;
            unique_ptr<device_buffer_c<uint64_t>> multiplier_offsets;
            unique_ptr<device_buffer_c<uint32_t>> words,byte_nums,error_flags,run_positions,run_values;
            unique_ptr<device_buffer_c<int32_t>> first_codes;
            unique_ptr<device_buffer_c<unsigned long long>> byte_offsets;
            unique_ptr<device_buffer_c<int32_t>> codes,compact_codes;
            unique_ptr<device_buffer_c<int>> code_positions;
            unique_ptr<device_buffer_c<unsigned long long>> byte_begins;
            unique_ptr<device_buffer_c<uint32_t>> label_one_counts;
            unique_ptr<device_buffer_c<uint8_t>> point_order_labels,prediction_order_labels;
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

        // 一批slice各自的参数。参考slice在同一批里时读这一批的重建值和标签，并等它的同一个partition；不在时它必须已经留在显存里
        vector<rice_slice_c> rice_batch_slices(const vector<const gpu_value_codec_input_c*>&inputs)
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
                        values=workspace.reconstructed_values->data+(uint64_t)found->second*point_num;
                        labels=workspace.prediction_order_labels->data+(uint64_t)found->second*point_num;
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
                if(codec_input.slice_index>=0)
                    batch_positions[codec_input.slice_index]=position;
            }
            return slices;
        }

        // 把这一批第position个slice按预测顺序的重建值（两种标签时还有标签）留在显存里，给后面批次的slice做跨slice预测
        void keep_rice_reconstruction(int64_t slice_index,uint32_t position,bool two_labels)
        {
            if(slice_index<0)
                return;
            uint64_t point_num=input.point_num,offset=(uint64_t)position*point_num;
            reference_slice_c&slice=new_reference_slice((uint32_t)slice_index,true,two_labels);
            check_cuda(cudaMemcpyAsync(slice.values->data,rice_workspace->reconstructed_values->data+offset,point_num*sizeof(float),cudaMemcpyDeviceToDevice),"cudaMemcpy");
            if(two_labels)
                check_cuda(cudaMemcpyAsync(slice.labels->data,rice_workspace->prediction_order_labels->data+offset,point_num,cudaMemcpyDeviceToDevice),"cudaMemcpy");
        }

        // 准备好Rice的显存，误差界倍数和上次不同才重新上传；返回压缩、解压共用的参数
        codec_arguments_c rice_codec_arguments(const gpu_value_codec_input_c&codec_input)
        {
            uint32_t partition_num=input.partition_num;
            uint64_t point_num=input.point_num;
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
            // 误差界倍数在预处理时上传，之后每个slice的输入不带倍数（multiplier_offsets为空）
            if(codec_input.multiplier_offsets.empty()&&workspace.host_multiplier_offsets.size()!=partition_num)
                throw runtime_error("Rice的误差界倍数还没有上传");
            if(!codec_input.multiplier_offsets.empty()&&(codec_input.eb_multipliers.size()!=workspace.eb_multipliers->size||codec_input.multiplier_offsets.size()!=partition_num))
                throw runtime_error("Rice的误差界倍数和预处理时的不一致");
            if(!codec_input.multiplier_offsets.empty()&&(workspace.host_eb_multipliers!=codec_input.eb_multipliers||workspace.host_multiplier_offsets!=codec_input.multiplier_offsets))
            {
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
            return arguments;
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
            workspace.byte_offsets=make_unique<device_buffer_c<unsigned long long>>(stream_num);
            workspace.byte_nums=make_unique<device_buffer_c<uint32_t>>(stream_num);
            workspace.first_codes=make_unique<device_buffer_c<int32_t>>(stream_num);
            workspace.run_positions=make_unique<device_buffer_c<uint32_t>>(2*point_num);
            workspace.run_values=make_unique<device_buffer_c<uint32_t>>(2*point_num);
            workspace.error_flags=make_unique<device_buffer_c<uint32_t>>(stream_num);
            workspace.done_flags=make_unique<device_buffer_c<uint32_t>>(stream_num);
            workspace.codes=make_unique<device_buffer_c<int32_t>>(point_num);
            workspace.compact_codes=make_unique<device_buffer_c<int32_t>>(point_num);
            workspace.code_positions=make_unique<device_buffer_c<int>>(point_num);
            workspace.label_one_counts=make_unique<device_buffer_c<uint32_t>>(stream_num);
            workspace.point_order_labels=make_unique<device_buffer_c<uint8_t>>(point_num);
            workspace.prediction_order_labels=make_unique<device_buffer_c<uint8_t>>(point_num);
            workspace.byte_begins=make_unique<device_buffer_c<unsigned long long>>(stream_num+1);
            workspace.slices=make_unique<device_buffer_c<rice_slice_c>>(slice_num);
            rice_lookback_states=make_unique<device_buffer_c<unsigned long long>>(stream_num);
            check_cuda(cudaMemset(rice_lookback_states->data,0,stream_num*sizeof(unsigned long long)),"cudaMemset");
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
            arguments.head_ids=head_ids->data;
            arguments.fallback_flags=fallback_flags->data;
            arguments.weights=weights->data;
            arguments.eb_multipliers=eb_multipliers.data;
            arguments.inverse_eb_multipliers=inverse_eb_multipliers.data;
            arguments.prediction_sequences=prediction_sequences->data;
            return arguments;
        }
    };

    gpu_spatial_preprocessor_c::~gpu_spatial_preprocessor_c()=default;

    gpu_spatial_preprocessor_c::gpu_spatial_preprocessor_c(const gpu_spatial_preprocessing_input_c&input)
    {
        implementation=make_unique<implementation_c>();
        implementation_c&state=*implementation;
        state.input=input;
        if(input.dim==0||input.dim>max_dim)
            throw runtime_error("GPU预处理只支持1到"+to_string(max_dim)+"维坐标");
        if(input.head_num==0||input.head_num>max_head_num||(input.head_num&(input.head_num-1))!=0)
            throw runtime_error("GPU反向构造的头数必须是不超过"+to_string(max_head_num)+"的2的幂");
        if(max(input.candidate_num,input.reference_num)>max_query_num)
            throw runtime_error("GPU反向构造每次最多搜索"+to_string(max_query_num)+"个点");
        if(input.partition_num==0||(input.partition_num&(input.partition_num-1))!=0||input.partition_num>input.point_num)
            throw runtime_error("partition数量必须是不超过点数的2的幂");
        if(!input.point_coords||input.point_num==0||input.point_num>(uint64_t)numeric_limits<int>::max())
            throw runtime_error("GPU预处理的点数必须在1到2^31-1之间");
        if(input.leaf_point_num==0)
            throw runtime_error("kd树叶节点点数必须是正数");

        // 主机按点数推演每一层的分段和kd树的形状
        auto partition_start_time=gpu_timing_now();
        partition_plan_c plan=plan_partitions(input.point_num,input.partition_num,input.leaf_point_num);
        uint32_t partition_num=input.partition_num;
        state.point_offsets=plan.point_offsets;
        state.reference_offsets.assign(partition_num+1,0);
        uint32_t maximum_word_num=0;
        uint64_t largest_point_num=0;
        for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
        {
            uint64_t point_num=plan.point_offsets[partition_id+1]-plan.point_offsets[partition_id];
            uint64_t block_num=plan.block_offsets[partition_id+1]-plan.block_offsets[partition_id];
            largest_point_num=max(largest_point_num,point_num);
            state.reference_offsets[partition_id+1]=state.reference_offsets[partition_id]+standard_reference_offset(point_num,input.reference_num);
            maximum_word_num=max(maximum_word_num,shared_layout_c(input.dim,point_num,block_num).word_num);
        }
        output.point_offsets=state.point_offsets;
        output.reference_offsets=state.reference_offsets;
        output.block_num=plan.block_offsets.back();
        output.split_level_num=plan.levels.size()-1;
        output.shared_memory_byte_num=maximum_word_num*4;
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
        // 共享内存够每个SM放4个block时，让寄存器也够放4个：8个头以内每个block最多256个线程，每个线程可以用64个寄存器；
        // 16个头时每个block有512个线程，每个线程只能用32个寄存器，有少量溢出，但比只放2个block快约1.4倍
        void(*kernel)(kernel_arguments_c)=input.head_num*threads_per_head>256?multi_head_reverse_construction_kernel<512>:multi_head_reverse_construction_kernel<256>;
        check_cuda(cudaFuncGetAttributes(&attributes,kernel),"cudaFuncGetAttributes");
        // 最大的partition放不进这块GPU时（比如在别的设备上压缩的大partition）不报错，写明原因后返回，由调用方改在CPU上做
        uint64_t shared_byte_num=(uint64_t)output.shared_memory_byte_num+attributes.sharedSizeBytes;
        uint32_t grid_bits=input.grid_bits;
        if(largest_point_num>=(1u<<16))
            output.limit_reason="最大的partition有"+to_string(largest_point_num)+"个点，超过65535（最近点缓存里的点编号用16位）";
        else if(grid_bits!=partition_grid_small_bits(input.dim))
            output.limit_reason="网格每维用"+to_string(grid_bits)+"位，GPU只支持每维"+to_string(partition_grid_small_bits(input.dim))+"位、一个点的坐标打包进一个32位整数";
        else if(shared_byte_num>property.sharedMemPerBlockOptin)
            output.limit_reason="最大的partition需要"+to_string(shared_byte_num)+"字节共享内存，超过了每个thread block最多"+to_string(property.sharedMemPerBlockOptin)+"字节";
        if(!output.limit_reason.empty())
            return;
        check_cuda(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,output.shared_memory_byte_num),"cudaFuncSetAttribute");
        int active_block_num=0;
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_block_num,kernel,input.head_num*threads_per_head,output.shared_memory_byte_num),"cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        output.active_blocks_per_sm=active_block_num;

        // 分配显存，上传坐标和partition的结构，上传不计时
        auto allocation_start_time=gpu_timing_now();
        uint64_t point_num=input.point_num,dim=input.dim;
        device_buffer_c<float> coords(point_num*dim);
        copy_between_host_and_device(coords.data,input.point_coords,point_num*dim*sizeof(float),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        state.device_point_offsets=make_unique<device_buffer_c<uint64_t>>(plan.point_offsets.size());
        state.device_reference_offsets=make_unique<device_buffer_c<uint64_t>>(state.reference_offsets.size());
        device_buffer_c<uint64_t>&point_offsets=*state.device_point_offsets,&reference_offsets=*state.device_reference_offsets;
        device_buffer_c<uint64_t> block_offsets(plan.block_offsets.size());
        device_buffer_c<int> block_children(plan.block_children.size());
        device_buffer_c<uint32_t> block_ranges(plan.block_ranges.size());
        point_offsets.upload(plan.point_offsets);
        block_offsets.upload(plan.block_offsets);
        reference_offsets.upload(state.reference_offsets);
        block_children.upload(plan.block_children);
        block_ranges.upload(plan.block_ranges);
        check_cuda(cudaDeviceSynchronize(),"cudaDeviceSynchronize");
        output.allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();

        partition_start_time=gpu_timing_now();
        state.partition_point_ids=make_unique<device_buffer_c<int>>(point_num);
        device_buffer_c<float> block_bounds(plan.block_offsets.back()*2*dim);
        // 逐层切分，得到partition和每个partition的kd树
        split_into_kd_trees(plan,coords.data,input.dim,point_num,nullptr,point_num,state.partition_point_ids->data,block_bounds.data);
        // 换成每个partition的整数网格坐标，见canonical_math.hpp
        uint64_t block_total=plan.block_offsets.back();
        device_buffer_c<float> grid_lower(partition_num*dim);
        device_buffer_c<double> grid_spacing(partition_num);
        device_buffer_c<uint32_t> grid_coords(point_num);
        partition_grid_kernel<<<grid_size(partition_num,256),256>>>(partition_num,input.dim,grid_bits,block_offsets.data,block_bounds.data,grid_lower.data,grid_spacing.data);
        grid_coords_kernel<<<grid_size(point_num,256),256>>>(point_num,input.dim,grid_bits,partition_num,point_offsets.data,coords.data,state.partition_point_ids->data,grid_lower.data,grid_spacing.data,grid_coords.data);
        grid_bounds_kernel<<<grid_size(block_total,256),256>>>(block_total,input.dim,grid_bits,partition_num,block_offsets.data,grid_lower.data,grid_spacing.data,block_bounds.data);
        check_cuda(cudaGetLastError(),"启动网格坐标的kernel");
        check_cuda(cudaDeviceSynchronize(),"GPU划分partition");
        output.partition_time=plan_time+chrono::duration<double>(gpu_timing_now()-partition_start_time).count();

        uint64_t total_reference_num=state.reference_offsets.back();
        state.prediction_sequences=make_unique<device_buffer_c<int>>(point_num);
        state.head_ids=make_unique<device_buffer_c<uint8_t>>(point_num);
        state.reference_ids=make_unique<device_buffer_c<int>>(total_reference_num);
        device_buffer_c<int> error_codes(partition_num);
        device_buffer_c<uint32_t> reverse_layers(point_num);
        check_cuda(cudaMemset(state.prediction_sequences->data,0xff,point_num*sizeof(int)),"cudaMemset");
        check_cuda(cudaMemset(error_codes.data,0,partition_num*sizeof(int)),"cudaMemset");
        check_cuda(cudaMemset(reverse_layers.data,0,point_num*sizeof(uint32_t)),"cudaMemset");
        kernel_arguments_c arguments;
        arguments.dim=input.dim;
        arguments.head_num=input.head_num;
        arguments.candidate_num=input.candidate_num;
        arguments.reference_num=input.reference_num;
        arguments.point_offsets=point_offsets.data;
        arguments.block_offsets=block_offsets.data;
        arguments.reference_offsets=reference_offsets.data;
        arguments.grid_bits=grid_bits;
        arguments.grid_coords=grid_coords.data;
        arguments.original_ids=state.partition_point_ids->data;
        arguments.block_bounds=block_bounds.data;
        arguments.block_children=block_children.data;
        arguments.block_ranges=block_ranges.data;
        arguments.prediction_sequences=state.prediction_sequences->data;
        arguments.head_ids=state.head_ids->data;
        arguments.reference_ids=state.reference_ids->data;
        arguments.error_codes=error_codes.data;
        arguments.reverse_layers=reverse_layers.data;
        gpu_timer_c timer;
        timer.start();
        kernel<<<partition_num,input.head_num*threads_per_head,output.shared_memory_byte_num>>>(arguments);
        output.kernel_time=timer.stop("反向构造kernel");
        vector<int> host_error_codes;
        error_codes.download(host_error_codes);
        for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
            if(host_error_codes[partition_id]!=no_error)
                throw runtime_error("GPU反向构造在第"+to_string(partition_id)+"个partition出错："+error_text(host_error_codes[partition_id]));
        if(count_negative(state.prediction_sequences->data,point_num)>0)
            throw runtime_error("GPU反向构造没有覆盖所有点");

        if(input.compute_rbf_weights)
        {
            state.weights=make_unique<device_buffer_c<float>>(total_reference_num);
            state.fallback_flags=make_unique<device_buffer_c<uint8_t>>(point_num);
            rbf_arguments_c rbf_arguments;
            rbf_arguments.dim=input.dim;
            rbf_arguments.reference_num=input.reference_num;
            rbf_arguments.partition_num=partition_num;
            rbf_arguments.total_point_num=point_num;
            rbf_arguments.squared_shape=input.rbf_shape*input.rbf_shape;
            rbf_arguments.nugget=input.rbf_nugget;
            rbf_arguments.tiny=(float)1e-12;
            rbf_arguments.point_offsets=point_offsets.data;
            rbf_arguments.reference_offsets=reference_offsets.data;
            rbf_arguments.point_coords=coords.data;
            rbf_arguments.prediction_sequences=state.prediction_sequences->data;
            rbf_arguments.reference_ids=state.reference_ids->data;
            rbf_arguments.weights=state.weights->data;
            rbf_arguments.fallback_flags=state.fallback_flags->data;
            timer.start();
            if(input.reference_num==10)
                rbf_weight_kernel<10><<<grid_size(point_num,128),128>>>(rbf_arguments);
            else
                rbf_weight_kernel<0><<<grid_size(point_num,128),128>>>(rbf_arguments);
            output.rbf_time=timer.stop("RBF权重kernel");
        }
        if(input.remap_to_prediction_order)
        {
            state.original_to_prediction_order=make_unique<device_buffer_c<int>>(point_num);
            int*original_to_prediction_order=state.original_to_prediction_order->data;
            timer.start();
            check_cuda(cudaMemset(original_to_prediction_order,0xff,point_num*sizeof(int)),"cudaMemset");
            scatter_prediction_order_kernel<<<grid_size(point_num,256),256>>>(state.prediction_sequences->data,point_num,original_to_prediction_order);
            check_cuda(cudaGetLastError(),"启动预测顺序kernel");
            // 点数和预测位置数相同，有点没被记到就说明预测序列有重复或者漏点
            if(count_negative(original_to_prediction_order,point_num)>0)
                throw runtime_error("GPU反向构造的预测序列有重复或者遗漏的点");
            remap_references_kernel<<<grid_size(total_reference_num,256),256>>>(state.reference_ids->data,total_reference_num,original_to_prediction_order);
            output.remap_time=timer.stop("预测顺序下标kernel");
            // 按层预测要的排列：每个partition一个warp，共享内存放各位置的层号
            state.level_order=make_unique<device_buffer_c<uint16_t>>(point_num);
            state.level_offsets=make_unique<device_buffer_c<uint32_t>>((uint64_t)partition_num*(max_codec_level_num+1));
            state.level_nums=make_unique<device_buffer_c<uint32_t>>(partition_num);
            size_t level_shared_byte_num=(size_t)state.maximum_point_count()*sizeof(uint16_t);
            if(level_shared_byte_num>48*1024-max_codec_level_num*sizeof(uint32_t))
                check_cuda(cudaFuncSetAttribute(level_order_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)level_shared_byte_num),"cudaFuncSetAttribute");
            timer.start();
            level_order_kernel<<<partition_num,32,level_shared_byte_num>>>(point_offsets.data,reference_offsets.data,input.reference_num,state.reference_ids->data,state.level_order->data,state.level_offsets->data,state.level_nums->data);
            output.level_time=timer.stop("按层排列kernel");
            vector<uint32_t> host_level_nums;
            state.level_nums->download(host_level_nums);
            output.max_level_num=*max_element(host_level_nums.begin(),host_level_nums.end());
            if(output.max_level_num>max_codec_level_num)
            {
                state.level_order.reset();
                state.level_offsets.reset();
                state.level_nums.reset();
            }
            else
            {
                timer.start();
                state.level_references=make_unique<device_buffer_c<uint16_t>>(point_num*input.reference_num);
                state.level_weights=make_unique<device_buffer_c<float>>(point_num*input.reference_num);
                state.level_point_ids=make_unique<device_buffer_c<int>>(point_num);
                level_layout_kernel<<<partition_num,256>>>(point_offsets.data,reference_offsets.data,input.reference_num,state.reference_ids->data,state.weights->data,state.prediction_sequences->data,state.level_order->data,state.level_references->data,state.level_weights->data,state.level_point_ids->data);
                output.level_time+=timer.stop("按层重排kernel");
            }
        }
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
        check_destination_num(destinations.head_ids.size(),"head_ids");
        check_destination_num(destinations.reference_ids.size(),"reference_ids");
        check_destination_num(destinations.rbf_weights.size(),"rbf_weights");
        check_destination_num(destinations.rbf_fallback_flags.size(),"rbf_fallback_flags");
        if(!state.weights&&(!destinations.rbf_weights.empty()||!destinations.rbf_fallback_flags.empty()))
            throw runtime_error("没有在GPU上算RBF权重，却要下载权重");
        if(!state.original_to_prediction_order&&destinations.original_to_prediction_order)
            throw runtime_error("没有在GPU上算预测顺序下标，却要下载它");
        gpu_transfer_scope_c transfer;
        staged_downloader_c downloader(state.input.thread_num);
        downloader.download(state.partition_point_ids->data,state.point_offsets,destinations.partition_point_ids);
        downloader.download(state.prediction_sequences->data,state.point_offsets,destinations.prediction_sequences);
        downloader.download(state.head_ids->data,state.point_offsets,destinations.head_ids);
        downloader.download(state.reference_ids->data,state.reference_offsets,destinations.reference_ids);
        if(state.weights)
        {
            downloader.download(state.weights->data,state.reference_offsets,destinations.rbf_weights);
            downloader.download(state.fallback_flags->data,state.point_offsets,destinations.rbf_fallback_flags);
        }
        if(destinations.original_to_prediction_order)
            downloader.download(state.original_to_prediction_order->data,vector<uint64_t>{0,state.input.point_num},vector<int*>{destinations.original_to_prediction_order});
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
        copy_between_host_and_device(coords.data,point_coords,point_num*dim*sizeof(float),cudaMemcpyHostToDevice,"cudaMemcpy上传");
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
        split_into_kd_trees(plan,coords.data,dim,candidate_num,device_candidate_ids.data,point_num,tree_ids.data,block_bounds.data);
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
        copy_between_host_and_device(values.data,input.values,point_num*sizeof(float),cudaMemcpyHostToDevice,"cudaMemcpy上传");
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
        // 下载不计时：按预测顺序的结果给后面的slice用，按点编号的解压结果只为写文件和统计误差
        if(input.downloads_prediction_order)
        {
            reconstructed_values.download(output.prediction_order_values);
            decoded_labels.download(output.prediction_order_labels);
        }
        point_order_values.download(output.point_order_values);
        point_order_labels.download(output.point_order_labels);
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

    // 单标签、标签不是常量，或者两种标签、只有一个标签要预测
    bool rice_supports_labels(const gpu_value_codec_input_c&input)
    {
        if(input.label_num==1)
            return !input.label_is_constant[0];
        return input.label_num==2&&input.label_is_constant[0]!=input.label_is_constant[1];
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
        bool two_labels=first.label_num==2,spatial_residual=false;
        for(const gpu_value_quantization_input_c*input:inputs)
        {
            if(!state.level_order||!rice_supports_labels(*input))
                throw runtime_error("Rice编码只支持单标签、标签不是常量，或者两种标签、只有一个标签要预测的slice，还要有按层预测的排列");
            if(input->label_num!=first.label_num)
                throw runtime_error("同一批slice的标签数要相同");
            spatial_residual|=input->spatial_residual;
        }
        if(state.input.reference_num>rice_max_reference_num)
            throw runtime_error("Rice编码最多支持"+to_string(rice_max_reference_num)+"个参考点");
        auto allocation_start_time=gpu_timing_now();
        codec_arguments_c arguments=state.rice_codec_arguments(first);
        state.ensure_rice_capacity(slice_num);
        implementation_c::rice_workspace_c&workspace=*state.rice_workspace;
        for(uint32_t position=0;position<slice_num;position++)
            copy_between_host_and_device(workspace.values->data+(uint64_t)position*point_num,inputs[position]->values,point_num*sizeof(float),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        vector<rice_slice_c> slices=state.rice_batch_slices(vector<const gpu_value_codec_input_c*>(inputs.begin(),inputs.end()));
        copy_between_host_and_device(workspace.slices->data,slices.data(),slice_num*sizeof(rice_slice_c),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        state.rice_epoch=state.rice_epoch%65535+1;
        // 码流按位或写进去，上次用过的部分先清零
        check_cuda(cudaMemsetAsync(workspace.words->data,0,workspace.dirty_byte_num),"cudaMemset");
        check_cuda(cudaMemsetAsync(workspace.done_flags->data,0,stream_num*sizeof(uint32_t)),"cudaMemset");
        double allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();
        arguments.values=workspace.values->data;
        arguments.reconstructed_values=workspace.reconstructed_values->data;
        rice_arguments_c rice{};
        rice.slices=workspace.slices->data;
        rice.done_flags=workspace.done_flags->data;
        rice.point_num=point_num;
        rice.words=workspace.words->data;
        rice.codes=workspace.codes->data;
        rice.compact_codes=workspace.compact_codes->data;
        rice.code_positions=workspace.code_positions->data;
        rice.run_positions=workspace.run_positions->data;
        rice.run_values=workspace.run_values->data;
        rice.partition_byte_offsets=workspace.byte_offsets->data;
        rice.partition_byte_nums=workspace.byte_nums->data;
        rice.first_codes=workspace.first_codes->data;
        rice.lookback_states=state.rice_lookback_states->data;
        rice.level_references=state.level_references->data;
        rice.level_weights=state.level_weights->data;
        rice.level_point_ids=state.level_point_ids->data;
        rice.ticket=state.rice_ticket->data;
        rice.epoch=state.rice_epoch;
        rice.label_comparison=(uint8_t)first.label_comparison;
        rice.label_threshold=first.label_threshold;
        rice.label_one_counts=workspace.label_one_counts->data;
        rice.point_order_labels=workspace.point_order_labels->data;
        rice.prediction_order_labels=workspace.prediction_order_labels->data;
        rice.active_level_counts=state.active_level_counts?state.active_level_counts->data:nullptr;
        size_t shared_byte_num=rice_shared_byte_num(state.maximum_point_count(),two_labels,spatial_residual,false);
        // 压缩kernel不预读：少占寄存器，每个SM能多放block；两种标签、partition有4096个点、加残差补偿时，
        // 标签和标签猜错没有用位存，共享内存约40KB，每个SM放得下4个block。在A100上定的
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
        gpu_timer_c timer;
        timer.start();
        kernel<<<(uint32_t)stream_num,rice_thread_num,shared_byte_num>>>(arguments,state.level_order->data,state.level_offsets->data,state.level_nums->data,rice,partition_num);
        double kernel_time=timer.stop("Rice压缩kernel");
        for(uint32_t position=0;position<slice_num;position++)
        {
            state.keep_rice_reconstruction(inputs[position]->keep_slice,position,two_labels);
            // 一批的时间都记在第一个slice上
            outputs[position]->allocation_time=position==0?allocation_time:0;
            outputs[position]->kernel_time=position==0?kernel_time:0;
        }
        // 码流和各partition的字节数只为写文件，重建值和标签只为统计误差和给后面的slice用，下载都不计时。
        // 误差统计只为验证，在GPU上算，和下载一起不计时
        gpu_transfer_scope_c transfer;
        vector<gpu_error_statistics_c> host_statistics(stream_num);
        {
            device_buffer_c<gpu_error_statistics_c> statistics(stream_num);
            gpu_timer_c statistics_timer;
            statistics_timer.start();
            rice_error_statistics_kernel<<<(uint32_t)stream_num,rice_thread_num>>>(arguments.point_offsets,arguments.prediction_sequences,workspace.values->data,workspace.reconstructed_values->data,two_labels?workspace.prediction_order_labels->data:nullptr,workspace.slices->data,point_num,partition_num,statistics.data);
            check_cuda(cudaGetLastError(),"启动误差统计kernel");
            printf("GPU error statistics kernel time (excluded from reported time)= %f s\n",statistics_timer.stop("误差统计kernel"));
            copy_between_host_and_device(host_statistics.data(),statistics.data,stream_num*sizeof(gpu_error_statistics_c),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        }
        vector<unsigned long long> host_offsets(stream_num);
        vector<uint32_t> host_byte_nums(stream_num),host_one_counts;
        vector<int32_t> host_first_codes(stream_num);
        copy_between_host_and_device(host_offsets.data(),workspace.byte_offsets->data,stream_num*sizeof(unsigned long long),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        copy_between_host_and_device(host_byte_nums.data(),workspace.byte_nums->data,stream_num*sizeof(uint32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        copy_between_host_and_device(host_first_codes.data(),workspace.first_codes->data,stream_num*sizeof(int32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        if(two_labels)
        {
            host_one_counts.resize(stream_num);
            copy_between_host_and_device(host_one_counts.data(),workspace.label_one_counts->data,stream_num*sizeof(uint32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        }
        uint64_t total=0;
        for(uint64_t stream=0;stream<stream_num;stream++)
        {
            if(host_offsets[stream]!=total)
                throw runtime_error("Rice压缩各partition的起点不连续");
            total+=host_byte_nums[stream];
        }
        if(total+rice_tail_word_num*sizeof(uint32_t)>workspace.word_bound*sizeof(uint32_t))
            throw runtime_error("Rice码流超出预留的显存");
        workspace.dirty_byte_num=(total+3)/4*4;
        workspace.stream_byte_num=total;
        for(uint32_t position=0;position<slice_num;position++)
        {
            gpu_rice_compression_output_c&output=*outputs[position];
            uint64_t stream_begin=(uint64_t)position*partition_num,offset=(uint64_t)position*point_num;
            output.partition_byte_nums.assign(host_byte_nums.begin()+stream_begin,host_byte_nums.begin()+stream_begin+partition_num);
            output.first_codes.assign(host_first_codes.begin()+stream_begin,host_first_codes.begin()+stream_begin+partition_num);
            uint64_t byte_begin=host_offsets[stream_begin],byte_num=accumulate(output.partition_byte_nums.begin(),output.partition_byte_nums.end(),(uint64_t)0);
            // 只有一个slice、不要求下载时码流留在显存里，写文件时用rice_download_stream
            if(output.downloads_stream||slice_num>1)
            {
                output.bytes.resize(byte_num);
                copy_between_host_and_device(output.bytes.data(),(const uint8_t*)workspace.words->data+byte_begin,byte_num,cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            }
            output.partition_statistics.assign(host_statistics.begin()+stream_begin,host_statistics.begin()+stream_begin+partition_num);
            if(two_labels)
            {
                uint64_t one_num=accumulate(host_one_counts.begin()+stream_begin,host_one_counts.begin()+stream_begin+partition_num,(uint64_t)0);
                output.label_point_nums[0]=point_num-one_num;
                output.label_point_nums[1]=one_num;
            }
            if(!output.downloads_reconstruction)
                continue;
            output.reconstructed_values.resize(point_num);
            copy_between_host_and_device(output.reconstructed_values.data(),workspace.reconstructed_values->data+offset,point_num*sizeof(float),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            if(two_labels)
            {
                output.point_order_labels.resize(point_num);
                output.prediction_order_labels.resize(point_num);
                copy_between_host_and_device(output.point_order_labels.data(),workspace.point_order_labels->data+offset,point_num,cudaMemcpyDeviceToHost,"cudaMemcpy下载");
                copy_between_host_and_device(output.prediction_order_labels.data(),workspace.prediction_order_labels->data+offset,point_num,cudaMemcpyDeviceToHost,"cudaMemcpy下载");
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
    void gpu_spatial_preprocessor_c::rice_upload_reconstruction(uint32_t slice_index,const std::vector<float>&values,const std::vector<uint8_t>&labels)
    {
        implementation_c&state=*implementation;
        if((!values.empty()&&values.size()!=state.input.point_num)||(!labels.empty()&&labels.size()!=state.input.point_num))
            throw runtime_error("上传的参考slice点数不对");
        gpu_transfer_scope_c transfer;
        implementation_c::reference_slice_c&slice=state.new_reference_slice(slice_index,!values.empty(),!labels.empty());
        if(!values.empty())
            slice.values->upload(values);
        else
            slice.values.reset();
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
        gpu_transfer_scope_c transfer;
        if(found->second.values)
            found->second.values->download(values);
        if(found->second.labels)
            found->second.labels->download(labels);
        return true;
    }

    void gpu_spatial_preprocessor_c::rice_release_reconstruction(uint32_t slice_index)
    {
        implementation->release_reference_slice(slice_index);
    }

    void gpu_spatial_preprocessor_c::rice_download_stream(std::vector<uint8_t>&destination)
    {
        implementation_c&state=*implementation;
        if(!state.rice_workspace)
            throw runtime_error("还没有在GPU上做过Rice压缩");
        gpu_transfer_scope_c transfer;
        uint64_t offset=destination.size(),byte_num=state.rice_workspace->stream_byte_num;
        destination.resize(offset+byte_num);
        copy_between_host_and_device(destination.data()+offset,state.rice_workspace->words->data,byte_num,cudaMemcpyDeviceToHost,"cudaMemcpy下载");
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
        bool two_labels=first.label_num==2,spatial_residual=false,writes_prediction_order=slice_num>1;
        for(const gpu_rice_decompression_input_c*input:inputs)
        {
            if(!state.level_order||!rice_supports_labels(*input))
                throw runtime_error("Rice解码只支持单标签、标签不是常量，或者两种标签、只有一个标签要预测的slice，还要有按层预测的排列");
            if(input->label_num!=first.label_num)
                throw runtime_error("同一批slice的标签数要相同");
            if(input->partition_byte_begins.size()!=partition_num+1||input->first_codes.size()!=partition_num)
                throw runtime_error("Rice码流的partition起点表或第0个码的表不完整");
            spatial_residual|=input->spatial_residual;
            writes_prediction_order|=input->downloads_prediction_order||input->keep_slice>=0;
        }
        if(state.input.reference_num>rice_max_reference_num)
            throw runtime_error("Rice编码最多支持"+to_string(rice_max_reference_num)+"个参考点");
        auto allocation_start_time=gpu_timing_now();
        codec_arguments_c arguments=state.rice_codec_arguments(first);
        state.ensure_rice_capacity(slice_num);
        implementation_c::rice_workspace_c&workspace=*state.rice_workspace;
        vector<unsigned long long> begins(stream_num+1);
        vector<int32_t> first_codes(stream_num);
        uint64_t byte_num=0;
        for(uint32_t position=0;position<slice_num;position++)
        {
            const gpu_rice_decompression_input_c&input=*inputs[position];
            for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
            {
                begins[(uint64_t)position*partition_num+partition_id]=byte_num+input.partition_byte_begins[partition_id];
                first_codes[(uint64_t)position*partition_num+partition_id]=input.first_codes[partition_id];
            }
            byte_num+=input.partition_byte_begins.back();
        }
        begins[stream_num]=byte_num;
        uint64_t word_num=(byte_num+3)/4;
        if(word_num+rice_tail_word_num>workspace.word_bound)
            throw runtime_error("Rice码流比预留的显存长");
        {
            // 上传码流和各partition的起点，码流后面清零，解码时可能多读
            gpu_transfer_scope_c transfer;
            check_cuda(cudaMemset(workspace.words->data+byte_num/4,0,(word_num-byte_num/4+rice_tail_word_num)*sizeof(uint32_t)),"cudaMemset");
            uint64_t byte_begin=0;
            for(const gpu_rice_decompression_input_c*input:inputs)
            {
                copy_between_host_and_device((uint8_t*)workspace.words->data+byte_begin,input->bytes,input->partition_byte_begins.back(),cudaMemcpyHostToDevice,"cudaMemcpy上传");
                byte_begin+=input->partition_byte_begins.back();
            }
            workspace.dirty_byte_num=max<uint64_t>(workspace.dirty_byte_num,word_num*4);
            copy_between_host_and_device(workspace.byte_begins->data,begins.data(),begins.size()*sizeof(unsigned long long),cudaMemcpyHostToDevice,"cudaMemcpy上传");
            copy_between_host_and_device(workspace.first_codes->data,first_codes.data(),first_codes.size()*sizeof(int32_t),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        }
        vector<rice_slice_c> slices=state.rice_batch_slices(vector<const gpu_value_codec_input_c*>(inputs.begin(),inputs.end()));
        copy_between_host_and_device(workspace.slices->data,slices.data(),slice_num*sizeof(rice_slice_c),cudaMemcpyHostToDevice,"cudaMemcpy上传");
        check_cuda(cudaMemsetAsync(workspace.error_flags->data,0,stream_num*sizeof(uint32_t)),"cudaMemset");
        check_cuda(cudaMemsetAsync(workspace.done_flags->data,0,stream_num*sizeof(uint32_t)),"cudaMemset");
        double allocation_time=chrono::duration<double>(gpu_timing_now()-allocation_start_time).count();
        // 按预测顺序的重建值：同一批里别的slice要参考、要留给后面的slice，或者要下载时才写
        arguments.reconstructed_values=writes_prediction_order?workspace.reconstructed_values->data:nullptr;
        rice_arguments_c rice{};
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
        rice.point_order_values=workspace.point_order_values->data;
        rice.point_order_labels=workspace.point_order_labels->data;
        rice.prediction_order_labels=workspace.prediction_order_labels->data;
        rice.level_references=state.level_references->data;
        rice.level_weights=state.level_weights->data;
        rice.level_point_ids=state.level_point_ids->data;
        size_t shared_byte_num=rice_shared_byte_num(state.maximum_point_count(),two_labels,spatial_residual,true);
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
        gpu_timer_c timer;
        timer.start();
        kernel<<<(uint32_t)stream_num,rice_thread_num,shared_byte_num>>>(arguments,state.level_order->data,state.level_offsets->data,state.level_nums->data,rice,partition_num);
        double kernel_time=timer.stop("Rice解压kernel");
        for(uint32_t position=0;position<slice_num;position++)
        {
            state.keep_rice_reconstruction(inputs[position]->keep_slice,position,two_labels);
            outputs[position]->allocation_time=position==0?allocation_time:0;
            outputs[position]->kernel_time=position==0?kernel_time:0;
        }
        gpu_transfer_scope_c transfer;
        vector<uint32_t> host_error_flags(stream_num);
        copy_between_host_and_device(host_error_flags.data(),workspace.error_flags->data,stream_num*sizeof(uint32_t),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
        for(uint64_t stream=0;stream<stream_num;stream++)
            if(host_error_flags[stream])
                throw runtime_error("第"+to_string(stream/partition_num)+"个slice第"+to_string(stream%partition_num)+"个partition的Rice码流有误");
        for(uint32_t position=0;position<slice_num;position++)
        {
            const gpu_rice_decompression_input_c&input=*inputs[position];
            gpu_value_reconstruction_output_c&output=*outputs[position];
            uint64_t offset=(uint64_t)position*point_num;
            auto download=[&](auto&destination,const auto*source)
            {
                destination.resize(point_num);
                copy_between_host_and_device(destination.data(),source+offset,point_num*sizeof(destination[0]),cudaMemcpyDeviceToHost,"cudaMemcpy下载");
            };
            download(output.point_order_values,workspace.point_order_values->data);
            if(input.downloads_prediction_order)
                download(output.prediction_order_values,workspace.reconstructed_values->data);
            if(two_labels)
            {
                download(output.point_order_labels,workspace.point_order_labels->data);
                if(input.downloads_prediction_order)
                    download(output.prediction_order_labels,workspace.prediction_order_labels->data);
            }
        }
    }

}
