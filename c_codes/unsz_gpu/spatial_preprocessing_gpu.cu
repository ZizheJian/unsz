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

        // 每个partition一个block。共享内存放这个partition的重建值，两种标签时后面再放标签，超过48 KB时要先声明
        template<bool two_labels,bool reconstructs>
        void launch_spatial_codec_kernel(uint32_t partition_num,uint32_t maximum_point_count,const codec_arguments_c&arguments)
        {
            size_t shared_byte_num=(size_t)maximum_point_count*(sizeof(float)+(two_labels?1:0));
            if(shared_byte_num>48*1024)
                check_cuda(cudaFuncSetAttribute(spatial_codec_kernel<two_labels,reconstructs>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared_byte_num),"cudaFuncSetAttribute");
            spatial_codec_kernel<two_labels,reconstructs><<<partition_num,32,shared_byte_num>>>(arguments);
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
}
