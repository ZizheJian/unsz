// GPU上的多头反向构造：一个thread block处理一个partition，partition的kd树和反向构造的状态都放在共享内存里。点编号留在全局内存里，只在距离正好相等时和写输出时读。
// 每一步的计算和multi_head_reverse_construction.tpp一一对应。距离用fmaf按维度依次累加，编译时用-fmad=false关掉自动合并乘加，所以结果和CPU版本逐位相同。
// 线程分工：每个头一个warp（32个线程）。搜索时整个warp一起沿kd树往下走，到了叶节点每个线程算一个点的距离。打分时每个候选点用1个线程。选点和标记由0号线程按头的编号依次完成。
#include "reverse_construction_gpu.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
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
                        check_cuda(cudaMemcpy(data,host.data(),size*sizeof(T),cudaMemcpyHostToDevice),"cudaMemcpy上传");
                }
                void download(vector<T>&host)
                {
                    host.resize(size);
                    if(size>0)
                        check_cuda(cudaMemcpy(host.data(),data,size*sizeof(T),cudaMemcpyDeviceToHost),"cudaMemcpy下载");
                }
        };

        // 一个partition在共享内存里的布局，以4字节为单位，各数组依次排列
        struct shared_layout_c
        {
            uint32_t coords,block_bounds,block_children,block_ranges,valid_num,compressed_bits,cached_nearest_ids,word_num;

            UNSZ_HOST_DEVICE shared_layout_c(uint32_t dim,uint32_t point_num,uint32_t block_num)
            {
                word_num=0;
                coords=word_num;
                word_num+=point_num*dim;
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
                cached_nearest_ids=word_num;
                word_num+=point_num;
            }
        };

        struct kernel_arguments_c
        {
            uint32_t dim,head_num,candidate_num,reference_num;
            const uint64_t*point_offsets,*block_offsets,*reference_offsets;
            const float*coords;
            const int*original_ids;
            const float*block_bounds;
            const int*block_children;
            const uint32_t*block_ranges;
            int*prediction_sequences;
            uint8_t*head_ids;
            int*reference_ids;
            int*error_codes;
        };

        // 一个partition的数据，除了点编号都在共享内存里。点用partition内的kd树顺序下标表示，只有距离正好相等和输出时才换成点编号
        struct partition_view_c
        {
            uint32_t dim,point_num,block_num;
            float*coords;
            const int*original_ids;//全局内存里本partition的点编号，按kd树顺序
            float*block_bounds;//每个block dim个最小坐标、dim个最大坐标
            int*block_children;
            uint32_t*block_ranges;
            int*valid_num;//每个block里已压缩点的个数
            uint32_t*compressed_bits;//每个点是否是已压缩点
            int*cached_nearest_ids;//最近的已压缩点，-1表示没有缓存或者当时没有别的已压缩点
        };

        __device__ inline bool is_compressed(const partition_view_c&view,int tree_id)
        {
            return (view.compressed_bits[tree_id>>5]>>(tree_id&31))&1u;
        }

        // 和get_canonical_squared_distance相同：逐维用fma累加
        __device__ inline float squared_distance(const float*coord1,const float*coord2,uint32_t dim)
        {
            float dist=0;
            for(uint32_t d=0;d<dim;d++)
            {
                float difference=__fsub_rn(coord1[d],coord2[d]);
                dist=__fmaf_rn(difference,difference,dist);
            }
            return dist;
        }

        // 和get_canonical_squared_distance_to_block相同
        __device__ inline float squared_distance_to_block(const float*coord,const float*min_coord,const float*max_coord,uint32_t dim)
        {
            float dist=0;
            for(uint32_t d=0;d<dim;d++)
            {
                float difference=0;
                if(coord[d]<min_coord[d])
                    difference=__fsub_rn(coord[d],min_coord[d]);
                else if(coord[d]>max_coord[d])
                    difference=__fsub_rn(coord[d],max_coord[d]);
                dist=__fmaf_rn(difference,difference,dist);
            }
            return dist;
        }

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
                        float dist=squared_distance(query_coord,view.coords+tree_id*dim,dim);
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

        // 一个warp一起搜索，找到的点和顺序都和find_nearest相同。32个线程一起沿kd树往下走，走法相同。到了叶节点，每个线程算一个点的距离，用__ballot_sync找出比当前第nearest_num名近的点，再一个一个插进名单。名单放在寄存器里，第j名在j号线程
        __device__ uint32_t find_nearest_warp(const partition_view_c&view,uint32_t nearest_num,const float*query_coord,float*result_distances,int*result_ids,int&error_code)
        {
            uint32_t lane=threadIdx.x&31,result_num=0;
            if(nearest_num==0)
                return 0;
            uint32_t dim=view.dim;
            float list_dist=INFINITY,kth_dist=INFINITY;
            int list_id=-1,kth_id=-1;
            auto block_distance=[&](int block_id){return squared_distance_to_block(query_coord,view.block_bounds+block_id*2*dim,view.block_bounds+block_id*2*dim+dim,dim);};
            int block_stack[search_stack_capacity];
            uint32_t stack_size=0;
            block_stack[stack_size++]=0;
            while(stack_size>0)
            {
                int block_id=block_stack[--stack_size];
                if(view.valid_num[block_id]==0)
                    continue;
                if(result_num==nearest_num&&block_distance(block_id)>kth_dist)
                    continue;
                int left_child_id=view.block_children[2*block_id],right_child_id=view.block_children[2*block_id+1];
                if(left_child_id==-1&&right_child_id==-1)
                {
                    uint32_t range_end=view.block_ranges[2*block_id+1];
                    for(uint32_t range_begin=view.block_ranges[2*block_id];range_begin<range_end;range_begin+=32)
                    {
                        int tree_id=range_begin+lane;
                        bool valid=(uint32_t)tree_id<range_end&&is_compressed(view,tree_id);
                        float dist=valid?squared_distance(query_coord,view.coords+tree_id*dim,dim):INFINITY;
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
                    break;
                }
                if(far_child_id!=-1)
                    block_stack[stack_size++]=far_child_id;
                if(near_child_id!=-1)
                    block_stack[stack_size++]=near_child_id;
            }
            if(lane<result_num)
            {
                result_distances[lane]=list_dist;
                result_ids[lane]=list_id;
            }
            return result_num;
        }

        // 把一个点标记为未压缩：从根节点往下走到它所在的叶节点，路上每个block的已压缩点数减1
        __device__ void mark_uncompressed(partition_view_c&view,int tree_id)
        {
            view.compressed_bits[tree_id>>5]&=~(1u<<(tree_id&31));
            int block_id=0;
            while(true)
            {
                view.valid_num[block_id]--;
                int left_child_id=view.block_children[2*block_id],right_child_id=view.block_children[2*block_id+1];
                if(left_child_id==-1&&right_child_id==-1)
                    return;
                block_id=left_child_id!=-1&&(uint32_t)tree_id<view.block_ranges[2*left_child_id+1]?left_child_id:right_child_id;
            }
        }

        __global__ void multi_head_reverse_construction_kernel(kernel_arguments_c arguments)
        {
            extern __shared__ uint32_t shared_words[];
            __shared__ float group_distances[max_head_num][max_query_num];
            __shared__ int group_ids[max_head_num][max_query_num];
            __shared__ float candidate_scores[max_head_num][max_query_num];
            __shared__ uint32_t group_sizes[max_head_num];
            __shared__ int current_targets[max_head_num];
            __shared__ uint32_t current_positions[max_head_num];
            __shared__ uint32_t compressed_num,head_num;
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
            view.coords=(float*)(shared_words+layout.coords);
            view.original_ids=arguments.original_ids+point_begin;
            view.block_bounds=(float*)(shared_words+layout.block_bounds);
            view.block_children=(int*)(shared_words+layout.block_children);
            view.block_ranges=shared_words+layout.block_ranges;
            view.valid_num=(int*)(shared_words+layout.valid_num);
            view.compressed_bits=shared_words+layout.compressed_bits;
            view.cached_nearest_ids=(int*)(shared_words+layout.cached_nearest_ids);
            // 载入kd树，开始时所有点都是已压缩点
            for(uint32_t index=thread_id;index<view.point_num*dim;index+=thread_num)
                view.coords[index]=arguments.coords[point_begin*dim+index];
            for(uint32_t index=thread_id;index<view.point_num;index+=thread_num)
                view.cached_nearest_ids[index]=-1;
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
                    uint32_t found_num=find_nearest_warp(view,min(query_num,compressed_num),view.coords+current_targets[head_id]*dim,group_distances[head_id],group_ids[head_id],error_code);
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
                            for(uint32_t reference_index=0;reference_index<keep_num;reference_index++)
                                arguments.reference_ids[reference_offset+reference_index]=view.original_ids[group_ids[head_id][reference_index]];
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
                // 2. 打分：求每个候选点到最近的另一个已压缩点的距离。缓存只读上一步结束时的内容，同一步里各头算出的距离相同，所以和CPU版本按头依次读写缓存的结果一样
                bool writes_cache=false;
                int candidate_id=-1,nearest_id=-1;
                float nearest_distance=INFINITY;
                if(head_id<active_head_num&&candidate_index<group_sizes[head_id])
                {
                    const float*distances=group_distances[head_id];
                    const int*ids=group_ids[head_id];
                    uint32_t group_size=group_sizes[head_id];
                    candidate_id=ids[candidate_index];
                    int cached_nearest_id=view.cached_nearest_ids[candidate_id];
                    if(cached_nearest_id>=0&&is_compressed(view,cached_nearest_id))
                        nearest_distance=squared_distance(view.coords+candidate_id*dim,view.coords+cached_nearest_id*dim,dim);//缓存只存最近点，距离按当初的算法重算，结果逐位相同
                    else
                    {
                        writes_cache=true;
                        // 三角不等式：搜索结果以外的已压缩点到候选点的距离不小于R-r，搜索结果里离候选点最近的点比它近时，就是候选点最近的已压缩点
                        bool certified=false;
                        if(group_size>1)
                        {
                            float guaranteed_radius=__fmul_rn(__fsub_rn(sqrtf(distances[group_size-1]),sqrtf(distances[candidate_index])),0.999f);
                            if(group_size==compressed_num)
                                guaranteed_radius=INFINITY;
                            if(guaranteed_radius>0)
                            {
                                for(uint32_t peer_index=0;peer_index<group_size;peer_index++)
                                {
                                    int peer_id=ids[peer_index];
                                    if(peer_id==candidate_id)
                                        continue;
                                    float dist=squared_distance(view.coords+candidate_id*dim,view.coords+peer_id*dim,dim);
                                    if(nearest_id<0||nearest_less(view,dist,peer_id,nearest_distance,nearest_id))
                                    {
                                        nearest_distance=dist;
                                        nearest_id=peer_id;
                                    }
                                }
                                certified=nearest_id>=0&&nearest_distance<__fmul_rn(guaranteed_radius,guaranteed_radius);
                            }
                        }
                        if(!certified)
                        {
                            // 搜索2个最近的已压缩点，其中一个通常是候选点自己
                            float search_distances[2];
                            int search_ids[2];
                            uint32_t found_num=find_nearest(view,min(2u,compressed_num),0,view.coords+candidate_id*dim,search_distances,search_ids,error_code);
                            nearest_distance=INFINITY;
                            nearest_id=-1;
                            for(uint32_t index=0;index<found_num;index++)
                                if(search_ids[index]!=candidate_id)
                                {
                                    nearest_distance=search_distances[index];
                                    nearest_id=search_ids[index];
                                    break;
                                }
                        }
                    }
                    candidate_scores[head_id][candidate_index]=nearest_distance;
                    if(error_code!=no_error)
                        arguments.error_codes[partition_id]=error_code;
                }
                if(__syncthreads_or(error_code!=no_error))
                    break;
                if(writes_cache)
                    view.cached_nearest_ids[candidate_id]=nearest_id;
                // 3. 选点：按头的编号依次选，选中后立即标记为未压缩，后面的头就会跳过它
                if(thread_id==0)
                {
                    for(uint32_t select_head_id=0;select_head_id<active_head_num;select_head_id++)
                    {
                        const float*distances=group_distances[select_head_id];
                        const int*ids=group_ids[select_head_id];
                        const float*scores=candidate_scores[select_head_id];
                        int best_index=-1;
                        for(uint32_t index=0;index<group_sizes[select_head_id];index++)
                        {
                            if(!is_compressed(view,ids[index]))
                                continue;
                            bool better=best_index<0;
                            if(!better)
                            {
                                if(scores[index]!=scores[best_index])
                                    better=scores[index]<scores[best_index];
                                else if(distances[index]!=distances[best_index])
                                    better=distances[index]<distances[best_index];
                                else
                                    better=view.original_ids[ids[index]]<view.original_ids[ids[best_index]];
                            }
                            if(better)
                                best_index=index;
                        }
                        if(best_index<0)
                        {
                            error_code=no_selectable_candidate;
                            arguments.error_codes[partition_id]=error_code;
                            break;
                        }
                        mark(select_head_id,ids[best_index]);
                    }
                }
                if(__syncthreads_or(error_code!=no_error))
                    break;
            }
        }
    }

    void run_gpu_multi_head_reverse_construction(const gpu_reverse_construction_input_c&input,gpu_reverse_construction_output_c&output)
    {
        uint32_t partition_num=input.point_offsets.size()-1;
        if(input.point_offsets.size()<2||input.block_offsets.size()!=input.point_offsets.size()||input.reference_offsets.size()!=input.point_offsets.size())
            throw runtime_error("GPU反向构造的partition偏移数组不一致");
        if(input.dim==0||input.dim>max_dim)
            throw runtime_error("GPU反向构造只支持1到"+to_string(max_dim)+"维坐标");
        if(input.head_num==0||input.head_num>max_head_num||(input.head_num&(input.head_num-1))!=0)
            throw runtime_error("GPU反向构造的头数必须是不超过"+to_string(max_head_num)+"的2的幂");
        if(max(input.candidate_num,input.reference_num)>max_query_num)
            throw runtime_error("GPU反向构造每次最多搜索"+to_string(max_query_num)+"个点");
        uint32_t maximum_word_num=0;
        for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
        {
            uint64_t point_num=input.point_offsets[partition_id+1]-input.point_offsets[partition_id];
            uint64_t block_num=input.block_offsets[partition_id+1]-input.block_offsets[partition_id];
            if(point_num==0||point_num>(1u<<24))
                throw runtime_error("GPU反向构造的partition点数必须在1到2^24之间");
            maximum_word_num=max(maximum_word_num,shared_layout_c(input.dim,point_num,block_num).word_num);
        }
        output.shared_memory_byte_num=maximum_word_num*4;
        // 第一次调用CUDA时创建上下文，单独计时
        auto initialization_start_time=chrono::steady_clock::now();
        check_cuda(cudaFree(0),"创建CUDA上下文");
        output.initialization_time=chrono::duration<double>(chrono::steady_clock::now()-initialization_start_time).count();
        int device_id=0;
        check_cuda(cudaGetDevice(&device_id),"cudaGetDevice");
        cudaDeviceProp property;
        check_cuda(cudaGetDeviceProperties(&property,device_id),"cudaGetDeviceProperties");
        cudaFuncAttributes attributes;
        check_cuda(cudaFuncGetAttributes(&attributes,multi_head_reverse_construction_kernel),"cudaFuncGetAttributes");
        if(output.shared_memory_byte_num+attributes.sharedSizeBytes>property.sharedMemPerBlockOptin)
            throw runtime_error("最大的partition需要"+to_string(output.shared_memory_byte_num+attributes.sharedSizeBytes)+"字节共享内存，超过了每个thread block最多"+to_string(property.sharedMemPerBlockOptin)+"字节，请减小-max-partition-point-num");
        check_cuda(cudaFuncSetAttribute(multi_head_reverse_construction_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,output.shared_memory_byte_num),"cudaFuncSetAttribute");
        int active_block_num=0;
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_block_num,multi_head_reverse_construction_kernel,input.head_num*threads_per_head,output.shared_memory_byte_num),"cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        output.active_blocks_per_sm=active_block_num;

        auto upload_start_time=chrono::steady_clock::now();
        device_buffer_c<uint64_t> point_offsets(input.point_offsets.size()),block_offsets(input.block_offsets.size()),reference_offsets(input.reference_offsets.size());
        device_buffer_c<float> coords(input.coords.size()),block_bounds(input.block_bounds.size());
        device_buffer_c<int> original_ids(input.original_ids.size()),block_children(input.block_children.size());
        device_buffer_c<uint32_t> block_ranges(input.block_ranges.size());
        point_offsets.upload(input.point_offsets);
        block_offsets.upload(input.block_offsets);
        reference_offsets.upload(input.reference_offsets);
        coords.upload(input.coords);
        block_bounds.upload(input.block_bounds);
        original_ids.upload(input.original_ids);
        block_children.upload(input.block_children);
        block_ranges.upload(input.block_ranges);
        uint64_t total_point_num=input.point_offsets.back();
        device_buffer_c<int> prediction_sequences(total_point_num),reference_ids(input.reference_offsets.back()),error_codes(partition_num);
        device_buffer_c<uint8_t> head_ids(total_point_num);
        check_cuda(cudaMemset(prediction_sequences.data,0xff,total_point_num*sizeof(int)),"cudaMemset");
        check_cuda(cudaMemset(error_codes.data,0,partition_num*sizeof(int)),"cudaMemset");
        check_cuda(cudaDeviceSynchronize(),"cudaDeviceSynchronize");
        output.upload_time=chrono::duration<double>(chrono::steady_clock::now()-upload_start_time).count();

        kernel_arguments_c arguments;
        arguments.dim=input.dim;
        arguments.head_num=input.head_num;
        arguments.candidate_num=input.candidate_num;
        arguments.reference_num=input.reference_num;
        arguments.point_offsets=point_offsets.data;
        arguments.block_offsets=block_offsets.data;
        arguments.reference_offsets=reference_offsets.data;
        arguments.coords=coords.data;
        arguments.original_ids=original_ids.data;
        arguments.block_bounds=block_bounds.data;
        arguments.block_children=block_children.data;
        arguments.block_ranges=block_ranges.data;
        arguments.prediction_sequences=prediction_sequences.data;
        arguments.head_ids=head_ids.data;
        arguments.reference_ids=reference_ids.data;
        arguments.error_codes=error_codes.data;
        cudaEvent_t kernel_start,kernel_end;
        check_cuda(cudaEventCreate(&kernel_start),"cudaEventCreate");
        check_cuda(cudaEventCreate(&kernel_end),"cudaEventCreate");
        check_cuda(cudaEventRecord(kernel_start),"cudaEventRecord");
        multi_head_reverse_construction_kernel<<<partition_num,input.head_num*threads_per_head,output.shared_memory_byte_num>>>(arguments);
        check_cuda(cudaGetLastError(),"启动反向构造kernel");
        check_cuda(cudaEventRecord(kernel_end),"cudaEventRecord");
        check_cuda(cudaEventSynchronize(kernel_end),"反向构造kernel");
        float kernel_milliseconds=0;
        check_cuda(cudaEventElapsedTime(&kernel_milliseconds,kernel_start,kernel_end),"cudaEventElapsedTime");
        output.kernel_time=kernel_milliseconds/1000;
        cudaEventDestroy(kernel_start);
        cudaEventDestroy(kernel_end);

        auto download_start_time=chrono::steady_clock::now();
        vector<int> host_error_codes;
        error_codes.download(host_error_codes);
        prediction_sequences.download(output.prediction_sequences);
        head_ids.download(output.head_ids);
        reference_ids.download(output.reference_ids);
        output.download_time=chrono::duration<double>(chrono::steady_clock::now()-download_start_time).count();
        for(uint32_t partition_id=0;partition_id<partition_num;partition_id++)
            if(host_error_codes[partition_id]!=no_error)
                throw runtime_error("GPU反向构造在第"+to_string(partition_id)+"个partition出错："+error_text(host_error_codes[partition_id]));
        for(int point_id:output.prediction_sequences)
            if(point_id<0)
                throw runtime_error("GPU反向构造没有覆盖所有点");
    }
}
