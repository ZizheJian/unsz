// GPU上的多头反向构造。这个头文件不依赖CUDA，压缩器和解压器的主机代码都可以包含它。
#pragma once

#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#define UNSZ_HOST_DEVICE __host__ __device__
#else
#define UNSZ_HOST_DEVICE
#endif

namespace unsz
{
    // 一批partition的kd树，按partition依次拼接。点按kd树顺序排列，block编号在每个partition内从0开始，0号是根节点。
    struct gpu_reverse_construction_input_c
    {
        uint32_t dim=3;
        uint32_t head_num=1;
        uint32_t candidate_num=16;
        uint32_t reference_num=10;
        std::vector<uint64_t> point_offsets;//partition_num+1个，第p个partition的点是[point_offsets[p],point_offsets[p+1])
        std::vector<uint64_t> block_offsets;//partition_num+1个
        std::vector<uint64_t> reference_offsets;//partition_num+1个，第p个partition的参考点在输出数组里的起点
        std::vector<float> coords;//每点dim个坐标
        std::vector<int> original_ids;//点编号
        std::vector<float> block_bounds;//每个block连续保存dim个最小坐标和dim个最大坐标
        std::vector<int> block_children;//每个block的左右子节点，-1表示没有
        std::vector<uint32_t> block_ranges;//每个block的index_begin和index_end，是partition内的kd树顺序下标
    };

    // 每个partition的预测序列、头编号和参考点，和multi_head_reverse_construction.tpp的输出格式相同，参考点是标准布局
    struct gpu_reverse_construction_output_c
    {
        std::vector<int> prediction_sequences;//按point_offsets拼接
        std::vector<uint8_t> head_ids;//按point_offsets拼接
        std::vector<int> reference_ids;//按reference_offsets拼接
        uint32_t shared_memory_byte_num=0;
        uint32_t active_blocks_per_sm=0;//每个SM同时能放几个block
        double initialization_time=0,upload_time=0,kernel_time=0,download_time=0;
    };

    // 标准布局下前position_num个预测位置的参考点总数，第i个位置有min(i,reference_num)个参考点
    UNSZ_HOST_DEVICE inline uint64_t standard_reference_offset(uint64_t position_num,uint32_t reference_num)
    {
        if(position_num<=reference_num)
            return position_num==0?0:position_num*(position_num-1)/2;
        return (uint64_t)reference_num*(reference_num-1)/2+(position_num-reference_num)*reference_num;
    }

    void run_gpu_multi_head_reverse_construction(const gpu_reverse_construction_input_c&input,gpu_reverse_construction_output_c&output);
}
