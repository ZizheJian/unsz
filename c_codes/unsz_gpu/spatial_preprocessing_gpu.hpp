// 单slice空间预测的GPU预处理：partition划分、反向构造、RBF权重和预测顺序下标。这个头文件不依赖CUDA，
// 压缩器和解压器的主机代码都可以包含它。
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "../unsz_core/canonical_math.hpp"
#include "../unsz_core/slice_dag_trial.hpp"

namespace unsz
{
    // 创建CUDA上下文，返回用的秒数。压缩器和解压器在开始计时之前调用：在GPU上的工作流里，数据由前面的GPU程序产生，上下文早已建好
    double initialize_gpu();

    // 主机和GPU之间的传输不计入报告的时间：在GPU上的工作流里，数据本来就在显存里，结果也留在显存里，传输只为和CPU上的部分衔接、统计误差和写文件。
    // gpu_transfer_nanoseconds返回这个线程到现在为止传输累计用的纳秒数，unsz.hpp里的timing_now减去它。
    // gpu_transfer_scope_c存在期间的时间都算作传输：开始前先等GPU做完之前的工作，嵌套时只算最外层
    uint64_t gpu_transfer_nanoseconds();
    class gpu_transfer_scope_c
    {
        public:
            std::chrono::steady_clock::time_point start_time;
            bool outermost=false;

            gpu_transfer_scope_c();
            ~gpu_transfer_scope_c();
            gpu_transfer_scope_c(const gpu_transfer_scope_c&)=delete;
            gpu_transfer_scope_c&operator=(const gpu_transfer_scope_c&)=delete;
    };

    // 单slice空间预测的GPU预处理：在GPU上把点划分成partition，再用一个kernel给每个partition做反向构造、算RBF权重、
    // 把参考点编号换成预测顺序下标、按层排列。划分规则和CPU上的build_partitions相同，
    // 每个partition的点集合都和CPU版本相同
    struct gpu_spatial_preprocessing_input_c
    {
        uint32_t dim=3;
        uint32_t candidate_num=16;
        uint32_t reference_num=10;
        uint32_t partition_num=1;//2的幂
        uint32_t grid_bits=10;//网格每维位数，见canonical_math.hpp，GPU只支持partition_grid_small_bits
        const float*point_coords=nullptr;//全部点按点编号排列的坐标，每点dim个
        uint64_t point_num=0;
        // RBF权重的算法和prediction_weights.tpp里的批量版本逐位相同
        float rbf_shape=0,rbf_nugget=0;
        uint32_t thread_num=1;//下载时把数据分到各partition用的CPU线程数
    };

    // 下载目标，每个partition一段，调用者按输出里的偏移事先分配好大小。某个数组为空表示不下载它
    struct gpu_spatial_preprocessing_destinations_c
    {
        // 第p段有point_offsets[p+1]-point_offsets[p]个，是这个partition的点编号，从小到大
        std::vector<int*> partition_point_ids;
        std::vector<int*> prediction_sequences;//和partition_point_ids的段长相同
        // 第p段有reference_offsets[p+1]-reference_offsets[p]个，标准布局。存预测顺序下标：
        // 第p个partition第i个预测位置是point_offsets[p]+i
        std::vector<int*> reference_ids;
        std::vector<float*> rbf_weights;//和reference_ids一一对应
        std::vector<uint8_t*> rbf_fallback_flags;//和prediction_sequences一一对应
        int*original_to_prediction_order=nullptr;//按点编号排列，point_num个
    };

    struct gpu_spatial_preprocessing_output_c
    {
        std::vector<uint64_t> point_offsets;//partition_num+1个，第p个partition的预测位置是[point_offsets[p],point_offsets[p+1])
        std::vector<uint64_t> reference_offsets;//partition_num+1个，第p个partition的参考点在输出数组里的起点
        uint32_t split_level_num=0;//划分partition一共切了几层
        uint32_t shared_memory_byte_num=0;
        uint32_t active_blocks_per_sm=0;//预处理kernel每个SM同时能放几个block
        std::string limit_reason;//最大的partition放不进这块GPU时写明原因，这时构造函数在分配显存之前就返回，不做GPU计算
        uint32_t max_level_num=0;//各partition的DAG层数的最大值，超过256时压缩和解压按步预测，否则按层预测
        double initialization_time=0,allocation_time=0,partition_time=0,kernel_time=0;
    };

    // 只用空间预测时，在GPU上按预测序列做预测和量化（压缩），或者按量化码重建（解压）。需要预处理时算了RBF权重和预测顺序下标。
    // 单标签时和compress.tpp、decompress.tpp里的compress_structure_values、decompress_values逐位相同，两种标签时和compress_labels_and_values、decompress_labels_and_values逐位相同
    struct gpu_value_codec_input_c
    {
        uint32_t label_num=1;
        float label_abs_eb[2]={0,0},label_inverse_double_abs_eb[2]={0,0};
        bool label_is_constant[2]={false,false};//常量标签的点不预测数值，重建值就是label_constant_values
        float label_constant_values[2]={0,0};
        std::vector<float> eb_multipliers,inverse_eb_multipliers;//各种partition点数的误差界倍数依次拼接
        std::vector<uint64_t> multiplier_offsets;//partition_num个，第p个partition的倍数从这里开始
        // 跨slice预测（只有Rice编码支持）：cross_mode 0不用，1外推（参考slice同一点的值），2插值（w0*左+w1*右）。
        // 两种标签时参考slice同一点的标签要和这个点的标签相同才能用。参考slice按预测顺序的重建值（和标签）要先留在显存里。
        // spatial_residual时再加邻近点残差的slice内预测，误差界按位置收紧；单标签不加时各点只依赖参考slice，误差界不收紧。
        // 两种标签时标签也可以跨slice预测：label_cross_mode 1用参考slice同一点的标签，2左右两个参考slice的标签相同时用它
        uint32_t cross_mode=0,label_cross_mode=0;
        bool spatial_residual=false;
        float cross_weights[2]={0,0};
        uint32_t cross_sources[2]={0,0},label_cross_sources[2]={0,0};
        int64_t keep_slice=-1;//大于等于0时把这一次按预测顺序的重建值（和标签）留在显存里，记作这个slice
        int64_t slice_index=-1;//这个slice的编号，同一批里别的slice参考它时用
        // 两种标签按有效层数分（Ocean-large有深度的field）：第d层的点，有效层数大于d减偏移、值有限且不是-99999时是标签0，
        // 和classify_structural_label相同。structural_height_limit是d减偏移，各点的有效层数用rice_set_active_level_counts上传
        bool structural_labels=false;
        int64_t structural_height_limit=0;
        // 数据在显存里按列放时：[时间][点][层]，一列有column_height个数，
        // 这个slice是第time_index个时间的第height_index层。column_height是1时每个slice各自连续放
        uint32_t column_height=1,column_time_num=1,time_index=0,height_index=0;
    };

    // 两种标签时按数值分标签的比较方式：数值（换成double）和阈值比较，满足条件的点是标签0，其余是标签1
    enum class gpu_label_comparison_e:uint8_t{less,less_equal,greater,greater_equal,equal,not_equal};

    struct gpu_value_quantization_input_c:gpu_value_codec_input_c
    {
        const float*values=nullptr;//全部点按点编号排列的数值
        gpu_label_comparison_e label_comparison=gpu_label_comparison_e::less;//两种标签时在GPU上分标签
        double label_threshold=0;
        bool downloads_prediction_order_labels=false;//两种标签、后面的slice要用按预测顺序的标签时下载
        // Huffman编码也在GPU上做时huffman_group_structure_num大于0：编号连续的这么多个partition一组，每组每个标签的量化码依次拼接，用一张Huffman表，见compression_format.tpp
        uint32_t huffman_group_structure_num=0;
        bool downloads_codes=true;//在GPU上编码时，check模式还要下载量化码和标签符号，和CPU比较
    };

    struct gpu_value_quantization_output_c
    {
        std::vector<int32_t> label_codes[2];//每个标签的量化码，按partition依次拼接，每个partition内按预测顺序，不可预测的点记成int32的最小值
        std::vector<uint64_t> label_code_offsets[2];//partition_num+1个
        uint64_t label_point_nums[2]={0,0};//两种标签时各标签的点数
        std::vector<uint32_t> label_error_positions;//两种标签时标签预测错了的预测位置，从小到大
        std::vector<uint8_t> label_symbols;//两种标签、下载量化码时按预测顺序的标签符号，标签预测错了是1
        std::vector<uint8_t> point_order_labels,prediction_order_labels;//两种标签时的标签：按点编号的只为统计误差才下载，不计时；按预测顺序的给后面的slice用
        std::vector<float> reconstructed_values;//按预测顺序
        std::vector<uint64_t> unpredictable_offsets;//partition_num+1个
        std::vector<float> unpredictable_values;//每个partition内按预测顺序
        // 第组*标签数+标签个流的Huffman字节，和CPU上对这些量化码调用huffman_encode得到的逐字节相同，没有量化码的流为空
        std::vector<std::vector<unsigned char>> huffman_streams;
        double allocation_time=0,kernel_time=0,compaction_time=0;
        double huffman_count_time=0,huffman_table_time=0,huffman_write_time=0;//GPU统计频次、CPU建树、GPU写码字
    };

    struct gpu_value_reconstruction_input_c:gpu_value_codec_input_c
    {
        const int32_t*label_codes[2]={nullptr,nullptr};//各有point_num个，第p个partition这个标签的量化码从point_offsets[p]开始按预测顺序存放
        std::vector<uint32_t> label_code_counts[2];//partition_num个，每个partition每个标签的量化码数
        std::vector<float> unpredictable_values;//按partition依次拼接，每个partition内按预测顺序
        std::vector<uint64_t> unpredictable_offsets;//partition_num+1个
        const uint32_t*label_error_positions=nullptr;//两种标签时标签预测错了的预测位置，从小到大
        uint64_t label_error_num=0;
        bool downloads_prediction_order=false;//还要下载按预测顺序的重建值和标签，给check模式或后面的slice用
    };

    struct gpu_value_reconstruction_output_c
    {
        std::vector<float> point_order_values,prediction_order_values;
        std::vector<uint8_t> point_order_labels,prediction_order_labels;//两种标签时
        double allocation_time=0,kernel_time=0,restore_time=0;
    };

    // 一个partition的误差统计（只为验证，不计时）：平方误差和，各标签的点数、平方误差和、原值的最小最大值，误差除以误差界最大的点
    struct gpu_error_statistics_c
    {
        double squared_error=0,label_squared_error[2]={0,0};
        unsigned long long label_point_num[2]={0,0};
        float label_minimum[2]={0,0},label_maximum[2]={0,0};
        double max_error_ratio=0,max_error=0,max_error_abs_eb=0;
        uint32_t max_error_point_id=0,max_error_label_id=0;
    };

    // 分partition Rice编码（见rice_codec.hpp）：压缩、解压各一个kernel
    struct gpu_rice_compression_output_c
    {
        bool downloads_stream=true;//调用前设置：false时码流留在显存里，写文件时用rice_download_stream直接下载到文件缓冲区
        bool downloads_reconstruction=true;//调用前设置：false时不下载重建值和标签，参考slice留在显存里，CPU要用时再用rice_download_reconstruction取
        std::vector<uint8_t> table_bytes,bytes;//编好的两张表（见rice_encode_tables），和码流，按partition依次按字节拼接
        // 表有几个字节，在这一批里是第几个slice；码流在显存里从第几个字节开始，有几个字节
        uint32_t table_byte_num=0,batch_position=0;
        uint64_t stream_byte_begin=0,stream_byte_num=0;
        std::vector<float> reconstructed_values;//按预测顺序，只为统计误差才下载，不计时
        uint64_t label_point_nums[2]={0,0};//两种标签时各标签的点数
        std::vector<uint8_t> point_order_labels,prediction_order_labels;//两种标签时按点编号和按预测顺序的标签，下载不计时
        std::vector<gpu_error_statistics_c> partition_statistics;//各partition的误差统计，按partition顺序
        double allocation_time=0,kernel_time=0;
    };

    struct gpu_rice_decompression_input_c:gpu_value_codec_input_c
    {
        const uint8_t*table_bytes=nullptr,*bytes=nullptr;//文件里的两张表（见rice_encode_tables）和码流
        uint32_t table_byte_num=0;
        uint64_t byte_num=0;
        bool downloads_prediction_order=false;//还要下载按预测顺序的重建值，给check模式用
    };

    // 测速时用：计时前每一批slice先把压缩、解压kernel跑几遍，和别的压缩器测速时的预热一样
    void set_gpu_repeat_num(uint32_t warmup_num,uint32_t repeat_num);

    // 构造时在GPU上做完全部计算，结果留在显存里，再用download取回
    class gpu_spatial_preprocessor_c
    {
        public:
            gpu_spatial_preprocessing_output_c output;

            gpu_spatial_preprocessor_c(const gpu_spatial_preprocessing_input_c&input);
            ~gpu_spatial_preprocessor_c();
            void download(const gpu_spatial_preprocessing_destinations_c&destinations);
            // 把各partition的预测序列连起来，取出其中这些位置的点编号
            std::vector<int> prediction_sequence_points(const std::vector<uint64_t>&positions) const;
            void quantize_values(const gpu_value_quantization_input_c&input,gpu_value_quantization_output_c&output);
            // 解压：按量化码逐步重建，在GPU上放回点编号顺序再下载
            void reconstruct_values(const gpu_value_reconstruction_input_c&input,gpu_value_reconstruction_output_c&output);
            // 单标签、标签不是常量，或者两种标签、最多一个标签要预测，各partition的DAG层数不超过256时可以用Rice编码，
            // 压缩和解压各一个kernel
            bool supports_rice_codec() const;
            // 预处理时分配Rice压缩、解压要用的显存，上传误差界倍数（只用到input里的倍数），以后各slice重复使用
            void prepare_rice_workspace(const gpu_value_codec_input_c&input,uint32_t slice_capacity=1);
            // 几个field共用同一份预处理结果时，每个field开始前调用：上一个field留在显存里的参考slice和有效层数不再有效
            void begin_field(uint32_t slice_capacity);
            void rice_compress(const gpu_value_quantization_input_c&input,gpu_rice_compression_output_c&output);
            // 一批slice在一个kernel里压缩，按处理顺序给，参考同一批里的slice时参考的排在前面
            void rice_compress_batch(const std::vector<const gpu_value_quantization_input_c*>&inputs,const std::vector<gpu_rice_compression_output_c*>&outputs);
            // 上一次压缩留在显存里的码流，从第byte_begin个字节开始取byte_num个，接到destination后面，算作传输
            // 把上一批第batch_position个slice的表和码流接到destination后面
            void rice_download_stream(const gpu_rice_compression_output_c&output,std::vector<uint8_t>&destination);
            // 跨slice预测用的参考slice重建值（按预测顺序）：是否在显存里，从主机上传，用完释放
            bool rice_has_reconstruction(uint32_t slice_index) const;
            // 按点编号的有效层数，按有效层数分标签时用；同一份数据只上传一次
            void rice_set_active_level_counts(const std::vector<uint32_t>&counts);
            void rice_upload_reconstruction(uint32_t slice_index,const std::vector<float>&values,
                const std::vector<uint8_t>&labels,bool two_labels);
            void rice_release_reconstruction(uint32_t slice_index);
            // 数据按列放时，解压一批以前登记这一批的slice：它所在的时间还没解完的，要留在显存里等着一起写
            void hold_column_slices(std::vector<gpu_rice_decompression_input_c>&inputs);
            // 最多同时要留slice_num个参考slice，先申请好显存，压缩、解压时不用再申请
            void reserve_reference_slices(uint32_t slice_num,bool needs_labels);
            // 把留在显存里的参考slice（按预测顺序的重建值和标签）下载到CPU，没有的那一项不动；不在显存里时返回false
            bool rice_download_reconstruction(uint32_t slice_index,std::vector<float>&values,std::vector<uint8_t>&labels);
            void rice_decompress(const gpu_rice_decompression_input_c&input,gpu_value_reconstruction_output_c&output);
            void rice_decompress_batch(const std::vector<const gpu_rice_decompression_input_c*>&inputs,const std::vector<gpu_value_reconstruction_output_c*>&outputs);

        private:
            friend class gpu_slice_dag_trial_c;
            struct implementation_c;
            std::unique_ptr<implementation_c> implementation;
    };

    // 精确的k近邻：对每个查询点，在候选点里找按(距离平方,点编号)最小的nearest_num个，结果按从近到远排列，和CPU上的find_canonical_nearest相同。
    // 候选点编号必须从小到大排列，GPU先给它们建一棵kd树再搜索。查询点自己如果也在候选点里，也会被找到。result_ids有query_ids.size()*nearest_num个，候选点不够时补-1
    struct gpu_exact_nearest_time_c
    {
        double initialization_time=0,allocation_time=0,tree_time=0,kernel_time=0;
    };
    void gpu_find_exact_nearest(const float*point_coords,uint64_t point_num,uint32_t dim,const std::vector<int>&candidate_ids,const std::vector<int>&query_ids,uint32_t nearest_num,std::vector<int>&result_ids,gpu_exact_nearest_time_c&time);

    // 压缩前的统计：一个slice里两种标签各自的最小值和最大值，以及标签0有几个点。
    // 没有的标签最小值是正无穷，最大值是负无穷
    struct gpu_label_range_c
    {
        float minimums[2],maximums[2];
        uint32_t label_zero_num;
    };

    // 怎样分标签。label_num是1时所有点都是标签0，active_level_counts不是空指针时按有效层数分
    struct gpu_label_rule_c
    {
        uint32_t label_num=1;
        gpu_label_comparison_e comparison=gpu_label_comparison_e::less;
        double threshold=0;
        const uint32_t*active_level_counts=nullptr;
    };

    class gpu_label_statistics_c
    {
        public:
            uint64_t point_num;
            uint32_t batch_slice_num,slice_num;
            bool keeps_chunks;

            // 一共slice_num个slice，一次最多统计batch_slice_num个。按点编号每chunk_point_num个点一段，
            // keeps_chunks时每一段的结果也留在显存里，给summarize_chunks用
            gpu_label_statistics_c(uint64_t point_num,uint32_t chunk_point_num,uint32_t batch_slice_num,
                uint32_t slice_num,bool keeps_chunks);
            ~gpu_label_statistics_c();
            gpu_label_statistics_c(const gpu_label_statistics_c&)=delete;
            gpu_label_statistics_c&operator=(const gpu_label_statistics_c&)=delete;
            void begin_field(const gpu_label_rule_c&rule);
            // 统计从第slice_begin个开始的几个slice。height_limits只在按有效层数分标签时用
            void run(const std::vector<const float*>&values,const std::vector<int64_t>&height_limits,
                uint32_t slice_begin);
            std::vector<gpu_label_range_c> slice_ranges() const;
            // 选跨slice DAG时用，和CPU上的summarize_slice_chunks相同。abs_ebs是各slice标签0的误差界，常量的是0
            void summarize_chunks(const std::vector<double>&abs_ebs,float minimum_abs_eb,
                std::vector<double>&difficulties,std::vector<uint8_t>&varying_chunks) const;

        private:
            struct implementation_c;
            std::unique_ptr<implementation_c> implementation;
    };

    // 在GPU上试压跨slice DAG的样本（见slice_dag_selection.tpp），只支持float和Rice编码。预测和量化用和CPU相同的代码
    // （slice_dag_trial.hpp），汇总的误差和比特数也和CPU相同。标签的比特数用lgamma算，最后几位可能不同
    struct gpu_slice_dag_sample_c
    {
        uint32_t slice_num=0,label_num=1;
        uint32_t upload_slice_num=1;//一次最多上传几个slice。只留下样本点的值，所以显存里不用放下整个field
        uint32_t pool_code_num=1;//数Rice比特时样本接到这么长
        double varying_fraction=1;
        uint32_t point_num=0;
        std::vector<std::pair<uint32_t,uint32_t>> centers;//{partition,中心点在预测序列里的位置}，按partition排好
        // 两种标签时怎样分标签，见gpu_value_codec_input_c和gpu_value_quantization_input_c。
        // 按有效层数分时height_limits是各slice的界限
        const uint32_t*active_level_counts=nullptr;
        std::vector<int64_t> height_limits;
        gpu_label_comparison_e label_comparison=gpu_label_comparison_e::less;
        double label_threshold=0;
        std::vector<uint32_t> code_order,piece_offsets;//见slice_dag_selection.tpp里的slice_dag_sample_c
        std::vector<uint32_t> structure_point_nums;//各partition的点数
    };

    struct gpu_slice_dag_plan_c
    {
        const std::vector<slice_dag_trial_slice_c<float,float>>*slices=nullptr;//按层排好
        const std::vector<uint32_t>*level_offsets=nullptr;
        uint32_t evaluated_num=0;
        bool use_spatial_residual=false;
        slice_dag_trial_total_c*totals=nullptr;//结果，evaluated_num个
    };

    class gpu_slice_dag_trial_c
    {
        public:
            double kernel_time=0;
            uint32_t sample_point_num=0;//样本点总数

            // Rice压缩要用的显存已经准备好时才支持
            static bool supports(const gpu_spatial_preprocessor_c&preprocessor);
            // 用预处理留在显存里的结果取各中心点的样本。patches和core_positions是下载的结果，
            // 见collect_slice_dag_patches
            gpu_slice_dag_trial_c(const gpu_spatial_preprocessor_c&preprocessor,const gpu_slice_dag_sample_c&sample,
                std::vector<slice_dag_patch_c>&patches,std::vector<uint32_t>&core_positions);
            // 去掉重复的核心点以后，各中心点的样本和码的顺序，见slice_dag_selection.tpp里的slice_dag_sample_c
            void set_code_order(const std::vector<slice_dag_patch_c>&patches,const std::vector<uint32_t>&code_order,
                const std::vector<uint32_t>&piece_offsets);
            ~gpu_slice_dag_trial_c();
            // 上传几个slice（不超过upload_slice_num个），values是它们的全部点，按点编号排列，再取出样本点。上传算作传输
            void take_samples(const std::vector<uint32_t>&slices,const std::vector<std::vector<float>>&values);
            void run(const std::vector<gpu_slice_dag_plan_c>&plans);

        private:
            struct implementation_c;
            std::unique_ptr<implementation_c> implementation;
    };

    // 标准布局下前position_num个预测位置的参考点总数，第i个位置有min(i,reference_num)个参考点
    UNSZ_HOST_DEVICE inline uint64_t standard_reference_offset(uint64_t position_num,uint32_t reference_num)
    {
        if(position_num<=reference_num)
            return position_num==0?0:position_num*(position_num-1)/2;
        return (uint64_t)reference_num*(reference_num-1)/2+(position_num-reference_num)*reference_num;
    }

}
