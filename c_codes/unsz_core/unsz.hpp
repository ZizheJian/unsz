#pragma once

#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <list>
#include <map>
#include <set>
#include <functional>
#include <memory>
#include <mutex>
#include <atomic>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include "../huffman.hpp"
#include "../third_party/zstd/lib/zstd.h"
#include "canonical_math.hpp"
#include "rice_codec.hpp"
#include "slice_dag_trial.hpp"
#include "../unsz_gpu/spatial_preprocessing_gpu.hpp"

using namespace std;

#include "simple_json.hpp"

// 代码沿用论文的术语，另有几处约定：
// label：每个点的标签，0表示有效值，1表示异常值（如-99999）。只有有效值时称单标签，此时不生成标签码流。
// 跨slice DAG：每个slice用哪几个slice预测、按什么顺序压，标签和数值共用。由若干步骤定义，见slice_dag.tpp；
//   压缩时自动选择，见slice_dag_selection.tpp。
// 残差补偿：跨slice预测以后，再用slice内的参考点预测剩下的残差。
// slice_prediction_mode_e：一个slice的具体预测方式，由它的参考slice个数和要不要加残差补偿决定。
// tensor prediction：用reference slice中同一个点的重建值预测当前点；slice DAG记录每个slice的reference slice。
// prediction structure：一个partition内的空间DAG，包括预测顺序、参考点和RBF权重。不分区时只有一个。
// quantized error：量化后的预测误差。unpredictable value：量化后仍超出误差上限而原样保存的值。
// MSD：mean squared distance，见generate_prediction_structure_and_weights.tpp。
namespace unsz
{
#ifdef UNSZ_CUDA
    uint64_t gpu_transfer_nanoseconds();//定义在spatial_preprocessing_gpu.cu
#endif
    // 计时用的时钟：减去这个线程到现在为止主机和GPU之间传输用掉的时间，所以任何一段计时都不含其中的传输。在GPU上的工作流里，数据本来就在显存里，结果也留在显存里
    inline chrono::steady_clock::time_point timing_now()
    {
#ifdef UNSZ_CUDA
        return chrono::steady_clock::now()-chrono::nanoseconds(gpu_transfer_nanoseconds());
#else
        return chrono::steady_clock::now();
#endif
    }
    inline double seconds_since(chrono::steady_clock::time_point start){return chrono::duration<double>(timing_now()-start).count();}

    // 用OpenMP并行执行function(0)..function(task_num-1)。异常不能抛出OpenMP并行区，因此记录第一个异常，全部任务结束后再抛出。
    template<typename Function>
    void parallel_for_tasks(uint32_t task_num,uint32_t thread_num,Function function)
    {
        exception_ptr first_exception;
#pragma omp parallel for schedule(dynamic) num_threads(thread_num) if(task_num>1&&thread_num>1)
        for(int64_t task_id=0;task_id<(int64_t)task_num;task_id++)
        {
            try
            {
                function((uint32_t)task_id);
            }
            catch(...)
            {
#pragma omp critical
                if(!first_exception)
                    first_exception=current_exception();
            }
        }
        if(first_exception)
            rethrow_exception(first_exception);
    }

    // 多线程把整个数组填成同一个值
    template<typename T>
    void fill_in_parallel(vector<T>&values,T value,uint32_t thread_num)
    {
#pragma omp parallel for schedule(static) num_threads(thread_num) if(thread_num>1)
        for(int64_t index=0;index<(int64_t)values.size();index++)
            values[index]=value;
    }

    template<typename T>
    class shared_vector_c
    {
        private:
            shared_ptr<vector<T>>values=make_shared<vector<T>>();

        public:
            using iterator=typename vector<T>::iterator;
            using const_iterator=typename vector<T>::const_iterator;

            void reset(){values=make_shared<vector<T>>();}
            void clear(){values->clear();}
            void resize(uint64_t size){values->resize(size);}
            void assign(uint64_t size,const T&value){values->assign(size,value);}
            void reserve(uint64_t size){values->reserve(size);}
            void push_back(const T&value){values->push_back(value);}
            bool empty() const{return values->empty();}
            uint64_t size() const{return values->size();}
            T&front(){return values->front();}
            const T&front() const{return values->front();}
            T&back(){return values->back();}
            const T&back() const{return values->back();}
            T&operator[](uint64_t index){return (*values)[index];}
            const T&operator[](uint64_t index) const{return (*values)[index];}
            iterator begin(){return values->begin();}
            const_iterator begin() const{return values->begin();}
            iterator end(){return values->end();}
            const_iterator end() const{return values->end();}
    };

    enum class label_codec_e:uint8_t{constant=2,rbf=5};
    enum class label_error_mode_e:uint8_t{relative=0,absolute=1,field_relative=2};
    enum class label_rule_operator_e:uint8_t{less=0,less_equal=1,greater=2,greater_equal=3,equal=4,not_equal=5};
    // label_interpolation_spatial_residual：对标签做两侧slice的线性插值，两侧标签一致时插值结果就是该标签。
    // 不一致时插值得到0.5，无法判定，改用空间预测补充。流程与数值的“插值＋空间残差”相似，因此沿用这个名字。
    enum class slice_prediction_mode_e:uint8_t{not_applicable=0,independent=1,extrapolation=2,label_interpolation_spatial_residual=5,interpolation=6,interpolation_spatial_residual=8,extrapolation_spatial_residual=9};
    struct tensor_field_config_c
    {
        array<uint32_t,2> shape{{0,0}};
        array<vector<double>,2> axis_coordinates;
    };

    struct prediction_framework_c
    {
        bool has_label=false;
        slice_prediction_mode_e label_mode=slice_prediction_mode_e::not_applicable;
        slice_prediction_mode_e value_mode=slice_prediction_mode_e::independent;
    };

    struct reference_slices_c
    {
        array<int32_t,2> source_indices{{-1,-1}};
        array<double,2> source_weights{{0,0}};
        uint8_t source_num=0;
    };

    // 跨slice DAG的定义：每一步沿哪条轴取，以及跨slice预测后加不加残差补偿
    struct slice_dag_choice_c
    {
        vector<uint8_t> steps;
        bool use_spatial_residual=false;
    };

    // 解压时放量化码的数组，各slice轮流用同一块，不用每次重新申请。复制param_c给各worker时不复制它，每个worker用自己的
    struct code_buffers_c
    {
        array<unique_ptr<int32_t[]>,2> buffers;
        uint64_t size=0;

        code_buffers_c()=default;
        code_buffers_c(const code_buffers_c&){}
        code_buffers_c&operator=(const code_buffers_c&){return *this;}
        unique_ptr<int32_t[]> take(uint32_t label_id,uint64_t size)
        {
            if(size!=this->size)
                buffers={};
            this->size=size;
            return buffers[label_id]?move(buffers[label_id]):unique_ptr<int32_t[]>(new int32_t[size]);
        }
    };

    // 用完的数组留着给后面的slice用，不用重新申请和清零。复制param_c给各worker时不复制
    template<typename T>
    struct array_pool_c
    {
        static constexpr uint32_t maximum_array_num=128;
        vector<vector<T>> arrays;

        array_pool_c()=default;
        array_pool_c(const array_pool_c&){}
        array_pool_c&operator=(const array_pool_c&){return *this;}
        // 有留着的就给一个，没有时array还是空的，由调用者申请
        void take(vector<T>&array)
        {
            if(arrays.empty())
                return;
            array.swap(arrays.back());
            arrays.pop_back();
        }
        void recycle(vector<T>&array)
        {
            if(!array.empty()&&arrays.size()<maximum_array_num)
                arrays.push_back(move(array));
            vector<T>().swap(array);
        }
    };

    // CPU上处理各slice的顺序和分批，见cpu_slice_schedule
    struct slice_schedule_c
    {
        vector<uint32_t> order;
        vector<uint8_t> ends_batch;
    };

    struct slice_dag_c
    {
        vector<uint32_t> processing_order;
        vector<reference_slices_c> dependencies;
    };

    struct encoded_compression_payload_c
    {
        vector<unsigned char> bytes;
        uint64_t label_position_delta_byte_num=0,label_zstd_byte_num=0,value_huffman_byte_num=0,value_zstd_byte_num=0,unpredictable_value_byte_num=0;
    };

    struct compression_file_state_c
    {
        double label_classification_time=0,label_setup_time=0,label_prediction_time=0,value_prediction_time=0,lossless_encoding_time=0;
        uint32_t label_num=0;
        bool has_label=false;
        // 编号连续的若干预测结构组成一组，每组一个payload，见compression_format.tpp
        vector<encoded_compression_payload_c> encoded_payload_vec;
        uint64_t label_target_num=0,label_error_num=0,tensor_prediction_num=0;
        // 这个slice的预测、量化和Huffman编码在GPU上做。两种标签时标签也由GPU按数值分，CPU只拿到标签预测错了的位置和各结构各标签的量化码数
        bool uses_gpu_codec=false;
        // 第组*标签数+标签个流的Huffman字节。check模式下CPU也编一遍，每个流、每组标签预测错了的位置是否不同记在两个differs里
        vector<vector<unsigned char>> gpu_huffman_streams;
        bool checks_gpu_huffman=false;
        vector<uint8_t> gpu_huffman_stream_differs,gpu_label_stream_differs;
        vector<uint32_t> gpu_label_error_positions;//按预测顺序，从小到大
        vector<vector<uint32_t>> gpu_structure_code_nums;//[结构][标签]
        // 分partition Rice编码（见rice_codec.hpp）：各partition的码流按字节依次拼接，和各partition的字节数
        bool uses_rice=false;
        const gpu_rice_compression_output_c*rice_gpu_output=nullptr;//不是空指针时长度表和码流还在显存里，写文件时才下载
        vector<uint8_t> rice_bytes;
        vector<uint32_t> rice_partition_byte_nums;
        vector<int32_t> rice_first_codes;//各partition的第0个码，int32的最小值表示不记，见rice_encode_tables
    };

    // 一个slice里各标签的统计：标签数，各标签的点数、最小值和最大值
    template<typename T_data>
    struct label_classification_c
    {
        uint32_t label_num=0;
        vector<uint32_t> point_nums;
        vector<T_data> minimums,maximums;
    };

    // GPU上一批一起压缩的slice，按处理顺序：原值、每个slice的输入和输出、每个slice准备输入用的时间
    struct gpu_compression_batch_c
    {
        vector<uint32_t> slice_indices;
        vector<vector<float>> values;
        vector<gpu_value_quantization_input_c> inputs;
        vector<gpu_rice_compression_output_c> outputs;
        vector<double> stage_times;
        uint64_t point_num=0;
    };

    // GPU上一批一起解压的slice，按处理顺序：压缩文件的字节（Rice码流指向它们）、每个slice的输入和输出、每个slice准备输入用的时间
    struct gpu_decompression_batch_c
    {
        vector<uint32_t> slice_indices;
        vector<vector<unsigned char>> compressed_bytes;
        vector<gpu_rice_decompression_input_c> inputs;
        vector<gpu_value_reconstruction_output_c> outputs;
        vector<double> stage_times;
        uint64_t point_num=0;
    };

    struct compression_diagnostics_c
    {
        double label_classification_time=0,label_setup_time=0,label_prediction_time=0,value_prediction_time=0,lossless_encoding_time=0;
        uint64_t label_target_num=0,label_error_num=0,tensor_prediction_num=0,label_position_delta_byte_num=0,label_zstd_byte_num=0,value_huffman_byte_num=0,value_zstd_byte_num=0,unpredictable_value_byte_num=0;
    };

    struct decompression_diagnostics_c
    {
        double stream_decode_time=0,label_decode_time=0,value_decode_time=0;
    };

    struct reconstruction_statistics_c
    {
        uint64_t point_num=0;
        double squared_error=0,minimum=numeric_limits<double>::infinity(),maximum=-numeric_limits<double>::infinity();
        // valid统计只包含配置中标签0的点，即排除-99999等异常值后的普通值
        uint64_t valid_point_num=0;
        double valid_squared_error=0,valid_minimum=numeric_limits<double>::infinity(),valid_maximum=-numeric_limits<double>::infinity();
        double max_error_ratio=0,max_error=0,max_error_abs_eb=0;
        uint32_t max_error_point_id=0,max_error_label_id=0;
    };

    template<typename T_data>
    struct value_compression_result_c
    {
        uint64_t tensor_prediction_num=0,label_error_num=0,label_one_num=0;
        vector<uint8_t> label_symbols;
        vector<vector<int32_t>> label_quantized_error_vec;
        vector<T_data> unpredictable_value_vec;
        vector<uint8_t> rice_bytes;//用Rice编码时的码流
        int32_t rice_first_code=0;//第0个码，int32的最小值表示不记
    };

    template<typename T_data>
    struct decompression_file_state_c
    {
        double stream_decode_time=0,label_decode_time=0,value_decode_time=0;
        uint32_t label_num=0;
        bool has_label=false;
        uint64_t label_target_num=0;
        // 每组的标签符号、量化码和不可预测值拆回各结构，各结构可以并行解压。structure_target_begins是各结构目标数的前缀和，
        // 第s个结构的预测位置是[structure_target_begins[s],structure_target_begins[s+1])，标签l的量化码在label_codes[l][structure_target_begins[s]...]，有label_code_counts[l][s]个。
        // 按预测顺序存放时structure_target_begins就是各结构的prediction_order_offset，和GPU上各partition的起点相同
        vector<uint64_t> structure_target_begins;
        vector<uint32_t> label_error_positions;//两种标签时标签预测错了的预测位置，从小到大
        vector<unique_ptr<int32_t[]>> label_codes;
        vector<vector<uint32_t>> label_code_counts;
        vector<const unsigned char*> structure_unpredictable_value_begin_vec,structure_unpredictable_value_end_vec;
        // 分partition Rice编码的码流（从文件里复制出来，按字对齐）和各partition的起点；在GPU上解码时CPU不解码
        // gpu_rice_modes：这个slice的预测方式GPU单kernel能重建，见decompress_current_file
        bool uses_rice=false,rice_gpu_decode=false,gpu_rice_modes=false;
        bool only_header=false;//调用前设置：只读文件头，不解码流
        const uint8_t*rice_table_bytes=nullptr,*rice_bytes=nullptr;//指向压缩文件缓冲区里的长度表和码流，不复制
        uint32_t rice_table_byte_num=0;
        uint64_t rice_byte_num=0;
        vector<uint64_t> rice_partition_byte_begins;
        vector<int32_t> rice_first_codes;//各partition的第0个码
    };

    struct label_config_c
    {
        label_codec_e codec=label_codec_e::rbf;
        label_error_mode_e error_mode=label_error_mode_e::relative;
        double eb=0;
    };

    struct label_rule_c
    {
        label_rule_operator_e operator_type=label_rule_operator_e::equal;
        double value=0;
    };

    template<typename T>
    class array_view_c
    {
        private:
            const T *data_ptr=nullptr;
            uint32_t element_num=0;

        public:
            array_view_c()=default;
            array_view_c(const vector<T> &data):data_ptr(data.data()),element_num((uint32_t)data.size()){}
            array_view_c(const T *data,uint32_t size):data_ptr(data),element_num(size){}
            inline bool empty() const{return element_num==0;}
            inline uint32_t size() const{return element_num;}
            inline const T&operator[](uint32_t id) const{return data_ptr[id];}
            inline const T*begin() const{return data_ptr;}
            inline const T*end() const{return data_ptr?data_ptr+element_num:data_ptr;}
    };

    template<typename T_calc>
    struct prediction_structure_c
    {
        struct reference_range_c
        {
            uint64_t begin;
            uint32_t num;
        };

        // target_ids按预测顺序列出目标点编号。第i个目标的参考点是reference_ids[reference_offsets[i]..reference_offsets[i+1])，按距离从近到远。
        // remap_prediction_data_to_prediction_order之后，reference_ids原地改存参考点的预测顺序下标而不是点编号，重建值也按预测顺序存放。
        // 原地复写省掉了第二个参考数组，get_storage_id据此给出重建值的存放位置。
        // 在GPU上做时这些数组平时是空的，内容只在显存里，CPU要用时再下载，见download_prediction_structures_if_needed。
        // target_num总是目标点数
        uint32_t target_num=0;
        vector<int> target_ids,reference_ids;
        vector<uint64_t> reference_offsets;
        vector<T_calc> prediction_weights;
        vector<uint8_t> rbf_fallback_flags;
        shared_ptr<const vector<T_calc>> eb_multiplier,inverse_eb_multiplier;//点数相同的partition共用一份
        uint32_t prediction_order_offset=0;

        inline uint32_t get_storage_id(uint32_t prediction_index,int target_id,bool uses_prediction_order) const
        {
            return uses_prediction_order?prediction_order_offset+prediction_index:(uint32_t)target_id;
        }

        // 标准参考布局：global DAG中预测序号为k（从0开始）的目标前面只有k个点，k<10时只有k个参考点，前10个目标共有0+1+...+9=45个参考点。
        // k>=10的目标恰好有10个参考点，从45+(k-10)*10开始，不必读reference_offsets。
        // 这个函数检查当前结构是否满足该布局（local排序或点数很少的partition可能不满足），满足时单标签逐点循环的第二段直接按上式递推参考区间，并固定使用10点预测。
        bool uses_standard_reference_layout(uint32_t max_reference_num) const
        {
            uint32_t initial_target_num=min<uint32_t>(max_reference_num,target_ids.size());
            uint64_t initial_reference_num=initial_target_num<2?0:(uint64_t)initial_target_num*(initial_target_num-1)/2;
            return reference_offsets.size()==target_ids.size()+1&&reference_offsets[initial_target_num]==initial_reference_num&&reference_offsets.back()==initial_reference_num+(uint64_t)(target_ids.size()-initial_target_num)*max_reference_num;
        }

        reference_range_c get_reference_range(uint32_t prediction_index,uint32_t max_reference_num,bool standard_reference_layout) const
        {
            if(standard_reference_layout&&prediction_index>=max_reference_num)
            {
                uint64_t initial_reference_num=(uint64_t)max_reference_num*(max_reference_num-1)/2;
                return {initial_reference_num+(uint64_t)(prediction_index-max_reference_num)*max_reference_num,max_reference_num};
            }
            uint64_t begin=reference_offsets[prediction_index];
            return {begin,(uint32_t)(reference_offsets[prediction_index+1]-begin)};
        }

    };

    template<typename T_data>
    struct partition_codes_c;
    template<typename T_data>
    struct partition_slice_c;
    template<typename T_data,typename T_calc>
    struct batch_slice_c;
    template<typename T_data,typename T_calc>
    struct slice_batch_c;
    template<typename T_data>
    struct partition_scratch_c;

    template<typename T_coord>
    class block_tree_structure_c;

    template<typename T_calc,typename T_coord>
    struct spatial_prediction_state_c
    {
        shared_vector_c<prediction_structure_c<T_calc>>structures;
        shared_vector_c<int>original_to_prediction_order;
        bool uses_prediction_order=false,gpu_references_in_prediction_order=false;//见param_c里的同名成员
        // 留在显存里的预处理结果，后面的field接着用。GPU上的缓冲区只能给一个线程用，几个线程各压各的field时为空
        shared_ptr<gpu_spatial_preprocessor_c> gpu_preprocessor;
    };

    template<typename T_calc,typename T_coord>
    struct shared_spatial_prediction_cache_c
    {
        once_flag initialization_flag;
        shared_ptr<const spatial_prediction_state_c<T_calc,T_coord>>state;
    };

    template<typename T_coord>
    class nearest_queue_c
    {
        private:
            static constexpr uint32_t small_capacity=11;//固定10个RBF参考点，反向查询额外包含目标自身
            struct distance_less_c
            {
                inline bool operator()(const pair<T_coord,int> &a,const pair<T_coord,int> &b) const{return a.first<b.first;}
            };
            array<pair<T_coord,int>,small_capacity> small_data;
            uint32_t small_size=0;
            priority_queue<pair<T_coord,int>,vector<pair<T_coord,int>>,distance_less_c> large_queue;
            bool use_large_queue=false;

        public:
            inline bool empty() const{return use_large_queue?large_queue.empty():small_size==0;}
            inline uint32_t size() const{return use_large_queue?(uint32_t)large_queue.size():small_size;}
            inline const pair<T_coord,int>&top() const{return use_large_queue?large_queue.top():small_data[small_size-1];}
            inline void push(const pair<T_coord,int> &value)
            {
                if (use_large_queue)
                {
                    large_queue.push(value);
                    return;
                }
                if (small_size==small_capacity)
                {
                    for (uint32_t i=0;i<small_size;i++)
                        large_queue.push(small_data[i]);
                    large_queue.push(value);
                    use_large_queue=true;
                    return;
                }
                uint32_t insert_id=small_size;
                while (insert_id>0 && value.first<small_data[insert_id-1].first)
                {
                    small_data[insert_id]=small_data[insert_id-1];
                    insert_id--;
                }
                small_data[insert_id]=value;
                small_size++;
            }
            inline void pop()
            {
                if (use_large_queue)
                {
                    large_queue.pop();
                    if (large_queue.empty())
                    {
                        use_large_queue=false;
                        small_size=0;
                    }
                }
                else
                    small_size--;
            }
    };

    template<typename T_coord>
    T_coord get_dist_to_coord(T_coord *coord1,T_coord *coord2,uint32_t dim);

    template<typename T_coord>
    T_coord get_dist_to_block(T_coord *coord,T_coord *min_coord,T_coord *max_coord,uint32_t dim);

    template<typename T>
    class Array2D{
        public:
            uint32_t n0=0,n1=0;
            vector<T> data;

            Array2D()=default;
            Array2D(uint32_t n0_,uint32_t n1_):n0(n0_),n1(n1_),data((uint64_t)n0_*n1_){}
            void resize(uint32_t n0_,uint32_t n1_)
            {
                n0=n0_;
                n1=n1_;
                data.resize((uint64_t)n0*n1);
            }
            inline T*operator[](uint32_t i){return data.data()+(uint64_t)i*n1;}
    };

    template<typename T_coord>
    class block_c
    {
        public:
            int parent_id=-1;
            int left_child_id=-1,right_child_id=-1;
            uint32_t index_begin=0,index_end=0;
    };

    template<typename T_coord>
    class block_tree_structure_c
    {
        public:
            uint32_t dim=3;
            vector<block_c<T_coord>> block_vec;
            vector<T_coord> block_coord_bounds;//每个block连续保存dim个最小坐标和dim个最大坐标
            shared_ptr<vector<int>> original_id_to_tree_id;//按点编号查kd树顺序下标，不在树里的点是-1。点集不相交的几棵kd树（比如各个partition）可以共用一个数组，各自只写自己的点
            vector<int> tree_id_to_original_id;
            vector<int> tree_id_to_block_vec_id;
            Array2D<T_coord> tree_order_coord_array;
            uint32_t leaf_point_num=1;
    };

    template<typename T_coord>
    class block_tree_c
    {
        public:
            uint32_t dim=3;
            shared_ptr<block_tree_structure_c<T_coord>> structure;
            vector<int> valid_num;//当前实际有效的点数，根据情况可能表示已压缩的点或者正在预测的点
            vector<uint8_t> point_valid;//按tree_id保存逐点有效性，多点叶节点查询时使用
            vector<uint64_t> leaf_valid_mask;//按block保存叶节点中有效点的位图
            bool use_leaf_valid_mask=false;

            inline T_coord*get_block_min_coord(int block_id){return structure->block_coord_bounds.data()+(uint64_t)block_id*dim*2;}
            inline T_coord*get_block_max_coord(int block_id){return get_block_min_coord(block_id)+dim;}
            inline uint64_t get_block_num() const{return structure->block_vec.size();}
            inline int get_tree_id(int original_id) const{return (*structure->original_id_to_tree_id)[original_id];}
            void split_block(Array2D<T_coord> &coord_array,int block_id);
            void initialize(Array2D<T_coord> &coord_array,vector<T_coord> &min_coord,vector<T_coord> &max_coord,const vector<int>&original_ids,uint32_t leaf_point_num,shared_ptr<vector<int>> original_id_to_tree_id);
            block_tree_c(Array2D<T_coord> &coord_array,vector<T_coord> &min_coord,vector<T_coord> &max_coord,const vector<int>&original_ids,uint32_t leaf_point_num=1,shared_ptr<vector<int>> original_id_to_tree_id=nullptr);
            block_tree_c(const block_tree_c<T_coord> &other)=default;
            void enable_leaf_valid_mask();
            void clear_all_valid_num();
            void set_point_valid(int original_id,bool value);
            void update_all_valid_num(int block_id);
            void update_point_valid_num_to_root(int original_id,int change_value);
            void find_original_nearest(nearest_queue_c<T_coord> &nearest_queue,Array2D<T_coord> &coord_array,
                uint32_t nearest_num,int block_id,T_coord *query_coord,bool valid_only=false);
                //寻找最近的点。如果query_coord是一个点的坐标，那么会找到自身
    };

    template<typename T_data,typename T_calc>
    struct slice_dag_sample_c;
    struct slice_dag_estimate_c;
    template<typename T_data,typename T_calc>
    struct slice_dag_trial_plan_c;

    template<typename T_coord,typename T_data>
    class param_c
    {
        public:
            using T_calc=common_type_t<T_coord,T_data>;
            static constexpr uint32_t rbf_reference_num=10;
            static constexpr double rbf_shape=0.01;
            static constexpr double rbf_nugget=1e-6;

            param_c()=default;

            string data_dir,compressed_dir,decompressed_dir,field_name,error_mode,coord_path,slice_coordinate_path;
            string label_config_path,tensor_metadata_path;
            vector<string> field_name_vec;
            vector<string> original_data_path_vec;
            // 解压时读进来的压缩文件，和处理顺序里第几个slice从第几个字节开始，见field_file_header
            vector<unsigned char> field_file_bytes;
            vector<uint64_t> field_slice_begins;
            // 原始文件<field>.dat.<slice>在-i目录里，一个field的压缩文件<field>.unsz在-z目录里，解压文件在-o目录里
            string field_file_path() const
            {
                return compressed_dir+field_name+".unsz";
            }
            string decompressed_file_path(const string&original_path) const
            {
                return decompressed_dir+filesystem::path(original_path).filename().string()+".unsz.bin";
            }
            map<string,tensor_field_config_c> tensor_field_config_map;
            // 当前field的全部slice排成的网格，没有张量信息时是{slice数,1}；坐标为空时等距
            array<uint32_t,2> current_tensor_shape{{0,0}};
            array<vector<double>,2> current_tensor_axis_coordinates;
            uint32_t dim=3;
            uint32_t point_num=0;
            T_data rel_eb=0,abs_eb=0;
            bool got_rel_eb=false,got_abs_eb=false;
            bool got_data_dir=false,got_field=false,got_slice=false,got_error_mode=false;
            vector<label_rule_c> label_rule_vec;
            vector<label_config_c> label_config_vec;
            vector<label_rule_c> configured_label_rule_vec;
            vector<label_config_c> configured_label_config_vec;
            vector<uint8_t> label_source_id_vec;
            // 跨slice DAG：auto自动选择，none全部只用slice内预测，或者像0,0,1+residual这样直接给出，见slice_dag_name。
            // 解压时由文件头决定
            string slice_dag_option="auto";
            slice_dag_choice_c slice_dag_choice;
            slice_dag_c current_slice_dag;
            vector<array<T_data,2>> compression_file_label_min_data_vec,compression_file_label_max_data_vec,compression_file_label_abs_eb_vec;
            vector<array<label_codec_e,2>> compression_file_label_codec_vec;
            // 压缩前统计的结果，选择跨slice DAG时用：每个slice有多少个数值（标签0的点），大约有多难压；
            // 按点编号每varying_chunk_point_num个点一段，这一段的值在全部slice里有没有变化
            vector<uint32_t> slice_value_num_vec;
            vector<double> slice_difficulty_vec;
            static constexpr uint32_t varying_chunk_point_num=1024;
            vector<uint8_t> varying_chunk_vec;
            // 上面后两项由summarize_slice_chunks从这些结果算出：每一段里标签0的最小值和最大值、两种标签各出现过没有
            // （CPU上统计时，[slice][第几段]），各slice标签0的误差界（常量的是0），和其中最小的误差界
            struct slice_chunk_range_c
            {
                T_data minimum=numeric_limits<T_data>::infinity(),maximum=-numeric_limits<T_data>::infinity();
                array<bool,2> has_label{{false,false}};
            };
            vector<vector<slice_chunk_range_c>> slice_chunk_ranges_vec;
            vector<double> slice_chunk_abs_eb_vec;
            T_data minimum_chunk_abs_eb=0;
            shared_ptr<gpu_label_statistics_c> gpu_label_statistics;//后面的field接着用，不用再申请显存
            array<double,2> field_label_min_data{{0,0}},field_label_max_data{{0,0}};//FIELD_REL按当前field全部slice计算的各标签range
            string coordinate_rescaling_mode="auto";//off / on / auto；off和on仅用于实验
            double coordinate_rescaling_first_sample_ratio=0.3;
            bool use_coordinate_rescaling=false;
            vector<double> coordinate_rescaling_diagonal;
            vector<double> original_coordinate_covariance;
            double original_coordinate_flatness=0;
            // 训练点对：是样本里的第几个点对，和除以误差界以后的数值差的绝对值。第g个训练slice的从group_begins[g]开始
            vector<uint32_t> coordinate_rescaling_training_pairs;
            vector<double> coordinate_rescaling_training_value_differences;
            vector<uint64_t> coordinate_rescaling_training_group_begins;
            double coordinate_rescaling_training_input_time=0,label_statistics_input_time=0;
            double current_label_statistics_time=0;//这个field压缩前统计各标签用的时间，算在压缩时间里
            vector<uint32_t> coordinate_rescaling_sample_target_offsets;
            vector<int> coordinate_rescaling_sample_target_ids,coordinate_rescaling_sample_reference_ids;
            vector<double> coordinate_rescaling_sample_squared_differences;//[点对][第几维]坐标差的平方
            bool print_compression_stage_time=false,prediction_data_uses_prediction_order=false,coordinates_are_original=true,write_decompressed_output=true;
            bool gpu_references_in_prediction_order=false;//GPU已经把参考点换成预测顺序下标，并给出了original_to_prediction_order
            // batch_slice_set是当前这一批slice的编号，参考它们的slice在准备时就当作参考slice已经重建好。
            // GPU上一批slice放进同一个kernel，一批最多gpu_batch_point_limit个点，0表示每个slice一个kernel
            uint64_t gpu_batch_point_limit=(uint64_t)1<<27;
            uint32_t cpu_batch_slice_num=4;//CPU上一批最多几个slice，再多就放不进缓存
            using batch_slice_type=batch_slice_c<T_data,T_calc>;
            using slice_batch_type=slice_batch_c<T_data,T_calc>;
            // 一批一起压缩时，各partition的误差统计在压缩时就算好，收尾时合成这个slice的统计
            bool current_has_batch_statistics=false;
            reconstruction_statistics_c current_batch_statistics;
            set<uint32_t> batch_slice_set;
            shared_ptr<gpu_spatial_preprocessor_c> gpu_preprocessor;//GPU预处理的结果留在显存里，只用空间预测时接着在GPU上做预测、量化和Huffman编码
            bool current_point_order_restored=false;//解压时GPU已经把结果放回点编号顺序写进current_decompressed_data，不用再在CPU上恢复
            string ordering_scope="global";//正式压缩使用global，local和forward只用于消融实验
            uint32_t ordering_score_min_ref_num=1;
            uint32_t ordering_candidate_num=16;
            uint32_t ordering_score_max_ref_num=1;
            uint32_t kd_tree_leaf_size=32;
            // 数值码流的编码：rice（每个partition单独做Rice编码，GPU上压缩、解压各一个kernel，见rice_codec.hpp），
            // 或huffman（按组的Huffman加Zstd）。选rice时，uses_rice_value_codec不支持的情况仍用huffman。
            // 解压时由文件头决定
            string value_codec="rice";
            // 单slice空间预处理（坐标缩放的近邻搜索、partition划分、按独立集分层、RBF权重）在哪里做：cpu、gpu，
            // 或者check（两边都做并逐位比较）。gpu和check需要global排序
            string ordering_device="cpu";
            // 有两条轴的field在内存或显存里怎么放：slices是每个slice各自连续；columns是同一个点的各层挨在一起，
            // 即[时间][点][层]，和模型输出的文件相同。只影响怎么读写数据，不影响压缩文件
            string data_layout="slices";
            bool stores_columns() const{return data_layout=="columns"&&current_tensor_shape[1]>1;}
            uint32_t gpu_warmup_num=0;//测速时计时前先把GPU上的压缩、解压kernel跑几遍
            uint32_t gpu_repeat_num=1;//测速时GPU上的压缩、解压kernel计时跑几遍，取中位数
            uint32_t partition_num=0;//2的幂，1就是不分partition，0表示没给。参考点都来自同一个partition。压缩时写进文件，解压时从文件读取
            uint32_t max_partition_point_num=0;//每个partition最多多少个点，0表示不用；给出时partition数取使每个partition不超过这个点数的最小2的幂
            // 生成预测序列用的网格每维位数：压缩时按partition的点数上限定（见canonical_math.hpp），写进文件头，
            // 解压时从文件头读
            uint32_t partition_grid_bit_num=0;
            uint32_t thread_num=1;
            uint32_t field_worker_num=1;
            vector<uint32_t>field_worker_id_vec;
            string eb_schedule="inverse_rank_log2";//none / inverse_rank_log2，none只用于消融实验
            string weight_mode="rbf";//rbf / idw，idw只用于消融实验
            bool spatial_residual_enabled=true;//false时自动选择不考虑残差补偿，只用于消融实验
            string coding_order_output_path;//非空时写出编码顺序（int32点编号），只用于可视化不同的排序
            double eb_schedule_start_ratio=0.8;
            double eb_schedule_log2_shift=0.5;//inverse_rank_log2的指数位移
            double eb_schedule_max_log2_exponent=7;//inverse_rank_log2的最小EB倍率由该指数限制，不依赖预测轮数
            uint32_t prediction_round_num=8;
            double round_size_growth_ratio_experimental=2;
            int zstd_compression_level=3;
            uint32_t partitions_per_group=128;//每组的partition数，组内共用Huffman表和zstd流

            Array2D<T_coord> coord_array,original_coord_array;
            vector<T_coord> min_coord,max_coord,original_min_coord,original_max_coord;
            shared_vector_c<prediction_structure_c<T_calc>>prediction_structure_vec;//未切分时只有一个结构；切分后每个结构独立完整
            shared_ptr<shared_spatial_prediction_cache_c<T_calc,T_coord>>shared_spatial_prediction_cache=make_shared<shared_spatial_prediction_cache_c<T_calc,T_coord>>();
            vector<T_data> current_data,current_decompressed_data,prediction_order_decompressed_data;
            shared_vector_c<int>original_to_prediction_order;
            vector<uint32_t> slice_vec;
            vector<uint32_t> configured_slice_vec;
            vector<T_coord> slice_coordinate_vec;
            vector<vector<T_data>> reconstructed_slice_data_vec;
            vector<vector<uint8_t>> reconstructed_slice_label_id_vec;
            vector<reference_slices_c> value_reference_slices_vec,label_reference_slices_vec;
            vector<uint32_t> value_slice_remaining_outdegree_vec,label_slice_remaining_outdegree_vec;
            array_pool_c<T_data> value_arrays;
            array_pool_c<uint8_t> label_arrays;
            uint32_t current_slice=0,current_slice_index=0;
            prediction_framework_c current_prediction_framework;
            array<T_calc,2> tensor_weights{{0,0}};
            bool previous_slice_value_available=false,previous_slice_label_available=false,tensor_value_interpolation_available=false,tensor_label_interpolation_available=false;
            vector<unsigned char> current_compressed_bytes;
            // 压缩文件里还留在显存的码流，写文件时才下载
            const gpu_rice_compression_output_c*current_gpu_output=nullptr;
            uint64_t current_compressed_byte_num() const;
            void download_current_gpu_stream();
            vector<uint8_t> label_id_vec,prediction_order_label_id_vec;
            vector<uint32_t> label_point_num_vec;
            vector<T_data> label_min_data_vec,label_max_data_vec,label_abs_eb_vec;
            vector<label_codec_e> label_codec_vec;
            uint64_t current_label_stream_bytes=0,current_value_stream_bytes=0,current_shared_metadata_bytes=0;
            compression_diagnostics_c current_compression_diagnostics;
            decompression_diagnostics_c current_decompression_diagnostics;
            double reported_compression_preprocessing_time=0,reported_compression_time=0,reported_decompression_preprocessing_time=0,reported_decompression_time=0;
            double current_field_preprocessing_time=0;

            void init();
            void load_slice_coordinates();
            void set_slice_dag(const slice_dag_choice_c&choice);
            void prepare_slice_order();
            void configure_labels();
            uint8_t classify_label(T_data value,uint32_t point_id,uint32_t slice_id) const;
            gpu_label_comparison_e gpu_label_comparison() const;
            T_data label_abs_eb(uint32_t label_id,bool field_range_known) const;
            void load_tensor_metadata();
            void activate_tensor_field(const tensor_field_config_c&config);
            void prepare_cli_parameters(const vector<uint32_t>&selected_slice_vec,T_data error_bound);
            void activate_field(uint32_t field_id);
            code_buffers_c code_buffers;
            void prepare_reference_slices();
            vector<uint32_t> slice_order_with_few_references() const;
            slice_schedule_c cpu_slice_schedule() const;
            uint32_t maximum_kept_slice_num(bool for_decompression) const;
            void reserve_gpu_reference_slices(bool for_decompression);
            void prepare_tensor_prediction();
            void fill_constant_reconstruction();
            // 只有一种标签、每个slice又都是常量的field，文件里只记常量的值，不用预测序列和误差界倍数
            bool is_constant_field() const
            {
                return label_config_vec.size()==1&&label_config_vec[0].codec==label_codec_e::constant;
            }
            void update_tensor_prediction_state();
            bool uses_spatial_residual() const
            {
                slice_prediction_mode_e mode=current_prediction_framework.value_mode;
                return mode==slice_prediction_mode_e::extrapolation_spatial_residual||
                    mode==slice_prediction_mode_e::interpolation_spatial_residual;
            }
            bool reference_slice_on_gpu(uint32_t slice_index) const;
            vector<uint8_t> find_slices_referenced_later(const vector<uint32_t>&slice_indices) const;
            void ensure_reference_slices_on_cpu();
            prediction_framework_c get_prediction_framework(uint32_t label_num) const;
            // 按当前slice的预测方式调用function，见dispatch_prediction_framework
            template<typename Function>
            void dispatch_current_framework(Function function) const
            {
                dispatch_prediction_framework(get_prediction_framework((uint32_t)label_config_vec.size()),function);
            }
            bool coordinate_rescaling_value_is_trainable(T_data value) const;
            void prepare_coordinate_rescaling_sample_geometry(uint32_t sample_file_num);
            bool prepare_coordinate_rescaling_training_data();
            void train_coordinate_rescaling();
            void restore_original_coordinates();
            void apply_coordinate_rescaling();
            void remap_prediction_data_to_prediction_order(bool for_decompression=false);
            void finalize_current_spatial_prediction_state(bool for_decompression);
            void prepare_current_spatial_prediction_state(bool for_decompression);
            uint32_t gpu_batch_slice_num() const;
            bool activate_shared_spatial_prediction_state();
            void release_current_spatial_prediction_state();
            vector<vector<int>> build_partitions();
            vector<uint32_t> get_round_target_num_vec(uint32_t local_point_num) const;
            void generate_partition_prediction_structures(bool uses_rbf);
            void generate_cpu_partition_prediction_structures(const vector<vector<int>>&partition_point_ids_vec,bool uses_rbf);
            bool generate_gpu_partition_prediction_structures(bool uses_rbf);
            void download_prediction_structures_if_needed();
            vector<T_calc> generate_pred_eb_multiplier_vec(uint32_t target_num,bool print_statistics=false);
            void generate_prediction_structures_and_weights();
            void print_dag_depth() const;
            void generate_prediction_structure_and_weights(block_tree_c<T_coord>&tree,const vector<int>&point_ids,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,prediction_structure_c<T_calc>&structure,chrono::steady_clock::time_point generation_start_time,bool uses_rbf);
            void generate_global_prediction_structure_and_weights(const vector<int>&point_ids,
                prediction_structure_c<T_calc>&structure,bool uses_rbf);
            void write_coding_order(const prediction_structure_c<T_calc>&structure) const;
            void generate_local_prediction_structure_and_weights(block_tree_c<T_coord>&tree,const vector<int>&point_ids,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,prediction_structure_c<T_calc>&structure,chrono::steady_clock::time_point generation_start_time,bool uses_rbf);
            void generate_forward_prediction_structure_and_weights(block_tree_c<T_coord>&tree,const vector<int>&point_ids,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,prediction_structure_c<T_calc>&structure,chrono::steady_clock::time_point generation_start_time,bool uses_rbf);
            void sort_targets_by_reverse_msd(block_tree_c<T_coord>&target_tree,block_tree_c<T_coord>&reference_tree,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,vector<vector<int>>&target_id_groups);
            void generate_batched_rbf_weights(const vector<int>&target_ids,const vector<int>&ref_ids,const vector<uint64_t>&ref_begin,vector<T_calc>&weights,vector<uint8_t>&rbf_fallback);
            pair<double,double> preprocess_current_compression_geometry();
            pair<double,double> preprocess_current_compression_field();
            double select_slice_dag();
            vector<int> prediction_sequence_points(const vector<pair<uint32_t,uint32_t>>&candidates,
                const vector<uint64_t>&positions) const;
            vector<pair<uint32_t,uint32_t>> choose_slice_dag_centers(slice_dag_sample_c<T_data,T_calc>&sample);
            void collect_slice_dag_patches(const vector<pair<uint32_t,uint32_t>>&centers,
                slice_dag_sample_c<T_data,T_calc>&sample,vector<uint32_t>&core_positions);
            void order_slice_dag_codes(slice_dag_sample_c<T_data,T_calc>&sample,const vector<uint32_t>&core_positions);
            void load_slice_dag_samples(slice_dag_sample_c<T_data,T_calc>&sample,const vector<uint8_t>&needed);
            slice_dag_trial_plan_c<T_data,T_calc> plan_slice_dag_trial(const slice_dag_c&dag,
                const vector<double>&slice_weights,bool use_spatial_residual,double eb_ratio);
            void try_slice_dag_plans_on_cpu(const slice_dag_sample_c<T_data,T_calc>&sample,
                vector<slice_dag_trial_plan_c<T_data,T_calc>>&plans);
            slice_dag_trial_total_c total_slice_dag_trial(const slice_dag_sample_c<T_data,T_calc>&sample,
                const slice_dag_trial_plan_c<T_data,T_calc>&plan,uint32_t evaluated_index);
            uint32_t slice_dag_pool_code_num() const;
            slice_dag_estimate_c estimate_slice_dag_size(const slice_dag_sample_c<T_data,T_calc>&sample,
                const slice_dag_trial_plan_c<T_data,T_calc>&plan,uint32_t evaluated_index);
            void prepare_gpu_label_statistics();
            void precompute_current_field_label_statistics();
            void summarize_slice_chunks();
            vector<unsigned char> field_file_header() const;
            void read_field_file();
            vector<unsigned char> field_slice_bytes(uint32_t file_id) const;
            void read_compressed_field_metadata();
            uint32_t valid_label_id() const;
            reconstruction_statistics_c calculate_reconstruction_statistics(const T_data*original,const T_data*reconstructed,uint32_t value_num,uint32_t point_offset=0) const;
            reconstruction_statistics_c merge_partition_error_statistics(
                const vector<partition_error_statistics_c>&partition_statistics) const;
            reconstruction_statistics_c calculate_prediction_order_reconstruction_statistics() const;
            void compress_files();
            void compress_current_file_by_mode();
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            void compress_current_file();
            template<bool two_labels>
            void classify_labels(const T_data*data,vector<slice_chunk_range_c>&chunk_ranges,
                label_classification_c<T_data>&result) const;
            void prepare_current_label_codecs_and_eb(compression_file_state_c&state);
            void load_current_label_statistics(compression_file_state_c&state);
            template<bool two_labels,slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
            void prepare_current_prediction_state(compression_file_state_c&state);
            template<bool two_labels,slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
            void prepare_current_compression(compression_file_state_c&state);
            bool uses_gpu_spatial_codec(uint32_t label_num) const;
            void fill_gpu_codec_input(uint32_t label_num,gpu_value_codec_input_c&input,bool with_eb_multipliers=true) const;
            void fill_gpu_cross_slice_input(gpu_value_codec_input_c&input);
            void fill_gpu_eb_multipliers(gpu_value_codec_input_c&input) const;
            void run_gpu_quantization(uint32_t label_num,compression_file_state_c&state,vector<value_compression_result_c<T_data>>&result_vec,vector<T_data>&reconstructed_values);
            bool uses_rice_value_codec(uint32_t label_num) const;
            bool uses_gpu_rice_codec(uint32_t label_num) const;
            void run_gpu_rice_compression(compression_file_state_c&state,gpu_rice_compression_output_c&output);
            void fill_gpu_rice_compression_input(uint32_t label_num,gpu_value_quantization_input_c&input);
            bool uses_gpu_compression_batches() const;
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            bool stage_gpu_batch_slice(gpu_compression_batch_c&batch);
            bool stage_gpu_batch_slice_by_mode(gpu_compression_batch_c&batch);
            void run_gpu_compression_batch(gpu_compression_batch_c&batch);
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            void finish_gpu_batch_slice(gpu_compression_batch_c&batch,uint32_t position);
            void merge_gpu_batch_statistics(const gpu_compression_batch_c&batch,uint32_t position);
            void finish_gpu_batch_slice_by_mode(gpu_compression_batch_c&batch,uint32_t position);
            static void encode_rice_partition(value_compression_result_c<T_data>&result,const int32_t*codes,
                uint32_t code_num,const uint8_t*symbols,uint32_t target_num);
            void encode_rice_partitions(uint32_t label_num,vector<value_compression_result_c<T_data>>&result_vec);
            void join_rice_partitions(compression_file_state_c&state,
                const vector<value_compression_result_c<T_data>>&result_vec);
            uint32_t count_gpu_quantization_mismatches(const vector<value_compression_result_c<T_data>>&cpu_result_vec,const vector<value_compression_result_c<T_data>>&gpu_result_vec,const vector<T_data>&gpu_reconstructed_values) const;
            // CPU上的预测、量化、Rice编码和重建，见partition_codec.tpp
            static uint8_t predict_label_in_slice(const prediction_structure_c<T_calc>&structure,
                uint32_t prediction_index,bool standard_layout,const uint8_t*labels);
            template<bool compresses>
            static void code_partition_labels(const batch_slice_type&slice,
                const prediction_structure_c<T_calc>&structure,const partition_slice_c<T_data>&partition,
                partition_codes_c<T_data>&coded);
            static bool is_quiet_partition(const prediction_structure_c<T_calc>&structure,const T_data*values,
                const partition_scratch_c<T_data>&scratch,T_data base_abs_eb,bool tightens_eb,bool all_have_codes);
            template<bool compresses>
            static void code_two_label_partition(const batch_slice_type&slice,
                const prediction_structure_c<T_calc>&structure,const partition_slice_c<T_data>&partition,
                partition_codes_c<T_data>&coded);
            template<bool compresses>
            static void code_single_label_partition(const batch_slice_type&slice,
                const prediction_structure_c<T_calc>&structure,const partition_slice_c<T_data>&partition,
                partition_codes_c<T_data>&coded);
            void compress_slice_partition(batch_slice_type&slice,const partition_slice_c<T_data>&partition,
                uint32_t structure_index) const;
            void decompress_slice_partition(const batch_slice_type&slice,const partition_slice_c<T_data>&partition,
                uint32_t structure_index) const;
            template<bool compresses>
            static void move_partition_values(slice_batch_type&batch,const prediction_structure_c<T_calc>&structure,
                const vector<partition_slice_c<T_data>>&partitions);
            void prepare_batch_slice(slice_batch_type&batch);
            void mark_kept_slices(slice_batch_type&batch) const;
            template<bool compresses>
            void run_slice_batch(slice_batch_type&batch);
            template<bool compresses>
            void take_batch_slice(batch_slice_type&slice);
            template<bool compresses>
            void convert_batch_columns(slice_batch_type&batch);
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            bool stage_compression_slice(slice_batch_type&batch);
            bool stage_compression_slice_by_mode(slice_batch_type&batch);
            void finish_compression_slice(batch_slice_type&slice);
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            bool stage_decompression_slice(slice_batch_type&batch);
            bool stage_decompression_slice_by_mode(slice_batch_type&batch);
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            void finish_decompression_slice(batch_slice_type&slice);
            void finish_decompression_slice_by_mode(batch_slice_type&slice);
            void compress_current_slice_on_cpu(bool keeps_codes,vector<value_compression_result_c<T_data>>&result_vec);
            void check_gpu_rice_compression(compression_file_state_c&state,
                const gpu_rice_compression_output_c&gpu_output);
            void compress_current_slice(compression_file_state_c&state);
            void decompress_current_slice(decompression_file_state_c<T_data>&state);
            uint32_t compression_group_structure_num() const;
            encoded_compression_payload_c encode_compression_group(compression_file_state_c&state,vector<value_compression_result_c<T_data>>&result_vec,uint32_t group_id);
            void encode_compression_groups(compression_file_state_c&state,vector<value_compression_result_c<T_data>>&result_vec);
            void assemble_current_compression_file(compression_file_state_c&state);
            void print_current_compression_diagnostics() const;
            template<bool two_labels>
            void decode_current_compression_streams(decompression_file_state_c<T_data>&state);
            void check_decompression_labels();
            void decompress_current_file_by_mode();
            void print_current_decompression_diagnostics() const;
            void restore_label_point_order();
            void validate_decoded_label_counts() const;
            template<bool two_labels,slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
            void decompress_current_file();
            void run_gpu_reconstruction(uint32_t label_num,decompression_file_state_c<T_data>&state,bool checks_cpu);
            void run_gpu_rice_reconstruction(decompression_file_state_c<T_data>&state,bool checks_cpu);
            void take_gpu_reconstruction_output(gpu_value_reconstruction_output_c&output,
                bool downloads_prediction_order);
            bool uses_gpu_decompression_batches() const;
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            void decode_current_file_header(decompression_file_state_c<T_data>&state);
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            bool stage_gpu_decompression_batch_slice(gpu_decompression_batch_c&batch);
            bool stage_gpu_decompression_batch_slice_by_mode(gpu_decompression_batch_c&batch);
            void run_gpu_decompression_batch(gpu_decompression_batch_c&batch);
            template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
            void finish_gpu_decompression_batch_slice(gpu_decompression_batch_c&batch,uint32_t position);
            void finish_gpu_decompression_batch_slice_by_mode(gpu_decompression_batch_c&batch,uint32_t position);
            void decode_rice_streams(decompression_file_state_c<T_data>&state,const unsigned char*&cursor,const unsigned char*end);
    };
}

#include "distance.tpp"
#include "binary_file.tpp"
#include "tree.tpp"
#include "slice_dag.tpp"
#include "init.tpp"
#include "coordinate_rescaling.tpp"
#include "prediction_round.tpp"
#include "partition.tpp"
#include "eb_schedule.tpp"
#include "independent_set_layers.tpp"
#include "generate_prediction_structure_and_weights.tpp"
#include "label_config.tpp"
#include "tensor_config.tpp"
#include "cli_parameter.tpp"
#include "tensor_prediction.tpp"
#include "prediction_framework.tpp"
#include "compression_format.tpp"
#include "reconstruction_statistics.tpp"
#include "prediction_weights.tpp"
#include "prediction_order.tpp"
#include "spatial_prediction_state.tpp"
#include "compress_entry.tpp"
#include "compress.tpp"
#include "partition_codec.tpp"
#include "slice_dag_selection.tpp"
#include "decompress.tpp"
