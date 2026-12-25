#pragma once

namespace unsz
{
    template<typename T_data>
    __attribute__((always_inline)) inline int32_t quantize_or_store_unpredictable(T_data value,T_data prediction,T_data abs_eb,T_data inverse_double_abs_eb,vector<T_data>&unpredictable_values,T_data&reconstructed_value)
    {
        T_data scaled_error=(value-prediction)*inverse_double_abs_eb;
        constexpr T_data min_predictable_quantized_error=(T_data)numeric_limits<int32_t>::min(),max_predictable_quantized_error=(T_data)numeric_limits<int32_t>::max();
        if(scaled_error>min_predictable_quantized_error&&scaled_error<max_predictable_quantized_error)
        {
            int32_t quantized_error=(int32_t)lrintf(scaled_error);
            reconstructed_value=prediction+(T_data)quantized_error*((T_data)2*abs_eb);
            if(abs(value-reconstructed_value)<=abs_eb)
                return quantized_error;
        }
        unpredictable_values.push_back(value);
        reconstructed_value=value;
        return numeric_limits<int32_t>::min();
    }

    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    void param_c<T_coord,T_data>::compress_current_file()
    {
        compression_file_state_c state;
        ensure_reference_slices_on_cpu();
        prepare_current_compression<two_labels,value_mode,label_mode>(state);
        if constexpr(two_labels)
            compress_labels_and_values<value_mode,label_mode>(state);
        else
            compress_values<value_mode>(state);
        assemble_current_compression_file(state);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::compress_current_file_by_mode()
    {
        dispatch_prediction_framework(get_prediction_framework((uint32_t)label_config_vec.size()),[&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template compress_current_file<decltype(two_labels)::value,decltype(value_mode)::value,decltype(label_mode)::value>();
        });
    }

    // 把当前slice的点分到各标签，并统计每个标签的点数和min/max。
    // 循环手工展开成4路，各路用独立的min/max累加器，打破相邻迭代间的依赖，编译器才能向量化。
    // 实测（gcc 11.2，-O3 -march=native）单标签快约9倍，两种标签快约1.4倍，结果与普通循环逐位相同。
    template<typename T_coord,typename T_data>
    template<bool two_labels,bool collect_statistics>
    void param_c<T_coord,T_data>::classify_current_labels(compression_file_state_c&state)
    {
        auto stage_start_time=timing_now();
        label_classification_c<T_data> result;
        classify_labels<two_labels,collect_statistics>(current_data.data(),current_slice,result);
        state.label_num=result.label_num;
        label_point_num_vec.swap(result.point_nums);
        if constexpr(collect_statistics)
        {
            label_min_data_vec.swap(result.minimums);
            label_max_data_vec.swap(result.maximums);
        }
        label_id_vec.swap(result.label_ids);
        state.label_classification_time=seconds_since(stage_start_time);
    }

    // 把一个slice的点分到各标签，统计每个标签的点数和min/max，结果放进result。data是这个slice按点编号的值，slice是它的slice编号。
    // 只读param里的配置，不改成员，所以多个线程可以同时给不同的slice分
    template<typename T_coord,typename T_data>
    template<bool two_labels,bool collect_statistics>
    void param_c<T_coord,T_data>::classify_labels(const T_data*data,uint32_t slice,label_classification_c<T_data>&result) const
    {
        uint32_t configured_label_num=(uint32_t)label_config_vec.size();
        result.point_nums.assign(configured_label_num,0);
        if constexpr(collect_statistics)
        {
            result.minimums.assign(configured_label_num,numeric_limits<T_data>::infinity());
            result.maximums.assign(configured_label_num,-numeric_limits<T_data>::infinity());
        }
        if constexpr(!two_labels)
        {
            result.label_num=1;
            result.label_ids.clear();
            result.point_nums[0]=point_num;
            if constexpr(collect_statistics)
            {
                T_data minimum[4]={numeric_limits<T_data>::infinity(),numeric_limits<T_data>::infinity(),numeric_limits<T_data>::infinity(),numeric_limits<T_data>::infinity()};
                T_data maximum[4]={-numeric_limits<T_data>::infinity(),-numeric_limits<T_data>::infinity(),-numeric_limits<T_data>::infinity(),-numeric_limits<T_data>::infinity()};
                uint32_t point_id=0;
                for(;point_id+3<point_num;point_id+=4)
                {
                    for(uint32_t lane=0;lane<4;lane++)
                    {
                        T_data value=data[point_id+lane];
                        minimum[lane]=min(minimum[lane],value);
                        maximum[lane]=max(maximum[lane],value);
                    }
                }
                for(;point_id<point_num;point_id++)
                {
                    minimum[0]=min(minimum[0],data[point_id]);
                    maximum[0]=max(maximum[0],data[point_id]);
                }
                for(uint32_t lane=1;lane<4;lane++)
                {
                    minimum[0]=min(minimum[0],minimum[lane]);
                    maximum[0]=max(maximum[0],maximum[lane]);
                }
                result.minimums[0]=minimum[0];
                result.maximums[0]=maximum[0];
            }
        }
        else if(current_active_level_counts)
        {
            result.label_ids.resize(point_num);
            uint32_t point_num_per_set[2]={0,0};
            T_data minimum[2]={numeric_limits<T_data>::infinity(),numeric_limits<T_data>::infinity()};
            T_data maximum[2]={-numeric_limits<T_data>::infinity(),-numeric_limits<T_data>::infinity()};
            const uint32_t*active_level_counts=current_active_level_counts->data();
            uint32_t height_index=slice%current_tensor_shape[1];
            for(uint32_t point_id=0;point_id<point_num;point_id++)
            {
                T_data value=data[point_id];
                uint32_t label_id=classify_structural_label(value,active_level_counts[point_id],height_index,current_active_level_count_offset);
                result.label_ids[point_id]=(uint8_t)label_id;
                point_num_per_set[label_id]++;
                if constexpr(collect_statistics)
                {
                    minimum[label_id]=min(minimum[label_id],value);
                    maximum[label_id]=max(maximum[label_id],value);
                }
            }
            for(uint32_t label_id=0;label_id<2;label_id++)
            {
                result.point_nums[label_id]=point_num_per_set[label_id];
                if constexpr(collect_statistics)
                {
                    result.minimums[label_id]=minimum[label_id];
                    result.maximums[label_id]=maximum[label_id];
                }
            }
            result.label_num=2;
        }
        else if(label_rule_vec.size()==1)
        {
            result.label_ids.resize(point_num);
            const label_rule_c &rule=label_rule_vec[0];
            auto classify_two_labels=[&](auto matches)
            {
                uint32_t point_num_per_set[4][2]={{0,0},{0,0},{0,0},{0,0}};
                T_data minimum[4][2],maximum[4][2];
                if constexpr(collect_statistics)
                    for(uint32_t lane=0;lane<4;lane++)
                        for(uint32_t label_id=0;label_id<2;label_id++)
                        {
                            minimum[lane][label_id]=numeric_limits<T_data>::infinity();
                            maximum[lane][label_id]=-numeric_limits<T_data>::infinity();
                        }
                uint32_t point_id=0;
                for(;point_id+3<point_num;point_id+=4)
                {
                    for(uint32_t lane=0;lane<4;lane++)
                    {
                        T_data value=data[point_id+lane];
                        uint32_t label_id=matches((double)value)?0:1;
                        result.label_ids[point_id+lane]=(uint8_t)label_id;
                        point_num_per_set[lane][label_id]++;
                        if constexpr(collect_statistics)
                        {
                            minimum[lane][label_id]=min(minimum[lane][label_id],value);
                            maximum[lane][label_id]=max(maximum[lane][label_id],value);
                        }
                    }
                }
                for(;point_id<point_num;point_id++)
                {
                    T_data value=data[point_id];
                    uint32_t label_id=matches((double)value)?0:1;
                    result.label_ids[point_id]=(uint8_t)label_id;
                    point_num_per_set[0][label_id]++;
                    if constexpr(collect_statistics)
                    {
                        minimum[0][label_id]=min(minimum[0][label_id],value);
                        maximum[0][label_id]=max(maximum[0][label_id],value);
                    }
                }
                for(uint32_t lane=1;lane<4;lane++)
                    for(uint32_t label_id=0;label_id<2;label_id++)
                    {
                        point_num_per_set[0][label_id]+=point_num_per_set[lane][label_id];
                        if constexpr(collect_statistics)
                        {
                            minimum[0][label_id]=min(minimum[0][label_id],minimum[lane][label_id]);
                            maximum[0][label_id]=max(maximum[0][label_id],maximum[lane][label_id]);
                        }
                    }
                for(uint32_t label_id=0;label_id<2;label_id++)
                {
                    result.point_nums[label_id]=point_num_per_set[0][label_id];
                    if constexpr(collect_statistics)
                    {
                        result.minimums[label_id]=minimum[0][label_id];
                        result.maximums[label_id]=maximum[0][label_id];
                    }
                }
                result.label_num=2;
            };
            double threshold=rule.value;
            switch(rule.operator_type)
            {
                case label_rule_operator_e::less:
                    classify_two_labels([threshold](double value){return value<threshold;});
                    break;
                case label_rule_operator_e::less_equal:
                    classify_two_labels([threshold](double value){return value<=threshold;});
                    break;
                case label_rule_operator_e::greater:
                    classify_two_labels([threshold](double value){return value>threshold;});
                    break;
                case label_rule_operator_e::greater_equal:
                    classify_two_labels([threshold](double value){return value>=threshold;});
                    break;
                case label_rule_operator_e::equal:
                    classify_two_labels([threshold](double value){return value==threshold;});
                    break;
                case label_rule_operator_e::not_equal:
                    classify_two_labels([threshold](double value){return value!=threshold;});
                    break;
                default:
                    throw runtime_error("未知的标签分类操作符");
            }
        }
        else
            throw runtime_error("双标签压缩要求恰好一条分类规则");
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_current_label_codecs_and_eb(compression_file_state_c&state)
    {
        uint32_t label_num=state.label_num;
        auto stage_start_time=timing_now();
        label_point_num_vec.resize(label_num);
        label_min_data_vec.resize(label_num);
        label_max_data_vec.resize(label_num);
        label_abs_eb_vec.resize(label_num);
        label_codec_vec.resize(label_num);
        for (uint32_t label_id=0;label_id<label_num;label_id++)
        {
            if (label_point_num_vec[label_id]==0)
            {
                label_min_data_vec[label_id]=0;
                label_max_data_vec[label_id]=0;
                label_abs_eb_vec[label_id]=0;
                label_codec_vec[label_id]=label_codec_e::constant;
                continue;
            }
            const label_config_c &config=label_config_vec[label_id];
            bool is_constant=label_min_data_vec[label_id]==label_max_data_vec[label_id];
            if (is_constant)
                label_codec_vec[label_id]=label_codec_e::constant;
            else
                label_codec_vec[label_id]=config.codec;
            if(!is_constant&&label_codec_vec[label_id]==label_codec_e::constant)
                throw runtime_error("非常量标签不能使用常量编码");
            label_abs_eb_vec[label_id]=is_constant?0:label_abs_eb(label_id,false);
            if(!is_constant&&!(label_abs_eb_vec[label_id]>0))
                throw runtime_error("标签"+to_string(label_id)+"的绝对误差上限必须大于0");
        }
        state.label_setup_time=seconds_since(stage_start_time);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::precompute_current_field_label_statistics()
    {
        compression_file_label_min_data_vec.resize(original_data_path_vec.size());
        compression_file_label_max_data_vec.resize(original_data_path_vec.size());
        compression_file_label_abs_eb_vec.resize(original_data_path_vec.size());
        compression_file_label_codec_vec.resize(original_data_path_vec.size());
        bool two_labels=label_config_vec.size()==2;
        slice_value_num_vec.assign(original_data_path_vec.size(),0);
        // 每一段点的数值在全部slice里的最小值和最大值，以及两种标签各出现过没有
        struct chunk_range_c
        {
            T_data minimum=numeric_limits<T_data>::infinity(),maximum=-numeric_limits<T_data>::infinity();
            array<bool,2> has_label{{false,false}};
        };
        bool selects_slice_dag=slice_vec.size()>1&&slice_dag_option=="auto";
        uint32_t chunk_num=(point_num+varying_chunk_point_num-1)/varying_chunk_point_num;
        vector<chunk_range_c> chunk_ranges(chunk_num);
        vector<vector<chunk_range_c>> all_slice_chunk_ranges(original_data_path_vec.size());
        array<uint64_t,2> field_label_point_num{{0,0}};
        array<bool,2> label_is_always_constant{{true,true}};
        field_label_min_data={{numeric_limits<double>::infinity(),numeric_limits<double>::infinity()}};
        field_label_max_data={{-numeric_limits<double>::infinity(),-numeric_limits<double>::infinity()}};
        // 各slice的读文件和分标签互不相关，多线程并行；读文件的时间是各线程读文件时间之和除以线程数
        uint32_t slice_num=(uint32_t)original_data_path_vec.size();
        vector<label_classification_c<T_data>> classifications(slice_num);
        exception_ptr error;
        mutex error_mutex;
        atomic<uint64_t> input_nanoseconds(0);
        uint32_t used_thread_num=max<uint32_t>(min<uint32_t>(thread_num,slice_num),1);
        // 合并各段的统计时，段数少就只用一个线程。线程数在两次并行之间变来变去时，OpenMP重新安排线程要几十毫秒，所以不取中间的数
        auto merge_thread_num=[&](uint64_t merged_chunk_num){return merged_chunk_num<50000?1:thread_num;};
        bool uses_gpu=false;
#ifdef UNSZ_CUDA
        // GPU上统计每个slice的每一段，CPU上再合起来
        if constexpr(is_same_v<T_data,float>)
            uses_gpu=ordering_device=="gpu";
        if(uses_gpu)
        {
            if(two_labels&&!current_active_level_counts&&label_rule_vec.size()!=1)
                throw runtime_error("双标签压缩要求恰好一条分类规则");
            uint32_t batch_slice_num=(uint32_t)min<uint64_t>(slice_num,max<uint64_t>(1,((uint64_t)1<<27)/point_num));
            // 不选跨slice DAG时用不到每一段的结果，段取大一些，CPU上合并得快
            uint32_t gpu_chunk_point_num=selects_slice_dag?varying_chunk_point_num:8192;
            uint32_t gpu_chunk_num=(point_num+gpu_chunk_point_num-1)/gpu_chunk_point_num;
            gpu_label_statistics_c statistics(point_num,gpu_chunk_point_num,batch_slice_num,two_labels?2:1,
                two_labels&&!current_active_level_counts?gpu_label_comparison():gpu_label_comparison_e::less,
                two_labels&&!current_active_level_counts?label_rule_vec[0].value:0,
                two_labels&&current_active_level_counts?current_active_level_counts->data():nullptr);
            vector<vector<T_data>> batch_values;
            vector<gpu_label_chunk_c> chunks;
            {
                gpu_transfer_scope_c transfer;
                batch_values.assign(batch_slice_num,vector<T_data>(point_num));
                chunks.resize((size_t)batch_slice_num*gpu_chunk_num);
            }
            for(uint32_t begin=0;begin<slice_num;begin+=batch_slice_num)
            {
                uint32_t batch_num=min(batch_slice_num,slice_num-begin);
                vector<const float*> values(batch_num);
                vector<int64_t> height_limits(batch_num,0);
                {
                    gpu_transfer_scope_c transfer;
                    parallel_for_tasks(batch_num,thread_num,[&](uint32_t position)
                    {
                        read_binary_file_exact(original_data_path_vec[begin+position],batch_values[position].data(),
                            point_num);
                    });
                }
                for(uint32_t position=0;position<batch_num;position++)
                {
                    values[position]=(const float*)batch_values[position].data();
                    if(two_labels&&current_active_level_counts)
                        height_limits[position]=(int64_t)(slice_vec[begin+position]%current_tensor_shape[1])-
                            (int64_t)current_active_level_count_offset;
                }
                statistics.run(values,height_limits,chunks.data());
                parallel_for_tasks(batch_num,merge_thread_num((uint64_t)batch_num*gpu_chunk_num),[&](uint32_t position)
                {
                    label_classification_c<T_data>&classification=classifications[begin+position];
                    uint32_t label_num=two_labels?2:1;
                    classification.label_num=label_num;
                    classification.point_nums.assign(label_num,0);
                    classification.minimums.assign(label_num,numeric_limits<T_data>::infinity());
                    classification.maximums.assign(label_num,-numeric_limits<T_data>::infinity());
                    vector<chunk_range_c>&slice_chunk_ranges=all_slice_chunk_ranges[begin+position];
                    slice_chunk_ranges.resize(selects_slice_dag?chunk_num:0);
                    for(uint32_t chunk_id=0;chunk_id<gpu_chunk_num;chunk_id++)
                    {
                        const gpu_label_chunk_c&chunk=chunks[(size_t)position*gpu_chunk_num+chunk_id];
                        uint32_t remaining_num=point_num-chunk_id*gpu_chunk_point_num;
                        uint32_t label_one_num=min(gpu_chunk_point_num,remaining_num)-chunk.label_zero_num;
                        uint32_t label_point_nums[2]={chunk.label_zero_num,label_one_num};
                        for(uint32_t label_id=0;label_id<label_num;label_id++)
                        {
                            classification.point_nums[label_id]+=label_point_nums[label_id];
                            T_data&minimum=classification.minimums[label_id],&maximum=classification.maximums[label_id];
                            minimum=min(minimum,(T_data)chunk.minimums[label_id]);
                            maximum=max(maximum,(T_data)chunk.maximums[label_id]);
                        }
                        if(selects_slice_dag)
                            slice_chunk_ranges[chunk_id]={(T_data)chunk.minimums[0],(T_data)chunk.maximums[0],
                                {{label_point_nums[0]>0,label_point_nums[1]>0}}};
                    }
                });
            }
            gpu_transfer_scope_c transfer;
            vector<vector<T_data>>().swap(batch_values);
        }
#endif
#pragma omp parallel num_threads(used_thread_num) if(!uses_gpu)
        {
            vector<T_data> data(uses_gpu?0:point_num);
#pragma omp for schedule(dynamic,1)
            for(int64_t slice_index=0;slice_index<(uses_gpu?0:(int64_t)slice_num);slice_index++)
            {
                try
                {
                    auto input_start_time=timing_now();
                    read_binary_file_exact(original_data_path_vec[slice_index],data.data(),point_num);
                    input_nanoseconds+=(uint64_t)(seconds_since(input_start_time)*1e9);
                    label_classification_c<T_data>&classification=classifications[slice_index];
                    if(two_labels)
                        classify_labels<true,true>(data.data(),slice_vec[slice_index],classification);
                    else
                        classify_labels<false,true>(data.data(),slice_vec[slice_index],classification);
                    vector<chunk_range_c>&slice_chunk_ranges=all_slice_chunk_ranges[slice_index];
                    slice_chunk_ranges.resize(selects_slice_dag?chunk_num:0);
                    for(uint32_t point_id=0;selects_slice_dag&&point_id<point_num;point_id++)
                    {
                        chunk_range_c&range=slice_chunk_ranges[point_id/varying_chunk_point_num];
                        uint8_t label=two_labels?classification.label_ids[point_id]:0;
                        range.has_label[label]=true;
                        if(label==0)
                        {
                            range.minimum=min(range.minimum,data[point_id]);
                            range.maximum=max(range.maximum,data[point_id]);
                        }
                    }
                    vector<uint8_t>().swap(classification.label_ids);
                }
                catch(...)
                {
                    lock_guard<mutex> lock(error_mutex);
                    if(!error)
                        error=current_exception();
                }
            }
        }
        if(error)
            rethrow_exception(error);
        label_statistics_input_time+=input_nanoseconds*1e-9/used_thread_num;
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
        {
            current_slice=slice_vec[slice_index];
            compression_file_state_c state;
            label_classification_c<T_data>&classification=classifications[slice_index];
            // 0和-0相等，取到哪个和比较的先后有关，统一成0，CPU和GPU的结果才相同
            for(uint32_t label_id=0;label_id<classification.label_num;label_id++)
            {
                classification.minimums[label_id]+=0;
                classification.maximums[label_id]+=0;
            }
            state.label_num=classification.label_num;
            label_point_num_vec.swap(classification.point_nums);
            label_min_data_vec.swap(classification.minimums);
            label_max_data_vec.swap(classification.maximums);
            slice_value_num_vec[slice_index]=label_point_num_vec[0];
            prepare_current_label_codecs_and_eb(state);
            for(uint32_t label_id=0;label_id<state.label_num;label_id++)
            {
                field_label_point_num[label_id]+=label_point_num_vec[label_id];
                if(label_point_num_vec[label_id]>0&&label_codec_vec[label_id]!=label_codec_e::constant)
                    label_is_always_constant[label_id]=false;
                if(label_point_num_vec[label_id]>0)
                {
                    field_label_min_data[label_id]=min(field_label_min_data[label_id],(double)label_min_data_vec[label_id]);
                    field_label_max_data[label_id]=max(field_label_max_data[label_id],(double)label_max_data_vec[label_id]);
                }
                compression_file_label_min_data_vec[slice_index][label_id]=label_min_data_vec[label_id];
                compression_file_label_max_data_vec[slice_index][label_id]=label_max_data_vec[label_id];
                compression_file_label_abs_eb_vec[slice_index][label_id]=label_abs_eb_vec[label_id];
                compression_file_label_codec_vec[slice_index][label_id]=label_codec_vec[label_id];
            }
        }
        // FIELD_REL用当前field全部slice的整体range换算同一个ABS EB；常量slice仍按常量精确保存
        for(uint32_t label_id=0;label_id<label_config_vec.size();label_id++)
        {
            const label_config_c&config=label_config_vec[label_id];
            if(config.error_mode!=label_error_mode_e::field_relative||field_label_point_num[label_id]==0)
                continue;
            T_data field_abs_eb=label_abs_eb(label_id,true);
            for(uint32_t slice_index=0;slice_index<original_data_path_vec.size();slice_index++)
                if(compression_file_label_codec_vec[slice_index][label_id]!=label_codec_e::constant)
                    compression_file_label_abs_eb_vec[slice_index][label_id]=field_abs_eb;
        }
        // 一个slice大约有多难压：每一段点的数值范围是误差界的多少倍，取log2(1+倍数)，再加起来。
        // 一段里两种标签都有时再加1。只用来决定多抽哪些slice，不准也不会让估计出偏差
        slice_difficulty_vec.assign(slice_num,0);
        uint32_t range_thread_num=merge_thread_num(selects_slice_dag?(uint64_t)slice_num*chunk_num:0);
        parallel_for_tasks(slice_num,range_thread_num,[&](uint32_t slice_index)
        {
            bool is_constant=compression_file_label_codec_vec[slice_index][0]==label_codec_e::constant;
            double abs_eb=(double)compression_file_label_abs_eb_vec[slice_index][0],difficulty=0;
            for(const chunk_range_c&range:all_slice_chunk_ranges[slice_index])
            {
                if(range.has_label[0]&&!is_constant&&abs_eb>0)
                    difficulty+=log2(1+((double)range.maximum-(double)range.minimum)/abs_eb);
                difficulty+=range.has_label[0]&&range.has_label[1];
            }
            slice_difficulty_vec[slice_index]=difficulty;
        });
        // 每个任务合并连续的一批段，各个slice里这批段在内存里是连续的
        constexpr uint32_t merged_chunk_num=256;
        uint32_t merge_task_num=selects_slice_dag?(chunk_num+merged_chunk_num-1)/merged_chunk_num:0;
        parallel_for_tasks(merge_task_num,range_thread_num,[&](uint32_t task_id)
        {
            uint32_t begin=task_id*merged_chunk_num,end=min(chunk_num,begin+merged_chunk_num);
            for(const vector<chunk_range_c>&slice_chunk_ranges:all_slice_chunk_ranges)
                for(uint32_t chunk_id=begin;chunk_id<end;chunk_id++)
                {
                    const chunk_range_c&range=slice_chunk_ranges[chunk_id];
                    chunk_range_c&merged=chunk_ranges[chunk_id];
                    merged.minimum=min(merged.minimum,range.minimum);
                    merged.maximum=max(merged.maximum,range.maximum);
                    for(uint32_t label=0;label<2;label++)
                        merged.has_label[label]|=range.has_label[label];
                }
        });
        // 一段点的数值在全部slice里相差不超过最小的误差界、标签也没有变过时，不管怎么预测，码都是0
        T_data minimum_abs_eb=numeric_limits<T_data>::infinity();
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
            if(compression_file_label_codec_vec[slice_index][0]!=label_codec_e::constant)
                minimum_abs_eb=min(minimum_abs_eb,compression_file_label_abs_eb_vec[slice_index][0]);
        varying_chunk_vec.resize(chunk_num);
        for(uint32_t chunk_id=0;chunk_id<chunk_num;chunk_id++)
        {
            const chunk_range_c&range=chunk_ranges[chunk_id];
            varying_chunk_vec[chunk_id]=(range.has_label[0]&&range.has_label[1])||
                range.maximum-range.minimum>minimum_abs_eb;
        }
        if(two_labels&&(field_label_point_num[0]==0||field_label_point_num[1]==0))
        {
            uint32_t source_label_id=field_label_point_num[0]>0?0:1;
            field_label_min_data[0]=field_label_min_data[source_label_id];
            field_label_max_data[0]=field_label_max_data[source_label_id];
            for(uint32_t slice_index=0;slice_index<original_data_path_vec.size();slice_index++)
            {
                compression_file_label_min_data_vec[slice_index][0]=compression_file_label_min_data_vec[slice_index][source_label_id];
                compression_file_label_max_data_vec[slice_index][0]=compression_file_label_max_data_vec[slice_index][source_label_id];
                compression_file_label_abs_eb_vec[slice_index][0]=compression_file_label_abs_eb_vec[slice_index][source_label_id];
                compression_file_label_codec_vec[slice_index][0]=compression_file_label_codec_vec[slice_index][source_label_id];
            }
            label_config_vec={label_config_vec[source_label_id]};
            if(label_is_always_constant[source_label_id])
                label_config_vec[0].codec=label_codec_e::constant;
            label_rule_vec.clear();
            label_source_id_vec={(uint8_t)source_label_id};
            slice_value_num_vec.assign(original_data_path_vec.size(),point_num);
            printf("effective label configuration: configured=2,effective=1,source=%u\n",source_label_id);
        }
        else
        {
            if(label_config_vec.size()==1&&label_is_always_constant[0])
                label_config_vec[0].codec=label_codec_e::constant;
            label_source_id_vec.resize(label_config_vec.size());
            iota(label_source_id_vec.begin(),label_source_id_vec.end(),0);
            printf("effective label configuration: configured=%u,effective=%u\n",(uint32_t)configured_label_config_vec.size(),(uint32_t)label_config_vec.size());
        }
        current_data.clear();
        label_id_vec.clear();
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::load_current_label_statistics(compression_file_state_c&state)
    {
        auto stage_start_time=timing_now();
        uint32_t label_num=state.label_num;
        if(current_slice_index>=compression_file_label_abs_eb_vec.size())
            throw runtime_error("当前slice缺少预计算的标签统计结果");
        label_min_data_vec.resize(label_num);
        label_max_data_vec.resize(label_num);
        label_abs_eb_vec.resize(label_num);
        label_codec_vec.resize(label_num);
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            label_min_data_vec[label_id]=compression_file_label_min_data_vec[current_slice_index][label_id];
            label_max_data_vec[label_id]=compression_file_label_max_data_vec[current_slice_index][label_id];
            label_abs_eb_vec[label_id]=compression_file_label_abs_eb_vec[current_slice_index][label_id];
            label_codec_vec[label_id]=compression_file_label_codec_vec[current_slice_index][label_id];
        }
        state.label_setup_time=seconds_since(stage_start_time);
    }

    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
    void param_c<T_coord,T_data>::prepare_current_prediction_state(compression_file_state_c&state)
    {
        prediction_framework_c prediction_framework;
        prediction_framework.has_label=two_labels;
        prediction_framework.value_mode=fixed_value_mode;
        prediction_framework.label_mode=fixed_label_mode;
        current_prediction_framework=prediction_framework;
        if(prediction_data_uses_prediction_order&&two_labels&&!state.gpu_classifies_labels)
        {
            prediction_order_label_id_vec.resize(point_num);
            for(const prediction_structure_c<T_calc>&structure:prediction_structure_vec)
                for(uint32_t prediction_index=0;prediction_index<structure.target_ids.size();prediction_index++)
                    prediction_order_label_id_vec[structure.prediction_order_offset+prediction_index]=label_id_vec[structure.target_ids[prediction_index]];
        }
        prepare_tensor_prediction();
        if constexpr(two_labels)
        {
            if(state.label_num!=2)
                throw runtime_error("融合两种标签预测要求当前文件恰好包含两个标签");
            for(label_codec_e codec:label_codec_vec)
                if(codec!=label_codec_e::constant&&codec!=label_codec_e::rbf)
                    throw runtime_error("融合两种标签预测只支持constant或RBF预测器");
        }
    }

    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
    void param_c<T_coord,T_data>::prepare_current_compression(compression_file_state_c&state)
    {
        // 先读预计算的标签统计，再决定这个slice是否在GPU上做：只用空间预测，预处理在GPU上做过；两种标签时还要按一条规则分标签。
        // 两种标签在GPU上做时标签由GPU按数值分，CPU不用分（check模式下CPU也分，用来比较）
        state.label_num=two_labels?2:1;
        load_current_label_statistics(state);
        // 按有效层数分标签只有Rice编码的GPU kernel支持
        if constexpr(two_labels&&fixed_value_mode==slice_prediction_mode_e::independent&&fixed_label_mode==slice_prediction_mode_e::independent)
            state.uses_gpu_codec=label_rule_vec.size()==1&&(!current_active_level_counts||uses_gpu_rice_codec(2))&&uses_gpu_spatial_codec(2);
        else if constexpr(two_labels)
            state.uses_gpu_codec=label_rule_vec.size()==1&&uses_gpu_rice_codec(2);
        else if constexpr(!two_labels&&fixed_value_mode==slice_prediction_mode_e::independent)
            state.uses_gpu_codec=uses_gpu_spatial_codec(1);
        else if constexpr(!two_labels)
            state.uses_gpu_codec=uses_gpu_rice_codec(1);
        state.gpu_classifies_labels=two_labels&&state.uses_gpu_codec&&ordering_device!="check";
        if(state.gpu_classifies_labels)
        {
            label_point_num_vec.assign(2,0);
            label_id_vec.clear();
        }
        else
            classify_current_labels<two_labels,false>(state);
        prepare_current_prediction_state<two_labels,fixed_value_mode,fixed_label_mode>(state);
        state.has_label=state.label_num==2;
    }

    // 单标签时逐点压缩一个prediction structure。
    // 单标签的跨slice预测对整个slice要么都可用、要么都不可用（如第一个slice），因此在循环外判断一次。
    // 可用时预测值为跨slice预测，空间残差方式再加上对邻近点跨slice残差的空间预测。不可用时只用空间预测。
    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e value_mode>
    value_compression_result_c<T_data> param_c<T_coord,T_data>::compress_structure_values(const prediction_structure_c<T_calc>&prediction_structure)
    {
        constexpr bool use_spatial_residual=value_mode==slice_prediction_mode_e::extrapolation_spatial_residual||value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        const vector<int>&target_ids=prediction_structure.target_ids;
        const vector<int>&reference_ids=prediction_structure.reference_ids;
        const vector<T_calc>&prediction_weights=prediction_structure.prediction_weights;
        const vector<T_calc>&pred_eb_multiplier_vec=prediction_structure.eb_multiplier;
        const vector<T_calc>&inverse_eb_multiplier_vec=prediction_structure.inverse_eb_multiplier;
        bool standard_reference_layout=prediction_structure.uses_standard_reference_layout(rbf_reference_num);
        vector<T_data>&reconstructed_data=prediction_data_uses_prediction_order?prediction_order_decompressed_data:current_decompressed_data;
        value_compression_result_c<T_data> result;
        result.label_quantized_error_vec.resize(1);
        if(label_codec_vec[0]==label_codec_e::constant)
        {
            for(uint32_t prediction_index=0;prediction_index<target_ids.size();prediction_index++)
                reconstructed_data[prediction_structure.get_storage_id(prediction_index,target_ids[prediction_index],prediction_data_uses_prediction_order)]=label_min_data_vec[0];
            return result;
        }
        vector<int32_t>&quantized_errors=result.label_quantized_error_vec[0];
        quantized_errors.resize(target_ids.size());
        T_data base_abs_eb=label_abs_eb_vec[0],inverse_double_base_abs_eb=(T_data)0.5/label_abs_eb_vec[0];
        auto cross_slice_predictor=get_single_label_tensor_predictor<value_mode>();
        bool use_cross_slice_prediction=cross_slice_predictor.first;
        const auto&predict_cross_slice=cross_slice_predictor.second;
        // 跨slice预测是否可用对整个slice相同，因此生成可用和不可用两个循环版本，循环内不再判断。
        auto compress_targets=[&](auto use_cross_slice_constant)
        {
            constexpr bool use_cross_slice=decltype(use_cross_slice_constant)::value;
            // GCC 11在CUDA构建里不接受内层lambda中由两个常量组成的if constexpr条件，所以先在这里算好
            constexpr bool tightens_eb=!use_cross_slice||use_spatial_residual,stores_residual=use_spatial_residual&&use_cross_slice;
            auto compress_target=[&](uint32_t prediction_index,uint64_t ref_begin,uint32_t ref_num) __attribute__((always_inline))
            {
                int pred_id=target_ids[prediction_index];
                uint32_t storage_id=prediction_structure.get_storage_id(prediction_index,pred_id,prediction_data_uses_prediction_order);
                T_data cross_slice_prediction=0,prediction;
                if constexpr(use_cross_slice)
                {
                    cross_slice_prediction=predict_cross_slice(storage_id);
                    prediction=cross_slice_prediction;
                    if constexpr(use_spatial_residual)
                        prediction+=predict_value_single_label(ref_begin,ref_num,reference_ids,prediction_weights,current_slice_spatial_residual_data);
                }
                else
                    prediction=predict_value_single_label(ref_begin,ref_num,reference_ids,prediction_weights,reconstructed_data);
                T_data point_abs_eb=base_abs_eb,inverse_double_abs_eb=inverse_double_base_abs_eb;
                // 只用跨slice预测、不加slice内残差时，这个slice的重建值只被别的slice里同一个点参考，
                // 每个点影响的点一样多，所以不按预测序列的位置收紧误差界。单标签时没有退回slice内预测的点
                if constexpr(tightens_eb)
                {
                    point_abs_eb*=pred_eb_multiplier_vec[prediction_index];
                    inverse_double_abs_eb*=inverse_eb_multiplier_vec[prediction_index];
                }
                quantized_errors[prediction_index]=quantize_or_store_unpredictable(current_data[pred_id],prediction,point_abs_eb,inverse_double_abs_eb,result.unpredictable_value_vec,reconstructed_data[storage_id]);
                // 单标签时同一slice的点全部使用或全部不用跨slice预测，残差有效标志只有两种标签会读取，这里不必写。
                if constexpr(stores_residual)
                    current_slice_spatial_residual_data[storage_id]=reconstructed_data[storage_id]-cross_slice_prediction;
            };
            // 标准参考布局时，前rbf_reference_num个目标之后每个目标恰好有rbf_reference_num个参考点，第二个循环直接递推参考区间，并固定使用10点预测。
            uint32_t target_num=(uint32_t)target_ids.size(),general_target_num=standard_reference_layout?min<uint32_t>(rbf_reference_num,target_num):target_num;
            for(uint32_t prediction_index=0;prediction_index<general_target_num;prediction_index++)
            {
                typename prediction_structure_c<T_calc>::reference_range_c reference_range=prediction_structure.get_reference_range(prediction_index,rbf_reference_num,false);
                compress_target(prediction_index,reference_range.begin,reference_range.num);
            }
            uint64_t ref_begin=(uint64_t)rbf_reference_num*(rbf_reference_num-1)/2;
            for(uint32_t prediction_index=general_target_num;prediction_index<target_num;prediction_index++,ref_begin+=rbf_reference_num)
                compress_target(prediction_index,ref_begin,rbf_reference_num);
        };
        if(use_cross_slice_prediction)
            compress_targets(true_type());
        else
            compress_targets(false_type());
        result.tensor_prediction_num=use_cross_slice_prediction?target_ids.size():0;
        return result;
    }

    // 预处理在GPU上做过、算了RBF权重和预测顺序下标时，只用空间预测的slice可以在GPU上做预测和量化（压缩）或者重建（解压）
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::uses_gpu_spatial_codec(uint32_t label_num) const
    {
        if constexpr(!is_same_v<T_data,float>)
            return false;
        if(!gpu_preprocessor||!prediction_data_uses_prediction_order||label_codec_vec.size()!=label_num)
            return false;
        if(label_num==1)
            return label_codec_vec[0]==label_codec_e::rbf;
        // 两种标签都是常量时只编码标签，用Rice编码时才能在GPU上做
        return label_codec_vec[0]==label_codec_e::rbf||label_codec_vec[1]==label_codec_e::rbf||uses_rice_value_codec(2);
    }

    // GPU上压缩和解压共用的输入：各标签的误差界和常量值，各partition的误差界倍数
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::fill_gpu_codec_input(uint32_t label_num,gpu_value_codec_input_c&input,bool with_eb_multipliers) const
    {
        input.label_num=label_num;
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            input.label_is_constant[label_id]=label_codec_vec[label_id]==label_codec_e::constant;
            input.label_abs_eb[label_id]=label_abs_eb_vec[label_id];
            input.label_inverse_double_abs_eb[label_id]=input.label_is_constant[label_id]?0:(T_data)0.5/label_abs_eb_vec[label_id];
            input.label_constant_values[label_id]=label_min_data_vec[label_id];
        }
        // Rice编码的误差界倍数在预处理时已经上传，见prepare_rice_workspace，每个slice不用再拼
        if(with_eb_multipliers)
            fill_gpu_eb_multipliers(input);
    }

    // 跨slice预测的参数：这个slice能用跨slice预测时（不是锚点），参考slice按预测顺序的重建值（两种标签时还有标签）不在显存里就上传；
    // 这个slice以后还要被参考时，GPU把它留在显存里
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::fill_gpu_cross_slice_input(gpu_value_codec_input_c&input)
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            slice_prediction_mode_e mode=current_prediction_framework.value_mode,label_mode=current_prediction_framework.label_mode;
            bool extrapolation=mode==slice_prediction_mode_e::extrapolation||mode==slice_prediction_mode_e::extrapolation_spatial_residual;
            bool interpolation=mode==slice_prediction_mode_e::interpolation||mode==slice_prediction_mode_e::interpolation_spatial_residual;
            bool two_labels=input.label_num==2;
            input.slice_index=current_slice_index;
            if(extrapolation&&previous_slice_value_available)
                input.cross_mode=1;
            else if(interpolation&&tensor_value_interpolation_available)
                input.cross_mode=2;
            if(two_labels&&label_mode==slice_prediction_mode_e::extrapolation&&previous_slice_label_available)
                input.label_cross_mode=1;
            else if(two_labels&&label_mode==slice_prediction_mode_e::label_interpolation_spatial_residual&&tensor_label_interpolation_available)
                input.label_cross_mode=2;
            input.spatial_residual=input.cross_mode!=0&&(mode==slice_prediction_mode_e::extrapolation_spatial_residual||mode==slice_prediction_mode_e::interpolation_spatial_residual);
            input.cross_weights[0]=tensor_weights[0];
            input.cross_weights[1]=tensor_weights[1];
            static const vector<uint8_t> no_labels;
            // 同一批里的参考slice还没压，GPU上直接读这一批的结果
            auto ensure_on_gpu=[&](uint32_t slice_index)
            {
                if(!gpu_batch_slice_set.count(slice_index)&&!gpu_preprocessor->rice_has_reconstruction(slice_index))
                    gpu_preprocessor->rice_upload_reconstruction(slice_index,reconstructed_slice_data_vec[slice_index],two_labels?reconstructed_slice_label_id_vec[slice_index]:no_labels);
            };
            for(uint32_t source=0;source<input.cross_mode;source++)
            {
                input.cross_sources[source]=(uint32_t)value_reference_slices_vec[current_slice_index].source_indices[source];
                ensure_on_gpu(input.cross_sources[source]);
            }
            for(uint32_t source=0;source<input.label_cross_mode;source++)
            {
                input.label_cross_sources[source]=(uint32_t)label_reference_slices_vec[current_slice_index].source_indices[source];
                ensure_on_gpu(input.label_cross_sources[source]);
            }
            if(value_slice_remaining_outdegree_vec[current_slice_index]>0||(two_labels&&label_slice_remaining_outdegree_vec[current_slice_index]>0))
                input.keep_slice=current_slice_index;
        }
#endif
    }

    // 误差界倍数只和partition的点数有关，每种点数传一份
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::fill_gpu_eb_multipliers(gpu_value_codec_input_c&input) const
    {
        map<uint64_t,uint64_t> multiplier_offset_by_size;
        input.multiplier_offsets.resize(prediction_structure_vec.size());
        for(uint32_t structure_index=0;structure_index<prediction_structure_vec.size();structure_index++)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
            auto found=multiplier_offset_by_size.find(structure.target_ids.size());
            if(found==multiplier_offset_by_size.end())
            {
                found=multiplier_offset_by_size.emplace(structure.target_ids.size(),input.eb_multipliers.size()).first;
                input.eb_multipliers.insert(input.eb_multipliers.end(),structure.eb_multiplier.begin(),structure.eb_multiplier.end());
                input.inverse_eb_multipliers.insert(input.inverse_eb_multipliers.end(),structure.inverse_eb_multiplier.begin(),structure.inverse_eb_multiplier.end());
            }
            input.multiplier_offsets[structure_index]=found->second;
        }
    }

    // 在GPU上做预测、量化和Huffman编码，结果按CPU版本的格式放进每个预测结构的result里，重建值按预测顺序放进reconstructed_values，各流的Huffman字节放进state。
    // 两种标签时标签由GPU按数值分，CPU只拿到各标签的点数、标签预测错了的位置和各结构各标签的量化码数；按点编号的标签只为统计误差才下载，不计时。
    // 量化码和标签符号只在check模式下载，用来和CPU比较
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::run_gpu_quantization(uint32_t label_num,compression_file_state_c&state,vector<value_compression_result_c<T_data>>&result_vec,vector<T_data>&reconstructed_values)
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            uint32_t structure_num=prediction_structure_vec.size();
            gpu_value_quantization_input_c input;
            fill_gpu_codec_input(label_num,input);
            input.values=current_data.data();
            if(label_num==2)
            {
                static const gpu_label_comparison_e comparisons[]={gpu_label_comparison_e::less,gpu_label_comparison_e::less_equal,gpu_label_comparison_e::greater,gpu_label_comparison_e::greater_equal,gpu_label_comparison_e::equal,gpu_label_comparison_e::not_equal};
                input.label_comparison=comparisons[(uint8_t)label_rule_vec[0].operator_type];
                input.label_threshold=label_rule_vec[0].value;
                input.downloads_prediction_order_labels=state.gpu_classifies_labels&&label_slice_remaining_outdegree_vec[current_slice_index]>0;
            }
            input.huffman_group_structure_num=compression_group_structure_num();
            input.downloads_codes=ordering_device=="check"||value_codec=="rice";
            gpu_value_quantization_output_c output;
            gpu_preprocessor->quantize_values(input,output);
            result_vec.assign(structure_num,{});
            state.gpu_structure_code_nums.assign(structure_num,{});
            parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
            {
                const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
                value_compression_result_c<T_data>&result=result_vec[structure_index];
                result.label_quantized_error_vec.resize(label_num);
                for(uint32_t label_id=0;label_id<label_num&&input.downloads_codes;label_id++)
                {
                    const vector<uint64_t>&offsets=output.label_code_offsets[label_id];
                    result.label_quantized_error_vec[label_id].assign(output.label_codes[label_id].begin()+offsets[structure_index],output.label_codes[label_id].begin()+offsets[structure_index+1]);
                }
                result.unpredictable_value_vec.assign(output.unpredictable_values.begin()+output.unpredictable_offsets[structure_index],output.unpredictable_values.begin()+output.unpredictable_offsets[structure_index+1]);
                state.gpu_structure_code_nums[structure_index].resize(label_num);
                for(uint32_t label_id=0;label_id<label_num;label_id++)
                    state.gpu_structure_code_nums[structure_index][label_id]=output.label_code_offsets[label_id][structure_index+1]-output.label_code_offsets[label_id][structure_index];
                if(label_num==2)
                {
                    uint64_t begin=structure.prediction_order_offset,end=begin+structure.target_ids.size();
                    const vector<uint32_t>&positions=output.label_error_positions;
                    result.label_error_num=lower_bound(positions.begin(),positions.end(),end)-lower_bound(positions.begin(),positions.end(),begin);
                    if(input.downloads_codes)
                        result.label_symbols.assign(output.label_symbols.begin()+begin,output.label_symbols.begin()+end);
                }
            });
            if(label_num==2)
            {
                if(!state.gpu_classifies_labels&&(label_point_num_vec[0]!=output.label_point_nums[0]||label_point_num_vec[1]!=output.label_point_nums[1]))
                    throw runtime_error("GPU分出的各标签点数和CPU版本不同");
                label_point_num_vec={(uint32_t)output.label_point_nums[0],(uint32_t)output.label_point_nums[1]};
                state.gpu_label_error_positions.swap(output.label_error_positions);
                if(state.gpu_classifies_labels)
                {
                    label_id_vec.swap(output.point_order_labels);
                    prediction_order_label_id_vec.swap(output.prediction_order_labels);
                }
            }
            reconstructed_values.swap(output.reconstructed_values);
            state.gpu_huffman_streams.swap(output.huffman_streams);
            state.checks_gpu_huffman=input.downloads_codes;
            printf("GPU quantization time: GPU memory allocation %f s, kernel %f s, compaction %f s, Huffman frequency counting %f s, Huffman trees on CPU %f s, Huffman code writing %f s\n",output.allocation_time,output.kernel_time,output.compaction_time,output.huffman_count_time,output.huffman_table_time,output.huffman_write_time);
        }
#else
        throw runtime_error("这个版本编译时没有打开CUDA，不能在GPU上做预测和量化");
#endif
    }

    // check模式：逐个预测结构比较CPU和GPU的标签符号、各标签的量化码、不可预测值和重建值，返回不同的结构数
    template<typename T_coord,typename T_data>
    uint32_t param_c<T_coord,T_data>::count_gpu_quantization_mismatches(const vector<value_compression_result_c<T_data>>&cpu_result_vec,const vector<value_compression_result_c<T_data>>&gpu_result_vec,const vector<T_data>&gpu_reconstructed_values) const
    {
        atomic<uint32_t> mismatch_num(0);
        parallel_for_tasks((uint32_t)prediction_structure_vec.size(),thread_num,[&](uint32_t structure_index)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
            const value_compression_result_c<T_data>&cpu=cpu_result_vec[structure_index],&gpu=gpu_result_vec[structure_index];
            bool same=cpu.label_quantized_error_vec==gpu.label_quantized_error_vec&&cpu.label_symbols==gpu.label_symbols&&cpu.label_error_num==gpu.label_error_num&&cpu.unpredictable_value_vec.size()==gpu.unpredictable_value_vec.size();
            for(uint64_t index=0;same&&index<cpu.unpredictable_value_vec.size();index++)
                same=float_to_bits(cpu.unpredictable_value_vec[index])==float_to_bits(gpu.unpredictable_value_vec[index]);
            for(uint64_t index=structure.prediction_order_offset;same&&index<structure.prediction_order_offset+structure.target_ids.size();index++)
                same=float_to_bits(prediction_order_decompressed_data[index])==float_to_bits(gpu_reconstructed_values[index]);
            if(!same)
                mismatch_num++;
        });
        return mismatch_num;
    }

    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e value_mode>
    void param_c<T_coord,T_data>::compress_values(compression_file_state_c&state)
    {
        // 只用空间预测、预处理在GPU上做过时，预测和量化也在GPU上做，见prepare_current_compression。check模式下CPU也做一遍，逐位比较
        bool gpu_quantization=state.uses_gpu_codec;
        if(gpu_compact_structures&&!gpu_quantization)
            throw runtime_error("预测结构只下载了预测序列，这个slice却不能在GPU上做预测和量化");
        bool checks_cpu=gpu_quantization&&ordering_device=="check";
        // 分partition Rice编码：能在GPU上做时预测、量化和编码在一个kernel里做完；check模式下CPU也做一遍，比较码流
        state.uses_rice=uses_rice_value_codec(1);
        if(state.uses_rice&&gpu_quantization&&uses_gpu_rice_codec(1))
        {
            auto gpu_start_time=timing_now();
            run_gpu_rice_compression(state,checks_cpu);
            state.value_prediction_time=seconds_since(gpu_start_time);
            if(!checks_cpu)
                return;
            vector<uint8_t> gpu_bytes;
            vector<uint32_t> gpu_byte_nums;
            vector<int32_t> gpu_first_codes;
            gpu_bytes.swap(state.rice_bytes);
            gpu_byte_nums.swap(state.rice_partition_byte_nums);
            gpu_first_codes.swap(state.rice_first_codes);
            vector<T_data> gpu_reconstructed_values;
            gpu_reconstructed_values.swap(prediction_order_decompressed_data);
            prediction_order_decompressed_data.resize(point_num);
            uint32_t structure_num=prediction_structure_vec.size();
            vector<value_compression_result_c<T_data>> result_vec(structure_num);
            prepare_spatial_residual_buffers();
            parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
            {
                result_vec[structure_index]=compress_structure_values<value_mode>(prediction_structure_vec[structure_index]);
            });
            encode_rice_partitions(state,result_vec);
            uint64_t differ_num=0;
            for(uint64_t index=0;index<point_num;index++)
                differ_num+=float_to_bits(prediction_order_decompressed_data[index])!=float_to_bits(gpu_reconstructed_values[index]);
            bool same_stream=gpu_bytes==state.rice_bytes&&gpu_byte_nums==state.rice_partition_byte_nums&&gpu_first_codes==state.rice_first_codes;
            printf("GPU Rice compression check: stream %s the CPU version, %llu of %llu reconstructed values differ\n",same_stream?"identical to":"DIFFERENT from",(unsigned long long)differ_num,(unsigned long long)point_num);
            if(!same_stream||differ_num>0)
                throw runtime_error("GPU的Rice压缩结果和CPU版本不同");
            return;
        }
        // 重建值按预测顺序或点编号顺序存放。只在GPU上做时，重建值直接从GPU下载过来，不用在这里分配
        vector<T_data>&reconstructed_data=prediction_data_uses_prediction_order?prediction_order_decompressed_data:current_decompressed_data;
        if(!gpu_quantization||checks_cpu)
            reconstructed_data.resize(point_num);
        auto stage_start_time=timing_now();
        uint32_t structure_num=prediction_structure_vec.size();
        vector<value_compression_result_c<T_data>> result_vec(structure_num);
        vector<value_compression_result_c<T_data>> gpu_result_vec;
        vector<T_data> gpu_reconstructed_values;
        if(gpu_quantization)
            run_gpu_quantization(1,state,gpu_result_vec,gpu_reconstructed_values);
        if(!gpu_quantization||checks_cpu)
            prepare_spatial_residual_buffers();
        if(!gpu_quantization||checks_cpu)
            parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
            {
                result_vec[structure_index]=compress_structure_values<value_mode>(prediction_structure_vec[structure_index]);
            });
        if(checks_cpu)
        {
            uint32_t mismatch_num=count_gpu_quantization_mismatches(result_vec,gpu_result_vec,gpu_reconstructed_values);
            printf("GPU value quantization check: %u of %u partitions differ from the CPU version\n",mismatch_num,structure_num);
            if(mismatch_num>0)
                throw runtime_error("GPU的预测和量化结果和CPU版本不同");
        }
        else if(gpu_quantization)
        {
            result_vec.swap(gpu_result_vec);
            prediction_order_decompressed_data.swap(gpu_reconstructed_values);
        }
        state.value_prediction_time=seconds_since(stage_start_time);
        if(state.uses_rice)
            encode_rice_partitions(state,result_vec);
        else
            encode_compression_groups(state,result_vec);
    }

    // 用Rice编码数值码流：单标签时标签不是常量；两种标签时最多一个标签要预测
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::uses_rice_value_codec(uint32_t label_num) const
    {
        if(value_codec!="rice")
            return false;
        if(label_num==1)
            return label_codec_vec[0]!=label_codec_e::constant;
        return label_codec_vec[0]==label_codec_e::constant||label_codec_vec[1]==label_codec_e::constant;
    }

    // 在GPU上用Rice编码时还要有按层预测的排列（各partition的DAG不超过256层），压缩和解压都只用一个kernel
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::uses_gpu_rice_codec(uint32_t label_num) const
    {
#ifdef UNSZ_CUDA
        if(!uses_rice_value_codec(label_num)||!uses_gpu_spatial_codec(label_num)||!gpu_preprocessor->supports_rice_codec())
            return false;
        return label_num==1||label_rule_vec.size()==1;
#else
        return false;
#endif
    }

    // check模式下CPU已经分过标签，不用GPU的标签
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::run_gpu_rice_compression(compression_file_state_c&state,bool checks_cpu)
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            gpu_value_quantization_input_c input;
            fill_gpu_rice_compression_input(state.label_num,input);
            input.values=current_data.data();
            gpu_rice_compression_output_c output;
            output.downloads_stream=checks_cpu;
            // 上一个slice或上一个field的重建值和标签已经用完，内存交给这次的下载接着用，免得在计时里释放、再申请
            if(!checks_cpu)
            {
                output.reconstructed_values.swap(prediction_order_decompressed_data);
                if(state.label_num==2)
                {
                    output.point_order_labels.swap(label_id_vec);
                    output.prediction_order_labels.swap(prediction_order_label_id_vec);
                }
            }
            gpu_preprocessor->rice_compress(input,output);
            take_gpu_rice_compression_output(state,output,!checks_cpu);
            printf("GPU Rice compression time: GPU memory allocation %f s, kernel %f s\n",output.allocation_time,output.kernel_time);
            return;
        }
#endif
        throw runtime_error("这个版本不能在GPU上做Rice压缩");
    }

    // 两种标签按数值分时，GPU上用的比较方式
    template<typename T_coord,typename T_data>
    gpu_label_comparison_e param_c<T_coord,T_data>::gpu_label_comparison() const
    {
        static const gpu_label_comparison_e comparisons[]={gpu_label_comparison_e::less,
            gpu_label_comparison_e::less_equal,gpu_label_comparison_e::greater,gpu_label_comparison_e::greater_equal,
            gpu_label_comparison_e::equal,gpu_label_comparison_e::not_equal};
        return comparisons[(uint8_t)label_rule_vec[0].operator_type];
    }

    // GPU上Rice压缩一个slice的输入（原值另给）：误差界、跨slice预测，两种标签时按数值分标签的规则
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::fill_gpu_rice_compression_input(uint32_t label_num,gpu_value_quantization_input_c&input)
    {
        fill_gpu_codec_input(label_num,input,false);
        fill_gpu_cross_slice_input(input);
        if(label_num==2&&current_active_level_counts)
        {
#ifdef UNSZ_CUDA
            gpu_preprocessor->rice_set_active_level_counts(*current_active_level_counts);
#endif
            input.structural_labels=true;
            input.structural_height_limit=(int64_t)(current_slice%current_tensor_shape[1])-(int64_t)current_active_level_count_offset;
        }
        else if(label_num==2)
        {
            input.label_comparison=gpu_label_comparison();
            input.label_threshold=label_rule_vec[0].value;
        }
    }

    // 收下GPU的Rice压缩结果：码流、各partition的字节数和第0个码、按预测顺序的重建值；takes_labels时还有GPU分出的标签
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::take_gpu_rice_compression_output(compression_file_state_c&state,
        gpu_rice_compression_output_c&output,bool takes_labels)
    {
        if constexpr(is_same_v<T_data,float>)
        {
            state.rice_bytes.swap(output.bytes);
            state.rice_bytes_on_gpu=!output.downloads_stream;
            state.rice_byte_begin=output.stream_byte_begin;
            state.rice_partition_byte_nums.swap(output.partition_byte_nums);
            state.rice_first_codes.swap(output.first_codes);
            prediction_order_decompressed_data.swap(output.reconstructed_values);
            if(state.label_num==2&&takes_labels)
            {
                label_point_num_vec={(uint32_t)output.label_point_nums[0],(uint32_t)output.label_point_nums[1]};
                label_id_vec.swap(output.point_order_labels);
                prediction_order_label_id_vec.swap(output.prediction_order_labels);
            }
        }
    }

    // 多slice、GPU上做Rice压缩时，一批slice放进同一个kernel，见compress_files
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::uses_gpu_compression_batches() const
    {
#ifdef UNSZ_CUDA
        return is_same_v<T_data,float>&&gpu_preprocessor&&gpu_preprocessor->supports_rice_codec()&&value_codec=="rice"&&ordering_device!="check"&&original_data_path_vec.size()>1&&gpu_batch_point_limit>0;
#else
        return false;
#endif
    }

    // 准备当前slice（原值在current_data里）：能在GPU上做Rice压缩时把输入加进这一批，返回true；不能时返回false，这个slice按原来的路径压缩
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    bool param_c<T_coord,T_data>::stage_gpu_batch_slice(gpu_compression_batch_c&batch)
    {
        if constexpr(is_same_v<T_data,float>)
        {
            auto stage_start_time=timing_now();
            compression_file_state_c state;
            prepare_current_compression<two_labels,value_mode,label_mode>(state);
            if(!state.uses_gpu_codec||!uses_rice_value_codec(state.label_num)||!uses_gpu_rice_codec(state.label_num))
                return false;
            batch.inputs.emplace_back();
            fill_gpu_rice_compression_input(state.label_num,batch.inputs.back());
            batch.values.push_back(move(current_data));
            batch.inputs.back().values=batch.values.back().data();
            batch.slice_indices.push_back(current_slice_index);
            batch.point_num+=point_num;
            batch.stage_times.push_back(seconds_since(stage_start_time));
            gpu_batch_slice_set.insert(current_slice_index);
            return true;
        }
        return false;
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::stage_gpu_batch_slice_by_mode(gpu_compression_batch_c&batch)
    {
        bool staged=false;
        dispatch_prediction_framework(get_prediction_framework((uint32_t)label_config_vec.size()),[&](auto two_labels,auto value_mode,auto label_mode)
        {
            staged=this->template stage_gpu_batch_slice<decltype(two_labels)::value,decltype(value_mode)::value,decltype(label_mode)::value>(batch);
        });
        return staged;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::run_gpu_compression_batch(gpu_compression_batch_c&batch)
    {
#ifdef UNSZ_CUDA
        vector<const gpu_value_quantization_input_c*> inputs;
        vector<gpu_rice_compression_output_c*> outputs;
        uint32_t batch_slice_num=(uint32_t)batch.inputs.size();
        batch.outputs.assign(batch_slice_num,{});
        keep_slices_for_later_batches(batch.slice_indices,batch.inputs);
        for(uint32_t position=0;position<batch_slice_num;position++)
        {
            inputs.push_back(&batch.inputs[position]);
            outputs.push_back(&batch.outputs[position]);
            // 误差统计在GPU上算，参考slice留在显存里，重建值和标签不用下载。码流在拼文件时直接下载到文件缓冲区
            batch.outputs[position].downloads_reconstruction=false;
            batch.outputs[position].downloads_stream=false;
        }
        gpu_preprocessor->rice_compress_batch(inputs,outputs);
        batch.table_bytes.resize(batch_slice_num);
        parallel_for_tasks(batch_slice_num,thread_num,[&](uint32_t position)
        {
            rice_encode_tables(batch.outputs[position].partition_byte_nums,batch.outputs[position].first_codes,
                batch.table_bytes[position]);
        });
        printf("GPU Rice compression time: GPU memory allocation %f s, kernel %f s, %u slices in one kernel\n",batch.outputs[0].allocation_time,batch.outputs[0].kernel_time,(uint32_t)inputs.size());
#else
        throw runtime_error("这个版本不能在GPU上做Rice压缩");
#endif
    }

    // 一批压完以后逐个slice收尾：恢复这个slice的标签统计和预测方式，收下GPU的结果，拼成压缩文件
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    void param_c<T_coord,T_data>::finish_gpu_batch_slice(gpu_compression_batch_c&batch,uint32_t position)
    {
        // 拼文件只要这个slice的标签统计和各标签的点数，不用再准备一遍预测
        compression_file_state_c state;
        state.label_num=two_labels?2:1;
        state.has_label=two_labels;
        load_current_label_statistics(state);
        if constexpr(!two_labels)
        {
            label_point_num_vec.assign(1,point_num);
            label_id_vec.clear();
        }
        state.uses_rice=true;
        take_gpu_rice_compression_output(state,batch.outputs[position],true);
        state.rice_table_bytes.swap(batch.table_bytes[position]);
        if constexpr(two_labels)
            state.label_target_num=point_num;
        assemble_current_compression_file(state);
    }

    // 一批里第position个slice的误差统计，只为验证，不计时
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::merge_gpu_batch_statistics(const gpu_compression_batch_c&batch,uint32_t position)
    {
        // 各partition的统计按partition的顺序合起来，挑统计范围的标签和calculate_prediction_order_reconstruction_statistics相同
        const vector<gpu_error_statistics_c>&partition_statistics=batch.outputs[position].partition_statistics;
        if(!partition_statistics.empty())
        {
            uint32_t primary_label_id=0;
            while(label_point_num_vec[primary_label_id]==0)
                primary_label_id++;
            uint32_t valid_set_id=valid_label_id();
            reconstruction_statistics_c result;
            for(const gpu_error_statistics_c&statistics:partition_statistics)
            {
                reconstruction_statistics_c partial;
                partial.squared_error=statistics.squared_error;
                if(statistics.label_point_num[primary_label_id]>0)
                {
                    partial.minimum=statistics.label_minimum[primary_label_id];
                    partial.maximum=statistics.label_maximum[primary_label_id];
                }
                if(valid_set_id<2&&statistics.label_point_num[valid_set_id]>0)
                {
                    partial.valid_point_num=statistics.label_point_num[valid_set_id];
                    partial.valid_squared_error=statistics.label_squared_error[valid_set_id];
                    partial.valid_minimum=statistics.label_minimum[valid_set_id];
                    partial.valid_maximum=statistics.label_maximum[valid_set_id];
                }
                partial.max_error_ratio=statistics.max_error_ratio;
                partial.max_error=statistics.max_error;
                partial.max_error_abs_eb=statistics.max_error_abs_eb;
                partial.max_error_point_id=statistics.max_error_point_id;
                partial.max_error_label_id=statistics.max_error_label_id;
                merge_reconstruction_statistics(result,partial);
            }
            result.point_num=point_num;
            current_gpu_statistics=result;
            current_has_gpu_statistics=true;
        }
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::finish_gpu_batch_slice_by_mode(gpu_compression_batch_c&batch,uint32_t position)
    {
        dispatch_prediction_framework(get_prediction_framework((uint32_t)label_config_vec.size()),[&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template finish_gpu_batch_slice<decltype(two_labels)::value,decltype(value_mode)::value,decltype(label_mode)::value>(batch,position);
        });
    }

    // CPU上的Rice编码：各结构并行编码，再按结构的顺序拼起来
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::encode_rice_partitions(compression_file_state_c&state,const vector<value_compression_result_c<T_data>>&result_vec)
    {
        auto encoding_start_time=timing_now();
        uint32_t structure_num=result_vec.size();
        vector<vector<uint8_t>> structure_bytes(structure_num);
        state.rice_first_codes.assign(structure_num,numeric_limits<int32_t>::min());
        parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
        {
            const value_compression_result_c<T_data>&result=result_vec[structure_index];
            uint32_t target_num=prediction_structure_vec[structure_index].target_ids.size();
            if(state.label_num==1)
            {
                const vector<int32_t>&codes=result.label_quantized_error_vec[0];
                if(codes.size()!=target_num)
                    throw runtime_error("Rice编码要求每个预测位置正好一个量化码");
                if(!codes.empty())
                    state.rice_first_codes[structure_index]=codes[0];
                rice_encode_partition<T_data>(codes.data(),codes.size(),result.unpredictable_value_vec.data(),structure_bytes[structure_index]);
                return;
            }
            // 两种标签：各预测位置“标签猜错了”的0/1，加上要预测的那个标签的码
            uint32_t predicted_label=label_codec_vec[0]==label_codec_e::constant?1:0;
            const vector<int32_t>&codes=result.label_quantized_error_vec[predicted_label];
            if(result.label_symbols.size()!=target_num)
                throw runtime_error("Rice编码要求每个预测位置正好一个标签符号");
            if(!codes.empty())
                state.rice_first_codes[structure_index]=codes[0];
            rice_encode_partition<T_data>(codes.data(),codes.size(),result.unpredictable_value_vec.data(),structure_bytes[structure_index],
                result.label_symbols.data(),target_num);
        });
        state.rice_bytes.clear();
        state.rice_partition_byte_nums.assign(structure_num,0);
        for(uint32_t structure_index=0;structure_index<structure_num;structure_index++)
        {
            state.rice_partition_byte_nums[structure_index]=structure_bytes[structure_index].size();
            state.rice_bytes.insert(state.rice_bytes.end(),structure_bytes[structure_index].begin(),structure_bytes[structure_index].end());
        }
        state.lossless_encoding_time=seconds_since(encoding_start_time);
    }

    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
    void param_c<T_coord,T_data>::compress_labels_and_values(compression_file_state_c&state)
    {
        constexpr bool try_tensor_label=fixed_label_mode==slice_prediction_mode_e::extrapolation||fixed_label_mode==slice_prediction_mode_e::label_interpolation_spatial_residual;
        constexpr bool try_tensor_value=fixed_value_mode==slice_prediction_mode_e::extrapolation||fixed_value_mode==slice_prediction_mode_e::interpolation||fixed_value_mode==slice_prediction_mode_e::extrapolation_spatial_residual||fixed_value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        constexpr bool use_spatial_residual=fixed_value_mode==slice_prediction_mode_e::extrapolation_spatial_residual||fixed_value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        array<T_data,2> inverse_double_base_abs_eb{{0,0}};
        for(uint32_t label_id=0;label_id<label_codec_vec.size();label_id++)
            if(label_codec_vec[label_id]!=label_codec_e::constant)
                inverse_double_base_abs_eb[label_id]=(T_data)0.5/label_abs_eb_vec[label_id];
        vector<T_data>&reconstructed_data=prediction_data_uses_prediction_order?prediction_order_decompressed_data:current_decompressed_data;
        auto stage_start_time=timing_now();
        auto compress_targets=[&](const prediction_structure_c<T_calc>&prediction_structure,value_compression_result_c<T_data>&result)
        {
            vector<uint8_t>&label_symbols=result.label_symbols;
            vector<vector<int32_t>>&label_quantized_errors=result.label_quantized_error_vec;
            vector<T_data>&unpredictable_values=result.unpredictable_value_vec;
            const vector<int>&target_ids=prediction_structure.target_ids;
            const vector<int>&ref_ids_vec=prediction_structure.reference_ids;
            const vector<T_calc>&weights=prediction_structure.prediction_weights;
            const vector<uint8_t>&rbf_fallback=prediction_structure.rbf_fallback_flags;
            const vector<T_calc>&eb_multipliers=prediction_structure.eb_multiplier;
            const vector<T_calc>&inverse_eb_multipliers=prediction_structure.inverse_eb_multiplier;
            bool standard_reference_layout=prediction_structure.uses_standard_reference_layout(rbf_reference_num);
            label_symbols.reserve(target_ids.size());
            for(uint32_t prediction_index=0;prediction_index<target_ids.size();prediction_index++)
            {
                int pred_id=target_ids[prediction_index];
                uint32_t storage_id=prediction_structure.get_storage_id(prediction_index,pred_id,prediction_data_uses_prediction_order);
                uint32_t actual_label_id=label_id_vec[pred_id];
                bool value_requires_prediction=label_codec_vec[actual_label_id]!=label_codec_e::constant;
                uint32_t predicted_label=0;
                T_data predicted_value=0,tensor_prediction=0;
                bool used_tensor_label=false,used_tensor_value=false;
                if constexpr(try_tensor_label)
                    used_tensor_label=predict_tensor_label<fixed_label_mode>(storage_id,0,predicted_label);
                if(used_tensor_label)
                {
                    if(value_requires_prediction)
                    {
                        bool has_rbf_weights=!rbf_fallback[prediction_index];
                        auto predict_spatial_value=[&](const vector<T_data>&data,const vector<uint8_t>*valid_ref_mask=nullptr)
                        {
                            typename prediction_structure_c<T_calc>::reference_range_c reference_range=prediction_structure.get_reference_range(prediction_index,rbf_reference_num,standard_reference_layout);
                            array_view_c<int> ref_ids(reference_range.num?ref_ids_vec.data()+reference_range.begin:nullptr,reference_range.num);
                            array_view_c<T_calc> ref_weights(reference_range.num?weights.data()+reference_range.begin:nullptr,reference_range.num);
                            return predict_value_with_labels_rbf(has_rbf_weights,ref_ids,ref_weights,data,actual_label_id,valid_ref_mask);
                        };
                        if constexpr(try_tensor_value)
                            used_tensor_value=predict_tensor_value<fixed_value_mode>(storage_id,actual_label_id,tensor_prediction);
                        predicted_value=tensor_prediction;
                        if(used_tensor_value)
                        {
                            if constexpr(use_spatial_residual)
                                predicted_value+=predict_spatial_value(current_slice_spatial_residual_data,&current_slice_spatial_residual_valid);
                        }
                        else
                            predicted_value=predict_spatial_value(reconstructed_data);
                    }
                }
                else
                {
                    typename prediction_structure_c<T_calc>::reference_range_c reference_range=prediction_structure.get_reference_range(prediction_index,rbf_reference_num,standard_reference_layout);
                    array_view_c<int> ref_ids(reference_range.num?ref_ids_vec.data()+reference_range.begin:nullptr,reference_range.num);
                    array_view_c<T_calc> ref_weights(reference_range.num?weights.data()+reference_range.begin:nullptr,reference_range.num);
                    bool has_rbf_weights=!rbf_fallback[prediction_index];
                    if constexpr(try_tensor_value)
                        if(value_requires_prediction)
                            used_tensor_value=predict_tensor_value<fixed_value_mode>(storage_id,actual_label_id,tensor_prediction);
                    predicted_value=tensor_prediction;
                    array<spatial_value_source_c<T_data>,2> spatial_value_sources;
                    if(value_requires_prediction)
                    {
                        if(used_tensor_value)
                        {
                            if constexpr(use_spatial_residual)
                                spatial_value_sources[actual_label_id]={&current_slice_spatial_residual_data,&current_slice_spatial_residual_valid};
                        }
                        else
                            spatial_value_sources[actual_label_id].data=&reconstructed_data;
                    }
                    bool needs_spatial_value_prediction=spatial_value_sources[actual_label_id].data!=nullptr;
                    fused_spatial_prediction_c<T_data> spatial_prediction;
                    spatial_prediction=predict_fused_spatial_rbf(has_rbf_weights,ref_ids,ref_weights,true,spatial_value_sources);
                    predicted_label=spatial_prediction.label;
                    if(needs_spatial_value_prediction)
                    {
                        if(used_tensor_value)
                            predicted_value+=spatial_prediction.values[actual_label_id];
                        else
                            predicted_value=spatial_prediction.values[actual_label_id];
                    }
                }
                result.tensor_prediction_num+=used_tensor_value;
                bool prediction_error=actual_label_id!=predicted_label;
                label_symbols.push_back(prediction_error?1:0);
                result.label_error_num+=prediction_error;
                if(!value_requires_prediction)
                    reconstructed_data[storage_id]=label_min_data_vec[actual_label_id];
                else
                {
                    T_data point_abs_eb=label_abs_eb_vec[actual_label_id]*eb_multipliers[prediction_index];
                    T_data inverse_double_abs_eb=inverse_double_base_abs_eb[actual_label_id]*inverse_eb_multipliers[prediction_index];
                    label_quantized_errors[actual_label_id].push_back(quantize_or_store_unpredictable(current_data[pred_id],predicted_value,point_abs_eb,inverse_double_abs_eb,unpredictable_values,reconstructed_data[storage_id]));
                }
                if(value_requires_prediction)
                    store_tensor_residual<fixed_value_mode>(storage_id,used_tensor_value,tensor_prediction);
            }
        };
        uint32_t structure_num=prediction_structure_vec.size();
        vector<value_compression_result_c<T_data>> result_vec(structure_num);
        // 标签和数值都只用空间预测、预处理在GPU上做过时，在GPU上做，见prepare_current_compression。check模式下CPU也做一遍，逐位比较
        bool gpu_quantization=state.uses_gpu_codec;
        if(gpu_compact_structures&&!gpu_quantization)
            throw runtime_error("预测结构只下载了预测序列，这个slice却不能在GPU上做预测和量化");
        bool checks_cpu=gpu_quantization&&ordering_device=="check";
        // 只在GPU上做时，重建值直接从GPU下载过来，不用在这里分配
        if(!gpu_quantization||checks_cpu)
            reconstructed_data.resize(point_num);
        // 分partition Rice编码：最多一个标签要预测时可用，能在GPU上做时分标签、预测、量化和编码在一个kernel里做完；
        // check模式下CPU也做一遍，比较码流
        state.uses_rice=uses_rice_value_codec(2);
        if(state.uses_rice&&gpu_quantization&&uses_gpu_rice_codec(2))
        {
            auto gpu_start_time=timing_now();
            run_gpu_rice_compression(state,checks_cpu);
            state.label_prediction_time=seconds_since(gpu_start_time);
            state.label_target_num=point_num;
            if(!checks_cpu)
                return;
            vector<uint8_t> gpu_bytes;
            vector<uint32_t> gpu_byte_nums;
            vector<int32_t> gpu_first_codes;
            gpu_bytes.swap(state.rice_bytes);
            gpu_byte_nums.swap(state.rice_partition_byte_nums);
            gpu_first_codes.swap(state.rice_first_codes);
            vector<T_data> gpu_reconstructed_values;
            gpu_reconstructed_values.swap(prediction_order_decompressed_data);
            prediction_order_decompressed_data.resize(point_num);
            prepare_spatial_residual_buffers();
            parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
            {
                result_vec[structure_index].label_quantized_error_vec.resize(state.label_num);
                compress_targets(prediction_structure_vec[structure_index],result_vec[structure_index]);
            });
            encode_rice_partitions(state,result_vec);
            uint64_t differ_num=0;
            for(uint64_t index=0;index<point_num;index++)
                differ_num+=float_to_bits(prediction_order_decompressed_data[index])!=float_to_bits(gpu_reconstructed_values[index]);
            bool same_stream=gpu_bytes==state.rice_bytes&&gpu_byte_nums==state.rice_partition_byte_nums&&gpu_first_codes==state.rice_first_codes;
            printf("GPU Rice compression check: stream %s the CPU version, %llu of %llu reconstructed values differ\n",same_stream?"identical to":"DIFFERENT from",(unsigned long long)differ_num,(unsigned long long)point_num);
            if(!same_stream||differ_num>0)
                throw runtime_error("GPU的Rice压缩结果和CPU版本不同");
            return;
        }
        vector<value_compression_result_c<T_data>> gpu_result_vec;
        vector<T_data> gpu_reconstructed_values;
        if(gpu_quantization)
            run_gpu_quantization(2,state,gpu_result_vec,gpu_reconstructed_values);
        if(!gpu_quantization||checks_cpu)
            prepare_spatial_residual_buffers();
        if(!gpu_quantization||checks_cpu)
            parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
            {
                result_vec[structure_index].label_quantized_error_vec.resize(state.label_num);
                compress_targets(prediction_structure_vec[structure_index],result_vec[structure_index]);
            });
        if(checks_cpu)
        {
            uint32_t mismatch_num=count_gpu_quantization_mismatches(result_vec,gpu_result_vec,gpu_reconstructed_values);
            printf("GPU label and value quantization check: %u of %u partitions differ from the CPU version\n",mismatch_num,structure_num);
            if(mismatch_num>0)
                throw runtime_error("GPU的标签预测和量化结果和CPU版本不同");
        }
        else if(gpu_quantization)
        {
            result_vec.swap(gpu_result_vec);
            prediction_order_decompressed_data.swap(gpu_reconstructed_values);
        }
        state.label_prediction_time=seconds_since(stage_start_time);
        state.label_target_num=point_num;
        if(state.uses_rice)
            encode_rice_partitions(state,result_vec);
        else
            encode_compression_groups(state,result_vec);
    }

}
