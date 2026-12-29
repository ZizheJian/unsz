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
        compress_current_slice(state);
        assemble_current_compression_file(state);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::compress_current_file_by_mode()
    {
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template compress_current_file<two_labels,value_mode,label_mode>();
        });
    }

    // 按规则的比较方式调用function(matches)，matches(value)给出一个值是不是标签0。
    // 阈值能用T_data准确表示时直接用T_data比较，不用把每个值先换成double，结果相同，编译器才能用向量指令
    template<typename T_data,typename Function>
    void with_label_rule(const label_rule_c&rule,Function function)
    {
        auto with_threshold=[&](auto threshold)
        {
            switch(rule.operator_type)
            {
                case label_rule_operator_e::less:
                    return function([threshold](T_data value){return value<threshold;});
                case label_rule_operator_e::less_equal:
                    return function([threshold](T_data value){return value<=threshold;});
                case label_rule_operator_e::greater:
                    return function([threshold](T_data value){return value>threshold;});
                case label_rule_operator_e::greater_equal:
                    return function([threshold](T_data value){return value>=threshold;});
                case label_rule_operator_e::equal:
                    return function([threshold](T_data value){return value==threshold;});
                case label_rule_operator_e::not_equal:
                    return function([threshold](T_data value){return value!=threshold;});
                default:
                    throw runtime_error("未知的标签分类操作符");
            }
        };
        T_data threshold=(T_data)rule.value;
        if((double)threshold==rule.value)
            with_threshold(threshold);
        else
            with_threshold(rule.value);
    }

    // 统计一个slice里每个标签的点数、最小值和最大值，data是按点编号的值。
    // chunk_ranges不是空的时候，每一段点的统计也记下来。
    // 只读param里的配置，不改成员，所以多个线程可以同时统计不同的slice。
    // 分成16路各自累加，编译器才能用向量指令。NaN不影响最小值和最大值
    template<typename T_coord,typename T_data>
    template<bool two_labels>
    void param_c<T_coord,T_data>::classify_labels(const T_data*data,vector<slice_chunk_range_c>&chunk_ranges,
        label_classification_c<T_data>&result) const
    {
        constexpr uint32_t lane_num=16;
        constexpr T_data infinity=numeric_limits<T_data>::infinity();
        if(two_labels&&label_rule_vec.size()!=1)
            throw runtime_error("双标签压缩要求恰好一条分类规则");
        uint32_t configured_label_num=(uint32_t)label_config_vec.size();
        result.label_num=two_labels?2:1;
        result.point_nums.assign(configured_label_num,0);
        result.minimums.assign(configured_label_num,infinity);
        result.maximums.assign(configured_label_num,-infinity);
        auto classify=[&](auto matches)
        {
            for(uint32_t begin=0;begin<point_num;begin+=varying_chunk_point_num)
            {
                const T_data*values=data+begin;
                uint32_t value_num=min(varying_chunk_point_num,point_num-begin),label_zero_nums[lane_num]={};
                T_data minimums[2][lane_num],maximums[2][lane_num];
                for(uint32_t label=0;label<2;label++)
                {
                    fill_n(minimums[label],lane_num,infinity);
                    fill_n(maximums[label],lane_num,-infinity);
                }
                for(uint32_t first=0;first<value_num;first+=lane_num)
                {
                    // 最后不满一组时，后面补上这一段的最后一个数，不影响最小值和最大值，点数另外减掉
                    T_data padded[lane_num];
                    const T_data*group=values+first;
                    if(first+lane_num>value_num)
                    {
                        for(uint32_t lane=0;lane<lane_num;lane++)
                            padded[lane]=values[min(first+lane,value_num-1)];
                        group=padded;
                    }
#pragma omp simd
                    for(uint32_t lane=0;lane<lane_num;lane++)
                        label_zero_nums[lane]+=!two_labels||matches(group[lane]);
#pragma omp simd
                    for(uint32_t lane=0;lane<lane_num;lane++)
                    {
                        T_data value=group[lane],other=!two_labels||matches(value)?value:infinity;
                        minimums[0][lane]=other<minimums[0][lane]?other:minimums[0][lane];
                    }
#pragma omp simd
                    for(uint32_t lane=0;lane<lane_num;lane++)
                    {
                        T_data value=group[lane],other=!two_labels||matches(value)?value:-infinity;
                        maximums[0][lane]=other>maximums[0][lane]?other:maximums[0][lane];
                    }
                    if constexpr(two_labels)
                    {
#pragma omp simd
                        for(uint32_t lane=0;lane<lane_num;lane++)
                        {
                            T_data value=group[lane],other=matches(value)?infinity:value;
                            minimums[1][lane]=other<minimums[1][lane]?other:minimums[1][lane];
                        }
#pragma omp simd
                        for(uint32_t lane=0;lane<lane_num;lane++)
                        {
                            T_data value=group[lane],other=matches(value)?-infinity:value;
                            maximums[1][lane]=other>maximums[1][lane]?other:maximums[1][lane];
                        }
                    }
                }
                uint32_t label_zero_num=accumulate(label_zero_nums,label_zero_nums+lane_num,0u);
                if(!two_labels||matches(values[value_num-1]))
                    label_zero_num-=(lane_num-value_num%lane_num)%lane_num;
                for(uint32_t label=0;label<result.label_num;label++)
                {
                    uint32_t label_num=label==0?label_zero_num:value_num-label_zero_num;
                    T_data minimum=*min_element(minimums[label],minimums[label]+lane_num);
                    T_data maximum=*max_element(maximums[label],maximums[label]+lane_num);
                    result.point_nums[label]+=label_num;
                    result.minimums[label]=min(result.minimums[label],minimum);
                    result.maximums[label]=max(result.maximums[label],maximum);
                    if(chunk_ranges.empty())
                        continue;
                    slice_chunk_range_c&range=chunk_ranges[begin/varying_chunk_point_num];
                    range.has_label[label]=label_num>0;
                    if(label==0)
                    {
                        range.minimum=minimum;
                        range.maximum=maximum;
                    }
                }
            }
        };
        if constexpr(two_labels)
            with_label_rule<T_data>(label_rule_vec[0],classify);
        else
            classify([](T_data){return true;});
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

    // 准备好在GPU上统计各slice值域和标签用的显存，点数和slice数没变时接着用原来的
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_gpu_label_statistics()
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            if(ordering_device!="gpu")
                return;
            uint32_t slice_num=(uint32_t)original_data_path_vec.size(),batch_slice_num=gpu_batch_slice_num();
            bool selects_slice_dag=slice_vec.size()>1&&slice_dag_option=="auto";
            if(gpu_label_statistics&&gpu_label_statistics->point_num==point_num&&
                gpu_label_statistics->slice_num==slice_num&&gpu_label_statistics->batch_slice_num==batch_slice_num&&
                gpu_label_statistics->keeps_chunks==selects_slice_dag)
                return;
            gpu_label_statistics.reset();
            gpu_label_statistics=make_shared<gpu_label_statistics_c>(point_num,varying_chunk_point_num,batch_slice_num,
                slice_num,selects_slice_dag);
        }
#endif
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
        bool selects_slice_dag=slice_vec.size()>1&&slice_dag_option=="auto";
        uint32_t chunk_num=(point_num+varying_chunk_point_num-1)/varying_chunk_point_num;
        slice_chunk_ranges_vec.assign(original_data_path_vec.size(),{});
        array<uint64_t,2> field_label_point_num{{0,0}};
        array<bool,2> label_is_always_constant{{true,true}};
        field_label_min_data={{numeric_limits<double>::infinity(),numeric_limits<double>::infinity()}};
        field_label_max_data={{-numeric_limits<double>::infinity(),-numeric_limits<double>::infinity()}};
        uint32_t slice_num=(uint32_t)original_data_path_vec.size();
        vector<label_classification_c<T_data>> classifications(slice_num);
        bool uses_gpu=gpu_label_statistics!=nullptr;
#ifdef UNSZ_CUDA
        // GPU上统计，CPU只取回每个slice的结果
        if constexpr(is_same_v<T_data,float>)
            if(uses_gpu)
            {
                if(two_labels&&label_rule_vec.size()!=1)
                    throw runtime_error("双标签压缩要求恰好一条分类规则");
                gpu_label_rule_c rule;
                rule.label_num=two_labels?2:1;
                if(two_labels)
                {
                    rule.comparison=gpu_label_comparison();
                    rule.threshold=label_rule_vec[0].value;
                }
                gpu_label_statistics->begin_field(rule);
                uint32_t batch_slice_num=gpu_label_statistics->batch_slice_num;
                vector<vector<float>> batch_values;
                for(uint32_t begin=0;begin<slice_num;begin+=batch_slice_num)
                {
                    uint32_t batch_num=min(batch_slice_num,slice_num-begin);
                    vector<const float*> values(batch_num);
                    {
                        gpu_transfer_scope_c transfer;
                        batch_values.resize(batch_slice_num);
                        parallel_for_tasks(batch_num,thread_num,[&](uint32_t position)
                        {
                            batch_values[position].resize(point_num);
                            read_binary_file_exact(original_data_path_vec[begin+position],batch_values[position].data(),
                                point_num);
                        });
                    }
                    for(uint32_t position=0;position<batch_num;position++)
                        values[position]=batch_values[position].data();
                    gpu_label_statistics->run(values,begin);
                }
                vector<gpu_label_range_c> ranges=gpu_label_statistics->slice_ranges();
                for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
                {
                    const gpu_label_range_c&range=ranges[slice_index];
                    label_classification_c<T_data>&classification=classifications[slice_index];
                    classification.label_num=rule.label_num;
                    classification.point_nums={range.label_zero_num,point_num-range.label_zero_num};
                    classification.point_nums.resize(rule.label_num);
                    classification.minimums.assign(range.minimums,range.minimums+rule.label_num);
                    classification.maximums.assign(range.maximums,range.maximums+rule.label_num);
                }
                gpu_transfer_scope_c transfer;
                vector<vector<float>>().swap(batch_values);
            }
#endif
        if(!uses_gpu)
        {
            // 每次先读好一组slice，再统计这一组，读文件不算进压缩时间
            auto start_time=timing_now();
            double statistics_time=0;
            vector<vector<T_data>> group_values(min(thread_num,slice_num));
            for(uint32_t begin=0;begin<slice_num;begin+=group_values.size())
            {
                uint32_t group_slice_num=min<uint32_t>(group_values.size(),slice_num-begin);
                parallel_for_tasks(group_slice_num,thread_num,[&](uint32_t position)
                {
                    group_values[position].resize(point_num);
                    read_binary_file_exact(original_data_path_vec[begin+position],group_values[position].data(),
                        point_num);
                });
                auto statistics_start_time=timing_now();
                parallel_for_tasks(group_slice_num,thread_num,[&](uint32_t position)
                {
                    uint32_t slice_index=begin+position;
                    slice_chunk_ranges_vec[slice_index].resize(selects_slice_dag?chunk_num:0);
                    if(two_labels)
                        classify_labels<true>(group_values[position].data(),slice_chunk_ranges_vec[slice_index],
                            classifications[slice_index]);
                    else
                        classify_labels<false>(group_values[position].data(),slice_chunk_ranges_vec[slice_index],
                            classifications[slice_index]);
                });
                statistics_time+=seconds_since(statistics_start_time);
            }
            vector<vector<T_data>>().swap(group_values);//释放读文件的缓冲区也不计时
            label_statistics_input_time+=seconds_since(start_time)-statistics_time;
        }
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
        slice_chunk_abs_eb_vec.assign(slice_num,0);
        minimum_chunk_abs_eb=numeric_limits<T_data>::infinity();
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
            if(compression_file_label_codec_vec[slice_index][0]!=label_codec_e::constant)
            {
                slice_chunk_abs_eb_vec[slice_index]=(double)compression_file_label_abs_eb_vec[slice_index][0];
                minimum_chunk_abs_eb=min(minimum_chunk_abs_eb,compression_file_label_abs_eb_vec[slice_index][0]);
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

    // 从各段的统计算出slice_difficulty_vec和varying_chunk_vec，只在选跨slice DAG时用
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::summarize_slice_chunks()
    {
        // 一个slice大约有多难压：每一段点的数值范围是误差界的多少倍，取log2(1+倍数)，再加起来。
        // 一段里两种标签都有时再加1。只用来决定多抽哪些slice，不准也不会让估计出偏差。
        // 一段点的数值在全部slice里相差不超过最小的误差界、标签也没有变过时，不管怎么预测，码都是0
        // 各段只统计了标签0。配置了两种标签、实际只有标签1时没有能用的统计，就当作每一段都有变化、各slice一样难
        if(label_source_id_vec[0]!=0)
        {
            slice_chunk_ranges_vec.clear();
            slice_difficulty_vec.assign(slice_vec.size(),1);
            varying_chunk_vec.assign((point_num+varying_chunk_point_num-1)/varying_chunk_point_num,1);
            return;
        }
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
            if(gpu_label_statistics)
            {
                gpu_label_statistics->summarize_chunks(slice_chunk_abs_eb_vec,minimum_chunk_abs_eb,
                    slice_difficulty_vec,varying_chunk_vec);
                return;
            }
#endif
        uint32_t slice_num=(uint32_t)slice_chunk_ranges_vec.size(),chunk_num=(uint32_t)slice_chunk_ranges_vec[0].size();
        // 段数少就只用一个线程。线程数在两次并行之间变来变去时，OpenMP重新安排线程要几十毫秒，所以不取中间的数
        uint32_t used_thread_num=(uint64_t)slice_num*chunk_num<50000?1:thread_num;
        slice_difficulty_vec.assign(slice_num,0);
        parallel_for_tasks(slice_num,used_thread_num,[&](uint32_t slice_index)
        {
            double abs_eb=slice_chunk_abs_eb_vec[slice_index],difficulty=0;
            for(const slice_chunk_range_c&range:slice_chunk_ranges_vec[slice_index])
            {
                if(range.has_label[0]&&abs_eb>0)
                    difficulty+=log2(1+((double)range.maximum-(double)range.minimum)/abs_eb);
                difficulty+=range.has_label[0]&&range.has_label[1];
            }
            slice_difficulty_vec[slice_index]=difficulty;
        });
        // 每个任务合并连续的一批段，各个slice里这批段在内存里是连续的
        constexpr uint32_t merged_chunk_num=256;
        varying_chunk_vec.resize(chunk_num);
        parallel_for_tasks((chunk_num+merged_chunk_num-1)/merged_chunk_num,used_thread_num,[&](uint32_t task_id)
        {
            uint32_t begin=task_id*merged_chunk_num,end=min(chunk_num,begin+merged_chunk_num);
            vector<slice_chunk_range_c> merged_ranges(end-begin);
            for(const vector<slice_chunk_range_c>&slice_chunk_ranges:slice_chunk_ranges_vec)
                for(uint32_t chunk_id=begin;chunk_id<end;chunk_id++)
                {
                    const slice_chunk_range_c&range=slice_chunk_ranges[chunk_id];
                    slice_chunk_range_c&merged=merged_ranges[chunk_id-begin];
                    merged.minimum=min(merged.minimum,range.minimum);
                    merged.maximum=max(merged.maximum,range.maximum);
                    for(uint32_t label=0;label<2;label++)
                        merged.has_label[label]|=range.has_label[label];
                }
            for(uint32_t chunk_id=begin;chunk_id<end;chunk_id++)
            {
                const slice_chunk_range_c&range=merged_ranges[chunk_id-begin];
                varying_chunk_vec[chunk_id]=(range.has_label[0]&&range.has_label[1])||
                    range.maximum-range.minimum>minimum_chunk_abs_eb;
            }
        });
        slice_chunk_ranges_vec.clear();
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
        if(!state.uses_gpu_codec||ordering_device=="check")
            download_prediction_structures_if_needed();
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
        // 先读预计算的标签统计，再决定这个slice是否在GPU上做：只用空间预测，预处理在GPU上做过；
        // 两种标签时还要按一条规则分标签
        state.label_num=two_labels?2:1;
        load_current_label_statistics(state);
        if constexpr(two_labels&&fixed_value_mode==slice_prediction_mode_e::independent&&fixed_label_mode==slice_prediction_mode_e::independent)
            state.uses_gpu_codec=label_rule_vec.size()==1&&uses_gpu_spatial_codec(2);
        else if constexpr(two_labels)
            state.uses_gpu_codec=label_rule_vec.size()==1&&uses_gpu_rice_codec(2);
        else if constexpr(!two_labels&&fixed_value_mode==slice_prediction_mode_e::independent)
            state.uses_gpu_codec=uses_gpu_spatial_codec(1);
        else if constexpr(!two_labels)
            state.uses_gpu_codec=uses_gpu_rice_codec(1);
        // 标签在预测、量化时才分，见code_partition_labels。这里只清掉上一个slice的
        label_point_num_vec={point_num};
        if constexpr(two_labels)
            label_point_num_vec={0,0};
        label_id_vec.clear();
        prepare_current_prediction_state<two_labels,fixed_value_mode,fixed_label_mode>(state);
        state.has_label=state.label_num==2;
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
            if(stores_columns())
            {
                input.column_height=current_tensor_shape[1];
                input.column_time_num=current_tensor_shape[0];
                input.time_index=current_slice/current_tensor_shape[1];
                input.height_index=current_slice%current_tensor_shape[1];
            }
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
                if(!batch_slice_set.count(slice_index)&&!gpu_preprocessor->rice_has_reconstruction(slice_index))
                    gpu_preprocessor->rice_upload_reconstruction(slice_index,reconstructed_slice_data_vec[slice_index],
                        two_labels?reconstructed_slice_label_id_vec[slice_index]:no_labels,two_labels);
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
            auto found=multiplier_offset_by_size.find(structure.target_num);
            if(found==multiplier_offset_by_size.end())
            {
                found=multiplier_offset_by_size.emplace(structure.target_num,input.eb_multipliers.size()).first;
                input.eb_multipliers.insert(input.eb_multipliers.end(),structure.eb_multiplier->begin(),
                    structure.eb_multiplier->end());
                input.inverse_eb_multipliers.insert(input.inverse_eb_multipliers.end(),
                    structure.inverse_eb_multiplier->begin(),structure.inverse_eb_multiplier->end());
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
                input.downloads_prediction_order_labels=label_slice_remaining_outdegree_vec[current_slice_index]>0;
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
                    uint64_t begin=structure.prediction_order_offset,end=begin+structure.target_num;
                    const vector<uint32_t>&positions=output.label_error_positions;
                    result.label_error_num=lower_bound(positions.begin(),positions.end(),end)-lower_bound(positions.begin(),positions.end(),begin);
                    if(input.downloads_codes)
                        result.label_symbols.assign(output.label_symbols.begin()+begin,output.label_symbols.begin()+end);
                }
            });
            if(label_num==2)
            {
                label_point_num_vec={(uint32_t)output.label_point_nums[0],(uint32_t)output.label_point_nums[1]};
                state.gpu_label_error_positions.swap(output.label_error_positions);
                label_id_vec.swap(output.point_order_labels);
                prediction_order_label_id_vec.swap(output.prediction_order_labels);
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
            for(uint64_t index=structure.prediction_order_offset;
                same&&index<structure.prediction_order_offset+structure.target_num;index++)
                same=float_to_bits(prediction_order_decompressed_data[index])==float_to_bits(gpu_reconstructed_values[index]);
            if(!same)
                mismatch_num++;
        });
        return mismatch_num;
    }

    // 单标签、这个slice是常量时，把重建值全部填成这个常量
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::fill_constant_reconstruction()
    {
        vector<T_data>&reconstructed_data=prediction_data_uses_prediction_order?prediction_order_decompressed_data:
            current_decompressed_data;
        reconstructed_data.resize(point_num);
        fill_in_parallel(reconstructed_data,label_min_data_vec[0],thread_num);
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

    // check模式下在GPU上压缩一个slice，码流和重建值都下载下来，和CPU的比较。平时见run_gpu_compression_batch
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::run_gpu_rice_compression(compression_file_state_c&state,
        gpu_rice_compression_output_c&output)
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            gpu_value_quantization_input_c input;
            fill_gpu_rice_compression_input(state.label_num,input);
            input.values=current_data.data();
            gpu_preprocessor->rice_compress(input,output);
            printf("GPU Rice compression time: GPU memory allocation %f s, kernel %f s\n",output.allocation_time,
                output.kernel_time);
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
        if(label_num==2)
        {
            input.label_comparison=gpu_label_comparison();
            input.label_threshold=label_rule_vec[0].value;
        }
    }

    // GPU上做Rice压缩时，一批slice放进同一个kernel，见compress_files
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::uses_gpu_compression_batches() const
    {
#ifdef UNSZ_CUDA
        return is_same_v<T_data,float>&&gpu_preprocessor&&gpu_preprocessor->supports_rice_codec()&&value_codec=="rice"&&
            ordering_device!="check";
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
            batch_slice_set.insert(current_slice_index);
            return true;
        }
        return false;
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::stage_gpu_batch_slice_by_mode(gpu_compression_batch_c&batch)
    {
        bool staged=false;
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            staged=this->template stage_gpu_batch_slice<two_labels,value_mode,label_mode>(batch);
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
        // 只有这一批以外还有slice要参考的，才把重建值另外留在显存里
        vector<uint8_t> is_referenced_later=find_slices_referenced_later(batch.slice_indices);
        for(uint32_t position=0;position<batch_slice_num;position++)
            if(!is_referenced_later[position])
                batch.inputs[position].keep_slice=-1;
        for(uint32_t position=0;position<batch_slice_num;position++)
        {
            inputs.push_back(&batch.inputs[position]);
            outputs.push_back(&batch.outputs[position]);
            // 误差统计在GPU上算，参考slice留在显存里，重建值和标签不用下载。码流在拼文件时直接下载到文件缓冲区
            batch.outputs[position].downloads_reconstruction=false;
            batch.outputs[position].downloads_stream=false;
        }
        gpu_preprocessor->rice_compress_batch(inputs,outputs);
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
        const gpu_rice_compression_output_c&output=batch.outputs[position];
        state.rice_gpu_output=&output;
        if constexpr(two_labels)
        {
            label_point_num_vec={(uint32_t)output.label_point_nums[0],(uint32_t)output.label_point_nums[1]};
            state.label_target_num=point_num;
        }
        assemble_current_compression_file(state);
        // 重建值和标签只在显存里。清空CPU上的数组，免得把别的slice或上一个field的数据当成这个slice的留给后面的slice
        prediction_order_decompressed_data.clear();
        prediction_order_label_id_vec.clear();
    }

    // 一批里第position个slice的误差统计，只为验证，不计时
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::merge_gpu_batch_statistics(const gpu_compression_batch_c&batch,uint32_t position)
    {
        const vector<partition_error_statistics_c>&partition_statistics=batch.outputs[position].partition_statistics;
        if(partition_statistics.empty())
            return;
        current_batch_statistics=merge_partition_error_statistics(partition_statistics);
        current_has_batch_statistics=true;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::finish_gpu_batch_slice_by_mode(gpu_compression_batch_c&batch,uint32_t position)
    {
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template finish_gpu_batch_slice<two_labels,value_mode,label_mode>(batch,position);
        });
    }

    // 一个partition的Rice码流和第0个码。两种标签时symbols是各预测位置“标签猜错了”的0/1，codes是要预测的那个标签的码
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::encode_rice_partition(value_compression_result_c<T_data>&result,const int32_t*codes,
        uint32_t code_num,const uint8_t*symbols,uint32_t target_num)
    {
        if(!symbols&&code_num!=target_num)
            throw runtime_error("Rice编码要求每个预测位置正好一个量化码");
        result.rice_first_code=code_num>0?codes[0]:numeric_limits<int32_t>::min();
        rice_encode_partition<T_data>(codes,code_num,result.unpredictable_value_vec.data(),result.rice_bytes,symbols,
            symbols?target_num:0);
    }

    // 量化码在GPU上算、Rice编码留给CPU时，编各个partition的码流
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::encode_rice_partitions(uint32_t label_num,
        vector<value_compression_result_c<T_data>>&result_vec)
    {
        parallel_for_tasks((uint32_t)result_vec.size(),thread_num,[&](uint32_t structure_index)
        {
            value_compression_result_c<T_data>&result=result_vec[structure_index];
            uint32_t target_num=prediction_structure_vec[structure_index].target_num;
            uint32_t predicted_label=label_num==2&&label_codec_vec[0]==label_codec_e::constant?1:0;
            const vector<int32_t>&codes=result.label_quantized_error_vec[predicted_label];
            if(label_num==2&&result.label_symbols.size()!=target_num)
                throw runtime_error("Rice编码要求每个预测位置正好一个标签符号");
            encode_rice_partition(result,codes.data(),codes.size(),
                label_num==2?result.label_symbols.data():nullptr,target_num);
        });
    }

    // 各partition的Rice码流按顺序拼起来
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::join_rice_partitions(compression_file_state_c&state,
        const vector<value_compression_result_c<T_data>>&result_vec)
    {
        auto encoding_start_time=timing_now();
        uint64_t byte_num=0;
        for(const value_compression_result_c<T_data>&result:result_vec)
        {
            state.rice_partition_byte_nums.push_back(result.rice_bytes.size());
            state.rice_first_codes.push_back(result.rice_first_code);
            state.label_error_num+=result.label_error_num;
            state.tensor_prediction_num+=result.tensor_prediction_num;
            byte_num+=result.rice_bytes.size();
        }
        state.rice_bytes.reserve(byte_num);
        for(const value_compression_result_c<T_data>&result:result_vec)
            state.rice_bytes.insert(state.rice_bytes.end(),result.rice_bytes.begin(),result.rice_bytes.end());
        state.lossless_encoding_time=seconds_since(encoding_start_time);
    }

    // 准备当前slice（原值在current_data里）：能在CPU上成批压缩时加进这一批，返回true。常量的slice没有码，不放进来
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    bool param_c<T_coord,T_data>::stage_compression_slice(slice_batch_c<T_data,T_calc>&batch)
    {
        auto stage_start_time=timing_now();
        compression_file_state_c state;
        prepare_current_compression<two_labels,value_mode,label_mode>(state);
        if(!two_labels&&label_codec_vec[0]==label_codec_e::constant)
            return false;
        batch.slices.emplace_back();
        batch_slice_c<T_data,T_calc>&slice=batch.slices.back();
        prepare_batch_slice(batch);
        slice.keeps_codes=!uses_rice_value_codec(state.label_num);
        slice.original.swap(current_data);
        batch_slice_set.insert(current_slice_index);
        slice.stage_time=seconds_since(stage_start_time);
        return true;
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::stage_compression_slice_by_mode(slice_batch_c<T_data,T_calc>&batch)
    {
        bool staged=false;
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            staged=this->template stage_compression_slice<two_labels,value_mode,label_mode>(batch);
        });
        return staged;
    }

    // 一批在CPU上压完以后，拼出其中一个slice的压缩文件
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::finish_compression_slice(batch_slice_c<T_data,T_calc>&slice)
    {
        compression_file_state_c state;
        state.label_num=slice.label_num;
        state.has_label=slice.label_num==2;
        state.label_target_num=state.has_label?point_num:0;
        load_current_label_statistics(state);
        take_batch_slice<true>(slice);
        state.uses_rice=!slice.keeps_codes;
        if(state.uses_rice)
            join_rice_partitions(state,slice.results);
        else
            encode_compression_groups(state,slice.results);
        assemble_current_compression_file(state);
    }

    // 当前slice单独在CPU上压缩，结果留在result_vec里
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::compress_current_slice_on_cpu(bool keeps_codes,
        vector<value_compression_result_c<T_data>>&result_vec)
    {
        slice_batch_c<T_data,T_calc> batch;
        batch.slices.resize(1);
        batch_slice_c<T_data,T_calc>&slice=batch.slices[0];
        prepare_batch_slice(batch);
        slice.keeps_codes=keeps_codes;
        slice.keeps_reconstruction=true;
        slice.original.swap(current_data);
        run_slice_batch<true>(batch);
        take_batch_slice<true>(slice);
        result_vec.swap(slice.results);
    }

    // check模式：比较GPU的Rice码流、重建值和CPU的
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::check_gpu_rice_compression(compression_file_state_c&state,
        const gpu_rice_compression_output_c&gpu_output)
    {
        vector<value_compression_result_c<T_data>> result_vec;
        compress_current_slice_on_cpu(false,result_vec);
        join_rice_partitions(state,result_vec);
        uint64_t differ_num=0;
        for(uint64_t index=0;index<point_num;index++)
            differ_num+=float_to_bits(prediction_order_decompressed_data[index])!=
                float_to_bits((T_data)gpu_output.reconstructed_values[index]);
        vector<uint8_t> table_bytes;
        rice_encode_tables(state.rice_partition_byte_nums,state.rice_first_codes,table_bytes);
        bool same_stream=gpu_output.bytes==state.rice_bytes&&gpu_output.table_bytes==table_bytes;
        printf("GPU Rice compression check: stream %s the CPU version, %llu of %llu reconstructed values differ\n",
            same_stream?"identical to":"DIFFERENT from",(unsigned long long)differ_num,(unsigned long long)point_num);
        if(!same_stream||differ_num>0)
            throw runtime_error("GPU的Rice压缩结果和CPU版本不同");
    }

    // 不成批地压缩当前slice：check模式，在GPU上量化、不用GPU上的Rice编码，或者这个slice是常量
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::compress_current_slice(compression_file_state_c&state)
    {
        auto stage_start_time=timing_now();
        uint32_t label_num=state.label_num;
        bool gpu_quantization=state.uses_gpu_codec,checks_cpu=gpu_quantization&&ordering_device=="check";
        double&prediction_time=label_num==2?state.label_prediction_time:state.value_prediction_time;
        state.label_target_num=label_num==2?point_num:0;
        state.uses_rice=uses_rice_value_codec(label_num);
        if(state.uses_rice&&gpu_quantization&&uses_gpu_rice_codec(label_num))
        {
            gpu_rice_compression_output_c gpu_output;
            run_gpu_rice_compression(state,gpu_output);
            prediction_time=seconds_since(stage_start_time);
            check_gpu_rice_compression(state,gpu_output);
            return;
        }
        vector<value_compression_result_c<T_data>> result_vec(prediction_structure_vec.size()),gpu_result_vec;
        vector<T_data> gpu_reconstructed_values;
        if(gpu_quantization)
            run_gpu_quantization(label_num,state,gpu_result_vec,gpu_reconstructed_values);
        if(label_num==1&&label_codec_vec[0]==label_codec_e::constant)
        {
            // 常量没有量化码。没有别的slice参考时，重建值只有统计误差要用，留到compress_files里不计时的部分再填
            for(value_compression_result_c<T_data>&result:result_vec)
                result.label_quantized_error_vec.resize(1);
            if(value_slice_remaining_outdegree_vec[current_slice_index]>0)
                fill_constant_reconstruction();
        }
        else if(!gpu_quantization||checks_cpu)
            compress_current_slice_on_cpu(!state.uses_rice||gpu_quantization,result_vec);
        if(checks_cpu)
        {
            uint32_t mismatch_num=count_gpu_quantization_mismatches(result_vec,gpu_result_vec,gpu_reconstructed_values);
            printf("GPU quantization check: %u of %u partitions differ from the CPU version\n",mismatch_num,
                (uint32_t)result_vec.size());
            if(mismatch_num>0)
                throw runtime_error("GPU的预测和量化结果和CPU版本不同");
        }
        else if(gpu_quantization)
        {
            result_vec.swap(gpu_result_vec);
            prediction_order_decompressed_data.swap(gpu_reconstructed_values);
        }
        prediction_time=seconds_since(stage_start_time);
        if(!state.uses_rice)
        {
            encode_compression_groups(state,result_vec);
            return;
        }
        if(gpu_quantization)
            encode_rice_partitions(label_num,result_vec);
        join_rice_partitions(state,result_vec);
    }
}
