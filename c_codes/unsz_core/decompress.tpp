#pragma once

namespace unsz
{
    // 解压前检查标签配置
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::check_decompression_labels()
    {
        uint32_t label_num=(uint32_t)label_config_vec.size();
        if(label_num!=1&&label_num!=2)
            throw runtime_error("解压只支持一个或两个标签");
        for(const label_config_c&config:label_config_vec)
            if(config.codec!=label_codec_e::constant&&config.codec!=label_codec_e::rbf)
                throw runtime_error("解压只支持constant或RBF空间预测器");
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::decompress_current_file_by_mode()
    {
        check_decompression_labels();
        uint32_t label_num=(uint32_t)label_config_vec.size();
        dispatch_prediction_framework(get_prediction_framework(label_num),[&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template decompress_current_file<decltype(two_labels)::value,decltype(value_mode)::value,decltype(label_mode)::value>();
        });
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::print_current_decompression_diagnostics() const
    {
        if(print_compression_stage_time)
            printf("decompression stage time: stream_decode=%f s, label_decode=%f s, value_decode=%f s\n",current_decompression_diagnostics.stream_decode_time,current_decompression_diagnostics.label_decode_time,current_decompression_diagnostics.value_decode_time);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::validate_decoded_label_counts() const
    {
        if(label_point_num_vec.size()==1)
        {
            if(label_point_num_vec[0]!=point_num)
                throw runtime_error("解码后的标签数量与文件头不一致");
            return;
        }
        if(label_point_num_vec.size()!=2||label_id_vec.size()!=point_num)
            throw runtime_error("解码后的标签数量与文件头不一致");
        array<uint32_t,2> decoded_label_num{{0,0}};
        for(uint32_t label_id:label_id_vec)
            decoded_label_num[label_id]++;
        if(decoded_label_num[0]!=label_point_num_vec[0]||decoded_label_num[1]!=label_point_num_vec[1])
            throw runtime_error("解码后的标签数量与文件头不一致");
    }

    // 解码当前slice压缩文件的头和码流，算出各标签的误差界，设好预测方式和跨slice预测的参考slice
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
    void param_c<T_coord,T_data>::decode_current_file_header(decompression_file_state_c<T_data>&state)
    {
        // GPU单kernel能重建的预测方式：数值slice内预测、跨slice外推或插值（可加残差补偿）；两种标签时标签slice内预测、跨slice外推或插值
        state.gpu_rice_modes=fixed_value_mode==slice_prediction_mode_e::independent||fixed_value_mode==slice_prediction_mode_e::extrapolation||fixed_value_mode==slice_prediction_mode_e::interpolation||fixed_value_mode==slice_prediction_mode_e::extrapolation_spatial_residual||fixed_value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        if constexpr(two_labels)
            state.gpu_rice_modes&=fixed_label_mode==slice_prediction_mode_e::independent||fixed_label_mode==slice_prediction_mode_e::extrapolation||fixed_label_mode==slice_prediction_mode_e::label_interpolation_spatial_residual;
        auto decompression_stage_start_time=timing_now();
        decode_current_compression_streams<two_labels>(state);
        uint32_t label_num=state.label_num;
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            label_abs_eb_vec[label_id]=label_codec_vec[label_id]==label_codec_e::constant?0:label_abs_eb(label_id,true);
            if(label_codec_vec[label_id]!=label_codec_e::constant&&!(label_abs_eb_vec[label_id]>0))
                throw runtime_error("标签"+to_string(label_id)+"的绝对误差上限必须大于0");
        }
        state.stream_decode_time=seconds_since(decompression_stage_start_time);
        prediction_framework_c prediction_framework;
        prediction_framework.has_label=two_labels;
        prediction_framework.value_mode=fixed_value_mode;
        prediction_framework.label_mode=fixed_label_mode;
        current_prediction_framework=prediction_framework;
        prepare_tensor_prediction();
    }

    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
    void param_c<T_coord,T_data>::decompress_current_file()
    {
        decompression_file_state_c<T_data> state;
        ensure_reference_slices_on_cpu();
        decode_current_file_header<two_labels,fixed_value_mode,fixed_label_mode>(state);
        if constexpr(two_labels)
        {
            label_id_vec.resize(point_num);
            if(prediction_data_uses_prediction_order)
                prediction_order_label_id_vec.resize(point_num);
        }
        else
        {
            label_id_vec.clear();
            prediction_order_label_id_vec.clear();
        }
        if constexpr(two_labels)
            decompress_labels_and_values<fixed_value_mode,fixed_label_mode>(state);
        else
            decompress_values<fixed_value_mode>(state);
        for(uint32_t label_id=0;label_id<state.label_codes.size();label_id++)
            code_buffers.buffers[label_id]=move(state.label_codes[label_id]);
        current_decompression_diagnostics.stream_decode_time=state.stream_decode_time;
        current_decompression_diagnostics.label_decode_time=state.label_decode_time;
        current_decompression_diagnostics.value_decode_time=state.value_decode_time;
    }

    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e fixed_value_mode,slice_prediction_mode_e fixed_label_mode>
    void param_c<T_coord,T_data>::decompress_labels_and_values(decompression_file_state_c<T_data>&state)
    {
        constexpr bool try_tensor_label=fixed_label_mode==slice_prediction_mode_e::extrapolation||fixed_label_mode==slice_prediction_mode_e::label_interpolation_spatial_residual;
        constexpr bool try_tensor_value=fixed_value_mode==slice_prediction_mode_e::extrapolation||fixed_value_mode==slice_prediction_mode_e::interpolation||fixed_value_mode==slice_prediction_mode_e::extrapolation_spatial_residual||fixed_value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        constexpr bool use_spatial_residual=fixed_value_mode==slice_prediction_mode_e::extrapolation_spatial_residual||fixed_value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        // 标签和数值都只用空间预测、预处理在GPU上做过时，在GPU上重建。check模式下CPU也做一遍，逐位比较
        bool gpu_reconstruction=false;
        if constexpr(fixed_value_mode==slice_prediction_mode_e::independent&&fixed_label_mode==slice_prediction_mode_e::independent)
            gpu_reconstruction=uses_gpu_spatial_codec(2);
        bool checks_cpu=gpu_reconstruction&&ordering_device=="check";
        if(state.rice_gpu_decode)
        {
            auto gpu_start_time=timing_now();
            run_gpu_rice_reconstruction(state,false);
            state.label_decode_time=seconds_since(gpu_start_time);
            state.value_decode_time=0;
            return;
        }
        if(gpu_reconstruction&&!checks_cpu)
        {
            auto gpu_start_time=timing_now();
            run_gpu_reconstruction(2,state,false);
            state.label_decode_time=seconds_since(gpu_start_time);
            state.value_decode_time=0;
            return;
        }
        download_prediction_structures_if_needed();
        current_decompressed_data.resize(point_num);
        if(prediction_data_uses_prediction_order)
            prediction_order_decompressed_data.resize(point_num);
        vector<T_data>&reconstructed_data=prediction_data_uses_prediction_order?prediction_order_decompressed_data:current_decompressed_data;
        auto stage_start_time=timing_now();
        auto decompress_targets=[&](bool counts_codes_by_labels,
            const prediction_structure_c<T_calc>&prediction_structure,const uint8_t*label_symbols,
            const array<array_view_c<int32_t>,2>&label_quantized_errors,vector<uint64_t>&quantized_error_indices,
            const unsigned char*&unpredictable_value_cursor,const unsigned char*unpredictable_value_end)
        {
            const vector<int>&target_ids=prediction_structure.target_ids;
            const vector<int>&ref_ids_vec=prediction_structure.reference_ids;
            const vector<T_calc>&weights=prediction_structure.prediction_weights;
            const vector<uint8_t>&rbf_fallback=prediction_structure.rbf_fallback_flags;
            const vector<T_calc>&eb_multipliers=*prediction_structure.eb_multiplier;
            bool standard_reference_layout=prediction_structure.uses_standard_reference_layout(rbf_reference_num);
            for(uint32_t prediction_index=0;prediction_index<target_ids.size();prediction_index++)
            {
                int pred_id=target_ids[prediction_index];
                uint32_t storage_id=prediction_structure.get_storage_id(prediction_index,pred_id,prediction_data_uses_prediction_order);
                uint32_t predicted_label=0;
                bool used_tensor_label=false;
                if constexpr(try_tensor_label)
                    used_tensor_label=predict_tensor_label<fixed_label_mode>(storage_id,0,predicted_label);
                uint32_t symbol=label_symbols[prediction_index];
                uint32_t label_id;
                T_data predicted_value=0,tensor_prediction=0;
                bool used_tensor_value=false;
                if(used_tensor_label)
                {
                    label_id=symbol==0?predicted_label:1-predicted_label;
                    label_id_vec[pred_id]=(uint8_t)label_id;
                    if(prediction_data_uses_prediction_order)
                        prediction_order_label_id_vec[storage_id]=(uint8_t)label_id;
                    if(label_codec_vec[label_id]==label_codec_e::constant)
                    {
                        reconstructed_data[storage_id]=label_min_data_vec[label_id];
                        continue;
                    }
                    bool has_rbf_weights=!rbf_fallback[prediction_index];
                    auto predict_spatial_value=[&](const vector<T_data>&data,const vector<uint8_t>*valid_ref_mask=nullptr)
                    {
                        typename prediction_structure_c<T_calc>::reference_range_c reference_range=prediction_structure.get_reference_range(prediction_index,rbf_reference_num,standard_reference_layout);
                        array_view_c<int> ref_ids(reference_range.num?ref_ids_vec.data()+reference_range.begin:nullptr,reference_range.num);
                        array_view_c<T_calc> ref_weights(reference_range.num?weights.data()+reference_range.begin:nullptr,reference_range.num);
                        return predict_value_with_labels_rbf(has_rbf_weights,ref_ids,ref_weights,data,label_id,valid_ref_mask);
                    };
                    if constexpr(try_tensor_value)
                        used_tensor_value=predict_tensor_value<fixed_value_mode>(storage_id,label_id,tensor_prediction);
                    predicted_value=tensor_prediction;
                    if(used_tensor_value)
                    {
                        if constexpr(use_spatial_residual)
                            predicted_value+=predict_spatial_value(current_slice_spatial_residual_data,&current_slice_spatial_residual_valid);
                    }
                    else
                        predicted_value=predict_spatial_value(reconstructed_data);
                }
                else
                {
                    typename prediction_structure_c<T_calc>::reference_range_c reference_range=prediction_structure.get_reference_range(prediction_index,rbf_reference_num,standard_reference_layout);
                    array_view_c<int> ref_ids(reference_range.num?ref_ids_vec.data()+reference_range.begin:nullptr,reference_range.num);
                    array_view_c<T_calc> ref_weights(reference_range.num?weights.data()+reference_range.begin:nullptr,reference_range.num);
                    bool has_rbf_weights=!rbf_fallback[prediction_index];
                    array<T_data,2> tensor_value_predictions{{0,0}};
                    array<uint8_t,2> used_tensor_value_predictions{{0,0}};
                    array<spatial_value_source_c<T_data>,2> spatial_value_sources;
                    for(uint32_t candidate_label_id=0;candidate_label_id<2;candidate_label_id++)
                    {
                        if(label_codec_vec[candidate_label_id]==label_codec_e::constant)
                            continue;
                        if constexpr(try_tensor_value)
                            used_tensor_value_predictions[candidate_label_id]=predict_tensor_value<fixed_value_mode>(storage_id,candidate_label_id,tensor_value_predictions[candidate_label_id]);
                        if(used_tensor_value_predictions[candidate_label_id])
                        {
                            if constexpr(use_spatial_residual)
                                spatial_value_sources[candidate_label_id]={&current_slice_spatial_residual_data,&current_slice_spatial_residual_valid};
                        }
                        else
                            spatial_value_sources[candidate_label_id].data=&reconstructed_data;
                    }
                    fused_spatial_prediction_c<T_data> spatial_prediction;
                    spatial_prediction=predict_fused_spatial_rbf(has_rbf_weights,ref_ids,ref_weights,true,spatial_value_sources);
                    predicted_label=spatial_prediction.label;
                    label_id=symbol==0?predicted_label:1-predicted_label;
                    label_id_vec[pred_id]=(uint8_t)label_id;
                    if(prediction_data_uses_prediction_order)
                        prediction_order_label_id_vec[storage_id]=(uint8_t)label_id;
                    used_tensor_value=used_tensor_value_predictions[label_id];
                    tensor_prediction=tensor_value_predictions[label_id];
                    predicted_value=tensor_prediction;
                    if(spatial_value_sources[label_id].data)
                    {
                        if(used_tensor_value_predictions[label_id])
                            predicted_value+=spatial_prediction.values[label_id];
                        else
                            predicted_value=spatial_prediction.values[label_id];
                    }
                }
                if(label_codec_vec[label_id]==label_codec_e::constant)
                {
                    reconstructed_data[storage_id]=label_min_data_vec[label_id];
                    continue;
                }
                if(quantized_error_indices[label_id]>=label_quantized_errors[label_id].size())
                    throw runtime_error("标签"+to_string(label_id)+"的量化索引不足");
                int32_t quantized_error=label_quantized_errors[label_id][quantized_error_indices[label_id]++];
                T_data point_abs_eb=label_abs_eb_vec[label_id]*eb_multipliers[prediction_index];
                if(quantized_error==numeric_limits<int32_t>::min())
                    reconstructed_data[storage_id]=read_binary<T_data>(unpredictable_value_cursor,unpredictable_value_end);
                else
                    reconstructed_data[storage_id]=predicted_value+(T_data)quantized_error*((T_data)2*point_abs_eb);
                store_tensor_residual<fixed_value_mode>(storage_id,used_tensor_value,tensor_prediction);
            }
            for(uint32_t label_id=0;label_id<state.label_num;label_id++)
                if(!counts_codes_by_labels&&quantized_error_indices[label_id]!=label_quantized_errors[label_id].size())
                    throw runtime_error("标签"+to_string(label_id)+"存在未使用的量化索引");
            if(unpredictable_value_cursor!=unpredictable_value_end)
                throw runtime_error("融合数值流存在未使用的不可预测值");
        };
        // 由标签预测错了的位置填出标签符号
        vector<uint8_t> label_symbols(state.structure_target_begins.back(),0);
        for(uint32_t position:state.label_error_positions)
            label_symbols[position]=1;
        prepare_spatial_residual_buffers();
        parallel_for_tasks((uint32_t)prediction_structure_vec.size(),thread_num,[&](uint32_t structure_index)
        {
            vector<uint64_t> quantized_error_indices(state.label_num,0);
            uint64_t target_begin=state.structure_target_begins[structure_index];
            array<array_view_c<int32_t>,2> label_quantized_errors;
            for(uint32_t label_id=0;label_id<state.label_num;label_id++)
                label_quantized_errors[label_id]=array_view_c<int32_t>(state.label_codes[label_id].get()+target_begin,state.label_code_counts[label_id][structure_index]);
            const unsigned char*unpredictable_value_cursor=state.structure_unpredictable_value_begin_vec[structure_index];
            // 码流为空的partition没有写码的个数，这里按标签用到几个就是几个
            bool counts_codes_by_labels=state.uses_rice&&
                state.rice_partition_byte_begins[structure_index]==state.rice_partition_byte_begins[structure_index+1];
            decompress_targets(counts_codes_by_labels,prediction_structure_vec[structure_index],
                label_symbols.data()+target_begin,label_quantized_errors,quantized_error_indices,
                unpredictable_value_cursor,state.structure_unpredictable_value_end_vec[structure_index]);
        });
        if(checks_cpu)
        {
            if(state.uses_rice&&uses_gpu_rice_codec(2))
                run_gpu_rice_reconstruction(state,true);
            else if(!state.uses_rice)
                run_gpu_reconstruction(2,state,true);
        }
        state.label_decode_time=seconds_since(stage_start_time);
        state.value_decode_time=0;
    }


    // 在GPU上按量化码重建，在GPU上放回点编号顺序，下载到current_decompressed_data，两种标签时标签下载到label_id_vec。
    // 后面的slice要用按预测顺序的结果时也下载它们。check模式下CPU已经重建过，这里逐位比较按预测顺序的重建值和标签，结果仍用CPU的
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::run_gpu_reconstruction(uint32_t label_num,decompression_file_state_c<T_data>&state,bool checks_cpu)
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            auto input_start_time=timing_now();
            uint32_t structure_num=prediction_structure_vec.size();
            gpu_value_reconstruction_input_c input;
            fill_gpu_codec_input(label_num,input);
            // 量化码解码时已经按各结构的预测顺序区间放好，标签符号由GPU按预测错了的位置填出，不可预测值按结构依次拼接
            if(state.structure_target_begins.back()!=point_num)
                throw runtime_error("GPU重建要求预测结构正好覆盖全部点");
            for(uint32_t label_id=0;label_id<label_num;label_id++)
            {
                input.label_codes[label_id]=state.label_codes[label_id].get();
                input.label_code_counts[label_id]=state.label_code_counts[label_id];
            }
            if(label_num==2)
            {
                input.label_error_positions=state.label_error_positions.data();
                input.label_error_num=state.label_error_positions.size();
            }
            input.unpredictable_offsets.assign(structure_num+1,0);
            for(uint32_t structure_index=0;structure_index<structure_num;structure_index++)
                input.unpredictable_offsets[structure_index+1]=input.unpredictable_offsets[structure_index]+(state.structure_unpredictable_value_end_vec[structure_index]-state.structure_unpredictable_value_begin_vec[structure_index])/sizeof(T_data);
            input.unpredictable_values.resize(input.unpredictable_offsets.back());
            for(uint32_t structure_index=0;structure_index<structure_num;structure_index++)
                memcpy(input.unpredictable_values.data()+input.unpredictable_offsets[structure_index],state.structure_unpredictable_value_begin_vec[structure_index],(input.unpredictable_offsets[structure_index+1]-input.unpredictable_offsets[structure_index])*sizeof(T_data));
            input.downloads_prediction_order=checks_cpu||value_slice_remaining_outdegree_vec[current_slice_index]>0||label_slice_remaining_outdegree_vec[current_slice_index]>0;
            double input_time=seconds_since(input_start_time);
            gpu_value_reconstruction_output_c output;
            gpu_preprocessor->reconstruct_values(input,output);
            if(checks_cpu)
            {
                uint64_t differ_num=0;
                for(uint64_t index=0;index<point_num;index++)
                    differ_num+=float_to_bits(output.prediction_order_values[index])!=float_to_bits(prediction_order_decompressed_data[index])||(label_num==2&&output.prediction_order_labels[index]!=prediction_order_label_id_vec[index]);
                printf("GPU reconstruction check: %llu of %llu values or labels differ from the CPU version\n",(unsigned long long)differ_num,(unsigned long long)point_num);
                if(differ_num>0)
                    throw runtime_error("GPU的重建结果和CPU版本不同");
            }
            else
                take_gpu_reconstruction_output(output,input.downloads_prediction_order);
            printf("GPU reconstruction time: input gathering (CPU) %f s, GPU memory allocation %f s, kernel %f s, restoring point order %f s\n",input_time,output.allocation_time,output.kernel_time,output.restore_time);
        }
#else
        throw runtime_error("这个版本编译时没有打开CUDA，不能在GPU上重建");
#endif
    }

    // 单标签时逐点解压，与compress_structure_values一一对应。
    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e value_mode>
    void param_c<T_coord,T_data>::decompress_values(decompression_file_state_c<T_data>&state)
    {
        constexpr bool use_spatial_residual=value_mode==slice_prediction_mode_e::extrapolation_spatial_residual||value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        // 只用空间预测、预处理在GPU上做过时，在GPU上重建。check模式下CPU也做一遍，逐位比较
        bool gpu_reconstruction=false;
        if constexpr(value_mode==slice_prediction_mode_e::independent)
            gpu_reconstruction=uses_gpu_spatial_codec(1);
        bool checks_cpu=gpu_reconstruction&&ordering_device=="check";
        if(state.rice_gpu_decode)
        {
            auto gpu_start_time=timing_now();
            run_gpu_rice_reconstruction(state,false);
            state.value_decode_time=seconds_since(gpu_start_time);
            return;
        }
        if(gpu_reconstruction&&!checks_cpu)
        {
            auto gpu_start_time=timing_now();
            run_gpu_reconstruction(1,state,false);
            state.value_decode_time=seconds_since(gpu_start_time);
            return;
        }
        // 常量的slice直接填，用不到预测结构。它可能在别的slice都在GPU上解压的field里，
        // 这时预测结构只在显存里，下载要一百多毫秒
        if(label_codec_vec[0]==label_codec_e::constant)
        {
            auto stage_start_time=timing_now();
            for(uint32_t structure_id=0;structure_id<prediction_structure_vec.size();structure_id++)
            {
                if(state.label_code_counts[0][structure_id]!=0)
                    throw runtime_error("常量标签的数值流不能包含量化索引");
                if(state.structure_unpredictable_value_begin_vec[structure_id]!=
                    state.structure_unpredictable_value_end_vec[structure_id])
                    throw runtime_error("常量标签的数值流不能包含不可预测值");
            }
            current_decompressed_data.resize(point_num);
            fill_in_parallel(current_decompressed_data,label_min_data_vec[0],thread_num);
            current_point_order_restored=true;
            if(prediction_data_uses_prediction_order&&value_slice_remaining_outdegree_vec[current_slice_index]>0)
                fill_constant_reconstruction();
            state.value_decode_time=seconds_since(stage_start_time);
            return;
        }
        download_prediction_structures_if_needed();
        vector<const unsigned char*>&structure_unpredictable_value_begin_vec=state.structure_unpredictable_value_begin_vec,&structure_unpredictable_value_end_vec=state.structure_unpredictable_value_end_vec;
        current_decompressed_data.resize(point_num);
        if(prediction_data_uses_prediction_order)
            prediction_order_decompressed_data.resize(point_num);
        vector<T_data>&reconstructed_data=prediction_data_uses_prediction_order?prediction_order_decompressed_data:current_decompressed_data;
        auto stage_start_time=timing_now();
        T_data base_abs_eb=label_abs_eb_vec[0];
        auto cross_slice_predictor=get_single_label_tensor_predictor<value_mode>();
        bool use_cross_slice_prediction=cross_slice_predictor.first;
        const auto&predict_cross_slice=cross_slice_predictor.second;
        prepare_spatial_residual_buffers();
        parallel_for_tasks((uint32_t)prediction_structure_vec.size(),thread_num,[&](uint32_t structure_index)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
            const vector<int>&target_ids=structure.target_ids;
            array_view_c<int32_t> quantized_error_vec(state.label_codes[0].get()+state.structure_target_begins[structure_index],state.label_code_counts[0][structure_index]);
            if(quantized_error_vec.size()!=target_ids.size())
                throw runtime_error("单标签数值流的量化索引数量与目标数量不一致");
            const unsigned char *unpredictable_value_cursor=structure_unpredictable_value_begin_vec[structure_index],*unpredictable_value_end=structure_unpredictable_value_end_vec[structure_index];
            // 跨slice预测是否可用对整个slice相同，因此生成可用和不可用两个循环版本，循环内不再判断。
            auto decompress_targets=[&](auto use_cross_slice_constant)
            {
                constexpr bool use_cross_slice=decltype(use_cross_slice_constant)::value;
                // GCC 11在CUDA构建里不接受内层lambda中由两个常量组成的if constexpr条件，所以先在这里算好
                constexpr bool tightens_eb=!use_cross_slice||use_spatial_residual,stores_residual=use_spatial_residual&&use_cross_slice;
                auto decompress_target=[&](uint32_t prediction_index,uint64_t ref_begin,uint32_t ref_num) __attribute__((always_inline))
                {
                    uint32_t storage_id=structure.get_storage_id(prediction_index,target_ids[prediction_index],prediction_data_uses_prediction_order);
                    T_data cross_slice_prediction=0,prediction;
                    if constexpr(use_cross_slice)
                    {
                        cross_slice_prediction=predict_cross_slice(storage_id);
                        prediction=cross_slice_prediction;
                        if constexpr(use_spatial_residual)
                            prediction+=predict_value_single_label(ref_begin,ref_num,structure.reference_ids,structure.prediction_weights,current_slice_spatial_residual_data);
                    }
                    else
                        prediction=predict_value_single_label(ref_begin,ref_num,structure.reference_ids,structure.prediction_weights,reconstructed_data);
                    int32_t quantized_error=quantized_error_vec[prediction_index];
                    // 和compress_structure_values相同：只用跨slice预测、不加slice内残差的slice不收紧误差界
                    T_data point_abs_eb=base_abs_eb;
                    if constexpr(tightens_eb)
                        point_abs_eb*=(*structure.eb_multiplier)[prediction_index];
                    if(quantized_error==numeric_limits<int32_t>::min())
                        reconstructed_data[storage_id]=read_binary<T_data>(unpredictable_value_cursor,unpredictable_value_end);
                    else
                        reconstructed_data[storage_id]=prediction+(T_data)quantized_error*((T_data)2*point_abs_eb);
                    if constexpr(stores_residual)
                        current_slice_spatial_residual_data[storage_id]=reconstructed_data[storage_id]-cross_slice_prediction;
                };
                // 与compress_structure_values相同，标准参考布局时第二个循环直接递推参考区间。
                uint32_t target_num=(uint32_t)target_ids.size(),general_target_num=structure.uses_standard_reference_layout(rbf_reference_num)?min<uint32_t>(rbf_reference_num,target_num):target_num;
                for(uint32_t prediction_index=0;prediction_index<general_target_num;prediction_index++)
                {
                    typename prediction_structure_c<T_calc>::reference_range_c reference_range=structure.get_reference_range(prediction_index,rbf_reference_num,false);
                    decompress_target(prediction_index,reference_range.begin,reference_range.num);
                }
                uint64_t ref_begin=(uint64_t)rbf_reference_num*(rbf_reference_num-1)/2;
                for(uint32_t prediction_index=general_target_num;prediction_index<target_num;prediction_index++,ref_begin+=rbf_reference_num)
                    decompress_target(prediction_index,ref_begin,rbf_reference_num);
            };
            if(use_cross_slice_prediction)
                decompress_targets(true_type());
            else
                decompress_targets(false_type());
            if(unpredictable_value_cursor!=unpredictable_value_end)
                throw runtime_error("单标签数值流存在未使用的不可预测值");
        });
        if(checks_cpu)
        {
            if(state.uses_rice&&uses_gpu_rice_codec(1))
                run_gpu_rice_reconstruction(state,true);
            else if(!state.uses_rice)
                run_gpu_reconstruction(1,state,true);
        }
        state.value_decode_time=seconds_since(stage_start_time);
    }

    // 收下GPU的解压结果：按点编号的重建值和标签，后面的slice要参考时还有按预测顺序的
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::take_gpu_reconstruction_output(gpu_value_reconstruction_output_c&output,
        bool downloads_prediction_order)
    {
        if constexpr(is_same_v<T_data,float>)
        {
            // 单标签时GPU不给标签，换成空的，免得留着上一个slice或上一个field的标签
            current_decompressed_data.swap(output.point_order_values);
            label_id_vec.swap(output.point_order_labels);
            if(downloads_prediction_order)
            {
                prediction_order_decompressed_data.swap(output.prediction_order_values);
                prediction_order_label_id_vec.swap(output.prediction_order_labels);
            }
            else
            {
                // 没下载时清空，免得把上一个slice的数据当成这个slice的留给后面的slice
                vector<T_data>().swap(prediction_order_decompressed_data);
                vector<uint8_t>().swap(prediction_order_label_id_vec);
            }
            current_point_order_restored=true;
        }
    }

    // Rice码流能在GPU上解压时，一批slice放进同一个kernel，见s1_decompress.cpp
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::uses_gpu_decompression_batches() const
    {
#ifdef UNSZ_CUDA
        return is_same_v<T_data,float>&&gpu_preprocessor&&gpu_preprocessor->supports_rice_codec()&&
            ordering_device!="check";
#else
        return false;
#endif
    }

    // 准备当前slice（压缩文件在current_compressed_bytes里）：码流能在GPU上解压时把输入加进这一批，返回true；不能时返回false，按原来的路径解压
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    bool param_c<T_coord,T_data>::stage_gpu_decompression_batch_slice(gpu_decompression_batch_c&batch)
    {
        if constexpr(is_same_v<T_data,float>)
        {
            auto stage_start_time=timing_now();
            decompression_file_state_c<T_data> state;
            decode_current_file_header<two_labels,value_mode,label_mode>(state);
            if(!state.rice_gpu_decode)
                return false;
            batch.inputs.emplace_back();
            gpu_rice_decompression_input_c&input=batch.inputs.back();
            fill_gpu_codec_input(state.label_num,input,false);
            fill_gpu_cross_slice_input(input);
            input.table_bytes=state.rice_table_bytes;
            input.table_byte_num=state.rice_table_byte_num;
            input.bytes=state.rice_bytes;
            input.byte_num=state.rice_byte_num;
            // 参考slice留在显存里，按预测顺序的重建值不用下载
            input.downloads_prediction_order=false;
            // 码流指向压缩文件的缓冲区，移走vector时缓冲区不动
            batch.compressed_bytes.push_back(move(current_compressed_bytes));
            batch.slice_indices.push_back(current_slice_index);
            batch.point_num+=point_num;
            batch.stage_times.push_back(seconds_since(stage_start_time));
            gpu_batch_slice_set.insert(current_slice_index);
            return true;
        }
        return false;
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::stage_gpu_decompression_batch_slice_by_mode(gpu_decompression_batch_c&batch)
    {
        check_decompression_labels();
        bool staged=false;
        dispatch_prediction_framework(get_prediction_framework((uint32_t)label_config_vec.size()),[&](auto two_labels,auto value_mode,auto label_mode)
        {
            staged=this->template stage_gpu_decompression_batch_slice<decltype(two_labels)::value,decltype(value_mode)::value,decltype(label_mode)::value>(batch);
        });
        return staged;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::run_gpu_decompression_batch(gpu_decompression_batch_c&batch)
    {
#ifdef UNSZ_CUDA
        vector<const gpu_rice_decompression_input_c*> inputs;
        vector<gpu_value_reconstruction_output_c*> outputs;
        batch.outputs.assign(batch.inputs.size(),{});
        keep_slices_for_later_batches(batch.slice_indices,batch.inputs);
        gpu_preprocessor->hold_column_slices(batch.inputs);
        for(uint32_t position=0;position<batch.inputs.size();position++)
        {
            inputs.push_back(&batch.inputs[position]);
            outputs.push_back(&batch.outputs[position]);
        }
        gpu_preprocessor->rice_decompress_batch(inputs,outputs);
        printf("GPU Rice decompression time: GPU memory allocation %f s, kernel %f s, %u slices in one kernel\n",batch.outputs[0].allocation_time,batch.outputs[0].kernel_time,(uint32_t)inputs.size());
#else
        throw runtime_error("这个版本不能在GPU上做Rice解压");
#endif
    }

    // 一批解压完以后逐个slice收尾：重新读这个slice的文件头（恢复各标签的统计），收下GPU的结果
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    void param_c<T_coord,T_data>::finish_gpu_decompression_batch_slice(gpu_decompression_batch_c&batch,uint32_t position)
    {
        current_compressed_bytes.swap(batch.compressed_bytes[position]);
        decompression_file_state_c<T_data> state;
        state.only_header=true;
        decode_current_file_header<two_labels,value_mode,label_mode>(state);
        take_gpu_reconstruction_output(batch.outputs[position],batch.inputs[position].downloads_prediction_order);
        current_decompression_diagnostics.stream_decode_time=state.stream_decode_time;
        current_decompression_diagnostics.label_decode_time=0;
        current_decompression_diagnostics.value_decode_time=0;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::finish_gpu_decompression_batch_slice_by_mode(gpu_decompression_batch_c&batch,uint32_t position)
    {
        dispatch_prediction_framework(get_prediction_framework((uint32_t)label_config_vec.size()),[&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template finish_gpu_decompression_batch_slice<decltype(two_labels)::value,decltype(value_mode)::value,decltype(label_mode)::value>(batch,position);
        });
    }

    // 在GPU上用一个kernel解码Rice码流并重建，直接按点编号写出。check模式下和CPU的重建值逐位比较
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::run_gpu_rice_reconstruction(decompression_file_state_c<T_data>&state,bool checks_cpu)
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            uint32_t label_num=state.label_num;
            gpu_rice_decompression_input_c input;
            fill_gpu_codec_input(label_num,input,false);
            fill_gpu_cross_slice_input(input);
            input.table_bytes=state.rice_table_bytes;
            input.table_byte_num=state.rice_table_byte_num;
            input.bytes=state.rice_bytes;
            input.byte_num=state.rice_byte_num;
            input.downloads_prediction_order=checks_cpu||value_slice_remaining_outdegree_vec[current_slice_index]>0||label_slice_remaining_outdegree_vec[current_slice_index]>0;
            gpu_value_reconstruction_output_c output;
            // 上一个slice或上一个field的重建值和标签已经用完，内存交给这次的下载接着用，免得在计时里释放、再申请
            if(!checks_cpu)
            {
                output.point_order_values.swap(current_decompressed_data);
                if(label_num==2)
                    output.point_order_labels.swap(label_id_vec);
                if(input.downloads_prediction_order)
                {
                    output.prediction_order_values.swap(prediction_order_decompressed_data);
                    if(label_num==2)
                        output.prediction_order_labels.swap(prediction_order_label_id_vec);
                }
            }
            gpu_preprocessor->rice_decompress(input,output);
            if(!checks_cpu)
                take_gpu_reconstruction_output(output,input.downloads_prediction_order);
            else
            {
                uint64_t differ_num=0;
                for(uint64_t index=0;index<point_num;index++)
                    differ_num+=float_to_bits(output.prediction_order_values[index])!=float_to_bits(prediction_order_decompressed_data[index])||(label_num==2&&output.prediction_order_labels[index]!=prediction_order_label_id_vec[index]);
                printf("GPU Rice reconstruction check: %llu of %llu values differ from the CPU version\n",(unsigned long long)differ_num,(unsigned long long)point_num);
                if(differ_num>0)
                    throw runtime_error("GPU的Rice重建结果和CPU版本不同");
            }
            printf("GPU Rice decompression time: GPU memory allocation %f s, kernel %f s\n",output.allocation_time,output.kernel_time);
            return;
        }
#endif
        throw runtime_error("这个版本不能在GPU上做Rice解压");
    }
}
