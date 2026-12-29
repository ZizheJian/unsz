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
            this->template decompress_current_file<two_labels,value_mode,label_mode>();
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

    // 统计误差要按点编号的标签。在CPU上解压时只有按预测顺序的，在这里换过去，不计时
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::restore_label_point_order()
    {
        if(label_point_num_vec.size()<2||!label_id_vec.empty())
            return;
        label_id_vec.resize(point_num);
#pragma omp parallel for schedule(static) num_threads(thread_num)
        for(int64_t point_id=0;point_id<(int64_t)point_num;point_id++)
            label_id_vec[point_id]=prediction_order_label_id_vec[original_to_prediction_order[point_id]];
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
        decompress_current_slice(state);
        for(uint32_t label_id=0;label_id<state.label_codes.size();label_id++)
            code_buffers.buffers[label_id]=move(state.label_codes[label_id]);
        current_decompression_diagnostics.stream_decode_time=state.stream_decode_time;
        current_decompression_diagnostics.label_decode_time=state.label_decode_time;
        current_decompression_diagnostics.value_decode_time=state.value_decode_time;
    }

    // 准备当前slice（压缩文件在current_compressed_bytes里）：能在CPU上成批解压时加进这一批，返回true。
    // 常量的slice不放进来
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    bool param_c<T_coord,T_data>::stage_decompression_slice(slice_batch_c<T_data,T_calc>&batch)
    {
        auto stage_start_time=timing_now();
        decompression_file_state_c<T_data> state;
        decode_current_file_header<two_labels,value_mode,label_mode>(state);
        if(!two_labels&&label_codec_vec[0]==label_codec_e::constant)
            return false;
        batch.slices.emplace_back();
        batch_slice_c<T_data,T_calc>&slice=batch.slices.back();
        prepare_batch_slice(batch);
        slice.decoded=move(state);
        // decoded里的指针指向压缩文件的缓冲区，移走vector时缓冲区不动
        slice.compressed_bytes.swap(current_compressed_bytes);
        batch_slice_set.insert(current_slice_index);
        slice.stage_time=seconds_since(stage_start_time);
        return true;
    }

    // 一批在CPU上解压完以后，收下其中一个slice的结果，重新读它的文件头，恢复各标签的统计
    template<typename T_coord,typename T_data>
    template<bool two_labels,slice_prediction_mode_e value_mode,slice_prediction_mode_e label_mode>
    void param_c<T_coord,T_data>::finish_decompression_slice(batch_slice_c<T_data,T_calc>&slice)
    {
        current_compressed_bytes.swap(slice.compressed_bytes);
        decompression_file_state_c<T_data> state;
        state.only_header=true;
        decode_current_file_header<two_labels,value_mode,label_mode>(state);
        take_batch_slice<false>(slice);
        for(uint32_t label_id=0;label_id<slice.decoded.label_codes.size();label_id++)
            code_buffers.buffers[label_id]=move(slice.decoded.label_codes[label_id]);
        current_decompression_diagnostics.stream_decode_time=slice.stage_time;
        current_decompression_diagnostics.label_decode_time=0;
        current_decompression_diagnostics.value_decode_time=0;
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::stage_decompression_slice_by_mode(slice_batch_c<T_data,T_calc>&batch)
    {
        check_decompression_labels();
        bool staged=false;
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            staged=this->template stage_decompression_slice<two_labels,value_mode,label_mode>(batch);
        });
        return staged;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::finish_decompression_slice_by_mode(batch_slice_c<T_data,T_calc>&slice)
    {
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template finish_decompression_slice<two_labels,value_mode,label_mode>(slice);
        });
    }

    // 不成批地解压当前slice：check模式，在GPU上重建、不用GPU上的Rice解码，或者这个slice是常量
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::decompress_current_slice(decompression_file_state_c<T_data>&state)
    {
        auto stage_start_time=timing_now();
        uint32_t label_num=state.label_num;
        double&reconstruction_time=label_num==2?state.label_decode_time:state.value_decode_time;
        // 数值和标签都只用空间预测、预处理在GPU上做过时，在GPU上重建。check模式下CPU也做一遍，逐位比较
        const prediction_framework_c&framework=current_prediction_framework;
        bool gpu_reconstruction=framework.value_mode==slice_prediction_mode_e::independent&&
            (label_num==1||framework.label_mode==slice_prediction_mode_e::independent)&&
            uses_gpu_spatial_codec(label_num);
        bool checks_cpu=gpu_reconstruction&&ordering_device=="check";
        if(state.rice_gpu_decode)
            run_gpu_rice_reconstruction(state,false);
        else if(gpu_reconstruction&&!checks_cpu)
            run_gpu_reconstruction(label_num,state,false);
        else if(label_num==1&&label_codec_vec[0]==label_codec_e::constant)
        {
            // 常量的slice直接填，用不到预测结构。它可能在别的slice都在GPU上解压的field里，
            // 这时预测结构只在显存里，下载要一百多毫秒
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
        }
        else
        {
            download_prediction_structures_if_needed();
            slice_batch_c<T_data,T_calc> batch;
            batch.slices.resize(1);
            batch_slice_c<T_data,T_calc>&slice=batch.slices[0];
            prepare_batch_slice(batch);
            slice.keeps_reconstruction=true;
            slice.decoded=move(state);
            run_slice_batch<false>(batch);
            take_batch_slice<false>(slice);
            state=move(slice.decoded);
            if(checks_cpu&&state.uses_rice&&uses_gpu_rice_codec(label_num))
                run_gpu_rice_reconstruction(state,true);
            else if(checks_cpu&&!state.uses_rice)
                run_gpu_reconstruction(label_num,state,true);
        }
        reconstruction_time=seconds_since(stage_start_time);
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
            batch_slice_set.insert(current_slice_index);
            return true;
        }
        return false;
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::stage_gpu_decompression_batch_slice_by_mode(gpu_decompression_batch_c&batch)
    {
        check_decompression_labels();
        bool staged=false;
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            staged=this->template stage_gpu_decompression_batch_slice<two_labels,value_mode,label_mode>(batch);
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
        vector<uint8_t> is_referenced_later=find_slices_referenced_later(batch.slice_indices);
        for(uint32_t position=0;position<batch.inputs.size();position++)
            if(!is_referenced_later[position])
                batch.inputs[position].keep_slice=-1;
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
        dispatch_current_framework([&](auto two_labels,auto value_mode,auto label_mode)
        {
            this->template finish_gpu_decompression_batch_slice<two_labels,value_mode,label_mode>(batch,position);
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
