#pragma once

namespace unsz
{
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_reference_slices()
    {
        uint32_t slice_num=(uint32_t)slice_vec.size();
        value_reference_slices_vec.assign(slice_num,{});
        label_reference_slices_vec.assign(slice_num,{});
        value_slice_remaining_outdegree_vec.assign(slice_num,0);
        label_slice_remaining_outdegree_vec.assign(slice_num,0);
        reconstructed_slice_data_vec.assign(slice_num,{});
        reconstructed_slice_label_id_vec.assign(slice_num,{});
        previous_slice_value_source=nullptr;
        previous_slice_value_label_source=nullptr;
        previous_slice_label_source=nullptr;
        // DAG里的slice按网格编号，这里换成处理顺序里的下标。只有一种标签时没有标签码流，标签不用参考slice
        const vector<uint32_t>&processing_order=current_slice_dag.processing_order;
        vector<int32_t> order_index_of(slice_num,-1);
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
        {
            order_index_of[processing_order[slice_index]]=(int32_t)slice_index;
            reference_slices_c&dependency=value_reference_slices_vec[slice_index];
            dependency=current_slice_dag.dependencies[processing_order[slice_index]];
            for(uint32_t source_index=0;source_index<dependency.source_num;source_index++)
            {
                int32_t&source=dependency.source_indices[source_index];
                source=order_index_of[(uint32_t)source];
            }
        }
        if(label_config_vec.size()>1)
            label_reference_slices_vec=value_reference_slices_vec;
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
        {
            reference_slices_c&value_dependency=value_reference_slices_vec[slice_index];
            reference_slices_c&label_dependency=label_reference_slices_vec[slice_index];
            for(uint32_t source_index=0;source_index<value_dependency.source_num;source_index++)
            {
                uint32_t source_slice_index=(uint32_t)value_dependency.source_indices[source_index];
                value_slice_remaining_outdegree_vec[source_slice_index]++;
                if(label_config_vec.size()>1)
                    label_slice_remaining_outdegree_vec[source_slice_index]++;
            }
            for(uint32_t source_index=0;source_index<label_dependency.source_num;source_index++)
                label_slice_remaining_outdegree_vec[(uint32_t)label_dependency.source_indices[source_index]]++;
        }
    }

    // CPU上处理slice的顺序，返回它们在文件里的下标。文件里按跨slice DAG的层排，照这个顺序做，要留着半个field的slice给后面参考。
    // 这里依次处理网格里的每个slice，处理前先把它的参考slice做完，用完的参考slice很快就能释放。
    // 网格可以先沿第0轴走，也可以先沿第1轴走，选同时留着的参考slice少的
    template<typename T_coord,typename T_data>
    vector<uint32_t> param_c<T_coord,T_data>::slice_order_with_few_references() const
    {
        uint32_t slice_num=(uint32_t)slice_vec.size(),axis1_length=max(1u,current_tensor_shape[1]);
        vector<uint32_t> best_order;
        uint32_t best_kept_num=UINT32_MAX;
        for(uint32_t first_axis=0;first_axis<2;first_axis++)
        {
            vector<pair<uint64_t,uint32_t>> targets(slice_num);
            for(uint32_t index=0;index<slice_num;index++)
            {
                uint64_t axis0_index=slice_vec[index]/axis1_length,axis1_index=slice_vec[index]%axis1_length;
                targets[index]={first_axis==0?axis1_index<<32|axis0_index:axis0_index<<32|axis1_index,index};
            }
            sort(targets.begin(),targets.end());
            vector<uint32_t> order,remaining=value_slice_remaining_outdegree_vec;
            vector<uint8_t> done(slice_num,0);
            uint32_t kept_num=0,largest_kept_num=0;
            function<void(uint32_t)> process=[&](uint32_t index)
            {
                if(done[index])
                    return;
                const reference_slices_c&dependency=value_reference_slices_vec[index];
                for(uint32_t source=0;source<dependency.source_num;source++)
                    process((uint32_t)dependency.source_indices[source]);
                done[index]=1;
                order.push_back(index);
                kept_num+=remaining[index]>0;
                largest_kept_num=max(largest_kept_num,kept_num);
                for(uint32_t source=0;source<dependency.source_num;source++)
                    kept_num-=--remaining[(uint32_t)dependency.source_indices[source]]==0;
            };
            for(const auto&target:targets)
                process(target.second);
            if(largest_kept_num<best_kept_num)
            {
                best_kept_num=largest_kept_num;
                best_order.swap(order);
            }
        }
        return best_order;
    }

    // 参考关系定下来、GPU上的预处理也做完以后，把要为后面的批留着的参考slice的显存一次申请好
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::reserve_gpu_reference_slices(bool for_decompression)
    {
#ifdef UNSZ_CUDA
        if(gpu_preprocessor)
            gpu_preprocessor->reserve_reference_slices(maximum_kept_slice_num(for_decompression),
                label_config_vec.size()>1);
#endif
    }

    // GPU上分批压缩或解压时，最多同时要为后面的批留着几个参考slice
    template<typename T_coord,typename T_data>
    uint32_t param_c<T_coord,T_data>::maximum_kept_slice_num(bool for_decompression) const
    {
        uint32_t slice_num=(uint32_t)slice_vec.size(),batch_slice_num=gpu_batch_slice_num();
        vector<uint32_t> last_batch(slice_num,0);//各slice最后一次被参考是在第几批
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
            for(const reference_slices_c*dependency:{&value_reference_slices_vec[slice_index],
                &label_reference_slices_vec[slice_index]})
                for(uint32_t index=0;index<dependency->source_num;index++)
                    last_batch[(uint32_t)dependency->source_indices[index]]=slice_index/batch_slice_num;
        // 数据按列放时，解压出来的slice还要留到同一个时间的各层都解完
        if(for_decompression&&gpu_data_layout=="columns"&&current_tensor_shape[1]>1)
        {
            vector<uint32_t> finish_batch(current_tensor_shape[0],0);
            for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
                finish_batch[slice_vec[slice_index]/current_tensor_shape[1]]=slice_index/batch_slice_num;
            for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
                last_batch[slice_index]=max(last_batch[slice_index],
                    finish_batch[slice_vec[slice_index]/current_tensor_shape[1]]);
        }
        // 从自己那一批留到最后一次用到它的那一批，每一批里留着的个数用差分累加
        vector<int64_t> changes(slice_num/batch_slice_num+2,0);
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
            if(last_batch[slice_index]>slice_index/batch_slice_num)
            {
                changes[slice_index/batch_slice_num]++;
                changes[last_batch[slice_index]+1]--;
            }
        partial_sum(changes.begin(),changes.end(),changes.begin());
        return (uint32_t)*max_element(changes.begin(),changes.end());
    }

    // 参考slice留在显存里（GPU上一批压缩或解压时不下载到CPU）
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::reference_slice_on_gpu(uint32_t slice_index) const
    {
#ifdef UNSZ_CUDA
        return gpu_preprocessor&&gpu_preprocessor->rice_has_reconstruction(slice_index);
#else
        return false;
#endif
    }

    // 一批slice放进同一个kernel时，只有这一批以外还有slice要参考的，才把重建值另外留在显存里
    template<typename T_coord,typename T_data>
    template<typename T_input>
    void param_c<T_coord,T_data>::keep_slices_for_later_batches(const vector<uint32_t>&slice_indices,
        vector<T_input>&inputs) const
    {
        vector<uint32_t> value_num(slice_vec.size(),0),label_num(slice_vec.size(),0);//各slice在这一批里被参考几次
        for(uint32_t slice_index:slice_indices)
        {
            const reference_slices_c&value_dependency=value_reference_slices_vec[slice_index];
            const reference_slices_c&label_dependency=label_reference_slices_vec[slice_index];
            for(uint32_t index=0;index<value_dependency.source_num;index++)
            {
                value_num[value_dependency.source_indices[index]]++;
                label_num[value_dependency.source_indices[index]]+=label_config_vec.size()>1;
            }
            for(uint32_t index=0;index<label_dependency.source_num;index++)
                label_num[label_dependency.source_indices[index]]++;
        }
        for(uint32_t position=0;position<slice_indices.size();position++)
        {
            uint32_t slice_index=slice_indices[position];
            if(value_slice_remaining_outdegree_vec[slice_index]==value_num[slice_index]&&
                label_slice_remaining_outdegree_vec[slice_index]==label_num[slice_index])
                inputs[position].keep_slice=-1;
        }
    }

    // 当前slice要在CPU上（或者逐slice地）压缩、解压时，只留在显存里的参考slice先下载到CPU
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::ensure_reference_slices_on_cpu()
    {
#ifdef UNSZ_CUDA
        if constexpr(is_same_v<T_data,float>)
        {
            if(!gpu_preprocessor)
                return;
            auto download=[&](const reference_slices_c&dependency)
            {
                for(uint32_t source_index=0;source_index<dependency.source_num;source_index++)
                {
                    uint32_t slice_index=(uint32_t)dependency.source_indices[source_index];
                    bool needs_values=reconstructed_slice_data_vec[slice_index].size()!=point_num;
                    bool needs_labels=label_config_vec.size()>1&&reconstructed_slice_label_id_vec[slice_index].size()!=point_num;
                    if(!needs_values&&!needs_labels)
                        continue;
                    vector<float> values;
                    vector<uint8_t> labels;
                    if(!gpu_preprocessor->rice_download_reconstruction(slice_index,values,labels))
                        continue;
                    if(needs_values&&values.size()==point_num)
                        reconstructed_slice_data_vec[slice_index].swap(values);
                    if(needs_labels&&labels.size()==point_num)
                        reconstructed_slice_label_id_vec[slice_index].swap(labels);
                }
            };
            download(value_reference_slices_vec[current_slice_index]);
            download(label_reference_slices_vec[current_slice_index]);
        }
#endif
    }

    // CPU上逐点压缩或解压、跨slice预测加残差补偿时用的残差和“有残差”标志。GPU上做的slice不用，所以只在CPU的路径里准备
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_spatial_residual_buffers()
    {
        slice_prediction_mode_e mode=current_prediction_framework.value_mode;
        if(mode==slice_prediction_mode_e::extrapolation_spatial_residual||mode==slice_prediction_mode_e::interpolation_spatial_residual)
        {
            current_slice_spatial_residual_data.resize(point_num);
            current_slice_spatial_residual_valid.assign(point_num,0);
        }
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_tensor_prediction()
    {
        previous_slice_value_source=nullptr;
        previous_slice_value_label_source=nullptr;
        previous_slice_label_source=nullptr;
        previous_slice_value_available=false;
        previous_slice_label_available=false;
        tensor_value_interpolation_available=false;
        tensor_label_interpolation_available=false;
        tensor_weights={{0,0}};
        const prediction_framework_c&framework=current_prediction_framework;
        const reference_slices_c&value_dependency=value_reference_slices_vec[current_slice_index];
        const reference_slices_c&label_dependency=label_reference_slices_vec[current_slice_index];
        // 参考slice的重建值和标签已经在CPU上，或者和这个slice在GPU上的同一批里（GPU上直接读）
        // 参考slice的重建值和标签已经在CPU上，或者留在显存里、或者和这个slice在GPU上的同一批里（GPU上直接读）
        auto values_ready=[&](uint32_t index){return reconstructed_slice_data_vec[index].size()==point_num||gpu_batch_slice_set.count(index)>0||reference_slice_on_gpu(index);};
        auto labels_ready=[&](uint32_t index){return reconstructed_slice_label_id_vec[index].size()==point_num||gpu_batch_slice_set.count(index)>0||reference_slice_on_gpu(index);};
        if((framework.value_mode==slice_prediction_mode_e::extrapolation||framework.value_mode==slice_prediction_mode_e::extrapolation_spatial_residual)&&value_dependency.source_num==1)
        {
            uint32_t source_index=(uint32_t)value_dependency.source_indices[0];
            previous_slice_value_source=&reconstructed_slice_data_vec[source_index];
            previous_slice_value_available=values_ready(source_index);
            if(label_config_vec.size()>1)
            {
                previous_slice_value_label_source=&reconstructed_slice_label_id_vec[source_index];
                previous_slice_value_available&=labels_ready(source_index);
            }
        }
        if(framework.label_mode==slice_prediction_mode_e::extrapolation&&label_dependency.source_num==1)
        {
            uint32_t source_index=(uint32_t)label_dependency.source_indices[0];
            previous_slice_label_source=&reconstructed_slice_label_id_vec[source_index];
            previous_slice_label_available=labels_ready(source_index);
        }
        if((framework.value_mode==slice_prediction_mode_e::interpolation||framework.value_mode==slice_prediction_mode_e::interpolation_spatial_residual)&&value_dependency.source_num==2)
        {
            uint32_t left_source=(uint32_t)value_dependency.source_indices[0],right_source=(uint32_t)value_dependency.source_indices[1];
            tensor_value_interpolation_available=values_ready(left_source)&&values_ready(right_source);
            if(label_config_vec.size()>1)
                tensor_value_interpolation_available&=labels_ready(left_source)&&labels_ready(right_source);
            tensor_weights[0]=(T_calc)value_dependency.source_weights[0];
            tensor_weights[1]=(T_calc)value_dependency.source_weights[1];
        }
        if(framework.label_mode==slice_prediction_mode_e::label_interpolation_spatial_residual&&label_dependency.source_num==2)
        {
            uint32_t left_source=(uint32_t)label_dependency.source_indices[0],right_source=(uint32_t)label_dependency.source_indices[1];
            tensor_label_interpolation_available=labels_ready(left_source)&&labels_ready(right_source);
        }
    }

    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e label_mode>
    bool param_c<T_coord,T_data>::predict_tensor_label(uint32_t storage_id,uint32_t label_channel_id,uint32_t&prediction)
    {
        auto get_binary_label=[label_channel_id,storage_id](const vector<uint8_t>&label_ids)
        {
            return label_ids[storage_id]==label_channel_id?0U:1U;
        };
        if constexpr(label_mode==slice_prediction_mode_e::label_interpolation_spatial_residual)
        {
            if(!tensor_label_interpolation_available)
                return false;
            const reference_slices_c&dependency=label_reference_slices_vec[current_slice_index];
            const vector<uint8_t>&left_label_ids=reconstructed_slice_label_id_vec[(uint32_t)dependency.source_indices[0]],&right_label_ids=reconstructed_slice_label_id_vec[(uint32_t)dependency.source_indices[1]];
            uint32_t left_label=get_binary_label(left_label_ids),right_label=get_binary_label(right_label_ids);
            if(left_label!=right_label)
                return false;
            prediction=left_label;
            return true;
        }
        if(!previous_slice_label_available)
            return false;
        if constexpr(label_mode==slice_prediction_mode_e::extrapolation)
        {
            prediction=get_binary_label(*previous_slice_label_source);
            return true;
        }
        return false;
    }

    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e value_mode>
    bool param_c<T_coord,T_data>::predict_tensor_value(uint32_t storage_id,uint32_t label_id,T_data&prediction)
    {
        if constexpr(value_mode==slice_prediction_mode_e::extrapolation||value_mode==slice_prediction_mode_e::extrapolation_spatial_residual)
        {
            if(!previous_slice_value_available)
                return false;
            if(label_config_vec.size()>1&&(*previous_slice_value_label_source)[storage_id]!=label_id)
                return false;
            prediction=(*previous_slice_value_source)[storage_id];
            return true;
        }
        if constexpr(value_mode==slice_prediction_mode_e::interpolation||value_mode==slice_prediction_mode_e::interpolation_spatial_residual)
        {
            if(!tensor_value_interpolation_available)
                return false;
            const reference_slices_c&dependency=value_reference_slices_vec[current_slice_index];
            uint32_t left_source=(uint32_t)dependency.source_indices[0],right_source=(uint32_t)dependency.source_indices[1];
            const vector<T_data>&left_data=reconstructed_slice_data_vec[left_source],&right_data=reconstructed_slice_data_vec[right_source];
            if(label_config_vec.size()>1)
            {
                const vector<uint8_t>&left_label_ids=reconstructed_slice_label_id_vec[left_source],&right_label_ids=reconstructed_slice_label_id_vec[right_source];
                if(left_label_ids[storage_id]!=label_id||right_label_ids[storage_id]!=label_id)
                    return false;
            }
            prediction=(T_data)(tensor_weights[0]*(T_calc)left_data[storage_id]+tensor_weights[1]*(T_calc)right_data[storage_id]);
            return true;
        }
        return false;
    }

    // 单标签时跨slice预测对整个slice要么都可用、要么都不可用。返回是否可用，以及按存放位置计算跨slice预测值的函数。
    // 算式与predict_tensor_value相同，只是把参考slice的查找移到逐点循环之外。
    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e value_mode>
    auto param_c<T_coord,T_data>::get_single_label_tensor_predictor() const
    {
        constexpr bool interpolation=value_mode==slice_prediction_mode_e::interpolation||value_mode==slice_prediction_mode_e::interpolation_spatial_residual;
        constexpr bool extrapolation=value_mode==slice_prediction_mode_e::extrapolation||value_mode==slice_prediction_mode_e::extrapolation_spatial_residual;
        bool available=false;
        const vector<T_data>*left_data=nullptr,*right_data=nullptr;
        if constexpr(extrapolation)
        {
            available=previous_slice_value_available;
            left_data=previous_slice_value_source;
        }
        else if constexpr(interpolation)
        {
            available=tensor_value_interpolation_available;
            if(available)
            {
                const reference_slices_c&dependency=value_reference_slices_vec[current_slice_index];
                left_data=&reconstructed_slice_data_vec[(uint32_t)dependency.source_indices[0]];
                right_data=&reconstructed_slice_data_vec[(uint32_t)dependency.source_indices[1]];
            }
        }
        array<T_calc,2> weights=tensor_weights;
        auto predict=[left_data,right_data,weights](uint32_t storage_id)->T_data
        {
            if constexpr(interpolation)
                return (T_data)(weights[0]*(T_calc)(*left_data)[storage_id]+weights[1]*(T_calc)(*right_data)[storage_id]);
            else if constexpr(extrapolation)
                return (*left_data)[storage_id];
            else
                return 0;
        };
        return pair<bool,decltype(predict)>(available,predict);
    }

    template<typename T_coord,typename T_data>
    template<slice_prediction_mode_e value_mode>
    void param_c<T_coord,T_data>::store_tensor_residual(uint32_t storage_id,bool used_tensor_prediction,T_data tensor_prediction)
    {
        if constexpr(value_mode!=slice_prediction_mode_e::extrapolation_spatial_residual&&value_mode!=slice_prediction_mode_e::interpolation_spatial_residual)
            return;
        if(used_tensor_prediction)
        {
            const vector<T_data>&reconstructed_data=prediction_data_uses_prediction_order?prediction_order_decompressed_data:current_decompressed_data;
            current_slice_spatial_residual_data[storage_id]=reconstructed_data[storage_id]-tensor_prediction;
            current_slice_spatial_residual_valid[storage_id]=1;
        }
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::update_tensor_prediction_state()
    {
        previous_slice_value_source=nullptr;
        previous_slice_value_label_source=nullptr;
        previous_slice_label_source=nullptr;
        if(value_slice_remaining_outdegree_vec[current_slice_index]>0)
        {
            if(prediction_data_uses_prediction_order)
                reconstructed_slice_data_vec[current_slice_index]=move(prediction_order_decompressed_data);
            else
                reconstructed_slice_data_vec[current_slice_index]=move(current_decompressed_data);
        }
        if(label_slice_remaining_outdegree_vec[current_slice_index]>0)
        {
            if(prediction_data_uses_prediction_order)
                reconstructed_slice_label_id_vec[current_slice_index]=move(prediction_order_label_id_vec);
            else
                reconstructed_slice_label_id_vec[current_slice_index]=move(label_id_vec);
        }
        // 不再被参考的slice：当前的数组刚刚交出去时，拿它的数组接着给下一个slice用，不用重新申请和清零
        auto recycle=[](auto&released,auto&working)
        {
            if(working.empty())
                working.swap(released);
            typename remove_reference<decltype(released)>::type().swap(released);
        };
        auto release_values=[&](uint32_t index)
        {
            recycle(reconstructed_slice_data_vec[index],
                prediction_data_uses_prediction_order?prediction_order_decompressed_data:current_decompressed_data);
        };
        auto release_labels=[&](uint32_t index)
        {
            recycle(reconstructed_slice_label_id_vec[index],
                prediction_data_uses_prediction_order?prediction_order_label_id_vec:label_id_vec);
        };
        const reference_slices_c&value_dependency=value_reference_slices_vec[current_slice_index];
        for(uint32_t source_index=0;source_index<value_dependency.source_num;source_index++)
        {
            uint32_t source_slice_index=(uint32_t)value_dependency.source_indices[source_index];
            if(--value_slice_remaining_outdegree_vec[source_slice_index]==0)
                release_values(source_slice_index);
            if(label_config_vec.size()>1&&--label_slice_remaining_outdegree_vec[source_slice_index]==0)
                release_labels(source_slice_index);
        }
        const reference_slices_c&label_dependency=label_reference_slices_vec[current_slice_index];
        for(uint32_t source_index=0;source_index<label_dependency.source_num;source_index++)
        {
            uint32_t source_slice_index=(uint32_t)label_dependency.source_indices[source_index];
            if(--label_slice_remaining_outdegree_vec[source_slice_index]==0)
                release_labels(source_slice_index);
        }
#ifdef UNSZ_CUDA
        // GPU上留着的参考slice同时有重建值和标签，两样都不再被参考时才释放
        if(gpu_preprocessor)
        {
            bool two_labels=label_config_vec.size()>1;
            auto release=[&](const reference_slices_c&dependency)
            {
                for(uint32_t source_index=0;source_index<dependency.source_num;source_index++)
                {
                    uint32_t source_slice_index=(uint32_t)dependency.source_indices[source_index];
                    if(value_slice_remaining_outdegree_vec[source_slice_index]==0&&(!two_labels||label_slice_remaining_outdegree_vec[source_slice_index]==0))
                        gpu_preprocessor->rice_release_reconstruction(source_slice_index);
                }
            };
            release(value_dependency);
            release(label_dependency);
        }
#endif
    }
}
