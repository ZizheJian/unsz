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

    // CPU上按什么顺序、怎样分批处理各slice，ends_batch标出每一批的最后一个。
    // 按列存放时，同一个时间的各层一批。有的时间要参考别的时间，先做被参考的
    template<typename T_coord,typename T_data>
    slice_schedule_c param_c<T_coord,T_data>::cpu_slice_schedule() const
    {
        slice_schedule_c schedule;
        uint32_t slice_num=(uint32_t)slice_vec.size();
        if(!stores_columns())
        {
            schedule.order=slice_order_with_few_references();
            for(uint32_t index=0;index<slice_num;index++)
                schedule.ends_batch.push_back(index%cpu_batch_slice_num==cpu_batch_slice_num-1);
            return schedule;
        }
        uint32_t height=current_tensor_shape[1];
        vector<vector<uint32_t>> time_slices(current_tensor_shape[0]);
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
            time_slices[slice_vec[slice_index]/height].push_back(slice_index);
        vector<uint8_t> has_visited_time(time_slices.size(),0),is_done(slice_num,0);
        auto for_each_source=[&](uint32_t slice_index,auto function)
        {
            const reference_slices_c&dependency=value_reference_slices_vec[slice_index];
            for(uint32_t source=0;source<dependency.source_num;source++)
                function((uint32_t)dependency.source_indices[source]);
        };
        function<void(uint32_t,uint32_t)> process_slice=[&](uint32_t slice_index,uint32_t time)
        {
            if(is_done[slice_index])
                return;
            is_done[slice_index]=1;
            for_each_source(slice_index,[&](uint32_t source)
            {
                if(slice_vec[source]/height==time)
                    process_slice(source,time);
                else if(!is_done[source])
                    throw runtime_error("两个时间互相参考，不能按时间分批");
            });
            schedule.order.push_back(slice_index);
        };
        function<void(uint32_t)> process_time=[&](uint32_t time)
        {
            if(has_visited_time[time])
                return;
            has_visited_time[time]=1;
            for(uint32_t slice_index:time_slices[time])
                for_each_source(slice_index,[&](uint32_t source){process_time(slice_vec[source]/height);});
            for(uint32_t slice_index:time_slices[time])
                process_slice(slice_index,time);
            schedule.ends_batch.resize(schedule.order.size(),0);
            if(!schedule.ends_batch.empty())
                schedule.ends_batch.back()=1;
        };
        for(uint32_t time=0;time<time_slices.size();time++)
            process_time(time);
        return schedule;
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
        if(for_decompression&&stores_columns())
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

    // 一批里的各slice，在这一批以外还有没有slice要参考它。没有的，重建值不用另外留一份
    template<typename T_coord,typename T_data>
    vector<uint8_t> param_c<T_coord,T_data>::find_slices_referenced_later(const vector<uint32_t>&slice_indices) const
    {
        vector<uint32_t> batch_reference_num(slice_vec.size(),0);//各slice在这一批里被参考几次
        for(uint32_t slice_index:slice_indices)
        {
            const reference_slices_c&dependency=value_reference_slices_vec[slice_index];
            for(uint32_t index=0;index<dependency.source_num;index++)
                batch_reference_num[(uint32_t)dependency.source_indices[index]]++;
        }
        vector<uint8_t> is_referenced_later;
        for(uint32_t slice_index:slice_indices)
            is_referenced_later.push_back(
                value_slice_remaining_outdegree_vec[slice_index]>batch_reference_num[slice_index]);
        return is_referenced_later;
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

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_tensor_prediction()
    {
        previous_slice_value_available=false;
        previous_slice_label_available=false;
        tensor_value_interpolation_available=false;
        tensor_label_interpolation_available=false;
        tensor_weights={{0,0}};
        const prediction_framework_c&framework=current_prediction_framework;
        const reference_slices_c&value_dependency=value_reference_slices_vec[current_slice_index];
        const reference_slices_c&label_dependency=label_reference_slices_vec[current_slice_index];
        // 参考slice的重建值和标签已经在CPU上，或者留在显存里，或者和这个slice在同一批里
        auto is_ready=[&](uint32_t index,size_t kept_value_num)
        {
            return kept_value_num==point_num||batch_slice_set.count(index)>0||reference_slice_on_gpu(index);
        };
        auto values_ready=[&](uint32_t index){return is_ready(index,reconstructed_slice_data_vec[index].size());};
        auto labels_ready=[&](uint32_t index){return is_ready(index,reconstructed_slice_label_id_vec[index].size());};
        if((framework.value_mode==slice_prediction_mode_e::extrapolation||framework.value_mode==slice_prediction_mode_e::extrapolation_spatial_residual)&&value_dependency.source_num==1)
        {
            uint32_t source_index=(uint32_t)value_dependency.source_indices[0];
            previous_slice_value_available=values_ready(source_index);
            if(label_config_vec.size()>1)
                previous_slice_value_available&=labels_ready(source_index);
        }
        if(framework.label_mode==slice_prediction_mode_e::extrapolation&&label_dependency.source_num==1)
        {
            uint32_t source_index=(uint32_t)label_dependency.source_indices[0];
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
    void param_c<T_coord,T_data>::update_tensor_prediction_state()
    {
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
        const reference_slices_c&value_dependency=value_reference_slices_vec[current_slice_index];
        for(uint32_t source_index=0;source_index<value_dependency.source_num;source_index++)
        {
            uint32_t source_slice_index=(uint32_t)value_dependency.source_indices[source_index];
            if(--value_slice_remaining_outdegree_vec[source_slice_index]==0)
                value_arrays.recycle(reconstructed_slice_data_vec[source_slice_index]);
            if(label_config_vec.size()>1&&--label_slice_remaining_outdegree_vec[source_slice_index]==0)
                label_arrays.recycle(reconstructed_slice_label_id_vec[source_slice_index]);
        }
        const reference_slices_c&label_dependency=label_reference_slices_vec[current_slice_index];
        for(uint32_t source_index=0;source_index<label_dependency.source_num;source_index++)
        {
            uint32_t source_slice_index=(uint32_t)label_dependency.source_indices[source_index];
            if(--label_slice_remaining_outdegree_vec[source_slice_index]==0)
                label_arrays.recycle(reconstructed_slice_label_id_vec[source_slice_index]);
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
