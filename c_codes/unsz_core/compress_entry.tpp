#pragma once

namespace unsz
{
    template<typename T_coord,typename T_data>
    pair<double,double> param_c<T_coord,T_data>::preprocess_current_compression_geometry()
    {
        auto coordinate_rescaling_start_time=timing_now();
        restore_original_coordinates();
        double coordinate_rescaling_time=0;
        double coordinate_rescaling_input_time=0;
        use_coordinate_rescaling=false;
        coordinate_rescaling_diagonal.assign(dim,1);
        bool uses_spatial_prediction=any_of(label_config_vec.begin(),label_config_vec.end(),[](const label_config_c&config){return config.codec!=label_codec_e::constant;});
        // 坐标缩放的决策流程，阈值含义见coordinate_rescaling.tpp开头：
        // auto模式先算原始flatness，点云接近各向同性时直接关闭；否则训练缩放系数，再按原始flatness或缩放前后flatness之比决定是否启用。
        // on模式总是训练并启用，off模式不训练。
        if(coordinate_rescaling_mode!="off"&&uses_spatial_prediction)
        {
            const vector<double>*coordinate_covariance=nullptr;
            double original_flatness=0,rescaled_flatness=0,flatness_ratio=0;
            bool train_rescaling=true;
            if(coordinate_rescaling_mode=="auto"||coordinate_rescaling_mode=="on")
            {
                if(original_coordinate_covariance.empty())
                {
                    auto covariance_start_time=timing_now();
                    original_coordinate_covariance=calculate_coordinate_covariance(coord_array,dim,thread_num);
                    original_coordinate_flatness=calculate_coordinate_flatness(original_coordinate_covariance,dim);
                    printf("coordinate covariance time= %f s\n",seconds_since(covariance_start_time));
                }
                coordinate_covariance=&original_coordinate_covariance;
                original_flatness=original_coordinate_flatness;
                printf("coordinate rescaling original flatness=%.9f\n",original_flatness);
                if(coordinate_rescaling_mode=="auto"&&original_flatness<=coordinate_rescaling_original_flatness_reject_threshold)
                {
                    train_rescaling=false;
                    use_coordinate_rescaling=false;
                    coordinate_rescaling_diagonal.assign(dim,1);
                    printf("coordinate rescaling rejected before training: original flatness <= %.3f\n",coordinate_rescaling_original_flatness_reject_threshold);
                }
            }
            // 点太少、或者抽到的点都没有要预测的数值时不缩放
            if(point_num<=rbf_reference_num)
                train_rescaling=false;
            if(train_rescaling)
            {
                train_rescaling=prepare_coordinate_rescaling_training_data();
                coordinate_rescaling_input_time=coordinate_rescaling_training_input_time;
                if(!train_rescaling)
                    printf("coordinate rescaling skipped: no sampled pair of points has predicted values\n");
            }
            if(train_rescaling)
            {
                auto coordinate_rescaling_optimization_start_time=timing_now();
                train_coordinate_rescaling();
                printf("coordinate rescaling optimization time= %.6f s\n",seconds_since(coordinate_rescaling_optimization_start_time));
                rescaled_flatness=calculate_coordinate_flatness(*coordinate_covariance,dim,&coordinate_rescaling_diagonal);
                flatness_ratio=isfinite(original_flatness)?original_flatness/rescaled_flatness:numeric_limits<double>::infinity();
                if(coordinate_rescaling_mode=="on")
                    use_coordinate_rescaling=true;
                if(coordinate_rescaling_mode=="auto")
                    use_coordinate_rescaling=original_flatness>=coordinate_rescaling_original_flatness_enable_threshold||flatness_ratio>=coordinate_rescaling_relative_flatness_enable_threshold;
                printf("coordinate rescaling rescaled flatness=%.9f,ratio=%.9f,use=%u\n",rescaled_flatness,flatness_ratio,(uint32_t)use_coordinate_rescaling);
            }
            apply_coordinate_rescaling();
        }
        coordinate_rescaling_time=seconds_since(coordinate_rescaling_start_time)-coordinate_rescaling_input_time;
        auto prediction_structure_start_time=timing_now();
        prepare_current_spatial_prediction_state(false);
        double prediction_structure_time=seconds_since(prediction_structure_start_time);
        return {coordinate_rescaling_time,prediction_structure_time};
    }

    template<typename T_coord,typename T_data>
    pair<double,double> param_c<T_coord,T_data>::preprocess_current_compression_field()
    {
        double slice_dag_time=select_slice_dag();
        auto reference_slices_start_time=timing_now();
        prepare_slice_order();
        prepare_reference_slices();
        reserve_gpu_reference_slices(false);
        double reference_slices_time=seconds_since(reference_slices_start_time);
        return {slice_dag_time,reference_slices_time};
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::compress_files()
    {
        uint64_t total_original_bytes=0;
        field_file_writer_c field_file(field_file_path(),field_file_header(),(uint32_t)original_data_path_vec.size());
        uint64_t total_compressed_bytes=field_file.byte_num;
        uint64_t total_label_stream_bytes=0,total_value_stream_bytes=0,total_shared_metadata_bytes=0;
        double total_compression_time=current_label_statistics_time,total_tensor_prediction_state_update_time=0,total_data_input_time=0,total_compressed_output_time=0,total_normalized_squared_error=0,total_slice_valid_normalized_squared_error=0,total_slice_normalized_squared_error=0;
        uint64_t total_normalized_value_num=0;
        reconstruction_statistics_c total_statistics;
        string max_error_data_path;
#ifdef UNSZ_CUDA
        uint64_t transfer_start_nanoseconds=gpu_transfer_nanoseconds();
#endif
        double total_statistics_time=0;
        // 一个slice压缩完以后：统计误差、更新跨slice预测的状态、写文件。current_data里是这个slice的原值
        auto finish_file=[&](uint32_t file_id,double compression_time)
        {
            current_slice_index=file_id;
            current_slice=slice_vec[file_id];
            auto &original_data_path=original_data_path_vec[file_id];
            bool print_file_details=original_data_path_vec.size()<=32||print_compression_stage_time;
            if(print_file_details)
                print_current_compression_diagnostics();
            total_original_bytes+=(uint64_t)point_num*sizeof(T_data);
            total_compressed_bytes+=current_compressed_byte_num();
            total_label_stream_bytes+=current_label_stream_bytes;
            total_value_stream_bytes+=current_value_stream_bytes;
            total_shared_metadata_bytes+=current_shared_metadata_bytes;
            auto statistics_start_time=timing_now();
            if(!current_has_batch_statistics)
                download_prediction_structures_if_needed();
            if(label_codec_vec.size()==1&&label_codec_vec[0]==label_codec_e::constant&&
                value_slice_remaining_outdegree_vec[file_id]==0)
                fill_constant_reconstruction();
            reconstruction_statistics_c file_statistics;
            if(current_has_batch_statistics)
                file_statistics=current_batch_statistics;
            else if(prediction_data_uses_prediction_order)
                file_statistics=calculate_prediction_order_reconstruction_statistics();
            else
                file_statistics=calculate_reconstruction_statistics(current_data.data(),current_decompressed_data.data(),
                    point_num);
            current_has_batch_statistics=false;
            total_statistics_time+=seconds_since(statistics_start_time);
            if(file_statistics.max_error_ratio>total_statistics.max_error_ratio)
                max_error_data_path=original_data_path;
            merge_reconstruction_statistics(total_statistics,file_statistics);
            add_normalized_reconstruction_error(total_normalized_squared_error,total_normalized_value_num,file_statistics,label_point_num_vec,label_min_data_vec,label_max_data_vec);
            add_slice_normalized_error(total_slice_valid_normalized_squared_error,total_slice_normalized_squared_error,file_statistics);
            double file_cr=(double)point_num*sizeof(T_data)/current_compressed_byte_num();
            double file_br=sizeof(T_data)*8/file_cr;
            if(print_file_details)
                printf("cr= %f, br= %f, psnr= %f\n",file_cr,file_br,reconstruction_psnr(file_statistics));
            auto tensor_state_update_start=timing_now();
            update_tensor_prediction_state();
            double tensor_state_update_time=seconds_since(tensor_state_update_start);
            total_tensor_prediction_state_update_time+=tensor_state_update_time;
            compression_time+=tensor_state_update_time;
            total_compression_time+=compression_time;
            if(print_file_details)
            {
                printf("time prediction state update time= %.9f s\n",tensor_state_update_time);
                printf("file compression time= %f s\n",compression_time);
            }
            auto output_start_time=timing_now();
            download_current_gpu_stream();
            field_file.put(file_id,current_compressed_bytes);
            total_compressed_output_time+=seconds_since(output_start_time);
        };
        // GPU上做Rice压缩时，按处理顺序把能在GPU上做的slice攒成一批，放进同一个kernel。
        // 一批里的slice可以互相参考，kernel里只等参考slice的同一个partition。遇到不能在GPU上做的slice，或者点数到了上限，就先压这一批
        bool uses_gpu_batches=uses_gpu_compression_batches();
        gpu_compression_batch_c batch;
        // CPU上也攒成一批，一个partition连着做这一批slice，见partition_codec.tpp
        bool uses_cpu_batches=!gpu_preprocessor;
        slice_batch_c<T_data,T_calc> cpu_batch;
        if(stores_columns())
            cpu_batch.column_height=current_tensor_shape[1];
        auto flush_cpu_batch=[&]()
        {
            convert_batch_columns<true>(cpu_batch);
            auto batch_start_time=timing_now();
            mark_kept_slices(cpu_batch);
            run_slice_batch<true>(cpu_batch);
            double batch_time=seconds_since(batch_start_time)-cpu_batch.statistics_time;
            total_statistics_time+=cpu_batch.statistics_time;
            for(batch_slice_c<T_data,T_calc>&slice:cpu_batch.slices)
            {
                current_slice_index=slice.slice_index;
                current_slice=slice_vec[current_slice_index];
                auto finish_start_time=timing_now();
                finish_compression_slice(slice);
                finish_file(slice.slice_index,seconds_since(finish_start_time)+slice.stage_time+batch_time);
                batch_time=0;//一批的时间记在第一个slice上
            }
            cpu_batch.clear();
            batch_slice_set.clear();
        };
        auto flush_batch=[&]()
        {
            if(!cpu_batch.slices.empty())
                flush_cpu_batch();
            if(batch.slice_indices.empty())
                return;
            auto batch_start_time=timing_now();
            run_gpu_compression_batch(batch);
            double batch_time=seconds_since(batch_start_time);
            for(uint32_t position=0;position<batch.slice_indices.size();position++)
            {
                current_slice_index=batch.slice_indices[position];
                current_slice=slice_vec[current_slice_index];
                current_data.swap(batch.values[position]);
                auto finish_start_time=timing_now();
                finish_gpu_batch_slice_by_mode(batch,position);
                double finish_time=seconds_since(finish_start_time);
                auto statistics_start_time=timing_now();
                merge_gpu_batch_statistics(batch,position);
                total_statistics_time+=seconds_since(statistics_start_time);
                // 一批的kernel时间记在第一个slice上
                finish_file(current_slice_index,finish_time+batch.stage_times[position]+(position==0?batch_time:0));
            }
            batch=gpu_compression_batch_c();
            batch_slice_set.clear();
        };
        // GPU上按层处理，一批里互不依赖的slice多。CPU上每个partition按顺序做各slice，换成留在内存里的参考slice少的顺序
        slice_schedule_c schedule;
        if(!uses_gpu_batches)
            schedule=cpu_slice_schedule();
        for(uint32_t index=0;index<original_data_path_vec.size();index++)
        {
            uint32_t file_id=uses_gpu_batches?index:schedule.order[index];
            current_slice_index=file_id;
            current_slice=slice_vec[file_id];
            auto &original_data_path=original_data_path_vec[file_id];
            bool print_file_details=original_data_path_vec.size()<=32||print_compression_stage_time;
            if(print_file_details)
                printf("Compressing %s\n",original_data_path.c_str());
            else if(index%128==0)
                printf("Compression progress: %u/%u slices\n",index,(uint32_t)original_data_path_vec.size());
            current_data.resize(point_num);
            auto input_start_time=timing_now();
            read_binary_file_exact(original_data_path,current_data.data(),point_num);
            total_data_input_time+=seconds_since(input_start_time);
            if(uses_gpu_batches||uses_cpu_batches)
            {
                if(uses_gpu_batches?stage_gpu_batch_slice_by_mode(batch):stage_compression_slice_by_mode(cpu_batch))
                {
                    if(uses_gpu_batches?batch.point_num>=gpu_batch_point_limit:schedule.ends_batch[index])
                        flush_batch();
                    continue;
                }
                // 这个slice不能放进这一批：先压完前面攒的一批，再单独压它
                vector<T_data> slice_data;
                slice_data.swap(current_data);
                flush_batch();
                current_data.swap(slice_data);
                current_slice_index=file_id;
                current_slice=slice_vec[file_id];
            }
            auto compression_start_time=timing_now();
            compress_current_file_by_mode();
            finish_file(file_id,seconds_since(compression_start_time));
        }
        flush_batch();
        auto output_start_time=timing_now();
        field_file.close();
        total_compressed_output_time+=seconds_since(output_start_time);
        printf("全部文件最大误差/用户误差上限= %.9f\n",total_statistics.max_error_ratio);
        if(total_statistics.max_error_ratio>1.01)
            throw runtime_error("全部文件压缩完成后误差检查失败：文件="+max_error_data_path+"，点="+to_string(total_statistics.max_error_point_id)+"，标签="+to_string(total_statistics.max_error_label_id)+"，误差="+to_string(total_statistics.max_error)+"，绝对误差上限="+to_string(total_statistics.max_error_abs_eb)+"，误差/上限="+to_string(total_statistics.max_error_ratio));
        double total_cr=(double)total_original_bytes/total_compressed_bytes;
        double total_psnr=reconstruction_psnr(total_statistics);
        double total_br=sizeof(T_data)*8/total_cr;
        printf("total cr= %f, total br= %f, total psnr= %f\n",total_cr,total_br,total_psnr);
        printf("total squared error= %.17g, total value count= %llu\n",total_statistics.squared_error,(unsigned long long)total_statistics.point_num);
        printf("total label stream bytes= %llu, total value stream bytes= %llu, total shared metadata bytes= %llu\n",(unsigned long long)total_label_stream_bytes,(unsigned long long)total_value_stream_bytes,(unsigned long long)total_shared_metadata_bytes);
        printf("total label stream br= %.9f, total value stream br= %.9f, total shared metadata br= %.9f\n",(double)total_label_stream_bytes*8/(point_num*original_data_path_vec.size()),(double)total_value_stream_bytes*8/(point_num*original_data_path_vec.size()),(double)total_shared_metadata_bytes*8/(point_num*original_data_path_vec.size()));
        printf("total time prediction state update time= %.9f s\n",total_tensor_prediction_state_update_time);
        printf("total compression time= %f s\n",total_compression_time);
        printf("normalized squared error sum= %.17g, normalized value count= %llu, normalized psnr= %.17g, maximum error over eb= %.17g\n",total_normalized_squared_error,(unsigned long long)total_normalized_value_num,normalized_reconstruction_psnr(total_normalized_squared_error,total_normalized_value_num),total_statistics.max_error_ratio);
        printf("compression data input time excluded from reported time= %f s\n",total_data_input_time);
        printf("compressed output time excluded from reported time= %f s\n",total_compressed_output_time);
        printf("reconstruction error statistics time excluded from reported time= %f s\n",total_statistics_time);
#ifdef UNSZ_CUDA
        printf("host-GPU transfer time excluded from reported time= %f s\n",(gpu_transfer_nanoseconds()-transfer_start_nanoseconds)*1e-9);
#endif
        printf("UNSZ FIELD RESULT side=compression field=%s slices=%u values=%llu valid_values=%llu compressed_bytes=%llu squared_error=%.17g valid_squared_error=%.17g slice_normalized_valid_squared_error=%.17g slice_normalized_squared_error=%.17g field_min=%.17g field_max=%.17g preprocessing_time=%.9f codec_time=%.9f max_error_over_eb=%.17g\n",field_name.c_str(),(uint32_t)original_data_path_vec.size(),(unsigned long long)total_statistics.point_num,(unsigned long long)total_statistics.valid_point_num,(unsigned long long)total_compressed_bytes,total_statistics.squared_error,total_statistics.valid_squared_error,total_slice_valid_normalized_squared_error,total_slice_normalized_squared_error,total_statistics.valid_minimum,total_statistics.valid_maximum,current_field_preprocessing_time,total_compression_time,total_statistics.max_error_ratio);
        reported_compression_time+=total_compression_time;
    }

    template<typename T_coord,typename T_data>
    void compress(param_c<T_coord,T_data>&param)
    {
        param.reported_compression_preprocessing_time=0;
        param.reported_compression_time=0;
        for(const label_config_c&config:param.label_config_vec)
        {
            if(config.codec==label_codec_e::constant)
                continue;
            if(config.codec!=label_codec_e::rbf)
                throw runtime_error("压缩只支持RBF空间预测器");
        }
        if(param.label_config_vec.size()!=1&&param.label_config_vec.size()!=2)
            throw runtime_error("unsz::compress只支持一个或两个标签");
        uint32_t field_num=(uint32_t)param.field_name_vec.size();
        param.label_statistics_input_time=0;
        double label_statistics_time=0,total_preprocessing_time=0;
        for(uint32_t field_id=0;field_id<field_num;field_id++)
        {
            param.activate_field(field_id);
            // 申请显存算进预处理时间，和Rice编码用的显存一样
            auto preparation_start_time=timing_now();
            param.prepare_gpu_label_statistics();
            double preparation_time=seconds_since(preparation_start_time);
            auto label_statistics_start_time=timing_now();
            double previous_input_time=param.label_statistics_input_time;
            param.precompute_current_field_label_statistics();
            // 各标签的个数、最小值和最大值是换算误差界要用的，算进这个field的压缩时间，只扣掉读文件的时间
            param.current_label_statistics_time=seconds_since(label_statistics_start_time)-
                (param.label_statistics_input_time-previous_input_time);
            label_statistics_time+=param.current_label_statistics_time;
            if(field_num>1||param.field_worker_num>1)
                printf("BEGIN UNSZ FIELD %s\n",param.field_name.c_str());
            auto [coordinate_rescaling_time,prediction_structure_time]=param.preprocess_current_compression_geometry();
            auto [slice_dag_time,reference_slices_time]=param.preprocess_current_compression_field();
            printf("selected cross-slice DAG: %s\n",slice_dag_name(param.slice_dag_choice).c_str());
            printf("coordinate rescaling preprocessing time excluding training-data input= %f s\n",coordinate_rescaling_time);
            printf("prediction DAG and weights preprocessing time= %f s\n",prediction_structure_time);
            printf("cross-slice DAG selection time excluding field-data input= %f s\n",slice_dag_time);
            printf("reference slice preprocessing time= %f s\n",reference_slices_time);
            double field_preprocessing_time=preparation_time+coordinate_rescaling_time+prediction_structure_time+
                slice_dag_time+reference_slices_time;
            total_preprocessing_time+=field_preprocessing_time;
            printf("preprocessing time excluding coordinate and field-data input= %f s\n",field_preprocessing_time);
            param.current_field_preprocessing_time=field_preprocessing_time;
            param.compress_files();
            param.release_current_spatial_prediction_state();
            if(field_num>1||param.field_worker_num>1)
                printf("END UNSZ FIELD %s\n",param.field_name.c_str());
        }
        printf("compression file label statistics input time excluded from reported time= %f s\n",param.label_statistics_input_time);
        printf("label statistics time included in compression time= %f s\n",label_statistics_time);
        printf("total compression preprocessing time excluding coordinate and field-data input= %f s\n",total_preprocessing_time);
        param.reported_compression_preprocessing_time=total_preprocessing_time;
    }
}
