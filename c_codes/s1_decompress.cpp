#include <string>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <omp.h>
#include "cli_common.hpp"

using namespace std;

template<typename T_coord>
void prepare_current_decompression_geometry(unsz::param_c<T_coord,float>&param)
{
    param.restore_original_coordinates();
    param.apply_coordinate_rescaling();
    param.prepare_current_spatial_prediction_state(true);
    param.reserve_gpu_reference_slices(true);
}

template<typename T_coord>
double prepare_current_decompression_field(unsz::param_c<T_coord,float>&param)
{
    auto preprocessing_start_time=unsz::timing_now();
    param.read_compressed_field_metadata();
    param.prepare_slice_order();
    param.prepare_reference_slices();
    return unsz::seconds_since(preprocessing_start_time);
}

template<typename T_coord>
double run_decompression_field(unsz::param_c<T_coord,float>&param,double preprocessing_time)
{
    uint32_t validated_file_num=0;
    uint64_t total_compressed_bytes=param.field_file_bytes.size();
    double total_decompression_time=0,total_tensor_prediction_state_update_time=0,total_normalized_squared_error=0,total_slice_valid_normalized_squared_error=0,total_slice_normalized_squared_error=0;
    uint64_t total_normalized_value_num=0;
    unsz::reconstruction_statistics_c total_statistics;
    string max_error_data_path;
    if(param.label_config_vec.size()!=1&&param.label_config_vec.size()!=2)
        throw runtime_error("解压只支持一个或两个标签");
    vector<float> original_data(param.point_num);
#ifdef UNSZ_CUDA
    uint64_t transfer_start_nanoseconds=unsz::gpu_transfer_nanoseconds();
#endif
    // 一个slice解压完以后：放回点编号顺序、写文件、统计误差、更新跨slice预测的状态
    auto finish_file=[&](uint32_t file_id,double decompression_time)
    {
        bool print_file_details=param.original_data_path_vec.size()<=32||param.print_compression_stage_time;
        param.current_slice_index=file_id;
        param.current_slice=param.slice_vec[file_id];
        string compressed_path=param.field_file_path();
        string decompressed_path=param.decompressed_file_path(param.original_data_path_vec[file_id]);
        if(print_file_details)
            param.print_current_decompression_diagnostics();
        param.restore_label_point_order();
        param.validate_decoded_label_counts();
        if(param.write_decompressed_output)
            unsz::write_binary_file(decompressed_path,param.current_decompressed_data.data(),param.point_num);
        bool has_original=unsz::try_read_binary_file_exact(param.original_data_path_vec[file_id],original_data.data(),param.point_num);
        if(!has_original&&print_file_details)
            printf("Decompressed %s（原始文件不存在，跳过误差验证）\n",param.write_decompressed_output?decompressed_path.c_str():compressed_path.c_str());
        if(has_original)
        {
            unsz::reconstruction_statistics_c file_statistics=param.calculate_reconstruction_statistics(original_data.data(),param.current_decompressed_data.data(),param.point_num);
            if(file_statistics.max_error_ratio>total_statistics.max_error_ratio)
                max_error_data_path=param.original_data_path_vec[file_id];
            unsz::merge_reconstruction_statistics(total_statistics,file_statistics);
            unsz::add_normalized_reconstruction_error(total_normalized_squared_error,total_normalized_value_num,file_statistics,param.label_point_num_vec,param.label_min_data_vec,param.label_max_data_vec);
            unsz::add_slice_normalized_error(total_slice_valid_normalized_squared_error,total_slice_normalized_squared_error,file_statistics);
            if(print_file_details)
                printf("Decompressed %s, psnr= %f\n",param.write_decompressed_output?decompressed_path.c_str():compressed_path.c_str(),unsz::reconstruction_psnr(file_statistics));
            validated_file_num++;
        }
        auto tensor_state_update_start=unsz::timing_now();
        param.update_tensor_prediction_state();
        double tensor_state_update_time=unsz::seconds_since(tensor_state_update_start);
        total_tensor_prediction_state_update_time+=tensor_state_update_time;
        decompression_time+=tensor_state_update_time;
        total_decompression_time+=decompression_time;
        if(print_file_details)
        {
            printf("time prediction state update time= %.9f s\n",tensor_state_update_time);
            printf("file decompression time= %f s\n",decompression_time);
        }
    };
    // Rice码流能在GPU上解压时，按处理顺序把slice攒成一批放进同一个kernel，见compress_files
    bool uses_gpu_batches=param.uses_gpu_decompression_batches();
    unsz::gpu_decompression_batch_c batch;
    // CPU上也攒成一批，见compress_files
    bool uses_cpu_batches=!param.gpu_preprocessor;
    typename unsz::param_c<T_coord,float>::slice_batch_type cpu_batch;
    if(param.stores_columns())
        cpu_batch.column_height=param.current_tensor_shape[1];
    auto flush_cpu_batch=[&]()
    {
        auto batch_start_time=unsz::timing_now();
        param.mark_kept_slices(cpu_batch);
        param.template run_slice_batch<false>(cpu_batch);
        double batch_time=unsz::seconds_since(batch_start_time);
        param.template convert_batch_columns<false>(cpu_batch);
        for(auto&slice:cpu_batch.slices)
        {
            param.current_slice_index=slice.slice_index;
            param.current_slice=param.slice_vec[slice.slice_index];
            auto finish_start_time=unsz::timing_now();
            param.finish_decompression_slice_by_mode(slice);
            finish_file(slice.slice_index,unsz::seconds_since(finish_start_time)+slice.stage_time+batch_time);
            batch_time=0;//一批的时间记在第一个slice上
        }
        cpu_batch.clear();
        param.batch_slice_set.clear();
    };
    auto flush_batch=[&]()
    {
        if(!cpu_batch.slices.empty())
            flush_cpu_batch();
        if(batch.slice_indices.empty())
            return;
        auto batch_start_time=unsz::timing_now();
        param.run_gpu_decompression_batch(batch);
        double batch_time=unsz::seconds_since(batch_start_time);
        for(uint32_t position=0;position<batch.slice_indices.size();position++)
        {
            uint32_t file_id=batch.slice_indices[position];
            param.current_slice_index=file_id;
            param.current_slice=param.slice_vec[file_id];
            auto finish_start_time=unsz::timing_now();
            param.finish_gpu_decompression_batch_slice_by_mode(batch,position);
            // 一批的kernel时间记在第一个slice上
            finish_file(file_id,unsz::seconds_since(finish_start_time)+batch.stage_times[position]+(position==0?batch_time:0));
        }
        batch=unsz::gpu_decompression_batch_c();
        param.batch_slice_set.clear();
    };
    // 处理slice的顺序见compress_files
    unsz::slice_schedule_c schedule;
    if(!uses_gpu_batches)
        schedule=param.cpu_slice_schedule();
    for(uint32_t index=0;index<param.original_data_path_vec.size();index++)
    {
        uint32_t file_id=uses_gpu_batches?index:schedule.order[index];
        bool print_file_details=param.original_data_path_vec.size()<=32||param.print_compression_stage_time;
        if(!print_file_details&&index%128==0)
            printf("Decompression progress: %u/%u slices\n",index,(uint32_t)param.original_data_path_vec.size());
        param.current_slice_index=file_id;
        param.current_slice=param.slice_vec[file_id];
        param.current_compressed_bytes=param.field_slice_bytes(file_id);
        param.current_point_order_restored=false;
        if(uses_gpu_batches||uses_cpu_batches)
        {
            if(uses_gpu_batches?param.stage_gpu_decompression_batch_slice_by_mode(batch):
                param.stage_decompression_slice_by_mode(cpu_batch))
            {
                if(uses_gpu_batches?batch.point_num>=param.gpu_batch_point_limit:schedule.ends_batch[index])
                    flush_batch();
                continue;
            }
            // 这个slice不能放进这一批：先解压完前面攒的一批，再单独解压它
            vector<unsigned char> compressed_bytes;
            compressed_bytes.swap(param.current_compressed_bytes);
            flush_batch();
            param.current_compressed_bytes.swap(compressed_bytes);
            param.current_slice_index=file_id;
            param.current_slice=param.slice_vec[file_id];
            param.current_point_order_restored=false;
        }
        auto decompression_start_time=unsz::timing_now();
        param.decompress_current_file_by_mode();
        finish_file(file_id,unsz::seconds_since(decompression_start_time));
    }
    flush_batch();
#ifdef UNSZ_CUDA
    if(uses_gpu_batches&&param.gpu_preprocessor->unwritten_column_time_num()>0)
        printf("WARNING: %u time steps were not written in the column layout, because some of their levels were "
            "decompressed on the CPU; the reported time does not include writing them\n",
            param.gpu_preprocessor->unwritten_column_time_num());
#endif
    printf("全部文件最大误差/用户误差上限= %.9f\n",total_statistics.max_error_ratio);
    if(total_statistics.max_error_ratio>1.01)
        throw runtime_error("全部文件解压完成后误差检查失败：文件="+max_error_data_path+"，点="+to_string(total_statistics.max_error_point_id)+"，标签="+to_string(total_statistics.max_error_label_id)+"，误差="+to_string(total_statistics.max_error)+"，绝对误差上限="+to_string(total_statistics.max_error_abs_eb)+"，误差/上限="+to_string(total_statistics.max_error_ratio));
    printf("total time prediction state update time= %.9f s\n",total_tensor_prediction_state_update_time);
    printf("total decompression time= %f s\n",total_decompression_time);
#ifdef UNSZ_CUDA
    printf("host-GPU transfer time excluded from reported time= %f s\n",(unsz::gpu_transfer_nanoseconds()-transfer_start_nanoseconds)*1e-9);
#endif
    printf("UNSZ FIELD RESULT side=decompression field=%s slices=%u values=%llu valid_values=%llu compressed_bytes=%llu squared_error=%.17g valid_squared_error=%.17g slice_normalized_valid_squared_error=%.17g slice_normalized_squared_error=%.17g field_min=%.17g field_max=%.17g preprocessing_time=%.9f codec_time=%.9f max_error_over_eb=%.17g\n",param.field_name.c_str(),(uint32_t)param.original_data_path_vec.size(),(unsigned long long)total_statistics.point_num,(unsigned long long)total_statistics.valid_point_num,(unsigned long long)total_compressed_bytes,total_statistics.squared_error,total_statistics.valid_squared_error,total_slice_valid_normalized_squared_error,total_slice_normalized_squared_error,total_statistics.valid_minimum,total_statistics.valid_maximum,preprocessing_time,total_decompression_time,total_statistics.max_error_ratio);
    if(validated_file_num>0)
    {
        printf("total decompressed psnr= %f\n",unsz::reconstruction_psnr(total_statistics));
        printf("total squared error= %.17g, total value count= %llu\n",total_statistics.squared_error,(unsigned long long)total_statistics.point_num);
        printf("normalized squared error sum= %.17g, normalized value count= %llu, normalized psnr= %.17g, maximum error over eb= %.17g\n",total_normalized_squared_error,(unsigned long long)total_normalized_value_num,unsz::normalized_reconstruction_psnr(total_normalized_squared_error,total_normalized_value_num),total_statistics.max_error_ratio);
    }
    return total_decompression_time;
}

namespace unsz
{
void decompress_fields(param_c<float,float>&param)
{
    param.reported_decompression_preprocessing_time=0;
    param.reported_decompression_time=0;
    double total_preprocessing_time=0,total_input_time=0;
    for(uint32_t field_id=0;field_id<param.field_name_vec.size();field_id++)
    {
        param.activate_field(field_id);
        printf("BEGIN UNSZ FIELD %s\n",param.field_name.c_str());
        auto input_start_time=unsz::timing_now();
        param.read_field_file();
        total_input_time+=seconds_since(input_start_time);
        double field_preprocessing_time=prepare_current_decompression_field(param);
        auto preprocessing_start_time=unsz::timing_now();
        prepare_current_decompression_geometry(param);
        double preprocessing_time=field_preprocessing_time+seconds_since(preprocessing_start_time);
        total_preprocessing_time+=preprocessing_time;
        printf("preprocessing time excluding coordinate and compressed-file input= %f s\n",preprocessing_time);
        param.reported_decompression_time+=run_decompression_field(param,preprocessing_time);
        param.release_current_spatial_prediction_state();
        printf("END UNSZ FIELD %s\n",param.field_name.c_str());
    }
    printf("total decompression preprocessing time excluding coordinate and compressed-file input= %f s\n",total_preprocessing_time);
    printf("compressed file input time excluded from reported time= %f s\n",total_input_time);
    param.reported_decompression_preprocessing_time=total_preprocessing_time;
}

int decompress_main(int argc,char **argv)
{
    param_c<float,float> param;
    parse_common_args(argc,argv,param,[&](const string&option,auto&)
    {
        if(option=="-decompression-stage-time")
            param.print_compression_stage_time=true;
        else if(option=="-skip-decompressed-output")
            param.write_decompressed_output=false;
        else
            return false;
        return true;
    });
    param.init();
    // 没给-o时解压文件和压缩文件放在同一个目录，这个目录已经存在
    if(param.write_decompressed_output&&param.decompressed_dir!=param.compressed_dir)
        filesystem::create_directories(param.decompressed_dir);
    initialize_gpu_before_timing(param);
    if(param.field_worker_num==1)
        decompress_fields(param);
    else
        run_field_workers(param,"decompression",[](param_c<float,float>&worker_param){decompress_fields(worker_param);},[](const param_c<float,float>&worker_param){return worker_param.reported_decompression_preprocessing_time+worker_param.reported_decompression_time;});
    return 0;
}
}

int main(int argc,char **argv)
{
    try
    {
        return unsz::decompress_main(argc,argv);
    }
    catch (const exception &error)
    {
        fprintf(stderr,"错误：%s\n",error.what());
        return 1;
    }
}
