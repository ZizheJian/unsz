#include <string>
#include <cstdio>
#include "cli_common.hpp"
#include "compress_cli.hpp"

using namespace std;

namespace unsz
{
    void parse_args(int argc,char**argv,param_c<float,float>&param)
    {
        parse_common_args(argc,argv,param,[&](const string&option,auto&read_value)
        {
            if(option=="-compression-stage-time")
                param.print_compression_stage_time=true;
            // 组大小和分段数写在压缩文件里，解压端从文件读取
            else if(option=="-partitions-per-group")
                param.partitions_per_group=parse_positive_uint32(read_value(),option);
            else if(option=="-quantization-band-num")
            {
                param.quantization_band_num=parse_positive_uint32(read_value(),option);
                if(param.quantization_band_num>max_quantization_band_num)
                    throw runtime_error("-quantization-band-num不能超过"+to_string(max_quantization_band_num));
            }
            else
                return false;
            return true;
        });
    }

    int parse_args_and_select_types(int argc,char**argv)
    {
        param_c<float,float> param;
        parse_args(argc,argv,param);
        param.init();
        // 多线程按partition并行，解压时的partition数从压缩文件读取，所以只在压缩时检查
        if(param.thread_num>1&&param.partition_num==0)
            throw runtime_error("多线程压缩需要指定-partition-num或-max-partition-point-num");
        printf("使用float处理坐标和距离\n");
        initialize_gpu_before_timing(param);
        if(param.field_worker_num==1)
            unsz::compress(param);
        else
            run_field_workers(param,"compression",[](param_c<float,float>&worker_param){unsz::compress(worker_param);},[](const param_c<float,float>&worker_param){return worker_param.reported_compression_preprocessing_time+worker_param.reported_compression_time;});
        return 0;
    }
}
