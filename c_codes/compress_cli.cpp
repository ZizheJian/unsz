#include <string>
#include <cstdio>
#include "cli_common.hpp"
#include "compress_cli.hpp"

using namespace std;

namespace unsz
{
    // 没给partition选项时，每个partition最多多少个点。用Rice、同PSNR，在82个field上比较过2048到65536和不分partition：
    // REL 1e-2、1e-3、1e-4下，8192比4096小3.3%、1.1%、0.4%，再大没有明显好处，16线程时还会因为partition太少而变慢。
    // GPU上partition大时每个SM能同时放的block变少，8192时kernel大多慢15%到35%，所以GPU用4096
    constexpr uint32_t default_partition_point_num=8192,default_gpu_partition_point_num=4096;

    void parse_args(int argc,char**argv,param_c<float,float>&param)
    {
        parse_common_args(argc,argv,param,[&](const string&option,auto&read_value)
        {
            if(option=="-compression-stage-time")
                param.print_compression_stage_time=true;
            // 组大小写在压缩文件里，解压端从文件读取
            else if(option=="-partitions-per-group")
                param.partitions_per_group=parse_positive_uint32(read_value(),option);
            else
                return false;
            return true;
        });
    }

    int parse_args_and_select_types(int argc,char**argv)
    {
        param_c<float,float> param;
        parse_args(argc,argv,param);
        // 没给partition选项时用默认大小。解压时的partition数从压缩文件读取，所以只在压缩时设
        if(param.partition_num==0&&param.max_partition_point_num==0)
            param.max_partition_point_num=param.ordering_device=="cpu"?
                default_partition_point_num:default_gpu_partition_point_num;
        param.init();
        filesystem::create_directories(param.compressed_dir);
        printf("使用float处理坐标和距离\n");
        initialize_gpu_before_timing(param);
        if(param.field_worker_num==1)
            unsz::compress(param);
        else
            run_field_workers(param,"compression",[](param_c<float,float>&worker_param){unsz::compress(worker_param);},[](const param_c<float,float>&worker_param){return worker_param.reported_compression_preprocessing_time+worker_param.reported_compression_time;});
        return 0;
    }
}
