// 在同一套计时和误差检查下测一个GPU压缩器。一个field的全部slice接成一个或几个数组，用同一个绝对误差界压缩
#include "codec.hpp"
#include "error_statistics.hpp"
#include "value_range.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <parallel/algorithm>
#include <sstream>
#include <vector>
using namespace std;

struct arguments_c
{
    map<string,string> values;

    arguments_c(int argc,char**argv)
    {
        for(int id=1;id+1<argc;id+=2)
            values[argv[id]]=argv[id+1];
    }
    string get(const string&key,const string&fallback="") const
    {
        auto iterator=values.find(key);
        if(iterator==values.end()&&fallback.empty())
            throw runtime_error("缺少参数"+key);
        return iterator==values.end()?fallback:iterator->second;
    }
};

struct statistics_c
{
    size_t compressed_bytes=0,valid_num=0,exceeded_num=0,valid_exceeded_num=0;
    double squared_error=0,max_error=0,valid_max_error=0,compression_time=0,decompression_time=0,range_time=0;
};

static vector<float> read_slice(const string&path)
{
    ifstream input(path,ios::binary|ios::ate);
    if(!input)
        throw runtime_error("打不开"+path);
    vector<float> data((size_t)input.tellg()/sizeof(float));
    input.seekg(0);
    input.read((char*)data.data(),data.size()*sizeof(float));
    return data;
}

// 把每个坐标量化成21位整数，按Morton曲线（空间填充曲线的一种）给点排序，空间上近的点排序后也近
static vector<uint32_t> morton_order(const string&path,size_t point_num)
{
    vector<float> coordinates=read_slice(path);
    size_t dim_num=coordinates.size()/point_num;
    vector<pair<uint64_t,uint32_t>> keys(point_num);
    vector<float> lower(dim_num,INFINITY),upper(dim_num,-INFINITY);
    for(size_t id=0;id<coordinates.size();id++)
    {
        lower[id%dim_num]=min(lower[id%dim_num],coordinates[id]);
        upper[id%dim_num]=max(upper[id%dim_num],coordinates[id]);
    }
    // 各维用同一个格子边长，这样各方向的远近才能比较
    float extent=0;
    for(size_t dim_id=0;dim_id<dim_num;dim_id++)
        extent=max(extent,upper[dim_id]-lower[dim_id]);
    #pragma omp parallel for
    for(size_t point_id=0;point_id<point_num;point_id++)
    {
        uint64_t key=0;
        for(size_t dim_id=0;dim_id<dim_num;dim_id++)
        {
            double position=(coordinates[point_id*dim_num+dim_id]-lower[dim_id])/extent;
            uint64_t cell=(uint64_t)(position*((1<<21)-1));
            for(int bit=0;bit<21;bit++)
                key|=(cell>>bit&1)<<(bit*dim_num+dim_id);
        }
        keys[point_id]={key,(uint32_t)point_id};
    }
    __gnu_parallel::sort(keys.begin(),keys.end());
    vector<uint32_t> order(point_num);
    for(size_t id=0;id<point_num;id++)
        order[id]=keys[id].second;
    return order;
}

static double median(vector<double> times)
{
    sort(times.begin(),times.end());
    return times[times.size()/2];
}

// 数据已经在显存里，结果也留在显存里，所以只计codec调用本身，前后都等GPU做完
template<typename T_function>
static double measure(T_function function)
{
    cudaDeviceSynchronize();
    auto begin=chrono::steady_clock::now();
    function();
    cudaDeviceSynchronize();
    return chrono::duration<double>(chrono::steady_clock::now()-begin).count();
}

int main(int argc,char**argv)
{
    try
    {
        arguments_c arguments(argc,argv);
        string field=arguments.get("-field"),layout=arguments.get("-layout","1d");
        string option=arguments.get("-option","none");
        size_t slice_num=stoul(arguments.get("-slice-num","1")),height_num=stoul(arguments.get("-height-num","1"));
        size_t array_slice_num=stoul(arguments.get("-array-slice-num",to_string(slice_num)));
        int warmup_num=stoi(arguments.get("-warmup-num","3")),repeat_num=stoi(arguments.get("-repeat-num","9"));
        float missing_value=stof(arguments.get("-missing-value","-99999"));
        // 有的数据用一个特定的值表示缺失，有的规定小于某个值就算缺失
        float valid_minimum=stof(arguments.get("-valid-minimum","-inf"));
        auto is_valid=[&](float value){return isfinite(value)&&value!=missing_value&&value>=valid_minimum;};

        vector<float> data;
        vector<uint32_t> order;
        string point_order=arguments.get("-point-order","file");
        // 有月份和深度两条轴时，文件里同一个月的各深度挨在一起。time-first改成同一深度的各个月挨在一起
        bool time_first=arguments.get("-slice-order","file")=="time-first";
        size_t time_num=slice_num/height_num,inner_slice_num=time_first?time_num:height_num;
        for(size_t slice_id=0;slice_id<slice_num;slice_id++)
        {
            size_t file_id=time_first?slice_id%time_num*height_num+slice_id/time_num:slice_id;
            vector<float> slice=read_slice(arguments.get("-i")+"/"+field+".dat."+to_string(file_id));
            if(point_order=="morton")
            {
                if(order.empty())
                    order=morton_order(arguments.get("-i")+"/coords.dat",slice.size());
                size_t begin=data.size();
                data.resize(begin+slice.size());
                #pragma omp parallel for
                for(size_t id=0;id<slice.size();id++)
                    data[begin+id]=slice[order[id]];
            }
            else
                data.insert(data.end(),slice.begin(),slice.end());
            if(slice_id==0)
                data.reserve(slice_num*slice.size());
        }
        size_t point_num=data.size()/slice_num;
        float minimum=INFINITY,maximum=-INFINITY;
        #pragma omp parallel for reduction(min:minimum) reduction(max:maximum)
        for(size_t id=0;id<data.size();id++)
            if(is_valid(data[id]))
            {
                minimum=min(minimum,data[id]);
                maximum=max(maximum,data[id]);
            }
        double range=(double)maximum-minimum;

        // 1d：slice依次接起来；1d-point-first：同一个点的各个slice挨在一起；2d：slice×点；
        // 2d-point-first：点×slice；3d：两条张量轴×点
        array_size_c size;
        size_t array_num=(slice_num+array_slice_num-1)/array_slice_num;
        if(slice_num%array_slice_num)
            throw runtime_error("slice数必须能被-array-slice-num整除");
        if(layout=="2d")
            size={point_num,array_slice_num,1};
        else if(layout=="2d-point-first")
            size={array_slice_num,point_num,1};
        else if(layout=="3d")
            size={point_num,inner_slice_num,array_slice_num/inner_slice_num};
        else
            size={point_num*array_slice_num,1,1};
        if(layout=="1d-point-first"||layout=="2d-point-first")
        {
            vector<float> reordered(data.size());
            #pragma omp parallel for
            for(size_t array_id=0;array_id<array_num;array_id++)
                for(size_t point_id=0;point_id<point_num;point_id++)
                    for(size_t slice_id=0;slice_id<array_slice_num;slice_id++)
                        reordered[array_id*size.count()+point_id*array_slice_num+slice_id]=
                            data[array_id*size.count()+slice_id*point_num+point_id];
            data.swap(reordered);
        }

        // 数据文件里缺失的位置统一存missing_value。-missing-fill给出原来在这些位置存的数时，压缩前先恢复成它
        string missing_fill=arguments.get("-missing-fill","keep");
        // 有的压缩器会按整块写重建值，超出数组末尾一点
        float*device_input=device_allocate<float>(size.count()+4096);
        float*device_output=device_allocate<float>(size.count()+4096);
        float*device_mask=missing_fill=="keep"?device_input:device_allocate<float>(size.count());
        vector<float> filled(missing_fill=="keep"?0:size.count());
        unique_ptr<codec_c> codec=make_codec(size,option);
        value_range_c value_range;
        vector<double> requested_bounds;
        string bound_text;
        stringstream bound_stream(arguments.get("-bounds"));
        while(getline(bound_stream,bound_text,','))
            requested_bounds.push_back(stod(bound_text));
        vector<statistics_c> totals(requested_bounds.size());
        float device_minimum=INFINITY,device_maximum=-INFINITY;
        // 每个数组只上传一次，在上面测完全部误差界
        for(size_t array_id=0;array_id<array_num;array_id++)
        {
            size_t byte_num=size.count()*sizeof(float);
            const float*input=data.data()+array_id*size.count();
            check_cuda(cudaMemcpy(device_mask,input,byte_num,cudaMemcpyHostToDevice),"上传");
            if(!filled.empty())
            {
                float fill=stof(missing_fill);
                #pragma omp parallel for
                for(size_t id=0;id<size.count();id++)
                    filled[id]=is_valid(input[id])?input[id]:fill;
                check_cuda(cudaMemcpy(device_input,filled.data(),byte_num,cudaMemcpyHostToDevice),"上传");
            }
            for(size_t bound_id=0;bound_id<requested_bounds.size();bound_id++)
            {
                double bound=codec->fixed_rate()?requested_bounds[bound_id]:requested_bounds[bound_id]*range;
                vector<double> compression_times,decompression_times,range_times;
                size_t compressed_bytes=0;
                for(int run_id=0;run_id<warmup_num+repeat_num;run_id++)
                {
                    // 相对误差界要先知道值域才能换成绝对误差界，和UNSZ一样算进压缩时间
                    double range_time=measure([&]
                    {
                        value_range.run(device_mask,size.count(),missing_value,valid_minimum);
                    });
                    codec->reset();
                    double time=measure([&]{compressed_bytes=codec->compress(device_input,bound);});
                    if(run_id>=warmup_num)
                    {
                        compression_times.push_back(time);
                        range_times.push_back(range_time);
                    }
                }
                device_minimum=min(device_minimum,value_range.minimum);
                device_maximum=max(device_maximum,value_range.maximum);
                cudaMemset(device_output,0,byte_num);
                codec->prepare_decompression();
                for(int run_id=0;run_id<warmup_num+repeat_num;run_id++)
                {
                    double time=measure([&]{codec->decompress(device_output);});
                    if(run_id>=warmup_num)
                        decompression_times.push_back(time);
                }
                check_cuda(cudaGetLastError(),"压缩或解压");
                // 允许单精度舍入带来的一点超出，和以前CPU实验的检查标准一样
                error_statistics_c errors=compute_error_statistics(device_input,device_mask,device_output,size.count(),
                    1.01*bound,missing_value,valid_minimum);
                statistics_c&total=totals[bound_id];
                total.compressed_bytes+=compressed_bytes;
                total.valid_num+=errors.valid_num;
                total.exceeded_num+=errors.exceeded_num;
                total.squared_error+=errors.squared_error;
                total.max_error=max(total.max_error,errors.max_error);
                total.valid_exceeded_num+=errors.valid_exceeded_num;
                total.valid_max_error=max(total.valid_max_error,errors.valid_max_error);
                // 固定码率的压缩器不用误差界，也就不用求值域
                double range_time=codec->fixed_rate()?0:median(range_times);
                total.range_time+=range_time;
                total.compression_time+=median(compression_times)+range_time;
                total.decompression_time+=median(decompression_times);
            }
        }
        if(device_minimum!=minimum||device_maximum!=maximum)
            throw runtime_error("GPU上求出的值域和CPU不同");
        for(size_t bound_id=0;bound_id<requested_bounds.size();bound_id++)
        {
            const statistics_c&total=totals[bound_id];
            double requested=requested_bounds[bound_id],bound=codec->fixed_rate()?requested:requested*range;
            double input_bytes=(double)data.size()*sizeof(float);
            double psnr=-10*log10(total.squared_error/total.valid_num/(range*range));
            double max_error_over_eb=codec->fixed_rate()?0:total.max_error/bound;
            printf("GPU BASELINE field=%s layout=%s order=%s option=%s requested=%.9g ",field.c_str(),layout.c_str(),
                point_order.c_str(),option.c_str(),requested);
            printf("values=%zu valid_values=%zu range=%.9g compressed_bytes=%zu compression_ratio=%.4f psnr=%.4f ",
                data.size(),total.valid_num,range,total.compressed_bytes,input_bytes/total.compressed_bytes,psnr);
            printf("valid_squared_error=%.9g max_error_over_eb=%.6g exceeded_values=%zu ",total.squared_error,
                max_error_over_eb,codec->fixed_rate()?0:total.exceeded_num);
            printf("valid_max_error_over_eb=%.6g valid_exceeded_values=%zu ",
                codec->fixed_rate()?0:total.valid_max_error/bound,codec->fixed_rate()?0:total.valid_exceeded_num);
            printf("compression_time=%.9g decompression_time=%.9g ",total.compression_time,total.decompression_time);
            printf("compression_GBps=%.3f decompression_GBps=%.3f range_time=%.9g\n",
                input_bytes/total.compression_time/1e9,input_bytes/total.decompression_time/1e9,total.range_time);
        }
        fflush(stdout);
        cudaFree(device_input);
        cudaFree(device_output);
    }
    catch(const exception&error)
    {
        fprintf(stderr,"错误：%s\n",error.what());
        return 1;
    }
}
