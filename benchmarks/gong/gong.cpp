// 按论文重写的Gong等人的方法（A General Framework for Error-controlled Unstructured Scientific Data Compression，
// e-Science 2024）。field先平均到规则网格上，网格上的值和每个点剩下的误差分别用SZ3压。作者的代码是用MGARD的ADIOS2插件
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include <SZ3/api/sz.hpp>

using namespace std;

static double now()
{
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

template<typename T>
static vector<T> read_file(const string&path)
{
    ifstream input(path,ios::binary|ios::ate);
    if(!input)throw runtime_error("读不了"+path);
    vector<T> values(input.tellg()/sizeof(T));
    input.seekg(0);
    input.read((char*)values.data(),values.size()*sizeof(T));
    return values;
}

static vector<string> split(const string&text)
{
    vector<string> parts;
    for(size_t begin=0;begin<text.size();)
    {
        size_t end=min(text.find(',',begin),text.size());
        parts.push_back(text.substr(begin,end-begin));
        begin=end+1;
    }
    return parts;
}

struct grid_c
{
    // 每个点对应x1里的第几个数，x1里每个数由几个点平均而来
    vector<uint32_t> node_of_point;
    vector<uint32_t> point_num_of_node;
    // x1的形状。有点的格子够多时是整个网格，否则是一维的，只存有点的格子（论文里的变体）
    vector<size_t> dims;
    double visited_fraction=0;

    // 算法1和算法2：percentile是网格间距取边长的百分位数，visited_threshold是用整个网格所需的有点格子的比例
    void build(const vector<float>&coords,const vector<int32_t>&connectivity,int cell_size,double percentile,
        double visited_threshold)
    {
        size_t point_num=coords.size()/3,cell_num=connectivity.size()/cell_size;
        // 边太多时每隔几个cell取一个，只用来估计百分位数
        size_t stride=cell_num*cell_size*(cell_size-1)/2/50000000+1;
        const double max_node_num=1<<20;
        vector<uint32_t> index[3];
#pragma omp parallel for num_threads(3)
        for(int dim=0;dim<3;dim++)
        {
            float low=INFINITY,high=-INFINITY;
            for(size_t point=0;point<point_num;point++)
            {
                low=min(low,coords[point*3+dim]);
                high=max(high,coords[point*3+dim]);
            }
            vector<float> lengths;
            for(size_t cell=0;cell<cell_num;cell+=stride)
                for(int a=0;a<cell_size;a++)
                    for(int b=0;b<a;b++)
                    {
                        size_t i=connectivity[cell*cell_size+a],j=connectivity[cell*cell_size+b];
                        // 四个编号表示三角形时，其中两个相同
                        if(i!=j)lengths.push_back(fabs(coords[i*3+dim]-coords[j*3+dim]));
                    }
            sort(lengths.begin(),lengths.end());
            // 网格一个方向上的格子太多时，加大百分位数
            double spacing=0;
            for(double k=percentile;k<=100;k++)
            {
                spacing=lengths[min(lengths.size()-1,(size_t)(k/100*lengths.size()))];
                if((high-low)<spacing*max_node_num)break;
            }
            index[dim].resize(point_num);
            if(high>low)
                for(size_t point=0;point<point_num;point++)
                    index[dim][point]=lround(((double)coords[point*3+dim]-low)/spacing);
            // 去掉一个点都没有的平面
            vector<uint32_t> new_index(*max_element(index[dim].begin(),index[dim].end())+1);
            for(uint32_t i:index[dim])
                new_index[i]=1;
            uint32_t plane_num=0;
            for(uint32_t&i:new_index)
                i=i?plane_num++:0;
            for(uint32_t&i:index[dim])
                i=new_index[i];
        }
        size_t axis_num[3];
        for(int dim=0;dim<3;dim++)
            axis_num[dim]=*max_element(index[dim].begin(),index[dim].end())+1;
        vector<uint64_t> node_id(point_num);
        for(size_t point=0;point<point_num;point++)
            node_id[point]=(index[0][point]*axis_num[1]+index[1][point])*axis_num[2]+index[2][point];
        vector<uint64_t> visited=node_id;
        sort(visited.begin(),visited.end());
        visited.erase(unique(visited.begin(),visited.end()),visited.end());
        visited_fraction=(double)visited.size()/axis_num[0]/axis_num[1]/axis_num[2];
        bool stores_whole_grid=visited_fraction>=visited_threshold;
        dims.clear();
        if(stores_whole_grid)
        {
            for(size_t num:axis_num)
                if(num>1)dims.push_back(num);
        }
        if(dims.empty())dims.push_back(visited.size());
        node_of_point.resize(point_num);
        point_num_of_node.assign(accumulate(dims.begin(),dims.end(),(size_t)1,multiplies<size_t>()),0);
        for(size_t point=0;point<point_num;point++)
        {
            node_of_point[point]=stores_whole_grid?node_id[point]:
                lower_bound(visited.begin(),visited.end(),node_id[point])-visited.begin();
            point_num_of_node[node_of_point[point]]++;
        }
    }
};

static vector<char> compress_array(const vector<double>&values,vector<size_t> dims,size_t slice_num,double bound)
{
    if(slice_num>1)dims.insert(dims.begin(),slice_num);
    SZ3::Config config;
    config.setDims(dims.begin(),dims.end());
    config.errorBoundMode=SZ3::EB_ABS;
    config.absErrorBound=bound;
    config.openmp=false;
    size_t byte_num=0;
    unique_ptr<char[]> bytes(SZ_compress<double>(config,values.data(),byte_num));
    return vector<char>(bytes.get(),bytes.get()+byte_num);
}

static vector<double> decompress_array(const vector<char>&bytes,size_t value_num)
{
    vector<double> values(value_num);
    double*output=values.data();
    SZ3::Config config;
    SZ_decompress<double>(config,bytes.data(),bytes.size(),output);
    return values;
}

struct stream_c
{
    vector<char> grid_bytes;
    vector<char> residual_bytes;
};

// 算法3：几个slice一起压。order是剩下的误差的存放顺序，空的表示按文件里的顺序
static stream_c compress(const grid_c&grid,const vector<uint32_t>&order,const vector<float>*slices,size_t slice_num,
    double grid_bound,double residual_bound)
{
    size_t point_num=grid.node_of_point.size(),node_num=grid.point_num_of_node.size();
    vector<double> grid_values(slice_num*node_num),residuals(slice_num*point_num);
    for(size_t slice=0;slice<slice_num;slice++)
    {
        double*nodes=&grid_values[slice*node_num];
        for(size_t point=0;point<point_num;point++)
            nodes[grid.node_of_point[point]]+=slices[slice][point];
        for(size_t node=0;node<node_num;node++)
            if(grid.point_num_of_node[node])nodes[node]/=grid.point_num_of_node[node];
        for(size_t i=0;i<point_num;i++)
        {
            size_t point=order.empty()?i:order[i];
            residuals[slice*point_num+i]=slices[slice][point]-nodes[grid.node_of_point[point]];
        }
    }
    stream_c stream;
    stream.grid_bytes=compress_array(grid_values,grid.dims,slice_num,grid_bound);
    stream.residual_bytes=compress_array(residuals,{point_num},slice_num,residual_bound);
    return stream;
}

// 算法4
static void decompress(const grid_c&grid,const vector<uint32_t>&order,const stream_c&stream,size_t slice_num,
    vector<float>*output)
{
    size_t point_num=grid.node_of_point.size(),node_num=grid.point_num_of_node.size();
    vector<double> grid_values=decompress_array(stream.grid_bytes,slice_num*node_num);
    vector<double> residuals=decompress_array(stream.residual_bytes,slice_num*point_num);
    for(size_t slice=0;slice<slice_num;slice++)
        for(size_t i=0;i<point_num;i++)
        {
            size_t point=order.empty()?i:order[i];
            output[slice][point]=grid_values[slice*node_num+grid.node_of_point[point]]+residuals[slice*point_num+i];
        }
}

// 和其他对手用的Morton顺序相同：坐标量化成21位整数，各维用同一个格子边长
static vector<uint32_t> morton_order(const vector<float>&coords)
{
    size_t point_num=coords.size()/3;
    float lower[3],extent=0;
    for(int dim=0;dim<3;dim++)
    {
        float low=INFINITY,high=-INFINITY;
        for(size_t point=0;point<point_num;point++)
        {
            low=min(low,coords[point*3+dim]);
            high=max(high,coords[point*3+dim]);
        }
        lower[dim]=low;
        extent=max(extent,high-low);
    }
    vector<pair<uint64_t,uint32_t>> keys(point_num);
    for(size_t point=0;point<point_num;point++)
    {
        uint64_t key=0;
        for(int dim=0;dim<3;dim++)
        {
            uint64_t cell=(double)(coords[point*3+dim]-lower[dim])/extent*((1<<21)-1);
            for(int bit=0;bit<21;bit++)
                key|=(cell>>bit&1)<<(bit*3+dim);
        }
        keys[point]={key,(uint32_t)point};
    }
    sort(keys.begin(),keys.end());
    vector<uint32_t> order(point_num);
    for(size_t i=0;i<point_num;i++)
        order[i]=keys[i].second;
    return order;
}

int main(int argc,char**argv)
{
    try
    {
        map<string,string> options;
        for(int i=1;i+1<argc;i+=2)
            options[argv[i]]=argv[i+1];
        string directory=options.at("-i");
        int slice_num=stoi(options.at("-slice-num"));
        // 几个slice放进一个数组，默认全部
        int array_slice_num=options.count("-array-slice-num")?stoi(options["-array-slice-num"]):slice_num;
        int array_num=slice_num/array_slice_num;
        int cell_size=stoi(options.at("-cell-size"));
        vector<string> relative_bounds=split(options.at("-bounds")),fields=split(options.at("-fields"));
        // 可以给几组，每组都压一遍，用来挑固定的设置
        vector<string> percentiles=split(options.at("-percentile")),grid_shares=split(options.at("-grid-share"));
        double visited_threshold=options.count("-visited-threshold")?stod(options["-visited-threshold"]):0.5;
        float missing_value=options.count("-missing-value")?stof(options["-missing-value"]):-99999.0f;
        vector<float> coords=read_file<float>(directory+"/coords.dat");
        vector<int32_t> connectivity=read_file<int32_t>(directory+"/conn.dat");
        size_t point_num=coords.size()/3;
        vector<uint32_t> order;
        if(options.count("-residual-order")&&options["-residual-order"]=="morton")order=morton_order(coords);
        vector<grid_c> grids(percentiles.size());
        for(size_t i=0;i<grids.size();i++)
        {
            double start=now();
            grids[i].build(coords,connectivity,cell_size,stod(percentiles[i]),visited_threshold);
            printf("GONG GRID percentile=%s points=%zu nodes=%zu ",percentiles[i].c_str(),point_num,
                grids[i].point_num_of_node.size());
            printf("visited_fraction=%.6g dimensions=%zu build_time=%.6f\n",grids[i].visited_fraction,
                grids[i].dims.size(),now()-start);
        }
        for(const string&field:fields)
        {
            vector<vector<float>> data(slice_num),restored(slice_num,vector<float>(point_num));
#pragma omp parallel for schedule(dynamic)
            for(int slice=0;slice<slice_num;slice++)
                data[slice]=read_file<float>(directory+"/"+field+".dat."+to_string(slice));
            for(const string&bound_text:relative_bounds)
                for(size_t setting=0;setting<percentiles.size()*grid_shares.size();setting++)
                {
                    const grid_c&grid=grids[setting/grid_shares.size()];
                    const string&grid_share=grid_shares[setting%grid_shares.size()];
                    double relative_bound=stod(bound_text),low=INFINITY,high=-INFINITY;
                    double start=now();
#pragma omp parallel for schedule(dynamic) reduction(min:low) reduction(max:high)
                    for(int slice=0;slice<slice_num;slice++)
                        for(float value:data[slice])
                            if(value!=missing_value)
                            {
                                low=min(low,(double)value);
                                high=max(high,(double)value);
                            }
                    double range=high-low,bound=range>0?relative_bound*range:numeric_limits<float>::min();
                    // 最后转成float还有舍入误差，先从误差界里扣掉
                    double array_bound=range>0?bound-max(fabs(low),fabs(high))*numeric_limits<float>::epsilon()/2:bound;
                    double grid_bound=stod(grid_share)*array_bound;
                    vector<stream_c> streams(array_num);
#pragma omp parallel for schedule(dynamic)
                    for(int i=0;i<array_num;i++)
                        streams[i]=compress(grid,order,&data[i*array_slice_num],array_slice_num,grid_bound,
                            array_bound-grid_bound);
                    double compression_time=now()-start;
                    start=now();
#pragma omp parallel for schedule(dynamic)
                    for(int i=0;i<array_num;i++)
                        decompress(grid,order,streams[i],array_slice_num,&restored[i*array_slice_num]);
                    double decompression_time=now()-start,squared_error=0,max_error=0;
                    uint64_t valid_num=0,grid_bytes=0,residual_bytes=0;
                    for(const stream_c&stream:streams)
                    {
                        grid_bytes+=stream.grid_bytes.size();
                        residual_bytes+=stream.residual_bytes.size();
                    }
                    // 缺失值的误差不算
#pragma omp parallel for schedule(dynamic) reduction(+:squared_error,valid_num) reduction(max:max_error)
                    for(int slice=0;slice<slice_num;slice++)
                        for(size_t point=0;point<point_num;point++)
                            if(data[slice][point]!=missing_value)
                            {
                                double error=fabs((double)data[slice][point]-restored[slice][point]);
                                max_error=max(max_error,error);
                                squared_error+=error*error;
                                valid_num++;
                            }
                    uint64_t value_num=(uint64_t)slice_num*point_num,compressed_bytes=grid_bytes+residual_bytes;
                    printf("GONG RESULT field=%s requested=%g percentile=%s grid_share=%s slices=%d values=%llu ",
                        field.c_str(),relative_bound,percentiles[setting/grid_shares.size()].c_str(),
                        grid_share.c_str(),slice_num,(unsigned long long)value_num);
                    printf("valid_values=%llu range=%.9g compressed_bytes=%llu grid_bytes=%llu residual_bytes=%llu ",
                        (unsigned long long)valid_num,range,(unsigned long long)compressed_bytes,
                        (unsigned long long)grid_bytes,(unsigned long long)residual_bytes);
                    printf("compression_ratio=%.4f psnr=%.4f valid_squared_error=%.9g max_error_over_eb=%.9g ",
                        value_num*4.0/compressed_bytes,-10*log10(squared_error/valid_num/(range*range)),squared_error,
                        range>0?max_error/bound:max_error);
                    printf("compression_time=%.6f decompression_time=%.6f\n",compression_time,decompression_time);
                    fflush(stdout);
                }
        }
    }
    catch(const exception&error)
    {
        fprintf(stderr,"错误：%s\n",error.what());
        return 1;
    }
}
