// PT（Ren、Liang、Guo，Computer Graphics Forum 2024，arXiv 2312.06080）的重新实现，只支持三角形网格。
// 作者公开的C++版本（github.com/rcrcarissa/UnstructuredLossyCompression，79dd92f）里写死了一个数据集的大小，不能直接用。
// 路线照作者的程序：随机挑一个还没走过的三角形作起点，它3个顶点的值原样存。从起点深度优先遍历：每走到一个三角形，
// 用来时那个三角形的3个已解出的值，按重心坐标外推新的顶点，量化残差，再把旁边没走过的三角形都放进栈，编号最小的先走。
// 3个顶点都已经解出的三角形算走过了。栈空了还有点没解出时，另挑起点。论文的算法2只写了把编号最小的邻居放进栈，
// 作者的C++和Python程序都是全部放进去。量化码最后用Huffman和Zstd编码。
// 和作者的程序不同的地方，都对PT有利：
//   1. 他们遇到量化不了的值就结束这一段，另挑起点，所以路线随数据变，每段还要存结束标记。这里路线只由网格定，
//      一套网格算一次，所有slice共用，量化不了的值原样存。
//   2. slice之间互不依赖，用OpenMP并行。
//   3. 量化后检查还原值，超出误差界的也原样存，所以保证误差界。
//   4. 原样存的值也用Zstd压。论文里也是这样，作者的C++程序没有压。
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include <zstd.h>
#include "../../c_codes/huffman.hpp"

using namespace std;

static double now()
{
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

template<typename T>
static vector<T> read_file(const string&path)
{
    ifstream input(path,ios::binary|ios::ate);
    if(!input)
        throw runtime_error("打不开"+path);
    vector<T> values(input.tellg()/sizeof(T));
    input.seekg(0);
    input.read((char*)values.data(),values.size()*sizeof(T));
    return values;
}

// 遍历的第i步解出点point。references是用来外推的3个点，weights是重心坐标。is_seed为真时是起点的顶点，值原样存
struct step_c
{
    uint32_t point;
    bool is_seed;
    array<uint32_t,3> references;
    array<float,3> weights;
};

struct mesh_c
{
    uint32_t point_num=0;
    vector<float> coords;//每个点3个
    vector<array<uint32_t,3>> triangles;
    vector<array<int32_t,3>> neighbors;//第i个是第i个顶点对面的那条边另一侧的三角形，没有是-1

    // connectivity是边的列表，每条边两个点。三角形是两两相连的3个点
    void build_from_edges(const vector<int32_t>&connectivity)
    {
        vector<uint32_t> begins(point_num+1,0);
        for(int32_t point:connectivity)
            begins[point+1]++;
        partial_sum(begins.begin(),begins.end(),begins.begin());
        vector<uint32_t> adjacent(connectivity.size()),fill(begins.begin(),begins.end()-1);
        for(size_t edge=0;edge<connectivity.size();edge+=2)
        {
            adjacent[fill[connectivity[edge]]++]=connectivity[edge+1];
            adjacent[fill[connectivity[edge+1]]++]=connectivity[edge];
        }
#pragma omp parallel for schedule(dynamic,4096)
        for(uint32_t point=0;point<point_num;point++)
            sort(adjacent.begin()+begins[point],adjacent.begin()+begins[point+1]);
        vector<vector<array<uint32_t,3>>> parts(omp_get_max_threads());
#pragma omp parallel
        {
            vector<array<uint32_t,3>>&part=parts[omp_get_thread_num()];
#pragma omp for schedule(static)
            for(uint32_t a=0;a<point_num;a++)
                for(uint32_t i=begins[a];i<begins[a+1];i++)
                {
                    uint32_t b=adjacent[i];
                    if(b<=a)
                        continue;
                    for(uint32_t j=i+1;j<begins[a+1];j++)
                    {
                        uint32_t c=adjacent[j];
                        if(c>b&&binary_search(adjacent.begin()+begins[b],adjacent.begin()+begins[b+1],c))
                            part.push_back({a,b,c});
                    }
                }
        }
        for(const auto&part:parts)
            triangles.insert(triangles.end(),part.begin(),part.end());
        connect_triangles();
    }

    // 有公共边的三角形相邻
    void connect_triangles()
    {
        struct side_c
        {
            uint64_t edge;
            uint32_t triangle,corner;
        };
        vector<side_c> sides(triangles.size()*3);
#pragma omp parallel for schedule(static)
        for(size_t id=0;id<triangles.size();id++)
            for(uint32_t corner=0;corner<3;corner++)
            {
                uint64_t a=triangles[id][(corner+1)%3],b=triangles[id][(corner+2)%3];
                sides[id*3+corner]={min(a,b)<<32|max(a,b),(uint32_t)id,corner};
            }
        sort(sides.begin(),sides.end(),[](const side_c&a,const side_c&b)
        {
            return a.edge!=b.edge?a.edge<b.edge:a.triangle<b.triangle;
        });
        neighbors.assign(triangles.size(),{-1,-1,-1});
        for(size_t id=0;id+1<sides.size();id++)
            if(sides[id].edge==sides[id+1].edge)
            {
                neighbors[sides[id].triangle][sides[id].corner]=(int32_t)sides[id+1].triangle;
                neighbors[sides[id+1].triangle][sides[id+1].corner]=(int32_t)sides[id].triangle;
                id++;
            }
    }

    // p投影到三角形所在的平面上，求它的重心坐标
    bool barycentric(const array<uint32_t,3>&triangle,uint32_t p,array<float,3>&weights) const
    {
        double u[3],v[3],w[3],uu=0,uv=0,vv=0,wu=0,wv=0;
        for(uint32_t axis=0;axis<3;axis++)
        {
            double origin=coords[3ull*triangle[0]+axis];
            u[axis]=coords[3ull*triangle[1]+axis]-origin;
            v[axis]=coords[3ull*triangle[2]+axis]-origin;
            w[axis]=coords[3ull*p+axis]-origin;
            uu+=u[axis]*u[axis];
            uv+=u[axis]*v[axis];
            vv+=v[axis]*v[axis];
            wu+=w[axis]*u[axis];
            wv+=w[axis]*v[axis];
        }
        double determinant=uu*vv-uv*uv;
        if(!(determinant>1e-12*uu*vv))
            return false;
        double b=(wu*vv-wv*uv)/determinant,c=(wv*uu-wu*uv)/determinant;
        weights={(float)(1-b-c),(float)b,(float)c};
        return true;
    }

    vector<step_c> traverse() const
    {
        // 每个点在哪些三角形里
        vector<uint32_t> begins(point_num+1,0),incident(triangles.size()*3);
        for(const array<uint32_t,3>&triangle:triangles)
            for(uint32_t point:triangle)
                begins[point+1]++;
        partial_sum(begins.begin(),begins.end(),begins.begin());
        vector<uint32_t> fill(begins.begin(),begins.end()-1);
        for(uint32_t id=0;id<triangles.size();id++)
            for(uint32_t point:triangles[id])
                incident[fill[point]++]=id;
        vector<step_c> steps;
        steps.reserve(point_num);
        vector<uint8_t> known(point_num,0),unknown_nums(triangles.size(),3);//三角形的顶点都解出来就算走过了
        auto finish=[&](const step_c&step)
        {
            steps.push_back(step);
            if(known[step.point])
                return;
            known[step.point]=1;
            for(uint32_t k=begins[step.point];k<begins[step.point+1];k++)
                unknown_nums[incident[k]]--;
        };
        vector<uint32_t> seeds(triangles.size());
        iota(seeds.begin(),seeds.end(),0);
        shuffle(seeds.begin(),seeds.end(),mt19937_64(0));
        vector<pair<uint32_t,int32_t>> stack;//{三角形，从哪个三角形来}，起点是-1
        vector<uint8_t> in_stack(triangles.size()*3,0);//第i个三角形从它的第k个邻居来的那一项是不是在栈里
        for(uint32_t seed:seeds)
        {
            if(unknown_nums[seed]==0)
                continue;
            for(uint32_t point:triangles[seed])
                finish({point,true,{},{}});
            stack.assign(1,{seed,-1});
            while(!stack.empty())
            {
                auto [current,previous]=stack.back();
                stack.pop_back();
                if(previous>=0)
                    for(uint32_t side=0;side<3;side++)
                        if(neighbors[current][side]==previous)
                            in_stack[3ull*current+side]=0;
                if(unknown_nums[current]>0)
                {
                    step_c step{0,false,triangles[previous],{}};
                    for(uint32_t point:triangles[current])
                        if(!known[point])
                            step.point=point;
                    if(!barycentric(triangles[previous],step.point,step.weights))
                        step.weights={1,0,0};//来时的三角形退化成一条线，直接用它的一个顶点
                    finish(step);
                }
                array<int32_t,3> next=neighbors[current];
                sort(next.begin(),next.end(),greater<int32_t>());
                for(int32_t neighbor:next)
                {
                    if(neighbor<0||unknown_nums[neighbor]==0)
                        continue;
                    uint32_t side=0;
                    while(neighbors[neighbor][side]!=(int32_t)current)
                        side++;
                    // 同一对（三角形，从哪里来）已经在栈里时不再放
                    if(in_stack[3ull*neighbor+side])
                        continue;
                    in_stack[3ull*neighbor+side]=1;
                    stack.push_back({(uint32_t)neighbor,(int32_t)current});
                }
            }
        }
        // 不在任何三角形里的点
        for(uint32_t point=0;point<point_num;point++)
            if(!known[point])
                steps.push_back({point,true,{},{}});
        return steps;
    }
};

constexpr int32_t code_radius=32768;

static float predict(const step_c&step,const float*values)
{
    float prediction=0;
    for(uint32_t i=0;i<3;i++)
        if(step.weights[i]!=0)
            prediction+=step.weights[i]*values[step.references[i]];
    return prediction;
}

static vector<unsigned char> compress(const vector<step_c>&steps,uint32_t point_num,const float*data,double bound)
{
    vector<float> reconstructed(point_num),stored;
    vector<int32_t> codes;
    codes.reserve(steps.size());
    for(const step_c&step:steps)
    {
        float value=data[step.point];
        if(step.is_seed)
        {
            stored.push_back(value);
            reconstructed[step.point]=value;
            continue;
        }
        float prediction=predict(step,reconstructed.data());
        double scaled=((double)value-prediction)/(2*bound);
        int32_t code=0;//0表示原样存
        if(fabs(scaled)<code_radius-1)
        {
            int32_t rounded=(int32_t)lrint(scaled);
            float restored=(float)(prediction+rounded*2*bound);
            if(fabs((double)value-restored)<=bound)
            {
                code=rounded+code_radius;
                reconstructed[step.point]=restored;
            }
        }
        if(code==0)
        {
            stored.push_back(value);
            reconstructed[step.point]=value;
        }
        codes.push_back(code);
    }
    huffman_encoder_class<int32_t> encoder;
    encoder.preprocess_encode(codes.data(),codes.size());
    vector<unsigned char> encoded(codes.size()*(2*sizeof(int32_t)+1)+4096);
    unsigned char*cursor=encoded.data();
    encoder.save(cursor);
    encoder.encode(codes.data(),codes.size(),cursor);
    uint64_t stored_num=stored.size(),encoded_byte_num=cursor-encoded.data();
    encoded.resize(encoded_byte_num);
    const unsigned char*stored_bytes=(const unsigned char*)stored.data();
    encoded.insert(encoded.end(),stored_bytes,stored_bytes+stored_num*sizeof(float));
    vector<unsigned char> output(3*sizeof(uint64_t)+ZSTD_compressBound(encoded.size()));
    uint64_t header[3]={stored_num,encoded_byte_num,encoded.size()};
    memcpy(output.data(),header,sizeof(header));
    size_t byte_num=ZSTD_compress(output.data()+sizeof(header),output.size()-sizeof(header),encoded.data(),
        encoded.size(),3);
    if(ZSTD_isError(byte_num))
        throw runtime_error("Zstd压缩失败");
    output.resize(sizeof(header)+byte_num);
    return output;
}

static void decompress(const vector<step_c>&steps,const vector<unsigned char>&input,double bound,float*output)
{
    uint64_t header[3];
    memcpy(header,input.data(),sizeof(header));
    vector<unsigned char> encoded(header[2]);
    size_t byte_num=ZSTD_decompress(encoded.data(),encoded.size(),input.data()+sizeof(header),
        input.size()-sizeof(header));
    if(ZSTD_isError(byte_num)||byte_num!=encoded.size())
        throw runtime_error("Zstd解压失败");
    huffman_encoder_class<int32_t> decoder;
    const unsigned char*cursor=encoded.data();
    decoder.load(cursor);
    vector<int32_t> codes(count_if(steps.begin(),steps.end(),[](const step_c&step){return !step.is_seed;}));
    decoder.decode(cursor,codes.data(),codes.size());
    const int32_t*code=codes.data();
    const unsigned char*stored=encoded.data()+header[1];
    for(const step_c&step:steps)
        if(step.is_seed||*code==0)
        {
            memcpy(output+step.point,stored,sizeof(float));
            stored+=sizeof(float);
            code+=!step.is_seed;
        }
        else
            output[step.point]=(float)(predict(step,output)+(*code++-code_radius)*2*bound);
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
        // 逗号分开的几个误差界，和逗号分开的几个field
        auto split=[&](const string&text)
        {
            vector<string> parts;
            for(size_t begin=0;begin<text.size();)
            {
                size_t end=min(text.find(',',begin),text.size());
                parts.push_back(text.substr(begin,end-begin));
                begin=end+1;
            }
            return parts;
        };
        vector<string> relative_bounds=split(options.at("-bounds")),fields=split(options.at("-fields"));
        float missing_value=options.count("-missing-value")?stof(options["-missing-value"]):-99999.0f;
        mesh_c mesh;
        mesh.coords=read_file<float>(directory+"/coords.dat");
        mesh.point_num=mesh.coords.size()/3;
        vector<int32_t> connectivity=read_file<int32_t>(directory+"/conn.dat");
        double start=now();
        mesh.build_from_edges(connectivity);
        double build_time=now()-start;
        start=now();
        vector<step_c> steps=mesh.traverse();
        double traversal_time=now()-start;
        size_t predicted_num=count_if(steps.begin(),steps.end(),[](const step_c&step){return !step.is_seed;});
        printf("PT MESH points=%u triangles=%zu predicted_points=%zu threads=%d build_time=%.6f traversal_time=%.6f\n",
            mesh.point_num,mesh.triangles.size(),predicted_num,omp_get_max_threads(),build_time,traversal_time);
        uint32_t point_num=mesh.point_num;
        for(const string&field:fields)
        {
            vector<vector<float>> data(slice_num),restored(slice_num);
            vector<vector<unsigned char>> streams(slice_num);
            vector<float> minimums(slice_num),maximums(slice_num);
#pragma omp parallel for schedule(dynamic)
            for(int slice=0;slice<slice_num;slice++)
            {
                data[slice]=read_file<float>(directory+"/"+field+".dat."+to_string(slice));
                restored[slice].resize(point_num);
            }
            for(const string&bound_text:relative_bounds)
            {
                double relative_bound=stod(bound_text);
                fill(minimums.begin(),minimums.end(),INFINITY);
                fill(maximums.begin(),maximums.end(),-INFINITY);
                start=now();
#pragma omp parallel for schedule(dynamic)
                for(int slice=0;slice<slice_num;slice++)
                    for(float value:data[slice])
                        if(value!=missing_value)
                        {
                            minimums[slice]=min(minimums[slice],value);
                            maximums[slice]=max(maximums[slice],value);
                        }
                double range=(double)*max_element(maximums.begin(),maximums.end())-
                    *min_element(minimums.begin(),minimums.end());
                // 全是同一个数的field：误差界是0，用一个很小的数，除0以外都原样存
                double bound=range>0?relative_bound*range:numeric_limits<float>::min();
#pragma omp parallel for schedule(dynamic)
                for(int slice=0;slice<slice_num;slice++)
                    streams[slice]=compress(steps,mesh.point_num,data[slice].data(),bound);
                double compression_time=now()-start;
                start=now();
#pragma omp parallel for schedule(dynamic)
                for(int slice=0;slice<slice_num;slice++)
                    decompress(steps,streams[slice],bound,restored[slice].data());
                double decompression_time=now()-start;
                double squared_error=0,max_error=0;
                uint64_t compressed_bytes=0,valid_num=0;
#pragma omp parallel for schedule(dynamic) reduction(+:squared_error,compressed_bytes,valid_num) \
        reduction(max:max_error)
                for(int slice=0;slice<slice_num;slice++)
                {
                    compressed_bytes+=streams[slice].size();
                    for(uint32_t point=0;point<point_num;point++)
                    {
                        double error=fabs((double)data[slice][point]-restored[slice][point]);
                        max_error=max(max_error,error);
                        if(data[slice][point]!=missing_value)
                        {
                            valid_num++;
                            squared_error+=error*error;
                        }
                    }
                }
                uint64_t value_num=(uint64_t)slice_num*point_num;
                printf("PT RESULT field=%s requested=%g slices=%d values=%llu valid_values=%llu range=%.9g ",
                    field.c_str(),relative_bound,slice_num,
                    (unsigned long long)value_num,(unsigned long long)valid_num,range);
                printf("compressed_bytes=%llu compression_ratio=%.4f psnr=%.4f valid_squared_error=%.9g ",
                    (unsigned long long)compressed_bytes,value_num*4.0/compressed_bytes,
                    -10*log10(squared_error/valid_num/(range*range)),squared_error);
                printf("max_error_over_eb=%.9g compression_time=%.6f decompression_time=%.6f\n",
                    range>0?max_error/bound:max_error,compression_time,decompression_time);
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
