#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

inline void check_cuda(cudaError_t error,const char*step)
{
    if(error!=cudaSuccess)
        throw std::runtime_error(std::string(step)+"："+cudaGetErrorString(error));
}

template<typename T>
T*device_allocate(size_t num)
{
    void*pointer=nullptr;
    check_cuda(cudaMalloc(&pointer,num*sizeof(T)),"申请显存");
    return (T*)pointer;
}

// 一个数组的大小，x变化最快。一维时y=z=1
struct array_size_c
{
    size_t x=1,y=1,z=1;

    size_t count() const{return x*y*z;}
    int dim_num() const{return z>1?3:y>1?2:1;}
};

// 各压缩器的统一接口。输入、码流和重建值都在显存里。工作区在构造函数里申请，不计时
struct codec_c
{
    virtual ~codec_c(){}
    // 每次压缩、解压前的清零，不计时
    virtual void reset(){}
    // 返回压缩后的字节数。bound是绝对误差界，固定码率的压缩器把它当作每个值的比特数
    virtual size_t compress(const float*input,double bound)=0;
    // 解压前要按码流申请工作区的压缩器用，不计时
    virtual void prepare_decompression(){}
    virtual void decompress(float*output)=0;
    virtual bool fixed_rate() const{return false;}
};

// 每个可执行文件链接一个压缩器，由它实现
std::unique_ptr<codec_c> make_codec(array_size_c size,const std::string&option);
