#include "codec.hpp"
#include <zfp.h>

// zfp的CUDA版本只支持固定码率，没有误差界
struct zfp_codec_c:codec_c
{
    array_size_c size;
    zfp_stream*zfp;
    bitstream*bits=nullptr;
    unsigned char*stream;
    size_t capacity,byte_num=0;

    zfp_codec_c(array_size_c size)
    {
        this->size=size;
        zfp=zfp_stream_open(nullptr);
        capacity=size.count()*sizeof(float)*5/4+65536;
        stream=device_allocate<unsigned char>(capacity);
        bits=stream_open(stream,capacity);
        zfp_stream_set_bit_stream(zfp,bits);
        if(!zfp_stream_set_execution(zfp,zfp_exec_cuda))
            throw std::runtime_error("zfp没有编译CUDA支持");
    }
    ~zfp_codec_c()
    {
        zfp_stream_close(zfp);
        stream_close(bits);
        cudaFree(stream);
    }
    bool fixed_rate() const override{return true;}
    zfp_field*field(float*data) const
    {
        int dim_num=size.dim_num();
        return dim_num==1?zfp_field_1d(data,zfp_type_float,size.x):
            dim_num==2?zfp_field_2d(data,zfp_type_float,size.x,size.y):
            zfp_field_3d(data,zfp_type_float,size.x,size.y,size.z);
    }
    size_t compress(const float*input,double rate) override
    {
        zfp_stream_set_rate(zfp,rate,zfp_type_float,size.dim_num(),zfp_false);
        zfp_field*description=field((float*)input);
        zfp_stream_rewind(zfp);
        byte_num=zfp_compress(zfp,description);
        zfp_field_free(description);
        if(!byte_num)
            throw std::runtime_error("zfp压缩失败");
        return byte_num;
    }
    void decompress(float*output) override
    {
        zfp_field*description=field(output);
        zfp_stream_rewind(zfp);
        size_t read=zfp_decompress(zfp,description);
        zfp_field_free(description);
        if(!read)
            throw std::runtime_error("zfp解压失败");
    }
};

std::unique_ptr<codec_c> make_codec(array_size_c size,const std::string&)
{
    return std::make_unique<zfp_codec_c>(size);
}
