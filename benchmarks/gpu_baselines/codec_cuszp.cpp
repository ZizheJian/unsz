#include "codec.hpp"
#include <cuSZp.h>

// option是编码方式：plain、outlier或fixed。按数组的维数用1D、2D或3D
struct cuszp_codec_c:codec_c
{
    array_size_c size;
    cuszp_mode_t mode;
    cuszp_dim_t dim;
    uint3 dims;
    unsigned char*stream;
    size_t byte_num=0;
    float bound=0;

    cuszp_codec_c(array_size_c size,const std::string&option)
    {
        this->size=size;
        mode=option=="plain"?CUSZP_MODE_PLAIN:option=="fixed"?CUSZP_MODE_FIXED:CUSZP_MODE_OUTLIER;
        dim=(cuszp_dim_t)size.dim_num();
        dims=make_uint3((unsigned)size.x,(unsigned)size.y,(unsigned)size.z);
        stream=device_allocate<unsigned char>(size.count()*sizeof(float)*5/4+65536);
    }
    ~cuszp_codec_c(){cudaFree(stream);}
    size_t compress(const float*input,double bound) override
    {
        this->bound=(float)bound;
        cuSZp_compress((void*)input,stream,size.count(),&byte_num,this->bound,dim,dims,CUSZP_TYPE_FLOAT,mode);
        return byte_num;
    }
    void decompress(float*output) override
    {
        cuSZp_decompress(output,stream,size.count(),byte_num,bound,dim,dims,CUSZP_TYPE_FLOAT,mode);
    }
};

std::unique_ptr<codec_c> make_codec(array_size_c size,const std::string&option)
{
    return std::make_unique<cuszp_codec_c>(size,option);
}
