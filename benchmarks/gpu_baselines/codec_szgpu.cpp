#include "codec.hpp"
#include <szgpu/szgpu.h>

// SZ-GPU（论文里叫FSZ）只有一维接口
struct szgpu_codec_c:codec_c
{
    size_t num;
    szgpu_workspace_t*workspace=nullptr;
    unsigned char*stream;
    szgpu_compress_result_t result{};
    float bound=0;

    szgpu_codec_c(array_size_c size)
    {
        num=size.count();
        stream=device_allocate<unsigned char>(szgpu_max_compressed_bytes(num));
        check(szgpu_workspace_create(&workspace,num));
    }
    ~szgpu_codec_c()
    {
        szgpu_workspace_destroy(workspace);
        cudaFree(stream);
    }
    static void check(szgpu_status_t status)
    {
        if(status!=SZGPU_STATUS_OK)
            throw std::runtime_error(szgpu_status_string(status));
    }
    size_t compress(const float*input,double bound) override
    {
        this->bound=(float)bound;
        check(szgpu_compress(input,stream,num,this->bound,workspace,0,&result));
        return result.cmp_size;
    }
    void decompress(float*output) override
    {
        check(szgpu_decompress(output,stream,num,bound,&result,workspace,0));
    }
};

std::unique_ptr<codec_c> make_codec(array_size_c size,const std::string&)
{
    return std::make_unique<szgpu_codec_c>(size);
}
