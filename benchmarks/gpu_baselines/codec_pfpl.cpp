#include "codec.hpp"
#include "pfpl_kernels.hpp"

// PFPL只有一维接口
struct pfpl_codec_c:codec_c
{
    int byte_num;
    unsigned char*stream;
    int*stream_bytes,*output_bytes,*carry;

    pfpl_codec_c(array_size_c size)
    {
        if(size.count()*sizeof(float)>=2147221529ULL)
            throw std::runtime_error("数组超过PFPL上游的大小限制");
        byte_num=(int)(size.count()*sizeof(float));
        stream=device_allocate<unsigned char>(pfpl_max_compressed_bytes(byte_num));
        stream_bytes=device_allocate<int>(1);
        output_bytes=device_allocate<int>(1);
        carry=device_allocate<int>(byte_num/16384+1);
    }
    ~pfpl_codec_c()
    {
        for(void*pointer:{(void*)stream,(void*)stream_bytes,(void*)output_bytes,(void*)carry})
            cudaFree(pointer);
    }
    size_t compress(const float*input,double bound) override
    {
        pfpl_compress(input,byte_num,stream,stream_bytes,carry,(float)bound);
        int result=0;
        check_cuda(cudaMemcpy(&result,stream_bytes,sizeof(int),cudaMemcpyDeviceToHost),"PFPL压缩");
        return (size_t)result;
    }
    void decompress(float*output) override{pfpl_decompress(stream,output,output_bytes);}
};

std::unique_ptr<codec_c> make_codec(array_size_c size,const std::string&)
{
    return std::make_unique<pfpl_codec_c>(size);
}
