#include "codec.hpp"
#include <cusz.h>

// option是压缩流程：lorenzo（Lorenzo预测加默认的Huffman编码）、lorenzo-hf（Lorenzo预测加较早的Huffman编码）、
// hicr和hitp（cuSZ-Hi的样条插值加两级无损编码，只支持2D和3D）
struct cusz_codec_c:codec_c
{
    psz_len3 len;
    psz_ppl pipeline;
    cudaStream_t cuda_stream;
    psz_ctx*compressor;
    psz_ctx*decompressor=nullptr;
    psz_header header{};
    uint8_t*stream=nullptr;
    size_t byte_num=0;

    cusz_codec_c(array_size_c size,const std::string&option)
    {
        len={size.x,size.y,size.z};
        if(option=="hicr")
            pipeline={SplineY25,HistGeneric,HF_r2,LC_RTR};
        else if(option=="hitp")
            pipeline={SplineY25,HistNull,LC_TCMS,LC_BITR};
        else if(option=="lorenzo-hf")
            pipeline={Lorenzo,HistGeneric,HF_r2,CodecNull};
        else
            pipeline={Lorenzo,HistGeneric,HFR_PBKC,CodecNull};
        check_cuda(cudaStreamCreate(&cuda_stream),"建立stream");
        compressor=pipeline.codec2==CodecNull?psz_compress_init(F4,len,cuda_stream):
            psz_compress_init_3stage(F4,len,cuda_stream);
        if(!compressor)
            check(psz_last_error());
    }
    ~cusz_codec_c()
    {
        if(decompressor)
            psz_free(decompressor);
        psz_free(compressor);
        cudaStreamDestroy(cuda_stream);
    }
    static void check(int error)
    {
        if(error!=PSZ_SUCCESS)
            throw std::runtime_error(psz_error_string(error));
    }
    void reset() override{check(psz_compress_reset(compressor));}
    size_t compress(const float*input,double bound) override
    {
        check(psz_compress_process_float(compressor,pipeline,bound,(float*)input));
        check(psz_compress_archive(compressor,&header,&stream,&byte_num));
        return byte_num;
    }
    void decompress(float*output) override
    {
        check(psz_decompress_process_float(decompressor,stream,byte_num,output));
    }
    // 解压的工作区要知道文件头才能申请，所以在压缩以后、计时以前建立
    void prepare_decompression() override
    {
        if(decompressor)
            psz_free(decompressor);
        decompressor=psz_decompress_init(&header,cuda_stream);
        if(!decompressor)
            check(psz_last_error());
    }
};

std::unique_ptr<codec_c> make_codec(array_size_c size,const std::string&option)
{
    return std::make_unique<cusz_codec_c>(size,option);
}
