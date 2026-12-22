#define main fz_gpu_original_main
#include "../../third_party/FZ-GPU/src/fz.cu"
#undef main
#include "codec.hpp"

// 步骤和申请的数组照搬fz.cu的runFzgpu，只把申请、清零和检查移到计时以外
struct fz_gpu_codec_c:codec_c
{
    dim3 len{1,1,1};
    int num,padded_num,flag_num,chunk_num;
    cudaStream_t stream;
    uint16_t*codes,*compressed,*decoded_codes;
    bool*signs;
    uint32_t*flags,*offset_counter,*start_positions,*compressed_sizes;
    double bound=0;

    fz_gpu_codec_c(array_size_c size)
    {
        if(size.count()*2>=INT_MAX)
            throw std::runtime_error("FZ-GPU用int记大小，数组太大");
        len=dim3(size.x,size.y,size.z);
        num=(int)size.count();
        chunk_num=(num*2+4095)/4096;
        padded_num=chunk_num*2048;
        flag_num=padded_num*2/(16*32);
        cudaStreamCreate(&stream);
        codes=device_allocate<uint16_t>(padded_num);
        signs=device_allocate<bool>(padded_num);
        compressed=device_allocate<uint16_t>(padded_num);
        decoded_codes=device_allocate<uint16_t>(padded_num);
        flags=device_allocate<uint32_t>(flag_num);
        offset_counter=device_allocate<uint32_t>(1);
        start_positions=device_allocate<uint32_t>(chunk_num);
        compressed_sizes=device_allocate<uint32_t>(chunk_num);
    }
    ~fz_gpu_codec_c()
    {
        for(void*pointer:{(void*)codes,(void*)signs,(void*)compressed,(void*)decoded_codes,(void*)flags,
            (void*)offset_counter,(void*)start_positions,(void*)compressed_sizes})
            cudaFree(pointer);
        cudaStreamDestroy(stream);
    }
    void reset() override
    {
        cudaMemset(codes,0,sizeof(uint16_t)*padded_num);
        cudaMemset(flags,0,sizeof(uint32_t)*flag_num);
        cudaMemset(offset_counter,0,sizeof(uint32_t));
        cudaMemset(start_positions,0,sizeof(uint32_t)*chunk_num);
        cudaMemset(compressed_sizes,0,sizeof(uint32_t)*chunk_num);
    }
    void prepare_decompression() override{cudaMemset(decoded_codes,0,sizeof(uint16_t)*padded_num);}
    size_t compress(const float*input,double bound) override
    {
        this->bound=bound;
        float kernel_time;
        cusz::experimental::launch_construct_LorenzoI_var<float,uint16_t,float>((float*)input,codes,signs,len,bound,
            kernel_time,stream);
        compressionFusedKernel<<<dim3(chunk_num),dim3(32,32)>>>((uint32_t*)codes,(uint32_t*)compressed,offset_counter,
            flags,start_positions,compressed_sizes);
        uint32_t word_num=0;
        cudaMemcpy(&word_num,offset_counter,sizeof(uint32_t),cudaMemcpyDeviceToHost);
        return sizeof(uint32_t)*((size_t)flag_num+word_num+chunk_num);
    }
    void decompress(float*output) override
    {
        float kernel_time;
        decompressionFusedKernel<<<dim3(chunk_num),dim3(32,32)>>>((uint32_t*)compressed,(uint32_t*)decoded_codes,flags,
            start_positions);
        cusz::experimental::launch_reconstruct_LorenzoI_var<float,uint16_t,float>(signs,decoded_codes,output,len,bound,
            kernel_time,stream);
    }
};

std::unique_ptr<codec_c> make_codec(array_size_c size,const std::string&)
{
    return std::make_unique<fz_gpu_codec_c>(size);
}
