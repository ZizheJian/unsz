#define main pfpl_original_compress_main
#define d_encode pfpl_encode_kernel
#include "../../third_party/PFPL/src/f32_abs_comp_gpu.cu"
#undef main
#include "pfpl_kernels.hpp"

static int pfpl_block_num()
{
    cudaDeviceProp property;
    cudaGetDeviceProperties(&property,0);
    return property.multiProcessorCount*(property.maxThreadsPerMultiProcessor/TPB);
}

size_t pfpl_max_compressed_bytes(size_t byte_num)
{
    size_t chunk_num=(byte_num+CS-1)/CS;
    return 3*sizeof(int)+chunk_num*sizeof(short)+chunk_num*CS;
}

// 步骤照搬上游main里计时的部分
void pfpl_compress(const float*input,int byte_num,unsigned char*stream,int*stream_bytes,int*carry,float bound)
{
    static const int block_num=pfpl_block_num();
    d_reset<<<1,1>>>();
    cudaMemset(carry,0,(byte_num+CS-1)/CS*sizeof(int));
    pfpl_encode_kernel<<<block_num,TPB>>>((const byte*)input,byte_num,(byte*)stream,stream_bytes,carry,bound,
        std::numeric_limits<float>::infinity());
}
