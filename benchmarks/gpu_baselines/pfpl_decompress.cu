#define main pfpl_original_decompress_main
#define d_decode pfpl_decode_kernel
#include "../../third_party/PFPL/src/f32_abs_decomp_gpu.cu"
#undef main
#include "pfpl_kernels.hpp"

void pfpl_decompress(const unsigned char*stream,float*output,int*output_bytes)
{
    static int block_num=0;
    if(!block_num)
    {
        cudaDeviceProp property;
        cudaGetDeviceProperties(&property,0);
        block_num=property.multiProcessorCount*(property.maxThreadsPerMultiProcessor/TPB);
    }
    d_reset<<<1,1>>>();
    pfpl_decode_kernel<<<block_num,TPB>>>((const byte*)stream,(byte*)output,output_bytes);
}
