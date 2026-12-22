#include <cuda_runtime.h>
#include <map>
#include <unordered_map>

static std::multimap<size_t,void*> free_buffers;
static std::unordered_map<void*,size_t> buffer_bytes;

cudaError_t pooled_malloc(void**pointer,size_t byte_num)
{
    auto iterator=free_buffers.find(byte_num);
    if(iterator!=free_buffers.end())
    {
        *pointer=iterator->second;
        free_buffers.erase(iterator);
        return cudaSuccess;
    }
    cudaError_t error=cudaMalloc(pointer,byte_num);
    if(error==cudaSuccess)
        buffer_bytes[*pointer]=byte_num;
    return error;
}

cudaError_t pooled_free(void*pointer)
{
    if(pointer)
        free_buffers.emplace(buffer_bytes.at(pointer),pointer);
    return cudaSuccess;
}
