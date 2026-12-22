#pragma once
// 编译cuSZp时强制包含。它每次压缩、解压都在内部申请和释放显存，数据小时这比kernel还慢。
// 其他压缩器的工作区都在计时以外申请，所以这里让释放的显存留着给下一次用，预热以后计时里就没有申请显存的时间
#include <cuda_runtime.h>
#include <cstddef>
cudaError_t pooled_malloc(void**pointer,size_t byte_num);
cudaError_t pooled_free(void*pointer);
#define cudaMalloc(pointer,byte_num) pooled_malloc((void**)(pointer),(byte_num))
#define cudaFree(pointer) pooled_free(pointer)
