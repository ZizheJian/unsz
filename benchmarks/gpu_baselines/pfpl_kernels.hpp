#pragma once
#include <cstddef>

// 上游的压缩和解压各是一个独立程序，有同名函数，所以分两个文件编译
size_t pfpl_max_compressed_bytes(size_t byte_num);
void pfpl_compress(const float*input,int byte_num,unsigned char*stream,int*stream_bytes,int*carry,float bound);
void pfpl_decompress(const unsigned char*stream,float*output,int*output_bytes);
