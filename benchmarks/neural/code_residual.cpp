// 给coordinate_network.py的残差码编码：每1M个码一段，各段用Huffman再用Zstd，多线程。编完解码回来写出，供检查
// 用法：code_residual <int32码的文件> <编码结果> <解码结果>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <zstd.h>
#include "../../c_codes/huffman.hpp"

using namespace std;

static double now()
{
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc,char**argv)
{
    if(argc!=4)
        return 1;
    ifstream input(argv[1],ios::binary|ios::ate);
    vector<int32_t> codes(input.tellg()/sizeof(int32_t)),decoded(codes.size());
    input.seekg(0);
    input.read((char*)codes.data(),codes.size()*sizeof(int32_t));
    constexpr size_t chunk_code_num=1<<20;
    size_t chunk_num=(codes.size()+chunk_code_num-1)/chunk_code_num;
    vector<vector<unsigned char>> chunks(chunk_num);
    vector<uint64_t> huffman_byte_nums(chunk_num);
    double start=now();
#pragma omp parallel for schedule(dynamic)
    for(size_t chunk=0;chunk<chunk_num;chunk++)
    {
        const int32_t*begin=codes.data()+chunk*chunk_code_num;
        size_t code_num=min(chunk_code_num,codes.size()-chunk*chunk_code_num);
        huffman_encoder_class<int32_t> encoder;
        encoder.preprocess_encode(begin,code_num);
        vector<unsigned char> encoded(code_num*(2*sizeof(int32_t)+1)+4096);
        unsigned char*cursor=encoded.data();
        encoder.save(cursor);
        encoder.encode(begin,code_num,cursor);
        huffman_byte_nums[chunk]=cursor-encoded.data();
        chunks[chunk].resize(ZSTD_compressBound(huffman_byte_nums[chunk]));
        chunks[chunk].resize(ZSTD_compress(chunks[chunk].data(),chunks[chunk].size(),encoded.data(),
            huffman_byte_nums[chunk],3));
    }
    double encoding_time=now()-start;
    start=now();
#pragma omp parallel for schedule(dynamic)
    for(size_t chunk=0;chunk<chunk_num;chunk++)
    {
        vector<unsigned char> encoded(huffman_byte_nums[chunk]);
        ZSTD_decompress(encoded.data(),encoded.size(),chunks[chunk].data(),chunks[chunk].size());
        huffman_encoder_class<int32_t> decoder;
        const unsigned char*cursor=encoded.data();
        decoder.load(cursor);
        decoder.decode(cursor,decoded.data()+chunk*chunk_code_num,
            min(chunk_code_num,codes.size()-chunk*chunk_code_num));
    }
    double decoding_time=now()-start;
    if(decoded!=codes)
    {
        fprintf(stderr,"错误：解码结果不同\n");
        return 1;
    }
    size_t byte_num=16*chunk_num;//每段记两个长度
    ofstream stream(argv[2],ios::binary),output(argv[3],ios::binary);
    for(const auto&chunk:chunks)
    {
        byte_num+=chunk.size();
        stream.write((const char*)chunk.data(),chunk.size());
    }
    output.write((const char*)decoded.data(),decoded.size()*sizeof(int32_t));
    printf("{\"bytes\":%zu,\"encoding_time\":%.6f,\"decoding_time\":%.6f}\n",byte_num,encoding_time,decoding_time);
}
