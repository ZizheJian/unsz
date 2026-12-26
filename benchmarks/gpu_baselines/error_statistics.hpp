#pragma once
#include <cstddef>

struct error_statistics_c
{
    size_t valid_num=0,exceeded_num=0,valid_exceeded_num=0;
    double squared_error=0,max_error=0,valid_max_error=0;
};

// 在GPU上逐个值比较原始值和重建值。limit是算超界的误差。平方误差和带valid的几项只算有效值，有没有效看mask里的值，
// 它和original只在缺失的位置可以不同
error_statistics_c compute_error_statistics(const float*original,const float*mask,const float*reconstructed,
    size_t value_num,double limit,float missing_value,float valid_minimum);
