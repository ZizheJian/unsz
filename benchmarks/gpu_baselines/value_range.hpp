#pragma once
#include <cstddef>
#include <cstdint>

struct value_range_c
{
    uint32_t*result=nullptr;//最小值和最大值，存成大小次序不变的无符号整数
    float minimum=0,maximum=0;

    value_range_c();
    ~value_range_c();
    void run(const float*values,size_t value_num,float missing_value,float valid_minimum);
};
