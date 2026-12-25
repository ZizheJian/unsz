#pragma once
#include <cstddef>

struct value_range_c
{
    static constexpr unsigned block_num=1024;
    float*results=nullptr;
    float minimum=0,maximum=0;

    value_range_c();
    ~value_range_c();
    void run(const float*values,size_t value_num,float missing_value,float valid_minimum);
};
