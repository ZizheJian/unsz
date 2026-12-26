#pragma once
#include <cstddef>
#include <cstdint>

// 原始文件里，一个月的数据是同一个点的各层挨在一起。这里把它改成每层的点挨在一起，restores为真时方向相反。
// order给出点的新顺序，为空时点的顺序不变
template<bool restores>
void month_transpose(const float*input,float*output,const uint32_t*order,size_t point_num,uint32_t slice_num);
