// 跨slice DAG的试压（见slice_dag_selection.tpp）：一个中心点的样本在一个slice上怎样预测和量化。
// 预测和量化一个点的代码CPU和GPU共用，所以两边的量化码和误差逐位相同
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include "canonical_math.hpp"

namespace unsz
{
    // 离中心点最近的core_num个点是核心点，再往外core_num*halo_ratio个是外围点。一起按预测顺序试压，只统计核心点。
    // 外围让核心点的参考点也带着压缩误差
    constexpr uint32_t slice_dag_patch_core_num=16,slice_dag_patch_halo_ratio=3;
    constexpr uint32_t slice_dag_patch_target_num=slice_dag_patch_core_num*(1+slice_dag_patch_halo_ratio);
    constexpr uint32_t slice_dag_piece_code_num=16;//估计大小时，样本的码每这么多个切成一片，见slice_dag_selection.tpp
    // 不可预测的点的码，和没有码的核心点（标签不是0）。别的码都比这两个数大
    constexpr int32_t slice_dag_unpredictable_code=std::numeric_limits<int32_t>::min();
    constexpr int32_t slice_dag_no_code=slice_dag_unpredictable_code+1;

    // 一个中心点的样本。里面的点从0开始编号：前target_num个是核心点和外围点，按预测顺序，后面的只当参考点
    struct slice_dag_patch_c
    {
        uint32_t structure_id=0,sample_begin=0,point_num=0,target_num=0;
        uint64_t core_mask=0,rbf_mask=0;//第几位是1，就表示第几个点是核心点、有RBF权重
    };

    // 要试压的一个slice
    template<typename T_data,typename T_calc>
    struct slice_dag_trial_slice_c
    {
        uint32_t slice_index=0,source_num=0;
        uint32_t source_indices[2]={0,0};
        int32_t source_slots[2]={-1,-1};//参考slice也试压时是它在试压列表里的位置；-1表示没试压，用原始值
        int32_t evaluated_index=-1;//第几个评估slice；-1表示只为了给别的slice当参考
        T_calc source_weights[2]={0,0};
        T_data abs_eb=0,inverse_double_abs_eb=0;
        bool is_constant=false;
    };

    struct slice_dag_patch_result_c
    {
        double squared_error=0;
        uint32_t code_num=0,unpredictable_num=0,label_num=0,label_error_num=0;
    };

    // 一个评估slice在全部中心点上的结果汇总
    struct slice_dag_trial_total_c
    {
        double squared_error=0,label_bits=0;//label_bits是整个slice的标签估计要多少比特
        uint64_t rice_bit_num=0;//样本的量化码用Rice编码后的比特数，不可预测的点按0算
        uint32_t code_num=0,unpredictable_num=0,label_num=0,label_error_num=0;
    };

    // n个里选k个有多少种选法，取以2为底的对数。标签用枚举编码时，每个partition的位置大约要这么多比特
    UNSZ_HOST_DEVICE inline double log2_combination(uint64_t n,uint64_t k)
    {
        if(k==0||k==n)
            return 0;
#ifdef __CUDA_ARCH__
        return (lgamma((double)n+1)-lgamma((double)k+1)-lgamma((double)(n-k)+1))/log(2.0);
#else
        int sign;//lgamma会写全局变量signgam，几个线程同时调用时有数据竞争，lgamma_r不写
        return (lgamma_r((double)n+1,&sign)-lgamma_r((double)k+1,&sign)-lgamma_r((double)(n-k)+1,&sign))/log(2.0);
#endif
    }

    // 一个partition的标签估计要多少比特：预测错的个数按样本比例放大到整个partition。varying_fraction是有变化的点占多少
    UNSZ_HOST_DEVICE inline double slice_dag_label_bits(uint32_t label_error_num,uint32_t label_num,
        double varying_fraction,uint64_t target_num)
    {
        double error_num=floor((double)label_error_num/label_num*varying_fraction*target_num+0.5);
        return log2_combination(target_num,error_num<target_num?(uint64_t)error_num:target_num);
    }

    // 各中心点的预测目标的参考点和权重：第patch*slice_dag_patch_target_num+i个预测目标的在它乘以reference_num处开始
    template<typename T_calc>
    struct slice_dag_patch_references_c
    {
        uint32_t reference_num=0;//最多几个参考点
        const uint8_t*counts=nullptr;
        const uint16_t*ids=nullptr;//中心点的样本里的编号
        const T_calc*weights=nullptr;
    };

    // 用RBF权重预测一个数值，和predict_from_usable_references的结果相同。is_valid(id)是这个参考点能不能用
    template<typename T_data,typename T_calc,typename F_valid>
    UNSZ_HOST_DEVICE inline T_data predict_slice_dag_value(bool has_rbf_weights,uint32_t ref_num,uint32_t reference_num,
        const uint16_t*ids,const T_calc*weights,const T_data*data,F_valid is_valid)
    {
        uint32_t nearest=0;
        while(nearest<ref_num&&!is_valid(ids[nearest]))
            nearest++;
        if(nearest==ref_num)
            return 0;
        T_data nearest_value=data[ids[nearest]];
        if(!has_rbf_weights||ref_num<reference_num)
            return nearest_value;
        usable_reference_sum_c<T_calc> sum;
        bool all_usable=true;
        for(uint32_t index=0;index<ref_num;index++)
        {
            if(!is_valid(ids[index]))
            {
                all_usable=false;
                continue;
            }
            sum.add(weights[index],(T_calc)data[ids[index]]);
        }
        return sum.predict(all_usable,nearest_value);
    }

    // 量化一个点，返回量化码，reconstructed是重建值。规则和quantize_or_store_unpredictable相同
    template<typename T_data>
    UNSZ_HOST_DEVICE inline int32_t quantize_slice_dag_value(T_data original,T_data prediction,T_data abs_eb,
        T_data inverse_double_abs_eb,T_data&reconstructed)
    {
        T_data scaled_error=(original-prediction)*inverse_double_abs_eb;
        if(scaled_error>(T_data)slice_dag_unpredictable_code&&scaled_error<-(T_data)slice_dag_unpredictable_code)
        {
            int32_t quantized_error=(int32_t)lrintf((float)scaled_error);
            reconstructed=prediction+(T_data)quantized_error*((T_data)2*abs_eb);
            T_data error=original-reconstructed;
            if((error<0?-error:error)<=abs_eb)
                return quantized_error;
        }
        reconstructed=original;
        return slice_dag_unpredictable_code;
    }

    // 在CPU上试压一个中心点在一个slice上的样本，GPU上是slice_dag_trial_kernel。各数组都从这个中心点的第0个点开始，
    // two_labels是false时不用标签。current写重建值，residual写跨slice预测的残差，has_baseline写能不能用跨slice预测，
    // 后面的slice和点要用。codes是空指针时不统计，否则第i个核心点的量化码写在codes[i]，一共slice_dag_patch_core_num个位置
    template<typename T_data,typename T_calc>
    void try_slice_dag_patch(const slice_dag_patch_c&patch,uint32_t patch_index,
        const slice_dag_patch_references_c<T_calc>&references,const T_calc*eb_multipliers,
        const T_calc*inverse_eb_multipliers,const slice_dag_trial_slice_c<T_data,T_calc>&slice,bool two_labels,
        const T_data*original,const uint8_t*labels,const T_data*const source_values[2],
        const uint8_t*const source_labels[2],bool use_spatial_residual,T_data*current,T_data*residual,
        uint8_t*has_baseline,int32_t*codes,slice_dag_patch_result_c&result)
    {
        uint64_t target_begin=(uint64_t)patch_index*slice_dag_patch_target_num;
        auto is_value=[&](uint32_t id){return !two_labels||labels[id]==0;};
        auto reference_ids=[&](uint32_t target)
        {
            return references.ids+(target_begin+target)*references.reference_num;
        };
        auto reference_weights=[&](uint32_t target)
        {
            return references.weights+(target_begin+target)*references.reference_num;
        };
        // 标签：参考slice一致时沿用它们的标签，不一致或者没有参考slice时用slice内预测
        for(uint32_t target=0;codes&&two_labels&&target<patch.target_num;target++)
        {
            if(!(patch.core_mask>>target&1))
                continue;
            uint32_t predicted_label;
            if(slice.source_num>0&&source_labels[0][target]==source_labels[1][target])
                predicted_label=source_labels[0][target];
            else
            {
                T_calc prediction=0;
                for(uint32_t index=0;index<references.counts[target_begin+target];index++)
                    prediction+=reference_weights(target)[index]*(T_calc)labels[reference_ids(target)[index]];
                predicted_label=prediction>(T_calc)0.5;
            }
            result.label_num++;
            result.label_error_num+=predicted_label!=labels[target];
        }
        for(uint32_t index=0;codes&&index<slice_dag_patch_core_num;index++)
            codes[index]=slice_dag_no_code;
        // 单标签、只用跨slice预测、不加残差补偿时，预测值只来自参考slice里的同一个点，用不到周围的点，只做核心点
        bool only_core=!two_labels&&slice.source_num>0&&!use_spatial_residual;
        uint32_t point_num=only_core?patch.target_num:patch.point_num;
        for(uint32_t id=0;id<point_num;id++)
            current[id]=original[id];
        if(slice.is_constant)
            return;
        // 跨slice预测值先放在residual里，量化以后换成残差。自己和参考slice在这个点上都是标签0时才能用
        for(uint32_t id=0;id<point_num;id++)
        {
            bool usable=slice.source_num>0&&is_value(id)&&
                (!two_labels||(source_labels[0][id]==0&&source_labels[1][id]==0));
            has_baseline[id]=usable;
            if(usable)
                residual[id]=(T_data)(slice.source_weights[0]*(T_calc)source_values[0][id]+
                    slice.source_weights[1]*(T_calc)source_values[1][id]);
        }
        // 单标签时，只用跨slice预测、不加残差补偿的点不收紧误差界
        auto quantize=[&](uint32_t id,T_data prediction)
        {
            T_data abs_eb=slice.abs_eb,inverse_double_abs_eb=slice.inverse_double_abs_eb;
            if(two_labels||!has_baseline[id]||use_spatial_residual)
            {
                abs_eb*=eb_multipliers[id];
                inverse_double_abs_eb*=inverse_eb_multipliers[id];
            }
            int32_t code=quantize_slice_dag_value(original[id],prediction,abs_eb,inverse_double_abs_eb,current[id]);
            if(has_baseline[id])
                residual[id]=current[id]-residual[id];
            return code;
        };
        // 只当参考点的点不做slice内预测，但也要带上误差，否则残差补偿显得比实际准，大小会估低一成左右
        for(uint32_t id=patch.target_num;id<point_num;id++)
            if(is_value(id))
                quantize(id,has_baseline[id]?residual[id]:(T_data)0);
        uint32_t core_index=0;
        for(uint32_t target=0;target<patch.target_num;target++)
        {
            bool is_core=patch.core_mask>>target&1;
            core_index+=is_core;
            if(!is_value(target)||(only_core&&!is_core))
                continue;
            bool has_rbf_weights=patch.rbf_mask>>target&1;
            uint32_t ref_num=references.counts[target_begin+target];
            T_data prediction=has_baseline[target]?residual[target]:(T_data)0;
            if(!has_baseline[target])
                prediction=predict_slice_dag_value(has_rbf_weights,ref_num,references.reference_num,
                    reference_ids(target),reference_weights(target),current,is_value);
            else if(use_spatial_residual)
                prediction+=predict_slice_dag_value(has_rbf_weights,ref_num,references.reference_num,
                    reference_ids(target),reference_weights(target),residual,
                    [&](uint32_t id){return has_baseline[id]!=0;});
            int32_t code=quantize(target,prediction);
            if(!codes||!is_core)
                continue;
            codes[core_index-1]=code;
            result.code_num++;
            result.unpredictable_num+=code==slice_dag_unpredictable_code;
            double error=(double)original[target]-(double)current[target];
            result.squared_error+=error*error;
        }
    }
}
