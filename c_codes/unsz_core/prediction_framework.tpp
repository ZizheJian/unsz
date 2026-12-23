#pragma once

namespace unsz
{
    constexpr uint32_t cross_slice_reference_num(slice_prediction_mode_e mode)
    {
        if(mode==slice_prediction_mode_e::extrapolation||mode==slice_prediction_mode_e::extrapolation_spatial_residual)
            return 1;
        if(mode==slice_prediction_mode_e::interpolation||mode==slice_prediction_mode_e::interpolation_spatial_residual||mode==slice_prediction_mode_e::label_interpolation_spatial_residual)
            return 2;
        return 0;
    }

    // 每个slice的预测方式在运行时才确定，而压缩和解压的内层循环要针对每种方式单独编译。
    // 这里把运行时的标签数、数值和标签预测方式转换成编译期常量，调用function(two_labels,value_mode,label_mode)，三个参数都是integral_constant。
    // 两种标签时，标签和数值使用相同的参考slice。
    template<typename Function>
    void dispatch_prediction_framework(const prediction_framework_c&framework,Function function)
    {
        using mode_e=slice_prediction_mode_e;
        auto dispatch_value_mode=[&](auto two_labels,auto label_mode)
        {
            auto call=[&](auto value_mode)
            {
                constexpr uint32_t label_ref_num=cross_slice_reference_num(decltype(label_mode)::value),value_ref_num=cross_slice_reference_num(decltype(value_mode)::value);
                if constexpr(label_ref_num==0||value_ref_num==0||label_ref_num==value_ref_num)
                    function(two_labels,value_mode,label_mode);
                else
                    throw runtime_error("两种标签的标签和数值必须使用相同数量的参考slice，或其中一方只用空间预测");
            };
            switch(framework.value_mode)
            {
                case mode_e::independent:return call(integral_constant<mode_e,mode_e::independent>());
                case mode_e::extrapolation:return call(integral_constant<mode_e,mode_e::extrapolation>());
                case mode_e::interpolation:return call(integral_constant<mode_e,mode_e::interpolation>());
                case mode_e::extrapolation_spatial_residual:return call(integral_constant<mode_e,mode_e::extrapolation_spatial_residual>());
                case mode_e::interpolation_spatial_residual:return call(integral_constant<mode_e,mode_e::interpolation_spatial_residual>());
                default:throw runtime_error("未知的数值预测方式");
            }
        };
        if(!framework.has_label)
            return dispatch_value_mode(false_type(),integral_constant<mode_e,mode_e::not_applicable>());
        switch(framework.label_mode)
        {
            case mode_e::independent:return dispatch_value_mode(true_type(),integral_constant<mode_e,mode_e::independent>());
            case mode_e::extrapolation:return dispatch_value_mode(true_type(),integral_constant<mode_e,mode_e::extrapolation>());
            case mode_e::label_interpolation_spatial_residual:return dispatch_value_mode(true_type(),integral_constant<mode_e,mode_e::label_interpolation_spatial_residual>());
            default:throw runtime_error("未知的标签预测方式");
        }
    }

    // 当前slice的预测方式：没有参考slice时只用slice内预测，有一个时直接用它的值，有两个时插值
    template<typename T_coord,typename T_data>
    prediction_framework_c param_c<T_coord,T_data>::get_prediction_framework(uint32_t label_num) const
    {
        using mode_e=slice_prediction_mode_e;
        if(label_num==0)
            throw runtime_error("标签数量不能为0");
        prediction_framework_c framework;
        framework.has_label=label_num>1;
        uint8_t reference_num=value_reference_slices_vec[current_slice_index].source_num;
        bool uses_residual=slice_dag_choice.use_spatial_residual;
        if(reference_num==1)
            framework.value_mode=uses_residual?mode_e::extrapolation_spatial_residual:mode_e::extrapolation;
        else if(reference_num==2)
            framework.value_mode=uses_residual?mode_e::interpolation_spatial_residual:mode_e::interpolation;
        if(framework.has_label)
            framework.label_mode=reference_num==0?mode_e::independent:
                reference_num==1?mode_e::extrapolation:mode_e::label_interpolation_spatial_residual;
        return framework;
    }
}
