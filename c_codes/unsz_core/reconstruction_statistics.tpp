#pragma once

namespace unsz
{
    inline void merge_reconstruction_statistics(reconstruction_statistics_c&total,const reconstruction_statistics_c&part)
    {
        total.point_num+=part.point_num;
        total.squared_error+=part.squared_error;
        total.minimum=min(total.minimum,part.minimum);
        total.maximum=max(total.maximum,part.maximum);
        total.valid_point_num+=part.valid_point_num;
        total.valid_squared_error+=part.valid_squared_error;
        total.valid_minimum=min(total.valid_minimum,part.valid_minimum);
        total.valid_maximum=max(total.valid_maximum,part.valid_maximum);
        if(part.max_error_ratio>total.max_error_ratio)
        {
            total.max_error_ratio=part.max_error_ratio;
            total.max_error=part.max_error;
            total.max_error_abs_eb=part.max_error_abs_eb;
            total.max_error_point_id=part.max_error_point_id;
            total.max_error_label_id=part.max_error_label_id;
        }
    }

    inline double reconstruction_psnr(const reconstruction_statistics_c&statistics)
    {
        if(statistics.point_num==0)
            return numeric_limits<double>::quiet_NaN();
        double mse=statistics.squared_error/statistics.point_num;
        if(mse==0)
            return numeric_limits<double>::infinity();
        return 10*log10(pow(statistics.maximum-statistics.minimum,2)/mse);
    }

    inline double normalized_reconstruction_psnr(double normalized_squared_error,uint64_t value_num)
    {
        if(value_num==0)
            return numeric_limits<double>::quiet_NaN();
        if(normalized_squared_error==0)
            return numeric_limits<double>::infinity();
        return -10*log10(normalized_squared_error/value_num);
    }

    // 一个点的误差。逐位相同时是0（无穷大减无穷大、NaN减NaN得不到0）
    template<typename T_data>
    double reconstruction_error(T_data original,T_data reconstructed)
    {
        return memcmp(&original,&reconstructed,sizeof(T_data))==0?0:(double)original-reconstructed;
    }

    // 误差是误差界的几倍。误差是NaN，说明NaN没有原样恢复，或者普通的值变成了NaN
    inline double reconstruction_error_ratio(double error,double abs_eb)
    {
        if(error==0)
            return 0;
        return abs_eb>0&&!isnan(error)?abs(error)/abs_eb:numeric_limits<double>::infinity();
    }

    template<typename T_data>
    double full_data_range(const vector<uint32_t>&label_point_num_vec,const vector<T_data>&label_min_data_vec,const vector<T_data>&label_max_data_vec)
    {
        if(label_point_num_vec.size()!=label_min_data_vec.size()||label_point_num_vec.size()!=label_max_data_vec.size())
            throw runtime_error("标签数量和值域数量不一致");
        double minimum=numeric_limits<double>::infinity(),maximum=-numeric_limits<double>::infinity();
        for(uint32_t label_id=0;label_id<label_point_num_vec.size();label_id++)
            if(label_point_num_vec[label_id]>0)
            {
                minimum=min(minimum,(double)label_min_data_vec[label_id]);
                maximum=max(maximum,(double)label_max_data_vec[label_id]);
            }
        // 有无穷大，或者全是NaN时，归一化误差没有意义，算成0
        if(!isfinite(minimum)||!isfinite(maximum)||maximum<minimum)
            return numeric_limits<double>::infinity();
        return maximum-minimum;
    }

    template<typename T_data>
    void add_normalized_reconstruction_error(double&normalized_squared_error,uint64_t&normalized_value_num,const reconstruction_statistics_c&statistics,const vector<uint32_t>&label_point_num_vec,const vector<T_data>&label_min_data_vec,const vector<T_data>&label_max_data_vec)
    {
        double data_range=full_data_range(label_point_num_vec,label_min_data_vec,label_max_data_vec);
        if(data_range>0)
            normalized_squared_error+=statistics.squared_error/(data_range*data_range);
        else if(statistics.squared_error!=0)
            throw runtime_error("常量文件未被精确恢复");
        normalized_value_num+=statistics.point_num;
    }

    inline void add_slice_normalized_error(double&valid_normalized_squared_error,double&all_normalized_squared_error,const reconstruction_statistics_c&statistics)
    {
        // per-slice协议的PSNR：每个slice的误差除以该slice普通值range的平方；普通值为常量的slice只能被精确恢复，不贡献误差
        double data_range=statistics.valid_point_num>0?statistics.valid_maximum-statistics.valid_minimum:0;
        if(data_range>0)
        {
            valid_normalized_squared_error+=statistics.valid_squared_error/(data_range*data_range);
            all_normalized_squared_error+=statistics.squared_error/(data_range*data_range);
        }
        else if(statistics.valid_squared_error!=0)
            throw runtime_error("普通值为常量的slice未被精确恢复");
    }

    template<typename T_coord,typename T_data>
    uint32_t param_c<T_coord,T_data>::valid_label_id() const
    {
        for(uint32_t label_id=0;label_id<label_source_id_vec.size();label_id++)
            if(label_source_id_vec[label_id]==0)
                return label_id;
        return numeric_limits<uint32_t>::max();
    }

    template<typename T_coord,typename T_data>
    reconstruction_statistics_c param_c<T_coord,T_data>::calculate_reconstruction_statistics(const T_data*original,const T_data*reconstructed,uint32_t value_num,uint32_t point_offset) const
    {
        uint32_t primary_label_id=0;
        while(label_point_num_vec[primary_label_id]==0)
            primary_label_id++;
        uint32_t valid_set_id=valid_label_id();
        // 按固定大小的块分别统计、并行，再按块的顺序合起来，结果和线程数无关
        constexpr uint32_t chunk_value_num=1u<<16;
        uint32_t chunk_num=(value_num+chunk_value_num-1)/chunk_value_num;
        vector<reconstruction_statistics_c> partial_results(chunk_num);
        parallel_for_tasks(chunk_num,thread_num,[&](uint32_t chunk_index)
        {
            reconstruction_statistics_c&result=partial_results[chunk_index];
            uint32_t chunk_end=min<uint32_t>(value_num,(chunk_index+1)*chunk_value_num);
            for(uint32_t value_id=chunk_index*chunk_value_num;value_id<chunk_end;value_id++)
            {
                uint32_t point_id=point_offset+value_id;
                double error=reconstruction_error(original[value_id],reconstructed[value_id]);
                result.squared_error+=error*error;
                uint32_t label_id=label_id_vec.empty()?0:label_id_vec[point_id];
                double abs_eb=label_abs_eb_vec[label_id];
                double error_ratio=reconstruction_error_ratio(error,abs_eb);
                if(error_ratio>result.max_error_ratio)
                {
                    result.max_error_ratio=error_ratio;
                    result.max_error=error;
                    result.max_error_abs_eb=abs_eb;
                    result.max_error_point_id=point_id;
                    result.max_error_label_id=label_id;
                }
                if(label_id==primary_label_id)
                {
                    result.minimum=min(result.minimum,(double)original[value_id]);
                    result.maximum=max(result.maximum,(double)original[value_id]);
                }
                if(label_id==valid_set_id)
                {
                    result.valid_point_num++;
                    result.valid_squared_error+=error*error;
                    result.valid_minimum=min(result.valid_minimum,(double)original[value_id]);
                    result.valid_maximum=max(result.valid_maximum,(double)original[value_id]);
                }
            }
        });
        reconstruction_statistics_c result;
        for(const reconstruction_statistics_c&partial_result:partial_results)
            merge_reconstruction_statistics(result,partial_result);
        result.point_num=value_num;
        return result;
    }

    // 一个partition的误差统计，在CPU上算，和GPU上的rice_error_statistics_kernel相同。
    // value(index)、label(index)给出按预测顺序第index个点的原值和标签
    template<typename T_data,typename T_value,typename T_label>
    partition_error_statistics_c calculate_partition_error_statistics(const int*target_ids,uint32_t target_num,
        const T_data*reconstructed,const vector<T_data>&label_abs_eb,const T_value&value,const T_label&label)
    {
        partition_error_statistics_c result;
        for(uint32_t label_id=0;label_id<2;label_id++)
        {
            result.label_minimum[label_id]=numeric_limits<float>::infinity();
            result.label_maximum[label_id]=-numeric_limits<float>::infinity();
        }
        for(uint32_t index=0;index<target_num;index++)
        {
            T_data original=value(index);
            uint32_t label_id=label(index);
            double error=reconstruction_error(original,reconstructed[index]);
            double error_ratio=reconstruction_error_ratio(error,label_abs_eb[label_id]);
            result.squared_error+=error*error;
            result.label_squared_error[label_id]+=error*error;
            result.label_point_num[label_id]++;
            result.label_minimum[label_id]=min(result.label_minimum[label_id],(float)original);
            result.label_maximum[label_id]=max(result.label_maximum[label_id],(float)original);
            if(error_ratio>result.max_error_ratio)
            {
                result.max_error_ratio=error_ratio;
                result.max_error=error;
                result.max_error_abs_eb=label_abs_eb[label_id];
                result.max_error_point_id=(uint32_t)target_ids[index];
                result.max_error_label_id=label_id;
            }
        }
        return result;
    }

    // 各partition的误差统计按partition的顺序合起来，结果和线程数无关
    template<typename T_coord,typename T_data>
    reconstruction_statistics_c param_c<T_coord,T_data>::merge_partition_error_statistics(
        const vector<partition_error_statistics_c>&partition_statistics) const
    {
        uint32_t primary_label_id=0;
        while(label_point_num_vec[primary_label_id]==0)
            primary_label_id++;
        uint32_t valid_set_id=valid_label_id();
        reconstruction_statistics_c result;
        for(const partition_error_statistics_c&statistics:partition_statistics)
        {
            reconstruction_statistics_c partial;
            partial.squared_error=statistics.squared_error;
            if(statistics.label_point_num[primary_label_id]>0)
            {
                partial.minimum=statistics.label_minimum[primary_label_id];
                partial.maximum=statistics.label_maximum[primary_label_id];
            }
            if(valid_set_id<2&&statistics.label_point_num[valid_set_id]>0)
            {
                partial.valid_point_num=statistics.label_point_num[valid_set_id];
                partial.valid_squared_error=statistics.label_squared_error[valid_set_id];
                partial.valid_minimum=statistics.label_minimum[valid_set_id];
                partial.valid_maximum=statistics.label_maximum[valid_set_id];
            }
            partial.max_error_ratio=statistics.max_error_ratio;
            partial.max_error=statistics.max_error;
            partial.max_error_abs_eb=statistics.max_error_abs_eb;
            partial.max_error_point_id=statistics.max_error_point_id;
            partial.max_error_label_id=statistics.max_error_label_id;
            merge_reconstruction_statistics(result,partial);
        }
        result.point_num=point_num;
        return result;
    }

    template<typename T_coord,typename T_data>
    reconstruction_statistics_c param_c<T_coord,T_data>::calculate_prediction_order_reconstruction_statistics() const
    {
        vector<partition_error_statistics_c> partition_statistics(prediction_structure_vec.size());
        bool two_labels=label_point_num_vec.size()==2;
        parallel_for_tasks((uint32_t)prediction_structure_vec.size(),thread_num,[&](uint32_t structure_index)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
            uint32_t offset=structure.prediction_order_offset;
            partition_statistics[structure_index]=calculate_partition_error_statistics(structure.target_ids.data(),
                structure.target_num,prediction_order_decompressed_data.data()+offset,label_abs_eb_vec,
                [&](uint32_t index){return current_data[structure.target_ids[index]];},
                [&](uint32_t index)->uint32_t{return two_labels?prediction_order_label_id_vec[offset+index]:0;});
        });
        return merge_partition_error_statistics(partition_statistics);
    }
}
