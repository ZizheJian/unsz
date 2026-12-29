#pragma once

// 在CPU上压缩（预测、量化、Rice编码）和解压（Rice解码、重建）各个partition，两个方向共用一份预测。
// 做法和GPU上的kernel对应，结果逐位相同：
// 1. 一次处理一批slice。一个partition的参考点和权重读进缓存以后，连着给这一批slice用，再换下一个partition。
//    原值也是一个partition一起取：数据按列存放时，同一个点的各层挨在一起，读一次内存能用上很多层；
// 2. 两种标签时先把整个partition的标签处理完，再处理数值；
// 3. 码全是0的partition不逐点预测；
// 4. 全部点都要预测数值、跨slice预测都能用或者都不用时，不逐点检查参考点能不能用。
// 数值、标签都按预测顺序存放，参考点也是预测顺序的下标，见remap_prediction_data_to_prediction_order
namespace unsz
{
    // 压缩时写，解压时读
    template<typename T_data>
    struct partition_codes_c
    {
        uint8_t*symbols=nullptr;//两种标签时各预测位置“标签猜错了”的0/1
        array<int32_t*,2> codes{{nullptr,nullptr}};//各标签的量化码，不可预测的点是int32的最小值
        array<uint32_t,2> code_nums{{0,0}};
        bool counts_codes_by_labels=false;//解压：码流是空的，没有写码的个数，由标签数出来
        vector<T_data>*unpredictable_values=nullptr;//压缩：不可预测的原值
        const unsigned char*unpredictable_begin=nullptr,*unpredictable_end=nullptr;//解压：同上
        uint64_t tensor_prediction_num=0,label_error_num=0,label_one_num=0;//压缩时统计
    };

    // 一个slice在一个partition里的数组，都按预测顺序，只有这个partition的点
    template<typename T_data>
    struct partition_slice_c
    {
        T_data*values=nullptr,*reconstructed=nullptr;//原值（只有压缩时有），重建值
        uint8_t*labels=nullptr;
        array<const T_data*,2> source_values{{nullptr,nullptr}};//参考slice的重建值和标签
        array<const uint8_t*,2> source_labels{{nullptr,nullptr}};
    };

    // 一批slice里的一个：压缩或解压它要用的参数和数组
    template<typename T_data,typename T_calc>
    struct batch_slice_c
    {
        uint32_t slice_index=0,label_num=1;
        uint32_t level=0;//按列存放时是一列里的第几个
        bool adds_residual=false;//跨slice预测以后加不加残差补偿
        bool keeps_codes=false;//压缩：量化码留在results里，不在这里做Rice编码
        bool keeps_reconstruction=false;//这一批以后还要用重建值和标签，所以另外留一份
        vector<label_codec_e> label_codecs;
        vector<T_data> label_abs_eb,label_constants;
        label_rule_c label_rule;
        // 参考slice：在这一批里的排在前面，source_positions是它的位置；不在这一批里的是-1，数组是整个slice的
        uint32_t source_num=0;
        array<T_calc,2> source_weights{{0,0}};
        array<int32_t,2> source_positions{{-1,-1}};
        array<const T_data*,2> source_values{{nullptr,nullptr}};
        array<const uint8_t*,2> source_labels{{nullptr,nullptr}};
        vector<T_data> original,point_order_values;//按点编号的原值（压缩）和重建值（解压），按列存放时不用
        vector<T_data> reconstructed;//按预测顺序，keeps_reconstruction时才有
        vector<uint8_t> labels;//按预测顺序，keeps_reconstruction时和解压时才有
        vector<value_compression_result_c<T_data>> results;//压缩的结果，每个partition一个
        vector<partition_error_statistics_c> statistics;//压缩的误差统计，每个partition一个
        vector<unsigned char> compressed_bytes;//解压：压缩文件，decoded里的指针指向它
        decompression_file_state_c<T_data> decoded;
        double stage_time=0;
    };

    // 在CPU上一起压缩或解压的一批slice
    template<typename T_data,typename T_calc>
    struct slice_batch_c
    {
        vector<batch_slice_c<T_data,T_calc>> slices;
        // 按列存放时，这一批slice是同一个时间的各层，[点编号][层]连续存放：压缩时是原值，解压时是结果。
        // 不填零，各线程直接写
        unique_ptr<T_data[]> columns;
        uint64_t column_value_num=0;
        uint32_t column_height=0;//一列几个数，0表示每个slice各自连续
        double statistics_time=0;//压缩时统计误差用的时间，不算进压缩时间

        void clear()
        {
            slices.clear();
            statistics_time=0;
        }
        void resize_columns(uint64_t value_num)
        {
            if(column_value_num>=value_num)
                return;
            columns.reset(new T_data[value_num]);
            column_value_num=value_num;
        }
    };

    // 每个线程自己的临时数组，各partition接着用
    template<typename T_data>
    struct partition_scratch_c
    {
        vector<partition_slice_c<T_data>> slices;//一批slice在这个partition里的数组，指向下面三个
        vector<T_data> slice_values,slice_reconstructed;
        vector<uint8_t> slice_labels;
        vector<T_data> cross_values,residuals;//跨slice预测值，残差
        vector<uint8_t> has_code,uses_cross;//要不要预测数值，能不能跨slice预测
        vector<uint8_t> kinds;//第l位：标签是l；第2+l位：标签是l而且能跨slice预测，有残差
        vector<uint8_t> symbols;
        vector<int32_t> codes;

        void resize(uint32_t target_num,uint32_t slice_num)
        {
            // 各slice的数组隔开一点，免得起点都落在L1缓存的同一组里
            uint64_t stride=((uint64_t)target_num+15)/16*16+16;
            slices.resize(slice_num);
            slice_values.resize(stride*slice_num);
            slice_reconstructed.resize(stride*slice_num);
            slice_labels.resize(stride*slice_num);
            for(uint32_t position=0;position<slice_num;position++)
            {
                slices[position].values=slice_values.data()+position*stride;
                slices[position].reconstructed=slice_reconstructed.data()+position*stride;
                slices[position].labels=slice_labels.data()+position*stride;
            }
            cross_values.resize(target_num);
            residuals.resize(target_num);
            for(vector<uint8_t>*array:{&has_code,&uses_cross,&kinds,&symbols})
                array->resize(target_num);
            codes.resize(target_num);
        }
        static partition_scratch_c&get()
        {
            static thread_local partition_scratch_c scratch;
            return scratch;
        }
    };

    template<typename T_data,typename T_calc>
    void predict_partition_across_slices(const batch_slice_c<T_data,T_calc>&slice,
        const partition_slice_c<T_data>&partition,uint32_t target_num,T_data*predictions)
    {
        const T_data*left=partition.source_values[0],*right=partition.source_values[1];
        if(slice.source_num==1)
            copy(left,left+target_num,predictions);
        else
            for(uint32_t index=0;index<target_num;index++)
                predictions[index]=(T_data)(slice.source_weights[0]*(T_calc)left[index]+
                    slice.source_weights[1]*(T_calc)right[index]);
    }

    // 参考点全都能用、一共10个时的加权和
    template<typename T_data,typename T_calc>
    __attribute__((always_inline)) inline T_data predict_from_ten_references(const int*ref_ids,const T_calc*ref_weights,
        const T_data*data)
    {
        auto pair=[&](uint32_t ref) __attribute__((always_inline))
        {
            return ref_weights[ref]*(T_calc)data[ref_ids[ref]]+ref_weights[ref+1]*(T_calc)data[ref_ids[ref+1]];
        };
        return (T_data)((pair(0)+pair(2))+(pair(4)+pair(6))+pair(8));
    }

    // 用RBF权重预测一个数值，参考点的kinds含needed_kind这一位才能用
    template<typename T_data,typename T_calc>
    T_data predict_from_usable_references(bool has_rbf_weights,uint32_t ref_num,uint32_t full_ref_num,const int*ref_ids,
        const T_calc*ref_weights,const T_data*data,const uint8_t*kinds,uint8_t needed_kind)
    {
        // 绝大多数预测目标的参考点全都能用。先一起检查，都能用时直接按顺序加，不用看每个权重的正负：
        // 权重的正负没有规律，CPU猜不准这个分支。结果和下面一般的做法逐位相同
        if(has_rbf_weights&&ref_num==full_ref_num)
        {
            uint8_t common_kind=needed_kind;
            for(uint32_t ref=0;ref<ref_num;ref++)
                common_kind&=kinds[ref_ids[ref]];
            if(common_kind)
            {
                T_calc prediction=0;
                for(uint32_t ref=0;ref<ref_num;ref++)
                    prediction+=ref_weights[ref]*data[ref_ids[ref]];
                return prediction-prediction==0?(T_data)prediction:data[ref_ids[0]];
            }
        }
        uint32_t nearest=0;
        while(nearest<ref_num&&!(kinds[ref_ids[nearest]]&needed_kind))
            nearest++;
        if(nearest==ref_num)
            return 0;
        T_data nearest_value=data[ref_ids[nearest]];
        if(!has_rbf_weights||ref_num<full_ref_num)
            return nearest_value;
        bool all_usable=true;
        usable_reference_sum_c<T_calc> sum;
        for(uint32_t ref=0;ref<ref_num;ref++)
            if(kinds[ref_ids[ref]]&needed_kind)
                sum.add(ref_weights[ref],data[ref_ids[ref]]);
            else
                all_usable=false;
        return sum.predict(all_usable,nearest_value);
    }

    // 用slice内参考点的标签预测标签。labels按参考点的下标取，见code_partition_labels
    template<typename T_coord,typename T_data>
    uint8_t param_c<T_coord,T_data>::predict_label_in_slice(const prediction_structure_c<T_calc>&structure,
        uint32_t prediction_index,bool standard_layout,const uint8_t*labels)
    {
        auto range=structure.get_reference_range(prediction_index,rbf_reference_num,standard_layout);
        uint32_t ref_num=min<uint32_t>(rbf_reference_num,range.num);
        T_calc sum=0;
        for(uint32_t ref=0;ref<ref_num;ref++)
            sum+=structure.prediction_weights[range.begin+ref]*(T_calc)labels[structure.reference_ids[range.begin+ref]];
        return sum>(T_calc)0.5;
    }

    // 两种标签时，一个partition全部点的标签都已知（压缩）或者由“标签猜错了”的0/1解出来（解压）
    template<typename T_coord,typename T_data>
    template<bool compresses>
    void param_c<T_coord,T_data>::code_partition_labels(const batch_slice_c<T_data,T_calc>&slice,
        const prediction_structure_c<T_calc>&structure,const partition_slice_c<T_data>&partition,
        partition_codes_c<T_data>&coded)
    {
        uint32_t target_num=structure.target_num;
        uint8_t*labels=partition.labels,*symbols=coded.symbols;
        if constexpr(compresses)
            with_label_rule<T_data>(slice.label_rule,[&](auto matches)
            {
                for(uint32_t index=0;index<target_num;index++)
                    labels[index]=!matches(partition.values[index]);
            });
        // 参考slice能定出预测标签的点不依赖这个slice里别的点，先一起做完；其余的点按预测顺序用slice内的参考点预测
        const uint8_t*left=nullptr,*right=nullptr;
        uint8_t any_undecided=1;
        if(slice.source_num>0)
        {
            left=partition.source_labels[0];
            right=partition.source_labels[slice.source_num-1];
            any_undecided=0;
            for(uint32_t index=0;index<target_num;index++)
            {
                any_undecided|=left[index]^right[index];
                if constexpr(compresses)
                    symbols[index]=left[index]^labels[index];
                else
                    labels[index]=left[index]^symbols[index];
            }
        }
        if(any_undecided)
        {
            bool standard_layout=structure.uses_standard_reference_layout(rbf_reference_num);
            // 参考点是整个slice里的下标，数组只有这个partition，所以往前挪
            const uint8_t*slice_labels=labels-structure.prediction_order_offset;
            for(uint32_t index=0;index<target_num;index++)
                if(!left||left[index]!=right[index])
                {
                    uint8_t predicted_label=predict_label_in_slice(structure,index,standard_layout,slice_labels);
                    if constexpr(compresses)
                        symbols[index]=predicted_label^labels[index];
                    else
                        labels[index]=predicted_label^symbols[index];
                }
        }
        if constexpr(compresses)
            for(uint32_t index=0;index<target_num;index++)
            {
                coded.label_one_num+=labels[index];
                coded.label_error_num+=symbols[index];
            }
    }

    // 有的partition里每个点的跨slice预测值都在误差界以内，码全是0。这时残差也全是0，slice内的残差预测是0，不用逐点算，
    // 重建值就是跨slice预测值。没有参考slice、数值都在0附近时也一样：第一个点预测为0，后面的点用它预测还是0。
    // 逐点算时要加上残差预测和“码乘误差界”，这里都是0，所以也要加0，-0才会一样变成0。压缩时检查是不是这样的partition
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::is_quiet_partition(const prediction_structure_c<T_calc>&structure,const T_data*values,
        const partition_scratch_c<T_data>&scratch,T_data base_abs_eb,bool tightens_eb,bool all_have_codes)
    {
        constexpr uint32_t block_size=256;
        T_data inverse_double_base_abs_eb=(T_data)0.5/base_abs_eb;
        const T_calc*eb_multipliers=structure.eb_multiplier->data();
        const T_calc*inverse_eb_multipliers=structure.inverse_eb_multiplier->data();
        for(uint32_t begin=0;begin<structure.target_num;begin+=block_size)
        {
            uint32_t end=min(begin+block_size,structure.target_num),loud=0;
            for(uint32_t index=begin;index<end;index++)
            {
                T_data abs_eb=tightens_eb?base_abs_eb*eb_multipliers[index]:base_abs_eb;
                T_data inverse_double_abs_eb=
                    tightens_eb?inverse_double_base_abs_eb*inverse_eb_multipliers[index]:inverse_double_base_abs_eb;
                T_data value=values[index],prediction=scratch.cross_values[index]+(T_data)0;
                bool rounds_to_zero=abs((value-prediction)*inverse_double_abs_eb)<=(T_data)0.5;
                bool within_bound=abs(value-prediction)<=abs_eb;
                loud|=(all_have_codes|scratch.has_code[index])&!(rounds_to_zero&within_bound);
            }
            if(loud)
                return false;
        }
        return true;
    }

    // 码全是0、又没有不可预测点。解压时检查
    template<typename T_data>
    bool has_only_zero_codes(const partition_codes_c<T_data>&coded,uint32_t label_id)
    {
        if(coded.unpredictable_begin!=coded.unpredictable_end)
            return false;
        int32_t any_code=0;
        for(uint32_t index=0;index<coded.code_nums[label_id];index++)
            any_code|=coded.codes[label_id][index];
        return any_code==0;
    }

    // 压缩时量化一个点，解压时由码重建一个点。返回重建值
    template<bool compresses,typename T_data>
    __attribute__((always_inline)) inline T_data code_value(partition_codes_c<T_data>&coded,int32_t&code,T_data value,
        T_data prediction,T_data abs_eb,T_data inverse_double_abs_eb)
    {
        if constexpr(compresses)
        {
            T_data reconstructed_value;
            code=quantize_or_store_unpredictable(value,prediction,abs_eb,inverse_double_abs_eb,
                *coded.unpredictable_values,reconstructed_value);
            return reconstructed_value;
        }
        else
            return code==numeric_limits<int32_t>::min()?
                read_binary<T_data>(coded.unpredictable_begin,coded.unpredictable_end):
                prediction+(T_data)code*((T_data)2*abs_eb);
    }

    template<typename T_coord,typename T_data>
    template<bool compresses>
    void param_c<T_coord,T_data>::code_two_label_partition(const batch_slice_c<T_data,T_calc>&slice,
        const prediction_structure_c<T_calc>&structure,const partition_slice_c<T_data>&partition,
        partition_codes_c<T_data>&coded)
    {
        uint32_t target_num=structure.target_num,offset=structure.prediction_order_offset;
        partition_scratch_c<T_data>&scratch=partition_scratch_c<T_data>::get();
        code_partition_labels<compresses>(slice,structure,partition,coded);
        const uint8_t*labels=partition.labels;
        T_data*reconstructed=partition.reconstructed;
        // 常量标签的点直接填
        array<bool,2> predicts_label{{slice.label_codecs[0]!=label_codec_e::constant,
            slice.label_codecs[1]!=label_codec_e::constant}};
        bool predicts_both=predicts_label[0]&&predicts_label[1],adds_residual=slice.adds_residual;
        uint32_t predicted_label=predicts_label[0]?0:1,code_num=0;
        for(uint32_t index=0;index<target_num;index++)
        {
            scratch.has_code[index]=predicts_label[labels[index]];
            code_num+=scratch.has_code[index];
        }
        if(code_num<target_num)
            for(uint32_t index=0;index<target_num;index++)
                if(!scratch.has_code[index])
                    reconstructed[index]=slice.label_constants[labels[index]];
        array<uint32_t,2> ranks{{0,0}};
        if(code_num>0)
        {
            // 参考slice同一点的标签都和这个点相同，才能跨slice预测数值
            uint32_t cross_num=0;
            if(slice.source_num>0)
            {
                const uint8_t*left=partition.source_labels[0],*right=partition.source_labels[slice.source_num-1];
                predict_partition_across_slices(slice,partition,target_num,scratch.cross_values.data());
                for(uint32_t index=0;index<target_num;index++)
                {
                    scratch.uses_cross[index]=scratch.has_code[index]&(left[index]==labels[index])&
                        (right[index]==labels[index]);
                    cross_num+=scratch.uses_cross[index];
                }
            }
            else
            {
                fill(scratch.uses_cross.begin(),scratch.uses_cross.end(),0);
                fill(scratch.cross_values.begin(),scratch.cross_values.end(),(T_data)0);
            }
            coded.tensor_prediction_num+=cross_num;
            bool all_have_codes=code_num==target_num,same_source=cross_num==0||cross_num==code_num,quiet=false;
            if(!predicts_both&&(slice.source_num==0||cross_num==code_num))
            {
                if constexpr(compresses)
                    quiet=is_quiet_partition(structure,partition.values,scratch,slice.label_abs_eb[predicted_label],
                        true,all_have_codes);
                else
                    quiet=has_only_zero_codes(coded,predicted_label);
            }
            if(quiet)
            {
                if constexpr(compresses)
                    fill(coded.codes[predicted_label],coded.codes[predicted_label]+code_num,0);
                ranks[predicted_label]=code_num;
                for(uint32_t index=0;index<target_num;index++)
                    if(all_have_codes|scratch.has_code[index])
                        reconstructed[index]=scratch.cross_values[index]+(T_data)0;
            }
            else
            {
                array<T_data,2> inverse_double_base_abs_eb{{0,0}};
                for(uint32_t label_id=0;label_id<2;label_id++)
                    if(predicts_label[label_id])
                        inverse_double_base_abs_eb[label_id]=(T_data)0.5/slice.label_abs_eb[label_id];
                bool standard_layout=structure.uses_standard_reference_layout(rbf_reference_num);
                const T_calc*eb_multipliers=structure.eb_multiplier->data();
                const T_calc*inverse_eb_multipliers=structure.inverse_eb_multiplier->data();
                // 参考点是整个slice里的下标，这些数组只有这个partition，所以往前挪offset个
                const T_data*slice_values=reconstructed-offset,*slice_residuals=scratch.residuals.data()-offset;
                const uint8_t*slice_kinds=scratch.kinds.data()-offset;
                // 只有一种标签要预测、全部点都要预测、来源又都一样时，参考点全都能用
                auto code_values=[&](auto all_usable_constant)
                {
                    constexpr bool all_usable=decltype(all_usable_constant)::value;
                    for(uint32_t index=0;index<target_num;index++)
                    {
                        if(!all_usable&&!scratch.has_code[index])
                            continue;
                        uint32_t label_id=labels[index];
                        bool uses_cross=scratch.uses_cross[index];
                        T_data prediction=uses_cross?scratch.cross_values[index]:(T_data)0;
                        if(!uses_cross||adds_residual)
                        {
                            auto range=structure.get_reference_range(index,rbf_reference_num,standard_layout);
                            uint32_t ref_num=min<uint32_t>(rbf_reference_num,range.num);
                            const int*ref_ids=structure.reference_ids.data()+range.begin;
                            const T_calc*ref_weights=structure.prediction_weights.data()+range.begin;
                            bool has_rbf_weights=!structure.rbf_fallback_flags[index];
                            const T_data*source=uses_cross?slice_residuals:slice_values;
                            T_data spatial_prediction;
                            if constexpr(all_usable)
                            {
                                spatial_prediction=ref_num>0?source[ref_ids[0]]:(T_data)0;
                                if(has_rbf_weights&&ref_num==rbf_reference_num)
                                {
                                    T_calc sum=0;
                                    for(uint32_t ref=0;ref<rbf_reference_num;ref++)
                                        sum+=ref_weights[ref]*(T_calc)source[ref_ids[ref]];
                                    if(sum-sum==0)
                                        spatial_prediction=(T_data)sum;
                                }
                            }
                            else
                                spatial_prediction=predict_from_usable_references(has_rbf_weights,ref_num,
                                    rbf_reference_num,ref_ids,ref_weights,source,slice_kinds,
                                    (uint8_t)((uses_cross?4:1)<<label_id));
                            // 不能写成0加上它：-0会变成0
                            prediction=uses_cross?prediction+spatial_prediction:spatial_prediction;
                        }
                        uint32_t rank=ranks[label_id]++;
                        if constexpr(!compresses)
                            if(!coded.counts_codes_by_labels&&rank>=coded.code_nums[label_id])
                                throw runtime_error("标签"+to_string(label_id)+"的量化索引不足");
                        reconstructed[index]=code_value<compresses>(coded,coded.codes[label_id][rank],
                            compresses?partition.values[index]:(T_data)0,prediction,
                            slice.label_abs_eb[label_id]*eb_multipliers[index],
                            inverse_double_base_abs_eb[label_id]*inverse_eb_multipliers[index]);
                        if(uses_cross&&adds_residual)
                            scratch.residuals[index]=reconstructed[index]-scratch.cross_values[index];
                    }
                };
                if(!predicts_both&&all_have_codes&&same_source)
                    code_values(true_type());
                else
                {
                    for(uint32_t index=0;index<target_num;index++)
                        scratch.kinds[index]=(uint8_t)((1u|(uint32_t)scratch.uses_cross[index]<<2)<<labels[index]);
                    code_values(false_type());
                }
            }
        }
        if constexpr(compresses)
            coded.code_nums=ranks;
        else
        {
            for(uint32_t label_id=0;label_id<2;label_id++)
                if(!coded.counts_codes_by_labels&&ranks[label_id]!=coded.code_nums[label_id])
                    throw runtime_error("标签"+to_string(label_id)+"的量化索引数量和标签不一致");
            if(coded.unpredictable_begin!=coded.unpredictable_end)
                throw runtime_error("融合数值流存在未使用的不可预测值");
        }
    }

    // 单标签的跨slice预测对整个slice要么都可用、要么都不可用（如第一个slice）
    template<typename T_coord,typename T_data>
    template<bool compresses>
    void param_c<T_coord,T_data>::code_single_label_partition(const batch_slice_c<T_data,T_calc>&slice,
        const prediction_structure_c<T_calc>&structure,const partition_slice_c<T_data>&partition,
        partition_codes_c<T_data>&coded)
    {
        uint32_t target_num=structure.target_num,offset=structure.prediction_order_offset;
        partition_scratch_c<T_data>&scratch=partition_scratch_c<T_data>::get();
        const T_data*values=partition.values,*cross_values=scratch.cross_values.data();
        T_data*reconstructed=partition.reconstructed;
        int32_t*codes=coded.codes[0];
        bool uses_cross=slice.source_num>0,adds_residual=uses_cross&&slice.adds_residual;
        if(uses_cross)
            predict_partition_across_slices(slice,partition,target_num,scratch.cross_values.data());
        else
            fill(scratch.cross_values.begin(),scratch.cross_values.end(),(T_data)0);
        coded.tensor_prediction_num=uses_cross?target_num:0;
        // 只用跨slice预测、不加残差预测时，这个slice的重建值只被别的slice里同一个点参考，
        // 每个点影响的点一样多，所以不按预测序列的位置收紧误差界
        bool tightens_eb=!uses_cross||adds_residual,quiet;
        T_data base_abs_eb=slice.label_abs_eb[0],inverse_double_base_abs_eb=(T_data)0.5/base_abs_eb;
        if constexpr(compresses)
            quiet=is_quiet_partition(structure,values,scratch,base_abs_eb,tightens_eb,true);
        else
            quiet=has_only_zero_codes(coded,0);
        if(quiet)
        {
            if constexpr(compresses)
                fill(codes,codes+target_num,0);
            for(uint32_t index=0;index<target_num;index++)
                reconstructed[index]=cross_values[index]+(T_data)0;
        }
        else if(uses_cross&&!adds_residual)
            for(uint32_t index=0;index<target_num;index++)
                reconstructed[index]=code_value<compresses>(coded,codes[index],compresses?values[index]:(T_data)0,
                    cross_values[index],base_abs_eb,inverse_double_base_abs_eb);
        else
        {
            T_data*residuals=scratch.residuals.data();
            const T_data*source=(adds_residual?residuals:reconstructed)-offset;//参考点是整个slice里的下标
            const T_calc*eb_multipliers=structure.eb_multiplier->data();
            const T_calc*inverse_eb_multipliers=structure.inverse_eb_multiplier->data();
            auto code_target=[&](uint32_t index,T_data prediction) __attribute__((always_inline))
            {
                if(adds_residual)
                    prediction=cross_values[index]+prediction;
                reconstructed[index]=code_value<compresses>(coded,codes[index],compresses?values[index]:(T_data)0,
                    prediction,base_abs_eb*eb_multipliers[index],inverse_double_base_abs_eb*inverse_eb_multipliers[index]);
                if(adds_residual)
                    residuals[index]=reconstructed[index]-cross_values[index];
            };
            // 标准参考布局时，前rbf_reference_num个目标之后每个目标恰好有rbf_reference_num个参考点，直接递推参考区间
            uint32_t general_target_num=structure.uses_standard_reference_layout(rbf_reference_num)?
                min<uint32_t>(rbf_reference_num,target_num):target_num;
            for(uint32_t index=0;index<general_target_num;index++)
            {
                auto range=structure.get_reference_range(index,rbf_reference_num,false);
                const int*ref_ids=structure.reference_ids.data()+range.begin;
                const T_calc*ref_weights=structure.prediction_weights.data()+range.begin;
                T_calc prediction=0;
                if(range.num>=rbf_reference_num)
                    prediction=predict_from_ten_references(ref_ids,ref_weights,source);
                else
                    for(uint32_t ref=0;ref<range.num;ref++)
                        prediction+=ref_weights[ref]*(T_calc)source[ref_ids[ref]];
                code_target(index,(T_data)prediction);
            }
            uint64_t ref_begin=(uint64_t)rbf_reference_num*(rbf_reference_num-1)/2;
            for(uint32_t index=general_target_num;index<target_num;index++,ref_begin+=rbf_reference_num)
                code_target(index,predict_from_ten_references(structure.reference_ids.data()+ref_begin,
                    structure.prediction_weights.data()+ref_begin,source));
        }
        if constexpr(compresses)
            coded.code_nums[0]=target_num;
        else if(coded.unpredictable_begin!=coded.unpredictable_end)
            throw runtime_error("单标签数值流存在未使用的不可预测值");
    }

    // 压缩一个slice的一个partition。用Rice编码时在这里编好，码不用留下
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::compress_slice_partition(batch_slice_c<T_data,T_calc>&slice,
        const partition_slice_c<T_data>&partition,uint32_t structure_index) const
    {
        static_assert(rbf_reference_num==10,"predict_from_ten_references固定用10个参考点");
        const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
        uint32_t target_num=structure.target_num,label_num=slice.label_num;
        value_compression_result_c<T_data>&result=slice.results[structure_index];
        partition_scratch_c<T_data>&scratch=partition_scratch_c<T_data>::get();
        partition_codes_c<T_data> coded;
        coded.unpredictable_values=&result.unpredictable_value_vec;
        coded.symbols=scratch.symbols.data();
        coded.codes={{scratch.codes.data(),scratch.codes.data()}};//用Rice编码时最多一个标签有码
        if(slice.keeps_codes)
        {
            result.label_quantized_error_vec.resize(label_num);
            for(uint32_t label_id=0;label_id<label_num;label_id++)
                if(slice.label_codecs[label_id]!=label_codec_e::constant)
                {
                    result.label_quantized_error_vec[label_id].resize(target_num);
                    coded.codes[label_id]=result.label_quantized_error_vec[label_id].data();
                }
            if(label_num==2)
            {
                result.label_symbols.resize(target_num);
                coded.symbols=result.label_symbols.data();
            }
        }
        if(label_num==1)
            code_single_label_partition<true>(slice,structure,partition,coded);
        else
            code_two_label_partition<true>(slice,structure,partition,coded);
        result.tensor_prediction_num=coded.tensor_prediction_num;
        result.label_error_num=coded.label_error_num;
        result.label_one_num=coded.label_one_num;
        if(slice.keeps_codes)
        {
            if(label_num==2)
                for(uint32_t label_id=0;label_id<2;label_id++)
                    result.label_quantized_error_vec[label_id].resize(coded.code_nums[label_id]);
            return;
        }
        uint32_t predicted_label=label_num==2&&slice.label_codecs[0]==label_codec_e::constant?1:0;
        encode_rice_partition(result,coded.codes[predicted_label],coded.code_nums[predicted_label],
            label_num==2?coded.symbols:nullptr,target_num);
    }

    // 解压一个slice的一个partition
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::decompress_slice_partition(const batch_slice_c<T_data,T_calc>&slice,
        const partition_slice_c<T_data>&partition,uint32_t structure_index) const
    {
        const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
        uint32_t target_num=structure.target_num,label_num=slice.label_num;
        const decompression_file_state_c<T_data>&decoded=slice.decoded;
        partition_scratch_c<T_data>&scratch=partition_scratch_c<T_data>::get();
        partition_codes_c<T_data> coded;
        coded.symbols=scratch.symbols.data();
        if(decoded.uses_rice)
        {
            // 两种标签时码只属于要预测的那个标签，另一个标签是常量，没有码
            uint32_t predicted_label=label_num==2&&slice.label_codecs[0]==label_codec_e::constant?1:0;
            uint32_t code_num=target_num,unpredictable_num=0;
            uint64_t byte_begin=decoded.rice_partition_byte_begins[structure_index];
            uint64_t byte_num=decoded.rice_partition_byte_begins[structure_index+1]-byte_begin;
            coded.unpredictable_begin=rice_decode_partition<T_data>(decoded.rice_bytes+byte_begin,byte_num,
                decoded.rice_first_codes[structure_index],code_num,scratch.codes.data(),unpredictable_num,
                label_num==2?coded.symbols:nullptr,target_num);
            coded.unpredictable_end=coded.unpredictable_begin+(uint64_t)unpredictable_num*sizeof(T_data);
            coded.codes={{scratch.codes.data(),scratch.codes.data()}};
            coded.code_nums[predicted_label]=code_num;
            // 码流为空的partition没有写码的个数，按标签用到几个就是几个
            coded.counts_codes_by_labels=byte_num==0;
        }
        else
        {
            uint64_t target_begin=decoded.structure_target_begins[structure_index];
            for(uint32_t label_id=0;label_id<label_num;label_id++)
            {
                coded.codes[label_id]=decoded.label_codes[label_id].get()+target_begin;
                coded.code_nums[label_id]=decoded.label_code_counts[label_id][structure_index];
            }
            coded.unpredictable_begin=decoded.structure_unpredictable_value_begin_vec[structure_index];
            coded.unpredictable_end=decoded.structure_unpredictable_value_end_vec[structure_index];
            // 由标签预测错了的位置填出标签符号
            fill(scratch.symbols.begin(),scratch.symbols.end(),0);
            const vector<uint32_t>&positions=decoded.label_error_positions;
            for(auto position=lower_bound(positions.begin(),positions.end(),target_begin);
                position!=positions.end()&&*position<target_begin+target_num;position++)
                scratch.symbols[*position-target_begin]=1;
        }
        if(label_num==1)
        {
            if(coded.code_nums[0]!=target_num)
                throw runtime_error("单标签数值流的量化索引数量与目标数量不一致");
            code_single_label_partition<false>(slice,structure,partition,coded);
        }
        else
            code_two_label_partition<false>(slice,structure,partition,coded);
    }

    // 压缩前取一批slice在一个partition里的原值，或者解压后把重建值放回点编号顺序。
    // 按列存放时一次做16个点：先读完它们的列，再按层写成连续的，反过来也一样
    template<typename T_coord,typename T_data>
    template<bool compresses>
    void param_c<T_coord,T_data>::move_partition_values(slice_batch_c<T_data,T_calc>&batch,
        const prediction_structure_c<T_calc>&structure,const vector<partition_slice_c<T_data>>&partitions)
    {
        uint32_t target_num=structure.target_num;
        const int*target_ids=structure.target_ids.data();
        if(batch.column_height==0)
        {
            for(uint32_t position=0;position<batch.slices.size();position++)
            {
                batch_slice_c<T_data,T_calc>&slice=batch.slices[position];
                for(uint32_t index=0;index<target_num;index++)
                    if constexpr(compresses)
                        partitions[position].values[index]=slice.original[target_ids[index]];
                    else
                        slice.point_order_values[target_ids[index]]=partitions[position].reconstructed[index];
            }
            return;
        }
        constexpr uint32_t group_point_num=16;
        for(uint32_t begin=0;begin<target_num;begin+=group_point_num)
        {
            uint32_t point_num=min(group_point_num,target_num-begin);
            T_data*columns[group_point_num];
            for(uint32_t index=0;index<point_num;index++)
                columns[index]=batch.columns.get()+(uint64_t)target_ids[begin+index]*batch.column_height;
            for(uint32_t position=0;position<batch.slices.size();position++)
            {
                uint32_t level=batch.slices[position].level;
                for(uint32_t index=0;index<point_num;index++)
                    if constexpr(compresses)
                        partitions[position].values[begin+index]=columns[index][level];
                    else
                        columns[index][level]=partitions[position].reconstructed[begin+index];
            }
        }
    }

    // 由当前slice的标签统计、预测方式和参考slice填一批slice里的最后一个
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_batch_slice(slice_batch_c<T_data,T_calc>&batch)
    {
        batch_slice_c<T_data,T_calc>&slice=batch.slices.back();
        slice.slice_index=current_slice_index;
        slice.level=stores_columns()?current_slice%current_tensor_shape[1]:0;
        slice.label_num=(uint32_t)label_codec_vec.size();
        slice.adds_residual=uses_spatial_residual();
        slice.label_codecs=label_codec_vec;
        slice.label_abs_eb=label_abs_eb_vec;
        slice.label_constants=label_min_data_vec;
        if(!label_rule_vec.empty())
            slice.label_rule=label_rule_vec[0];
        // 两种标签时，标签和数值的参考slice相同
        const reference_slices_c&dependency=value_reference_slices_vec[current_slice_index];
        slice.source_num=dependency.source_num;
        slice.source_weights=tensor_weights;
        for(uint32_t source=0;source<slice.source_num;source++)
        {
            uint32_t source_index=(uint32_t)dependency.source_indices[source];
            for(uint32_t position=0;position+1<batch.slices.size();position++)
                if(batch.slices[position].slice_index==source_index)
                    slice.source_positions[source]=(int32_t)position;
            if(slice.source_positions[source]>=0)
                continue;
            const vector<T_data>&values=reconstructed_slice_data_vec[source_index];
            const vector<uint8_t>&labels=reconstructed_slice_label_id_vec[source_index];
            if(values.size()!=point_num||(slice.label_num==2&&labels.size()!=point_num))
                throw runtime_error("参考slice还没有重建好");
            slice.source_values[source]=values.data();
            slice.source_labels[source]=labels.data();
        }
    }

    // 标出一批里哪些slice以后还要被参考，它们的重建值另外留一份
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::mark_kept_slices(slice_batch_c<T_data,T_calc>&batch) const
    {
        vector<uint32_t> slice_indices;
        for(const batch_slice_c<T_data,T_calc>&slice:batch.slices)
            slice_indices.push_back(slice.slice_index);
        vector<uint8_t> is_referenced_later=find_slices_referenced_later(slice_indices);
        for(uint32_t position=0;position<batch.slices.size();position++)
            batch.slices[position].keeps_reconstruction=is_referenced_later[position];
    }

    // 压缩或解压一批slice：一个partition连着做这一批slice，做完再换下一个partition
    template<typename T_coord,typename T_data>
    template<bool compresses>
    void param_c<T_coord,T_data>::run_slice_batch(slice_batch_c<T_data,T_calc>&batch)
    {
        uint32_t structure_num=prediction_structure_vec.size(),slice_num=batch.slices.size();
        // 先准备好要留下的数组。申请时会填零，各线程分着做
        for(batch_slice_c<T_data,T_calc>&slice:batch.slices)
        {
            if(slice.keeps_reconstruction)
                value_arrays.take(slice.reconstructed);
            if(slice.label_num==2&&(slice.keeps_reconstruction||!compresses))
                label_arrays.take(slice.labels);
            if(!compresses&&batch.column_height==0)
                value_arrays.take(slice.point_order_values);
        }
        parallel_for_tasks(slice_num,thread_num,[&](uint32_t position)
        {
            batch_slice_c<T_data,T_calc>&slice=batch.slices[position];
            if(slice.keeps_reconstruction)
                slice.reconstructed.resize(point_num);
            if(slice.label_num==2&&(slice.keeps_reconstruction||!compresses))
                slice.labels.resize(point_num);
            if(!compresses&&batch.column_height==0)
                slice.point_order_values.resize(point_num);
            if(compresses)
            {
                slice.results.resize(structure_num);
                slice.statistics.resize(structure_num);
            }
        });
        if(batch.column_height>0)
            batch.resize_columns((uint64_t)point_num*batch.column_height);
        atomic<uint64_t> statistics_nanoseconds(0);
        parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_index];
            uint32_t target_num=structure.target_num,offset=structure.prediction_order_offset;
            partition_scratch_c<T_data>&scratch=partition_scratch_c<T_data>::get();
            scratch.resize(target_num,slice_num);
            vector<partition_slice_c<T_data>>&partitions=scratch.slices;
            if constexpr(compresses)
                move_partition_values<true>(batch,structure,partitions);
            for(uint32_t position=0;position<slice_num;position++)
            {
                batch_slice_c<T_data,T_calc>&slice=batch.slices[position];
                partition_slice_c<T_data>&partition=partitions[position];
                for(uint32_t source=0;source<slice.source_num;source++)
                {
                    int32_t source_position=slice.source_positions[source];
                    partition.source_values[source]=
                        source_position>=0?partitions[source_position].reconstructed:slice.source_values[source]+offset;
                    partition.source_labels[source]=
                        source_position>=0?partitions[source_position].labels:slice.source_labels[source]+offset;
                }
                if constexpr(compresses)
                    compress_slice_partition(slice,partition,structure_index);
                else
                    decompress_slice_partition(slice,partition,structure_index);
                if(slice.keeps_reconstruction)
                    copy(partition.reconstructed,partition.reconstructed+target_num,slice.reconstructed.data()+offset);
                if(!slice.labels.empty())
                    copy(partition.labels,partition.labels+target_num,slice.labels.data()+offset);
            }
            if constexpr(!compresses)
                move_partition_values<false>(batch,structure,partitions);
            else
            {
                auto statistics_start_time=timing_now();
                for(uint32_t position=0;position<slice_num;position++)
                {
                    batch_slice_c<T_data,T_calc>&slice=batch.slices[position];
                    const partition_slice_c<T_data>&partition=partitions[position];
                    slice.statistics[structure_index]=calculate_partition_error_statistics(structure.target_ids.data(),
                        target_num,partition.reconstructed,slice.label_abs_eb,
                        [&](uint32_t index){return partition.values[index];},
                        [&](uint32_t index)->uint32_t{return slice.label_num==2?partition.labels[index]:0;});
                }
                statistics_nanoseconds+=(uint64_t)(seconds_since(statistics_start_time)*1e9);
            }
        });
        // 各线程统计误差的时间平均下来，就是这一批因此多用的时间
        batch.statistics_time=statistics_nanoseconds*1e-9/min(thread_num,max(structure_num,1u));
    }

    // 一批做完以后，把其中一个slice的标签点数、误差统计和要留下的数组交给当前slice
    template<typename T_coord,typename T_data>
    template<bool compresses>
    void param_c<T_coord,T_data>::take_batch_slice(batch_slice_c<T_data,T_calc>&slice)
    {
        value_arrays.recycle(prediction_order_decompressed_data);
        label_arrays.recycle(prediction_order_label_id_vec);
        prediction_order_decompressed_data.swap(slice.reconstructed);
        prediction_order_label_id_vec.swap(slice.labels);
        label_id_vec.clear();
        if constexpr(compresses)
        {
            label_point_num_vec={point_num};
            if(slice.label_num==2)
            {
                uint32_t label_one_num=0;
                for(const value_compression_result_c<T_data>&result:slice.results)
                    label_one_num+=result.label_one_num;
                label_point_num_vec={point_num-label_one_num,label_one_num};
            }
            current_batch_statistics=merge_partition_error_statistics(slice.statistics);
            current_has_batch_statistics=true;
        }
        else
        {
            value_arrays.recycle(current_decompressed_data);
            current_decompressed_data.swap(slice.point_order_values);
            current_point_order_restored=true;
        }
    }

    // 按列存放时，把各slice的原值换成列（压缩前），或者把列换成各slice的重建值（解压后）。
    // 程序按slice读文件、检查误差，才需要这一步，不计时
    template<typename T_coord,typename T_data>
    template<bool compresses>
    void param_c<T_coord,T_data>::convert_batch_columns(slice_batch_c<T_data,T_calc>&batch)
    {
        uint32_t height=batch.column_height;
        if(height==0)
            return;
        batch.resize_columns((uint64_t)point_num*height);
        if constexpr(!compresses)
            parallel_for_tasks((uint32_t)batch.slices.size(),thread_num,[&](uint32_t position)
            {
                batch.slices[position].point_order_values.resize(point_num);
            });
        constexpr uint32_t group_point_num=16;
        parallel_for_tasks((point_num+4095)/4096,thread_num,[&](uint32_t task_id)
        {
            uint32_t task_end=min(point_num,(task_id+1)*4096);
            for(uint32_t begin=task_id*4096;begin<task_end;begin+=group_point_num)
                for(batch_slice_c<T_data,T_calc>&slice:batch.slices)
                    for(uint32_t point_id=begin;point_id<min(task_end,begin+group_point_num);point_id++)
                    {
                        T_data&value=batch.columns[(uint64_t)point_id*height+slice.level];
                        if constexpr(compresses)
                            value=slice.original[point_id];
                        else
                            slice.point_order_values[point_id]=value;
                    }
        });
        if constexpr(compresses)
            for(batch_slice_c<T_data,T_calc>&slice:batch.slices)
                vector<T_data>().swap(slice.original);
    }
}
