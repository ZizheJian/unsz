#pragma once

// 压缩时自动选择跨slice DAG（见slice_dag.tpp），即逐层决定：从最后压的一层往前，每一步在“沿第0轴取”“沿第1轴取”和
// “停下，剩下的slice都只用slice内预测”里选省字节最多的。加残差补偿和不加各决定一遍，得到两个完整的DAG，再从中选一个。
// 每种选择的大小和误差都靠试压估计：取少量slice、少量点，用正式压缩的预测和量化压一遍
namespace unsz
{
    // 样本点由许多空间小块组成，每块在一个partition里：离一个伪随机点最近的slice_dag_patch_core_num个点是核心，
    // 再往外slice_dag_patch_halo_ratio倍的点是外围。一起按预测顺序试压，只统计核心点。
    // 外围让核心点的参考点也带着压缩误差。
    // 块要多：几乎全是0的field里，少数非0的码扎堆，块少时碰没碰上就差一倍。只有一条轴的66个field在REL 1e-2下，
    // 512块时有两个field选错三成多，1024块时最差只大10%。有两条轴时slice大，256块就够，省下的时间用来多抽slice
    constexpr uint32_t slice_dag_patch_num=1024,slice_dag_two_axis_patch_num=256;
    constexpr uint32_t slice_dag_patch_core_num=16,slice_dag_patch_halo_ratio=3;
    constexpr uint32_t slice_dag_evaluated_slice_num=64;//每一层最多抽这么多个slice来试压
    constexpr uint32_t slice_dag_final_slice_num=128;//最后比较两个完整的DAG时一共抽这么多个slice。只比一次，所以抽得多
    // 参考slice沿DAG往上这么多层也试压，不计入大小，只为让重建值带上压缩误差。用原始值时，跨slice预测显得比实际准
    constexpr uint32_t slice_dag_source_level_num=4;
    // 实际码流与试压估计之比。标签码流按“n个标签里标出k个预测错的位置至少要多少比特”估计，实际记录的是错误位置的间隔，
    // 再用Zstd压，错误成片时小得多
    constexpr double slice_dag_label_estimate_ratio=0.733,slice_dag_value_estimate_ratio=1.091;

    // 比较误差不同的两种选择时，要知道误差变小时文件变大多少。把误差界乘这个比例再试压一遍，就能直接量出来
    constexpr double slice_dag_tighter_eb_ratio=0.9;

    // 样本点按partition分开放，每个partition里的样本点从0开始编号。参考点只在partition内部，所以各partition可以同时试压
    template<typename T_calc>
    struct slice_dag_partition_sample_c
    {
        struct target_c
        {
            uint32_t prediction_index=0,sample_id=0;
            bool counted=false;//核心点计入统计，外围点只试压
            bool has_rbf_weights=true;
            vector<int> reference_sample_ids;
            vector<T_calc> reference_weights;
        };
        vector<uint32_t> patch_indices,core_indices;//样本点和其中的核心点在预测序列里的位置，升序
        vector<uint32_t> point_ids;//样本点的原始编号，升序
        uint64_t sample_begin=0;//这个partition的样本点在整个样本里从哪里开始
        vector<target_c> targets;//要试压的点，按预测顺序
        vector<pair<uint32_t,uint32_t>> edge_points;//只当参考点、自己不试压的样本点：{在预测序列里的位置,样本编号}
    };

    template<typename T_data,typename T_calc>
    struct slice_dag_sample_c
    {
        uint32_t patch_num=slice_dag_patch_num;
        vector<slice_dag_partition_sample_c<T_calc>> partitions;
        vector<uint32_t> sorted_point_ids,sorted_positions;//全部样本点按原始编号排序，和它们在样本里的位置，读文件时用
        vector<vector<T_data>> values;//[slice][样本里的位置]，用到这个slice时才读
        vector<vector<uint8_t>> labels,is_value;//标签，以及标签是不是0
        double varying_fraction=1;//有变化的点占多少，样本只取在这些点上
        double input_time=0;
    };

    // 一个slice在一个partition里试压的结果
    struct slice_dag_trial_c
    {
        vector<int32_t> codes;//核心点的量化码
        double squared_error=0;
        uint64_t unpredictable_num=0,label_error_num=0,label_num=0;
    };

    struct slice_dag_estimate_c
    {
        double bytes=0,squared_error=0;

        double log_bytes() const
        {
            return log(max(bytes,1e-300));
        }

        double log_error() const
        {
            return log(max(squared_error,1e-300));
        }
    };

    // 误差每变成1/e倍，文件大约变成e的多少次方倍。tighter是同一个DAG在更紧的误差界下的估计
    inline double slice_dag_rate_slope(const slice_dag_estimate_c&estimate,const slice_dag_estimate_c&tighter)
    {
        double error_change=estimate.log_error()-tighter.log_error();
        return error_change>1e-6?max(0.0,(tighter.log_bytes()-estimate.log_bytes())/error_change):0;
    }

    // 只读取采样点的数值：采样点覆盖的1MiB块不到文件的30%时按块读取，否则整个文件读入更快。
    template<typename T_data>
    vector<T_data> read_slice_dag_sample_values(const string&path,const vector<uint32_t>&sample_ids,
        uint32_t point_num,double&input_time)
    {
        vector<T_data> result(sample_ids.size());
        if(sample_ids.empty())
            return result;
        constexpr uint64_t block_byte_num=1ULL<<20;
        uint64_t block_value_num=max<uint64_t>(1,block_byte_num/sizeof(T_data));
        vector<uint64_t> block_ids;
        block_ids.reserve(sample_ids.size());
        uint64_t previous_block=numeric_limits<uint64_t>::max();
        for(uint32_t point_id:sample_ids)
        {
            uint64_t block_id=point_id/block_value_num;
            if(block_id!=previous_block)
            {
                block_ids.push_back(block_id);
                previous_block=block_id;
            }
        }
        uint64_t touched_value_num=min<uint64_t>(point_num,block_ids.size()*block_value_num);
        if(touched_value_num*10>=point_num*3)
        {
            vector<T_data> full_data(point_num);
            auto input_start=timing_now();
            read_binary_file_exact(path,full_data.data(),point_num);
            input_time+=seconds_since(input_start);
            for(uint32_t sample_id=0;sample_id<sample_ids.size();sample_id++)
                result[sample_id]=full_data[sample_ids[sample_id]];
            return result;
        }
        FILE*file=fopen(path.c_str(),"rb");
        if(!file)
            throw runtime_error("找不到文件："+path);
        if(fseek(file,0,SEEK_END)!=0)
        {
            fclose(file);
            throw runtime_error("无法定位到文件末尾："+path);
        }
        long file_byte_num=ftell(file);
        if(file_byte_num<0||(uint64_t)file_byte_num!=(uint64_t)point_num*sizeof(T_data))
        {
            fclose(file);
            throw runtime_error("文件大小与预期不一致："+path);
        }
        uint32_t sample_begin=0;
        vector<T_data> block_data;
        for(uint64_t block_id:block_ids)
        {
            uint64_t value_begin=block_id*block_value_num;
            uint64_t value_num=min<uint64_t>(block_value_num,(uint64_t)point_num-value_begin);
            block_data.resize(value_num);
            auto input_start=timing_now();
            bool read_failed=fseek(file,(long)(value_begin*sizeof(T_data)),SEEK_SET)!=0||
                fread(block_data.data(),sizeof(T_data),value_num,file)!=value_num;
            input_time+=seconds_since(input_start);
            if(read_failed)
            {
                fclose(file);
                throw runtime_error("分块读取文件失败："+path);
            }
            while(sample_begin<sample_ids.size()&&sample_ids[sample_begin]<value_begin+value_num)
            {
                result[sample_begin]=block_data[sample_ids[sample_begin]-value_begin];
                sample_begin++;
            }
        }
        if(fclose(file)!=0)
            throw runtime_error("关闭文件失败："+path);
        if(sample_begin!=sample_ids.size())
            throw runtime_error("跨slice DAG试压的样本值没有完整读取");
        return result;
    }

    // log2(C(n,k))：在n个标签中标出k个预测错误位置所需的最少比特数，用来估计标签码流大小。
    inline double log2_combination(uint64_t n,uint64_t k)
    {
        if(k==0||k==n)
            return 0;
        return (lgamma((double)n+1)-lgamma((double)k+1)-lgamma((double)(n-k)+1))/log(2.0);
    }

    // 第1步：取样本块。先用固定种子的伪随机数选partition，再在里面选一个点，同样的输入总是选中同样的点。
    // 只在值有变化的地方取（见varying_chunk_vec），其余地方的码都是0，取了没有用。有的field只有河口、海冰这样的少数地方
    // 有数值，不这样做就几乎抽不到
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::choose_slice_dag_patches(slice_dag_sample_c<T_data,T_calc>&sample)
    {
        uint32_t structure_num=(uint32_t)prediction_structure_vec.size();
        vector<vector<uint32_t>> structure_centers(structure_num);
        uint64_t trial_num=0,maximum_trial_num=(uint64_t)sample.patch_num*1000;
        for(uint32_t patch_id=0;patch_id<sample.patch_num&&trial_num<maximum_trial_num;trial_num++)
        {
            uint32_t structure_id=(uint32_t)(mix_random_bits(2*trial_num)%structure_num);
            const vector<int>&target_ids=prediction_structure_vec[structure_id].target_ids;
            uint32_t center=(uint32_t)(mix_random_bits(2*trial_num+1)%target_ids.size());
            if(!varying_chunk_vec[(uint32_t)target_ids[center]/varying_chunk_point_num])
                continue;
            structure_centers[structure_id].push_back(center);
            patch_id++;
        }
        uint64_t varying_chunk_num=count(varying_chunk_vec.begin(),varying_chunk_vec.end(),1);
        sample.varying_fraction=(double)varying_chunk_num/varying_chunk_vec.size();
        sample.partitions.resize(structure_num);
        vector<pair<double,uint32_t>> nearby;
        vector<double> coordinates,subsample_distances;
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
        {
            if(structure_centers[structure_id].empty())
                continue;
            const vector<int>&target_ids=prediction_structure_vec[structure_id].target_ids;
            uint32_t target_num=(uint32_t)target_ids.size();
            uint32_t core_num=min(slice_dag_patch_core_num,target_num);
            uint32_t patch_point_num=min(slice_dag_patch_core_num*(1+slice_dag_patch_halo_ratio),target_num);
            vector<uint8_t> role(target_num,0);//0：不在样本里，1：外围，2：核心
            // 坐标按预测顺序复制成连续数组。再沿坐标范围最大的轴把点分桶（计数排序），每块只扫描半径覆盖到的桶
            coordinates.resize((uint64_t)target_num*dim);
            vector<double> lower(dim,numeric_limits<double>::infinity()),upper(dim,-numeric_limits<double>::infinity());
            for(uint32_t index=0;index<target_num;index++)
                for(uint32_t d=0;d<dim;d++)
                {
                    double value=coord_array[target_ids[index]][d];
                    coordinates[(uint64_t)index*dim+d]=value;
                    lower[d]=min(lower[d],value);
                    upper[d]=max(upper[d],value);
                }
            uint32_t axis=0;
            for(uint32_t d=1;d<dim;d++)
                if(upper[d]-lower[d]>upper[axis]-lower[axis])
                    axis=d;
            double extent=upper[axis]-lower[axis];
            uint32_t bucket_num=extent>0?max<uint32_t>(1,min<uint32_t>(4096,target_num/64)):1;
            auto bucket_of=[&](double value)
            {
                return (uint32_t)min<double>(bucket_num-1,max(0.0,floor((value-lower[axis])/extent*bucket_num)));
            };
            vector<uint32_t> bucket_begin(bucket_num+1,0),bucketed(target_num);
            for(uint32_t index=0;index<target_num;index++)
                bucket_begin[bucket_of(coordinates[(uint64_t)index*dim+axis])+1]++;
            partial_sum(bucket_begin.begin(),bucket_begin.end(),bucket_begin.begin());
            {
                vector<uint32_t> position(bucket_begin.begin(),bucket_begin.end()-1);
                for(uint32_t index=0;index<target_num;index++)
                    bucketed[position[bucket_of(coordinates[(uint64_t)index*dim+axis])]++]=index;
            }
            auto squared_distance=[&](uint32_t index,const double*center)
            {
                double result=0;
                for(uint32_t d=0;d<dim;d++)
                {
                    double difference=coordinates[(uint64_t)index*dim+d]-center[d];
                    result+=difference*difference;
                }
                return result;
            };
            // 先用每隔stride个点抽出的约4096个点估一个距离阈值，阈值内应有约两倍patch_point_num个点。不够时退回全部的点
            uint32_t stride=max<uint32_t>(1,target_num/4096);
            uint32_t subsample_rank=min<uint64_t>((uint64_t)(target_num-1)/stride,
                2*((uint64_t)patch_point_num+stride-1)/stride);
            for(uint32_t center_index:structure_centers[structure_id])
            {
                vector<double> center(coordinates.begin()+(uint64_t)center_index*dim,
                    coordinates.begin()+(uint64_t)(center_index+1)*dim);
                subsample_distances.clear();
                for(uint32_t index=0;index<target_num;index+=stride)
                    subsample_distances.push_back(squared_distance(index,center.data()));
                nth_element(subsample_distances.begin(),subsample_distances.begin()+subsample_rank,
                    subsample_distances.end());
                double threshold=stride==1?numeric_limits<double>::infinity():subsample_distances[subsample_rank];
                uint32_t first_bucket=0,last_bucket=bucket_num-1;
                if(isfinite(threshold))
                {
                    first_bucket=bucket_of(center[axis]-sqrt(threshold));
                    last_bucket=bucket_of(center[axis]+sqrt(threshold));
                }
                nearby.clear();
                for(uint32_t position=bucket_begin[first_bucket];position<bucket_begin[last_bucket+1];position++)
                {
                    double distance=squared_distance(bucketed[position],center.data());
                    if(distance<=threshold)
                        nearby.push_back({distance,bucketed[position]});
                }
                if(nearby.size()<patch_point_num)
                {
                    nearby.clear();
                    for(uint32_t index=0;index<target_num;index++)
                        nearby.push_back({squared_distance(index,center.data()),index});
                }
                // 先取出最近的patch_point_num个点，再在其中取出最近的core_num个点。
                // 距离相同时按预测序号区分，结果是确定的
                nth_element(nearby.begin(),nearby.begin()+(patch_point_num-1),nearby.end());
                nth_element(nearby.begin(),nearby.begin()+(core_num-1),nearby.begin()+patch_point_num);
                for(uint32_t rank=0;rank<patch_point_num;rank++)
                    role[nearby[rank].second]=max<uint8_t>(role[nearby[rank].second],rank<core_num?2:1);
            }
            for(uint32_t index=0;index<target_num;index++)
            {
                if(role[index])
                    sample.partitions[structure_id].patch_indices.push_back(index);
                if(role[index]==2)
                    sample.partitions[structure_id].core_indices.push_back(index);
            }
        }
    }

    // 第2步：列出要试压的点和它们的参考点，给用到的点编号
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::collect_slice_dag_targets(slice_dag_sample_c<T_data,T_calc>&sample)
    {
        parallel_for_tasks((uint32_t)sample.partitions.size(),thread_num,[&](uint32_t structure_id)
        {
            slice_dag_partition_sample_c<T_calc>&partition=sample.partitions[structure_id];
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
            bool standard_layout=structure.uses_standard_reference_layout(rbf_reference_num);
            // 参考点有两种记法：原始编号，或者预测序列下标。都换成原始编号
            auto reference_point_id=[&](uint64_t reference_index)
            {
                int reference_id=structure.reference_ids[reference_index];
                if(!prediction_data_uses_prediction_order)
                    return (uint32_t)reference_id;
                int64_t local_index=(int64_t)reference_id-structure.prediction_order_offset;
                return (uint32_t)structure.target_ids[(uint64_t)local_index];
            };
            vector<uint32_t>&point_ids=partition.point_ids;
            for(uint32_t prediction_index:partition.patch_indices)
            {
                auto references=structure.get_reference_range(prediction_index,rbf_reference_num,standard_layout);
                point_ids.push_back((uint32_t)structure.target_ids[prediction_index]);
                for(uint32_t index=0;index<references.num;index++)
                    point_ids.push_back(reference_point_id(references.begin+index));
            }
            sort(point_ids.begin(),point_ids.end());
            point_ids.erase(unique(point_ids.begin(),point_ids.end()),point_ids.end());
            auto sample_id_of=[&](uint32_t point_id)
            {
                return (uint32_t)(lower_bound(point_ids.begin(),point_ids.end(),point_id)-point_ids.begin());
            };
            vector<uint8_t> is_target(point_ids.size(),0);
            for(uint32_t prediction_index:partition.patch_indices)
            {
                auto references=structure.get_reference_range(prediction_index,rbf_reference_num,standard_layout);
                typename slice_dag_partition_sample_c<T_calc>::target_c target;
                target.prediction_index=prediction_index;
                target.sample_id=sample_id_of((uint32_t)structure.target_ids[prediction_index]);
                target.counted=binary_search(partition.core_indices.begin(),partition.core_indices.end(),
                    prediction_index);
                target.has_rbf_weights=structure.rbf_fallback_flags.empty()||
                    !structure.rbf_fallback_flags[prediction_index];
                for(uint32_t index=0;index<references.num;index++)
                {
                    uint64_t reference_index=references.begin+index;
                    target.reference_sample_ids.push_back((int)sample_id_of(reference_point_id(reference_index)));
                    target.reference_weights.push_back(structure.prediction_weights[reference_index]);
                }
                is_target[target.sample_id]=1;
                partition.targets.push_back(move(target));
            }
            // 样本最外圈的参考点自己不试压，但也要量化一遍，否则残差补偿拿到的是没有误差的残差，大小会估低一成左右。
            // 量化时要知道它们在预测序列里的位置
            uint32_t scanned_num=point_ids.empty()?0:(uint32_t)structure.target_ids.size();
            for(uint32_t prediction_index=0;prediction_index<scanned_num;prediction_index++)
            {
                uint32_t point_id=(uint32_t)structure.target_ids[prediction_index],sample_id=sample_id_of(point_id);
                if(sample_id<point_ids.size()&&point_ids[sample_id]==point_id&&!is_target[sample_id])
                    partition.edge_points.push_back({prediction_index,sample_id});
            }
        });
        uint64_t sample_num=0;
        vector<pair<uint32_t,uint32_t>> sorted_points;
        for(auto&partition:sample.partitions)
        {
            partition.sample_begin=sample_num;
            for(uint32_t point_id:partition.point_ids)
                sorted_points.push_back({point_id,(uint32_t)sample_num++});
        }
        sort(sorted_points.begin(),sorted_points.end());
        for(const auto&point:sorted_points)
        {
            sample.sorted_point_ids.push_back(point.first);
            sample.sorted_positions.push_back(point.second);
        }
    }

    // 读还没读过的slice的样本值，分出标签。各slice互不相关，多线程并行
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::load_slice_dag_samples(slice_dag_sample_c<T_data,T_calc>&sample,
        const vector<uint8_t>&needed)
    {
        vector<uint32_t> slices;
        for(uint32_t slice_index=0;slice_index<needed.size();slice_index++)
            if(needed[slice_index]&&sample.values[slice_index].empty())
                slices.push_back(slice_index);
        if(slices.empty())
            return;
        uint32_t used_thread_num=min<uint32_t>(max<uint32_t>(thread_num,1),(uint32_t)slices.size());
        double input_time=0;
        exception_ptr error;
#pragma omp parallel for num_threads(used_thread_num) schedule(dynamic,1) reduction(+:input_time)
        for(int64_t index=0;index<(int64_t)slices.size();index++)
        {
            uint32_t slice_index=slices[index];
            try
            {
                vector<T_data> sorted_values=read_slice_dag_sample_values<T_data>(original_data_path_vec[slice_index],
                    sample.sorted_point_ids,point_num,input_time);
                uint32_t sample_num=(uint32_t)sorted_values.size();
                vector<T_data> values(sample_num);
                vector<uint8_t> labels(sample_num,0),is_value(sample_num,1);
                for(uint32_t index=0;index<sample_num;index++)
                {
                    uint32_t position=sample.sorted_positions[index];
                    values[position]=sorted_values[index];
                    if(label_config_vec.size()==2)
                        labels[position]=classify_label(sorted_values[index],sample.sorted_point_ids[index],
                            slice_vec[slice_index]);
                    is_value[position]=labels[position]==0;
                }
                sample.values[slice_index]=move(values);
                sample.labels[slice_index]=move(labels);
                sample.is_value[slice_index]=move(is_value);
            }
            catch(...)
            {
#pragma omp critical(slice_dag_sample_error)
                error=current_exception();
            }
        }
        if(error)
            rethrow_exception(error);
        sample.input_time+=input_time/used_thread_num;
    }

    // 要试压的slice：评估slice（权重大于0），和从它们沿DAG往上level_num层以内的参考slice
    inline vector<uint8_t> slice_dag_trial_slices(const slice_dag_c&dag,const vector<double>&slice_weights,
        uint32_t level_num)
    {
        vector<uint8_t> trial(slice_weights.size(),0);
        vector<uint32_t> frontier,next_frontier;
        for(uint32_t slice_index=0;slice_index<trial.size();slice_index++)
            if(slice_weights[slice_index]>0)
            {
                trial[slice_index]=1;
                frontier.push_back(slice_index);
            }
        for(uint32_t level=0;level<level_num&&!frontier.empty();level++)
        {
            next_frontier.clear();
            for(uint32_t slice_index:frontier)
                for(uint32_t source_index=0;source_index<dag.dependencies[slice_index].source_num;source_index++)
                {
                    uint32_t source=(uint32_t)dag.dependencies[slice_index].source_indices[source_index];
                    if(!trial[source])
                    {
                        trial[source]=1;
                        next_frontier.push_back(source);
                    }
                }
            frontier.swap(next_frontier);
        }
        return trial;
    }

    // 从一组slice里最多抽wanted_num个，越难压的越容易抽中，权重是抽中的可能性的倒数，所以加权和仍是整组的估计。
    // 有的field一大半字节都在海面那几个slice里，不这样做，没抽到它们时会估小好几倍。
    // 做法：把slice按长轴的位置排好（同一位置的打乱顺序），难度首尾相接成一条线，在线上等间隔取点，落在谁身上就抽谁。
    // 难度超过一个间隔的一定会抽中，先单独拿出来，权重是1
    inline void pick_slice_dag_samples(const array<uint32_t,2>&shape,vector<uint32_t> slices,uint32_t wanted_num,
        const vector<double>&slice_difficulty_vec,vector<double>&slice_weights)
    {
        uint32_t long_axis=shape[1]>=shape[0]?1:0;
        auto sort_key=[&](uint32_t slice_index)
        {
            uint32_t position=long_axis==1?slice_index%shape[1]:slice_index/shape[1];
            return pair<uint32_t,uint64_t>(position,mix_random_bits(slice_index));
        };
        sort(slices.begin(),slices.end(),[&](uint32_t a,uint32_t b){return sort_key(a)<sort_key(b);});
        double total=0;
        for(uint32_t slice_index:slices)
            total+=slice_difficulty_vec[slice_index];
        // 难度全是0时，码和标签都几乎不花字节，抽谁都一样
        auto difficulty=[&](uint32_t slice_index){return total>0?slice_difficulty_vec[slice_index]:1.0;};
        while(wanted_num>0&&!slices.empty())
        {
            double rest=0;
            for(uint32_t slice_index:slices)
                rest+=difficulty(slice_index);
            if(rest<=0)
                break;
            double interval=rest/wanted_num;
            vector<uint32_t> others;
            for(uint32_t slice_index:slices)
                if(difficulty(slice_index)>=interval)
                    slice_weights[slice_index]=1;
                else
                    others.push_back(slice_index);
            if(others.size()<slices.size())
            {
                wanted_num-=min<uint32_t>(wanted_num,(uint32_t)(slices.size()-others.size()));
                slices.swap(others);
                continue;
            }
            double position=0,next=0.5*interval;
            for(uint32_t slice_index:slices)
            {
                position+=difficulty(slice_index);
                if(next<position)
                {
                    slice_weights[slice_index]=interval/difficulty(slice_index);
                    next+=interval;
                }
            }
            break;
        }
    }

    // 一个partition里的样本，按dag的顺序把各slice试压一遍。trial_slices是要试压的slice，
    // 评估slice（权重大于0）的结果写进trials。
    // 预测、量化和误差界是否收紧都和正式压缩相同。只读成员变量，可以多线程同时做
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::try_slice_dag_partition(const slice_dag_sample_c<T_data,T_calc>&sample,
        uint32_t structure_id,const slice_dag_c&dag,const vector<uint8_t>&trial_slices,
        const vector<double>&slice_weights,bool use_spatial_residual,double eb_ratio,
        vector<vector<slice_dag_trial_c>>&trials)
    {
        const slice_dag_partition_sample_c<T_calc>&partition=sample.partitions[structure_id];
        const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
        uint32_t sample_num=(uint32_t)partition.point_ids.size();
        if(sample_num==0)
            return;
        bool two_labels=label_config_vec.size()==2;
        vector<vector<T_data>> reconstructed(trial_slices.size());//试压过的slice的重建值，没试压的参考slice用原始值
        vector<T_data> baseline(sample_num),residual(sample_num),unpredictable_values;
        vector<uint8_t> has_baseline(sample_num),is_value(sample_num),labels(sample_num);
        for(uint32_t slice_index:dag.processing_order)
        {
            if(!trial_slices[slice_index])
                continue;
            const reference_slices_c&dependency=dag.dependencies[slice_index];
            const T_data*original=sample.values[slice_index].data()+partition.sample_begin;
            const uint8_t*slice_labels=sample.labels[slice_index].data()+partition.sample_begin;
            copy_n(sample.is_value[slice_index].data()+partition.sample_begin,sample_num,is_value.begin());
            slice_dag_trial_c*trial=slice_weights[slice_index]>0?&trials[slice_index][structure_id]:nullptr;
            vector<T_data>&current=reconstructed[slice_index];
            current.assign(original,original+sample_num);
            array<const T_data*,2> source_values{{nullptr,nullptr}};
            array<const uint8_t*,2> source_labels{{nullptr,nullptr}};
            for(uint32_t index=0;dependency.source_num>0&&index<2;index++)
            {
                uint32_t source=(uint32_t)dependency.source_indices[dependency.source_num==2?index:0];
                source_values[index]=reconstructed[source].empty()?sample.values[source].data()+partition.sample_begin:
                    reconstructed[source].data();
                source_labels[index]=sample.labels[source].data()+partition.sample_begin;
            }
            // 标签：参考slice一致时沿用它们的标签，不一致或者没有参考slice时用slice内预测
            if(trial&&two_labels)
            {
                labels.assign(slice_labels,slice_labels+sample_num);
                for(const auto&target:partition.targets)
                {
                    if(!target.counted)
                        continue;
                    uint32_t sample_id=target.sample_id,predicted_label;
                    if(source_labels[0]&&source_labels[0][sample_id]==source_labels[1][sample_id])
                        predicted_label=source_labels[0][sample_id];
                    else
                        predicted_label=predict_label(0,(uint32_t)target.reference_sample_ids.size(),
                            target.reference_sample_ids,target.reference_weights,labels);
                    trial->label_error_num+=predicted_label!=slice_labels[sample_id];
                    trial->label_num++;
                }
            }
            if(compression_file_label_codec_vec[slice_index][0]==label_codec_e::constant)
                continue;
            // 跨slice预测值。自己和参考slice在这个点上都是标签0时才能用
            T_calc weight0=(T_calc)dependency.source_weights[0],
                weight1=dependency.source_num==2?(T_calc)dependency.source_weights[1]:0;
            for(uint32_t sample_id=0;sample_id<sample_num;sample_id++)
            {
                has_baseline[sample_id]=dependency.source_num>0&&is_value[sample_id]&&source_labels[0][sample_id]==0&&
                    source_labels[1][sample_id]==0;
                if(has_baseline[sample_id])
                    baseline[sample_id]=(T_data)(weight0*(T_calc)source_values[0][sample_id]+
                        weight1*(T_calc)source_values[1][sample_id]);
            }
            T_data slice_abs_eb=compression_file_label_abs_eb_vec[slice_index][0]*(T_data)eb_ratio;
            // 量化一个点，返回量化码。单标签时，只用跨slice预测、不加残差补偿的点不收紧误差界
            auto quantize=[&](uint32_t prediction_index,uint32_t sample_id,T_data prediction)
            {
                T_data abs_eb=slice_abs_eb,inverse_double_abs_eb=(T_data)0.5/slice_abs_eb;
                if(two_labels||!has_baseline[sample_id]||use_spatial_residual)
                {
                    abs_eb*=structure.eb_multiplier[prediction_index];
                    inverse_double_abs_eb*=structure.inverse_eb_multiplier[prediction_index];
                }
                int32_t code=quantize_or_store_unpredictable(original[sample_id],prediction,abs_eb,
                    inverse_double_abs_eb,unpredictable_values,current[sample_id]);
                if(has_baseline[sample_id])
                    residual[sample_id]=current[sample_id]-baseline[sample_id];
                return code;
            };
            for(const auto&edge:partition.edge_points)
                if(is_value[edge.second])
                    quantize(edge.first,edge.second,has_baseline[edge.second]?baseline[edge.second]:(T_data)0);
            for(const auto&target:partition.targets)
            {
                uint32_t sample_id=target.sample_id;
                if(!is_value[sample_id])
                    continue;
                array_view_c<int> reference_ids(target.reference_sample_ids);
                array_view_c<T_calc> reference_weights(target.reference_weights);
                // 参考点能不能用只由最后一个参数决定，成员变量里的标签已经全设成0
                T_data prediction;
                if(!has_baseline[sample_id])
                    prediction=predict_value_with_labels_rbf(target.has_rbf_weights,reference_ids,reference_weights,
                        current,0,&is_value);
                else if(!use_spatial_residual)
                    prediction=baseline[sample_id];
                else
                    prediction=baseline[sample_id]+predict_value_with_labels_rbf(target.has_rbf_weights,reference_ids,
                        reference_weights,residual,0,&has_baseline);
                unpredictable_values.clear();
                int32_t code=quantize(target.prediction_index,sample_id,prediction);
                if(!trial||!target.counted)
                    continue;
                trial->codes.push_back(code);
                trial->unpredictable_num+=unpredictable_values.size();
                double error=(double)original[sample_id]-(double)current[sample_id];
                trial->squared_error+=error*error;
            }
        }
    }

    // 由一个slice在各partition的试压结果，估计整个slice压缩后多大、平方误差多少
    template<typename T_coord,typename T_data>
    slice_dag_estimate_c param_c<T_coord,T_data>::estimate_slice_dag_size(
        const slice_dag_sample_c<T_data,T_calc>&sample,const vector<slice_dag_trial_c>&trials,uint32_t slice_index)
    {
        slice_dag_estimate_c estimate;
        uint32_t structure_num=(uint32_t)trials.size();
        bool two_labels=label_config_vec.size()==2;
        uint64_t label_error_num=0,label_num=0,code_num=0,unpredictable_num=0;
        double squared_error=0;
        for(const slice_dag_trial_c&trial:trials)
        {
            label_error_num+=trial.label_error_num;
            label_num+=trial.label_num;
            code_num+=trial.codes.size();
            unpredictable_num+=trial.unpredictable_num;
            squared_error+=trial.squared_error;
        }
        // 标签：预测错的个数按样本比例放大到整个partition，没有样本的partition按平均错误率算
        for(uint32_t structure_id=0;label_num>0&&structure_id<structure_num;structure_id++)
        {
            const slice_dag_trial_c&trial=trials[structure_id];
            double error_rate=trial.label_num>0?(double)trial.label_error_num/trial.label_num:
                (double)label_error_num/label_num;
            uint64_t target_num=prediction_structure_vec[structure_id].target_ids.size();
            uint64_t error_num=(uint64_t)llround(error_rate*sample.varying_fraction*target_num);
            estimate.bytes+=slice_dag_label_estimate_ratio*log2_combination(target_num,min(error_num,target_num))/8;
        }
        if(code_num==0)
            return estimate;
        double scale=(double)slice_value_num_vec[slice_index]*sample.varying_fraction/code_num;
        double byte_num=unpredictable_num*sizeof(T_data)*scale;
        // 两种标签又不分partition时，正式压缩不用Rice（见uses_rice_value_codec）
        if(value_codec=="rice"&&(!two_labels||structure_num>1))
        {
            // 样本块按码的总和排序，再接成一个partition那么长来数比特：每个partition的固定开销不会按样本比例放大，
            // 正式压缩时聚在少数partition里的非0码，样本里也聚在一起
            vector<pair<uint64_t,vector<uint32_t>>> pieces;//{码的总和,码}
            for(const slice_dag_trial_c&trial:trials)
                for(size_t begin=0;begin<trial.codes.size();begin+=slice_dag_patch_core_num)
                {
                    pieces.push_back({0,{}});
                    for(size_t index=begin;index<min<size_t>(trial.codes.size(),begin+slice_dag_patch_core_num);index++)
                    {
                        int32_t code=trial.codes[index];
                        pieces.back().second.push_back(code==numeric_limits<int32_t>::min()?0:rice_zigzag(code));
                        pieces.back().first+=pieces.back().second.back();
                    }
                }
            sort(pieces.begin(),pieces.end());
            uint64_t bit_num=0;
            vector<uint32_t> pool;
            for(size_t index=0;index<pieces.size();index++)
            {
                pool.insert(pool.end(),pieces[index].second.begin(),pieces[index].second.end());
                if(pool.size()<max<uint32_t>(1,point_num/structure_num)&&index+1<pieces.size())
                    continue;
                uint64_t pool_bit_num=0;
                rice_best_mode(pool.data(),(uint32_t)pool.size(),false,pool_bit_num);
                bit_num+=pool_bit_num;
                pool.clear();
            }
            byte_num+=bit_num/8.0*scale;
        }
        else
        {
            // 和正式压缩一样，编号连续的若干partition共用一张码表。码表单独用Zstd压，不按点数放大
            uint32_t group_structure_num=compression_group_structure_num(),sampled_group_num=0;
            uint32_t group_num=compression_group_num(structure_num,group_structure_num);
            double header_byte_num=0;
            vector<unsigned char> payload;
            for(uint32_t group_id=0;group_id<group_num;group_id++)
            {
                pair<uint32_t,uint32_t> range=compression_group_range(group_id,structure_num,group_structure_num);
                vector<int32_t> codes;
                for(uint32_t structure_id=range.first;structure_id<range.second;structure_id++)
                    codes.insert(codes.end(),trials[structure_id].codes.begin(),trials[structure_id].codes.end());
                if(codes.empty())
                    continue;
                uint64_t group_header_byte_num=0;
                vector<unsigned char> bytes=huffman_encode<int32_t>(codes,nullptr,nullptr,&group_header_byte_num);
                vector<unsigned char> header(bytes.begin(),bytes.begin()+group_header_byte_num);
                payload.insert(payload.end(),bytes.begin()+group_header_byte_num,bytes.end());
                header_byte_num+=zstd_compress(header,zstd_compression_level).size();
                sampled_group_num++;
            }
            byte_num+=header_byte_num*group_num/sampled_group_num+
                zstd_compress(payload,zstd_compression_level).size()*scale;
        }
        estimate.bytes+=slice_dag_value_estimate_ratio*byte_num;
        estimate.squared_error=squared_error*scale;
        return estimate;
    }

    // 决定当前field的跨slice DAG，返回用掉的时间，不含读样本值的时间。解压时DAG从文件头读，不调用这个函数
    template<typename T_coord,typename T_data>
    double param_c<T_coord,T_data>::select_slice_dag()
    {
        uint32_t slice_num=(uint32_t)slice_vec.size();
        bool all_constant=all_of(label_config_vec.begin(),label_config_vec.end(),
            [](const label_config_c&config){return config.codec==label_codec_e::constant;});
        if(slice_num<2||all_constant)
        {
            set_slice_dag({});
            return 0;
        }
        if(slice_dag_option!="auto")
        {
            set_slice_dag(parse_slice_dag(slice_dag_option));
            return 0;
        }
        if(label_config_vec.size()==2&&
            (label_config_vec[0].codec==label_codec_e::constant||label_config_vec[1].codec!=label_codec_e::constant))
            throw runtime_error("两种标签时，自动选择跨slice DAG要求标签0用RBF、标签1用constant");
        auto start_time=timing_now();
        const array<uint32_t,2>&shape=current_tensor_shape;
        const array<vector<double>,2>&coordinates=current_tensor_axis_coordinates;
        slice_dag_sample_c<T_data,T_calc> sample;
        if(shape[0]>1&&shape[1]>1)
            sample.patch_num=slice_dag_two_axis_patch_num;
        sample.values.resize(slice_num);
        sample.labels.resize(slice_num);
        sample.is_value.resize(slice_num);
        choose_slice_dag_patches(sample);
        collect_slice_dag_targets(sample);
        // 试压时参考点用样本编号，能不能用由传进去的标记决定，所以预测函数读到的标签全部设成0
        bool saved_prediction_order=prediction_data_uses_prediction_order;
        prediction_data_uses_prediction_order=false;
        size_t maximum_sample_num=0;
        for(const auto&partition:sample.partitions)
            maximum_sample_num=max(maximum_sample_num,partition.point_ids.size());
        label_id_vec.assign(maximum_sample_num,0);
        struct task_c
        {
            const slice_dag_c*dag;
            const vector<double>*slice_weights;
            bool use_spatial_residual;
            double eb_ratio;
            slice_dag_estimate_c estimate;
        };
        // 几个估计一起做，按partition分给各线程
        auto run_tasks=[&](vector<task_c>&tasks)
        {
            uint32_t task_num=(uint32_t)tasks.size(),structure_num=(uint32_t)sample.partitions.size();
            vector<uint8_t> needed(slice_num,0);
            vector<vector<uint8_t>> trial_slices(task_num);
            vector<vector<vector<slice_dag_trial_c>>> trials(task_num,vector<vector<slice_dag_trial_c>>(slice_num));
            vector<pair<uint32_t,uint32_t>> evaluated;//{估计,评估slice}
            for(uint32_t task_id=0;task_id<task_num;task_id++)
            {
                const task_c&task=tasks[task_id];
                trial_slices[task_id]=slice_dag_trial_slices(*task.dag,*task.slice_weights,slice_dag_source_level_num);
                vector<uint8_t> read=slice_dag_trial_slices(*task.dag,*task.slice_weights,slice_dag_source_level_num+1);
                for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
                {
                    needed[slice_index]|=read[slice_index];
                    if((*task.slice_weights)[slice_index]>0)
                    {
                        trials[task_id][slice_index].resize(structure_num);
                        evaluated.push_back({task_id,slice_index});
                    }
                }
            }
            load_slice_dag_samples(sample,needed);
            parallel_for_tasks(task_num*structure_num,thread_num,[&](uint32_t index)
            {
                const task_c&task=tasks[index/structure_num];
                try_slice_dag_partition(sample,index%structure_num,*task.dag,trial_slices[index/structure_num],
                    *task.slice_weights,task.use_spatial_residual,task.eb_ratio,trials[index/structure_num]);
            });
            vector<slice_dag_estimate_c> estimates(evaluated.size());
            parallel_for_tasks((uint32_t)evaluated.size(),thread_num,[&](uint32_t index)
            {
                auto [task_id,slice_index]=evaluated[index];
                estimates[index]=estimate_slice_dag_size(sample,trials[task_id][slice_index],slice_index);
            });
            for(uint32_t index=0;index<evaluated.size();index++)
            {
                task_c&task=tasks[evaluated[index].first];
                double weight=(*task.slice_weights)[evaluated[index].second];
                task.estimate.bytes+=weight*estimates[index].bytes;
                task.estimate.squared_error+=weight*estimates[index].squared_error;
            }
        };
        slice_dag_c in_slice_dag=generate_slice_dag(shape,coordinates,{});
        double error_price=0;//平方误差每多1，相当于文件大多少字节
        map<array<uint32_t,3>,slice_dag_estimate_c> in_slice_estimates;//{两条轴的间隔,轴}那一层只用slice内预测时的估计
        // 从最后压的一层往前，一步一步地选。sum是各层估计之和
        auto choose_steps=[&](bool use_spatial_residual,slice_dag_estimate_c&sum)
        {
            vector<uint8_t> steps;
            array<uint32_t,2> stride{{1,1}};
            sum={};
            while(true)
            {
                array<slice_dag_c,2> dags;
                array<vector<double>,2> slice_weights;
                vector<task_c> tasks;
                vector<uint8_t> axes;
                for(uint8_t axis=0;axis<2;axis++)
                {
                    if(stride[axis]>=shape[axis])
                        continue;
                    axes.push_back(axis);
                    dags[axis]=in_slice_dag;
                    slice_weights[axis].assign(slice_num,0);
                    vector<uint8_t> in_layer(slice_num,0);
                    vector<uint32_t> layer;
                    for(const auto&target:slice_dag_step_targets(shape,coordinates,stride,axis))
                    {
                        dags[axis].dependencies[target.first]=target.second;
                        in_layer[target.first]=1;
                        layer.push_back(target.first);
                    }
                    stable_partition(dags[axis].processing_order.begin(),dags[axis].processing_order.end(),
                        [&](uint32_t slice_index){return !in_layer[slice_index];});
                    pick_slice_dag_samples(shape,layer,slice_dag_evaluated_slice_num,slice_difficulty_vec,
                        slice_weights[axis]);
                    tasks.push_back({&dags[axis],&slice_weights[axis],use_spatial_residual,1,{}});
                    if(!in_slice_estimates.count({{stride[0],stride[1],axis}}))
                        tasks.push_back({&in_slice_dag,&slice_weights[axis],false,1,{}});
                }
                run_tasks(tasks);
                int best_axis=-1;
                double best_saving=0;
                slice_dag_estimate_c best;
                uint32_t task_index=0;
                for(uint8_t axis:axes)
                {
                    const slice_dag_estimate_c cross=tasks[task_index++].estimate;
                    array<uint32_t,3> key{{stride[0],stride[1],axis}};
                    if(!in_slice_estimates.count(key))
                        in_slice_estimates[key]=tasks[task_index++].estimate;
                    const slice_dag_estimate_c&in_slice=in_slice_estimates[key];
                    double saving=in_slice.bytes-cross.bytes+error_price*(in_slice.squared_error-cross.squared_error);
                    printf("slice DAG step %zu: axis=%u,residual=%d,cross-slice bytes=%.0f,in-slice bytes=%.0f\n",
                        steps.size(),(uint32_t)axis,(int)use_spatial_residual,cross.bytes,in_slice.bytes);
                    if(saving>best_saving)
                    {
                        best_saving=saving;
                        best_axis=axis;
                        best=cross;
                    }
                }
                if(best_axis<0)
                    break;
                steps.push_back((uint8_t)best_axis);
                sum.bytes+=best.bytes;
                sum.squared_error+=best.squared_error;
                stride[best_axis]*=2;
            }
            // 剩下的slice只用slice内预测
            vector<double> slice_weights(slice_num,0);
            pick_slice_dag_samples(shape,slice_dag_first_layer(shape,stride),slice_dag_evaluated_slice_num,
                slice_difficulty_vec,slice_weights);
            vector<task_c> tasks{{&in_slice_dag,&slice_weights,false,1,{}}};
            run_tasks(tasks);
            sum.bytes+=tasks[0].estimate.bytes;
            sum.squared_error+=tasks[0].estimate.squared_error;
            return steps;
        };
        // 估计一个或两个完整的DAG时抽哪些slice：按slice在各DAG里属于哪一层分组，每组至少抽2个
        auto pick_whole_dag_samples=[&](const vector<vector<uint32_t>>&dag_layers)
        {
            map<vector<uint32_t>,vector<uint32_t>> groups;
            for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
            {
                vector<uint32_t> group;
                for(const vector<uint32_t>&layers:dag_layers)
                    group.push_back(layers[slice_index]);
                groups[group].push_back(slice_index);
            }
            vector<double> slice_weights(slice_num,0);
            for(const auto&group:groups)
            {
                uint64_t wanted_num=(uint64_t)slice_dag_final_slice_num*group.second.size()/slice_num;
                pick_slice_dag_samples(shape,group.second,max<uint32_t>(2,(uint32_t)wanted_num),slice_difficulty_vec,
                    slice_weights);
            }
            return slice_weights;
        };
        slice_dag_estimate_c sum;
        array<vector<uint8_t>,2> steps;//0不加残差补偿，1加
        array<slice_dag_c,2> dags;
        array<vector<uint32_t>,2> layers;
        steps[1]=choose_steps(spatial_residual_enabled,sum);
        dags[1]=generate_slice_dag(shape,coordinates,steps[1],&layers[1]);
        // 不加残差补偿的slice不收紧误差界，文件小、误差大，和只用slice内预测比时要把误差也折算成字节。
        // 在两个误差界下各试压一遍，量出误差变小时文件变大多少
        {
            vector<double> slice_weights=pick_whole_dag_samples({layers[1]});
            vector<task_c> tasks{{&dags[1],&slice_weights,spatial_residual_enabled,1,{}},
                {&dags[1],&slice_weights,spatial_residual_enabled,slice_dag_tighter_eb_ratio,{}}};
            run_tasks(tasks);
            if(sum.squared_error>0)
                error_price=slice_dag_rate_slope(tasks[0].estimate,tasks[1].estimate)*sum.bytes/sum.squared_error;
        }
        steps[0]=choose_steps(false,sum);
        slice_dag_choice_c choice{steps[0],false};
        if(spatial_residual_enabled)
        {
            // 两个完整的DAG在同一批slice上比。误差不同，所以把不加残差补偿的那个换算到另一个的误差下再比
            dags[0]=generate_slice_dag(shape,coordinates,steps[0],&layers[0]);
            vector<double> slice_weights=pick_whole_dag_samples({layers[0],layers[1]});
            vector<task_c> tasks{{&dags[0],&slice_weights,false,1,{}},{&dags[1],&slice_weights,true,1,{}},
                {&dags[0],&slice_weights,false,slice_dag_tighter_eb_ratio,{}}};
            run_tasks(tasks);
            const slice_dag_estimate_c&without_residual=tasks[0].estimate,&with_residual=tasks[1].estimate;
            for(uint32_t index=0;index<2;index++)
                printf("slice DAG candidate %s: estimated bytes=%.0f,squared error=%.9g\n",
                    slice_dag_name({steps[index],index==1}).c_str(),tasks[index].estimate.bytes,
                    tasks[index].estimate.squared_error);
            double converted_log_bytes=without_residual.log_bytes()+
                slice_dag_rate_slope(without_residual,tasks[2].estimate)*
                (without_residual.log_error()-with_residual.log_error());
            if(with_residual.log_bytes()<=converted_log_bytes)
                choice={steps[1],true};
        }
        prediction_data_uses_prediction_order=saved_prediction_order;
        label_id_vec.clear();
        set_slice_dag(choice);
        double selection_time=seconds_since(start_time)-sample.input_time;
        size_t read_slice_num=count_if(sample.values.begin(),sample.values.end(),
            [](const vector<T_data>&values){return !values.empty();});
        printf("slice DAG selection: patches=%u,varying points=%.1f%%,sample points=%zu,slices read=%zu,"
            "input time excluded=%f s\n",sample.patch_num,100*sample.varying_fraction,sample.sorted_point_ids.size(),
            read_slice_num,sample.input_time);
        return selection_time;
    }
}
