#pragma once

// 压缩时自动选择跨slice DAG（见slice_dag.tpp），即逐层决定：从最后压的一层往前，每一步在“沿第0轴取”“沿第1轴取”和
// “停下，剩下的slice都只用slice内预测”里选省字节最多的。加残差补偿和不加各决定一遍，得到两个完整的DAG，再从中选一个。
// 每种选择的大小和误差都靠试压估计：取少量slice、少量点，用正式压缩的预测和量化压一遍
namespace unsz
{
    // 样本点由许多空间小块组成，每块是一个伪随机的中心点和它附近的点（见slice_dag_trial.hpp），各块可以同时试压。
    // 块要多：几乎全是0的field里，少数非0的码扎堆，块少时碰没碰上就差一倍。只有一条轴的72个field在REL 1e-2下，
    // 512块时有两个field选错三成多，1024块时最差只大10%。有两条轴时slice大，256块就够，省下的时间用来多抽slice
    constexpr uint32_t slice_dag_patch_num=1024,slice_dag_two_axis_patch_num=256;
    constexpr uint32_t slice_dag_evaluated_slice_num=64;//每一层最多抽这么多个slice来试压
    constexpr uint32_t slice_dag_final_slice_num=128;//最后比较两个完整的DAG时一共抽这么多个slice。只比一次，所以抽得多
    // 参考slice沿DAG往上这么多层也试压，不计入大小，只为让重建值带上压缩误差。用原始值时，跨slice预测显得比实际准
    constexpr uint32_t slice_dag_source_level_num=4;
    // 实际码流与试压估计之比。标签码流按“n个标签里标出k个预测错的位置至少要多少比特”估计，实际记录的是错误位置的间隔，
    // 再用Zstd压，错误成片时小得多
    constexpr double slice_dag_label_estimate_ratio=0.733,slice_dag_value_estimate_ratio=1.091;

    // 比较误差不同的两种选择时，要知道误差变小时文件变大多少。把误差界乘这个比例再试压一遍，就能直接量出来
    constexpr double slice_dag_tighter_eb_ratio=0.9;

    template<typename T_data,typename T_calc>
    struct slice_dag_sample_c
    {
        uint32_t patch_num=slice_dag_patch_num;
        vector<slice_dag_patch_c> patches;//按partition排好
        vector<uint8_t> reference_counts;
        vector<uint16_t> reference_ids;
        vector<T_calc> reference_weights;
        vector<T_calc> eb_multipliers,inverse_eb_multipliers;//每个样本点的
        // 估计大小时，同一个partition里各中心点的核心点按预测顺序合起来，每slice_dag_piece_code_num个切成一片。
        // code_order是各核心点的码在哪里（中心点*slice_dag_patch_core_num+第几个核心点），
        // 第i片从piece_offsets[i]开始，第p个partition从structure_offsets[p]开始
        vector<uint32_t> code_order,piece_offsets,structure_offsets;
        uint32_t point_num=0;//样本点总数
        vector<uint32_t> point_ids;//各样本点的原始编号
        vector<uint32_t> sorted_point_ids,sorted_positions;//按原始编号排序，和它们在样本里的位置，读文件时用
        vector<vector<T_data>> values;//[slice][样本里的位置]，用到这个slice时才读
        vector<vector<uint8_t>> labels;//同上，单标签时是空的
        double varying_fraction=1;//有变化的点占多少，样本只取在这些点上
        double input_time=0;

        slice_dag_patch_references_c<T_calc> references(uint32_t reference_num) const
        {
            return {reference_num,reference_counts.data(),reference_ids.data(),reference_weights.data()};
        }
    };

    // 一个DAG要试压哪些slice，按层排好：同一层的slice互不参考，后面的层只参考前面的层
    template<typename T_data,typename T_calc>
    struct slice_dag_trial_plan_c
    {
        vector<slice_dag_trial_slice_c<T_data,T_calc>> slices;
        vector<uint32_t> level_offsets;
        vector<uint32_t> evaluated_slices;//各评估slice的编号
        bool use_spatial_residual=false;
        vector<int32_t> codes;//[评估slice][中心点][第几个核心点]
        vector<slice_dag_patch_result_c> results;//[评估slice][中心点]
        vector<slice_dag_trial_total_c> totals;//[评估slice]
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
            auto input_start=timing_now();
            vector<T_data> full_data(point_num);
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

    // 各个{partition,在预测序列里的位置}的点编号。positions是把各partition的预测序列连起来以后的位置
    template<typename T_coord,typename T_data>
    vector<int> param_c<T_coord,T_data>::prediction_sequence_points(
        const vector<pair<uint32_t,uint32_t>>&candidates,const vector<uint64_t>&positions) const
    {
#ifdef UNSZ_CUDA
        if(prediction_structure_vec.front().target_ids.empty())
            return gpu_preprocessor->prediction_sequence_points(positions);
#endif
        vector<int> point_ids;
        for(const auto&[structure_id,position]:candidates)
            point_ids.push_back(prediction_structure_vec[structure_id].target_ids[position]);
        return point_ids;
    }

    // 选样本块的中心点，返回{partition,中心点在预测序列里的位置}，按partition排好。先用固定种子的伪随机数选partition，
    // 再在里面选一个点，同样的输入总是选中同样的点。只在值有变化的地方取（见varying_chunk_vec），其余地方的码都是0，
    // 取了没有用。有的field只有河口、海冰这样的少数地方有数值，不这样做就几乎抽不到
    template<typename T_coord,typename T_data>
    vector<pair<uint32_t,uint32_t>> param_c<T_coord,T_data>::choose_slice_dag_centers(
        slice_dag_sample_c<T_data,T_calc>&sample)
    {
        uint32_t structure_num=(uint32_t)prediction_structure_vec.size();
        vector<pair<uint32_t,uint32_t>> centers;
        // 一批一批地选。预测序列只在显存里时，每批从显存取一次这些候选点的编号
        uint64_t maximum_trial_num=(uint64_t)sample.patch_num*1000,batch_trial_num=(uint64_t)sample.patch_num*4;
        vector<uint64_t> structure_begins(structure_num+1,0);
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
            structure_begins[structure_id+1]=structure_begins[structure_id]+
                prediction_structure_vec[structure_id].target_num;
        for(uint64_t trial_begin=0;centers.size()<sample.patch_num&&trial_begin<maximum_trial_num;
            trial_begin+=batch_trial_num)
        {
            vector<pair<uint32_t,uint32_t>> candidates;
            vector<uint64_t> positions;
            for(uint64_t trial_num=trial_begin;trial_num<min(trial_begin+batch_trial_num,maximum_trial_num);trial_num++)
            {
                uint32_t structure_id=(uint32_t)(mix_random_bits(2*trial_num)%structure_num);
                uint32_t center=(uint32_t)(mix_random_bits(2*trial_num+1)%
                    prediction_structure_vec[structure_id].target_num);
                candidates.push_back({structure_id,center});
                positions.push_back(structure_begins[structure_id]+center);
            }
            vector<int> point_ids=prediction_sequence_points(candidates,positions);
            for(size_t index=0;index<candidates.size()&&centers.size()<sample.patch_num;index++)
                if(varying_chunk_vec[(uint32_t)point_ids[index]/varying_chunk_point_num])
                    centers.push_back(candidates[index]);
        }
        stable_sort(centers.begin(),centers.end(),[](const auto&a,const auto&b){return a.first<b.first;});
        uint64_t varying_chunk_num=count(varying_chunk_vec.begin(),varying_chunk_vec.end(),1);
        sample.varying_fraction=(double)varying_chunk_num/varying_chunk_vec.size();
        return centers;
    }

    // 在CPU上列出各中心点的样本：要试压的点、它们的参考点和权重。core_positions是[中心点][第几个核心点]
    // 在预测序列里的位置，没有的是uint32的最大值。GPU上用slice_dag_patch_kernel，结果相同
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::collect_slice_dag_patches(const vector<pair<uint32_t,uint32_t>>&centers,
        slice_dag_sample_c<T_data,T_calc>&sample,vector<uint32_t>&core_positions)
    {
        uint32_t patch_num=(uint32_t)centers.size(),structure_num=(uint32_t)prediction_structure_vec.size();
        sample.patches.resize(patch_num);
        sample.reference_counts.assign((uint64_t)patch_num*slice_dag_patch_target_num,0);
        sample.reference_ids.assign((uint64_t)patch_num*slice_dag_patch_target_num*rbf_reference_num,0);
        sample.reference_weights.assign((uint64_t)patch_num*slice_dag_patch_target_num*rbf_reference_num,0);
        core_positions.assign((uint64_t)patch_num*slice_dag_patch_core_num,numeric_limits<uint32_t>::max());
        // 有中心点的partition先把坐标按预测顺序排好。参考点记的是原始编号时，还要从原始编号查位置
        vector<uint8_t> is_used(structure_num,0);
        for(const auto&center:centers)
            is_used[center.first]=1;
        vector<vector<double>> structure_coords(structure_num);
        vector<vector<pair<int,uint32_t>>> position_of_point(structure_num);
        parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_id)
        {
            const vector<int>&target_ids=prediction_structure_vec[structure_id].target_ids;
            for(uint32_t position=0;is_used[structure_id]&&position<target_ids.size();position++)
            {
                for(uint32_t d=0;d<dim;d++)
                    structure_coords[structure_id].push_back(coord_array[target_ids[position]][d]);
                if(!prediction_data_uses_prediction_order)
                    position_of_point[structure_id].push_back({target_ids[position],position});
            }
            sort(position_of_point[structure_id].begin(),position_of_point[structure_id].end());
        });
        vector<vector<uint32_t>> patch_points(patch_num);//各样本点在预测序列里的位置
        parallel_for_tasks(patch_num,thread_num,[&](uint32_t patch_index)
        {
            auto [structure_id,center]=centers[patch_index];
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
            uint32_t structure_point_num=(uint32_t)structure.target_num;
            uint32_t target_num=min(slice_dag_patch_target_num,structure_point_num);
            uint32_t core_num=min(slice_dag_patch_core_num,target_num);
            // 最近的target_num个点，距离相同时取预测序列里靠前的
            const double*coords=structure_coords[structure_id].data();
            vector<pair<double,uint32_t>> nearby(structure_point_num);
            for(uint32_t position=0;position<structure_point_num;position++)
            {
                double distance=0;
                for(uint32_t d=0;d<dim;d++)
                {
                    double difference=coords[(uint64_t)position*dim+d]-coords[(uint64_t)center*dim+d];
                    distance+=difference*difference;
                }
                nearby[position]={distance,position};
            }
            nth_element(nearby.begin(),nearby.begin()+(target_num-1),nearby.end());
            nth_element(nearby.begin(),nearby.begin()+(core_num-1),nearby.begin()+target_num);
            vector<pair<uint32_t,bool>> targets;//{在预测序列里的位置,是不是核心点}
            for(uint32_t rank=0;rank<target_num;rank++)
                targets.push_back({nearby[rank].second,rank<core_num});
            sort(targets.begin(),targets.end());
            slice_dag_patch_c&patch=sample.patches[patch_index];
            patch.structure_id=structure_id;
            patch.target_num=target_num;
            vector<uint32_t>&points=patch_points[patch_index];
            uint32_t core_index=0;
            for(uint32_t target=0;target<target_num;target++)
            {
                uint32_t position=targets[target].first;
                points.push_back(position);
                if(targets[target].second)
                {
                    core_positions[(uint64_t)patch_index*slice_dag_patch_core_num+core_index++]=position;
                    patch.core_mask|=(uint64_t)1<<target;
                }
                if(structure.rbf_fallback_flags.empty()||!structure.rbf_fallback_flags[position])
                    patch.rbf_mask|=(uint64_t)1<<target;
            }
            // 参考点在预测序列里的位置。要试压的点以外的参考点排在它们后面，按位置从小到大
            bool standard_layout=structure.uses_standard_reference_layout(rbf_reference_num);
            const vector<pair<int,uint32_t>>&positions=position_of_point[structure_id];
            vector<uint32_t> reference_positions((uint64_t)target_num*rbf_reference_num);
            for(uint32_t target=0;target<target_num;target++)
            {
                auto range=structure.get_reference_range(points[target],rbf_reference_num,standard_layout);
                uint64_t target_index=(uint64_t)patch_index*slice_dag_patch_target_num+target;
                uint32_t reference_num=min<uint32_t>(range.num,rbf_reference_num);
                sample.reference_counts[target_index]=(uint8_t)reference_num;
                for(uint32_t index=0;index<reference_num;index++)
                {
                    int reference_id=structure.reference_ids[range.begin+index];
                    uint32_t position=prediction_data_uses_prediction_order?
                        (uint32_t)((int64_t)reference_id-structure.prediction_order_offset):
                        lower_bound(positions.begin(),positions.end(),pair<int,uint32_t>(reference_id,0))->second;
                    reference_positions[(uint64_t)target*rbf_reference_num+index]=position;
                    if(!binary_search(points.begin(),points.begin()+target_num,position))
                        points.push_back(position);
                    sample.reference_weights[target_index*rbf_reference_num+index]=
                        structure.prediction_weights[range.begin+index];
                }
            }
            sort(points.begin()+target_num,points.end());
            points.erase(unique(points.begin()+target_num,points.end()),points.end());
            patch.point_num=(uint32_t)points.size();
            for(uint32_t target=0;target<target_num;target++)
            {
                uint64_t target_index=(uint64_t)patch_index*slice_dag_patch_target_num+target;
                for(uint32_t index=0;index<sample.reference_counts[target_index];index++)
                {
                    uint32_t position=reference_positions[(uint64_t)target*rbf_reference_num+index];
                    auto found=lower_bound(points.begin(),points.begin()+target_num,position);
                    if(found==points.begin()+target_num||*found!=position)
                        found=lower_bound(points.begin()+target_num,points.end(),position);
                    sample.reference_ids[target_index*rbf_reference_num+index]=(uint16_t)(found-points.begin());
                }
            }
        });
        for(uint32_t patch_index=0;patch_index<patch_num;patch_index++)
        {
            slice_dag_patch_c&patch=sample.patches[patch_index];
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[patch.structure_id];
            patch.sample_begin=(uint32_t)sample.point_ids.size();
            for(uint32_t position:patch_points[patch_index])
            {
                sample.point_ids.push_back((uint32_t)structure.target_ids[position]);
                sample.eb_multipliers.push_back((*structure.eb_multiplier)[position]);
                sample.inverse_eb_multipliers.push_back((*structure.inverse_eb_multiplier)[position]);
            }
        }
        sample.point_num=(uint32_t)sample.point_ids.size();
    }

    // 估计大小时各核心点的码怎么排（见slice_dag_sample_c里的code_order）。几块重叠时，同一个点只在第一块里算核心点
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::order_slice_dag_codes(slice_dag_sample_c<T_data,T_calc>&sample,
        const vector<uint32_t>&core_positions)
    {
        uint32_t patch_num=(uint32_t)sample.patches.size(),structure_num=(uint32_t)prediction_structure_vec.size();
        // {partition和在预测序列里的位置,中心点*slice_dag_patch_core_num+第几个核心点}
        vector<pair<uint64_t,uint32_t>> cores;
        for(uint32_t index=0;index<core_positions.size();index++)
            if(core_positions[index]!=numeric_limits<uint32_t>::max())
                cores.push_back({(uint64_t)sample.patches[index/slice_dag_patch_core_num].structure_id<<32|
                    core_positions[index],index});
        sort(cores.begin(),cores.end());
        auto same_point=[](const auto&a,const auto&b){return a.first==b.first;};
        cores.erase(unique(cores.begin(),cores.end(),same_point),cores.end());
        vector<uint32_t> code_positions(core_positions.size(),numeric_limits<uint32_t>::max());//留下的核心点的码在哪里
        for(const auto&core:cores)
            code_positions[core.second]=0;
        for(uint32_t patch_index=0;patch_index<patch_num;patch_index++)
        {
            uint64_t remaining=sample.patches[patch_index].core_mask;
            uint32_t begin=patch_index*slice_dag_patch_core_num,kept_num=0;
            for(uint32_t index=begin;remaining;index++)
            {
                uint64_t lowest=remaining&(~remaining+1);
                remaining^=lowest;
                if(code_positions[index]==0)
                    code_positions[index]=begin+kept_num++;
                else
                    sample.patches[patch_index].core_mask^=lowest;
            }
        }
        size_t core_index=0;
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
        {
            sample.structure_offsets.push_back((uint32_t)core_index);
            for(;core_index<cores.size()&&cores[core_index].first>>32==structure_id;core_index++)
            {
                if((core_index-sample.structure_offsets.back())%slice_dag_piece_code_num==0)
                    sample.piece_offsets.push_back((uint32_t)core_index);
                sample.code_order.push_back(code_positions[cores[core_index].second]);
            }
        }
        sample.structure_offsets.push_back((uint32_t)core_index);
        sample.piece_offsets.push_back((uint32_t)core_index);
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
        if(sample.sorted_point_ids.empty())
        {
            vector<pair<uint32_t,uint32_t>> sorted_points;
            for(uint32_t position=0;position<sample.point_ids.size();position++)
                sorted_points.push_back({sample.point_ids[position],position});
            sort(sorted_points.begin(),sorted_points.end());
            for(const auto&point:sorted_points)
            {
                sample.sorted_point_ids.push_back(point.first);
                sample.sorted_positions.push_back(point.second);
            }
        }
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
                vector<uint8_t> labels(label_config_vec.size()==2?sample_num:0);
                for(uint32_t index=0;index<sample_num;index++)
                {
                    uint32_t position=sample.sorted_positions[index];
                    values[position]=sorted_values[index];
                    if(!labels.empty())
                        labels[position]=classify_label(sorted_values[index],sample.sorted_point_ids[index],
                            slice_vec[slice_index]);
                }
                sample.values[slice_index]=move(values);
                sample.labels[slice_index]=move(labels);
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

    // 列出一个DAG要试压的slice，按层排好：评估slice（权重大于0），和往上slice_dag_source_level_num层以内的参考slice
    template<typename T_coord,typename T_data>
    auto param_c<T_coord,T_data>::plan_slice_dag_trial(const slice_dag_c&dag,
        const vector<double>&slice_weights,bool use_spatial_residual,double eb_ratio)
        ->slice_dag_trial_plan_c<T_data,T_calc>
    {
        slice_dag_trial_plan_c<T_data,T_calc> plan;
        plan.use_spatial_residual=use_spatial_residual;
        vector<uint8_t> trial_slices=slice_dag_trial_slices(dag,slice_weights,slice_dag_source_level_num);
        vector<int32_t> levels(trial_slices.size(),-1),slots(trial_slices.size(),-1);
        vector<vector<uint32_t>> level_slices;
        for(uint32_t slice_index:dag.processing_order)
        {
            if(!trial_slices[slice_index])
                continue;
            const reference_slices_c&dependency=dag.dependencies[slice_index];
            int32_t level=0;
            for(uint32_t index=0;index<dependency.source_num;index++)
                level=max(level,levels[dependency.source_indices[index]]+1);
            levels[slice_index]=level;
            level_slices.resize(max<size_t>(level_slices.size(),level+1));
            level_slices[level].push_back(slice_index);
        }
        plan.level_offsets.push_back(0);
        for(const vector<uint32_t>&slices:level_slices)
        {
            for(uint32_t slice_index:slices)
            {
                const reference_slices_c&dependency=dag.dependencies[slice_index];
                slice_dag_trial_slice_c<T_data,T_calc> slice;
                slice.slice_index=slice_index;
                slice.source_num=dependency.source_num;
                for(uint32_t index=0;dependency.source_num>0&&index<2;index++)
                {
                    uint32_t source=(uint32_t)dependency.source_indices[dependency.source_num==2?index:0];
                    slice.source_indices[index]=source;
                    slice.source_slots[index]=slots[source];
                    slice.source_weights[index]=index<dependency.source_num?(T_calc)dependency.source_weights[index]:0;
                }
                if(slice_weights[slice_index]>0)
                {
                    slice.evaluated_index=(int32_t)plan.evaluated_slices.size();
                    plan.evaluated_slices.push_back(slice_index);
                }
                slice.is_constant=compression_file_label_codec_vec[slice_index][0]==label_codec_e::constant;
                if(!slice.is_constant)
                {
                    slice.abs_eb=compression_file_label_abs_eb_vec[slice_index][0]*(T_data)eb_ratio;
                    slice.inverse_double_abs_eb=(T_data)0.5/slice.abs_eb;
                }
                slots[slice_index]=(int32_t)plan.slices.size();
                plan.slices.push_back(slice);
            }
            plan.level_offsets.push_back((uint32_t)plan.slices.size());
        }
        return plan;
    }

    // 在CPU上试压。各中心点互不影响，分给各线程
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::try_slice_dag_plans_on_cpu(const slice_dag_sample_c<T_data,T_calc>&sample,
        vector<slice_dag_trial_plan_c<T_data,T_calc>>&plans)
    {
        uint32_t patch_num=(uint32_t)sample.patches.size();
        bool two_labels=label_config_vec.size()==2;
        for(auto&plan:plans)
        {
            plan.codes.resize((uint64_t)plan.evaluated_slices.size()*patch_num*slice_dag_patch_core_num);
            plan.results.resize((uint64_t)plan.evaluated_slices.size()*patch_num);
        }
        parallel_for_tasks((uint32_t)plans.size()*patch_num,thread_num,[&](uint32_t index)
        {
            slice_dag_trial_plan_c<T_data,T_calc>&plan=plans[index/patch_num];
            uint32_t patch_index=index%patch_num;
            const slice_dag_patch_c&patch=sample.patches[patch_index];
            uint64_t begin=patch.sample_begin,value_num=(uint64_t)plan.slices.size()*patch.point_num;
            // 各线程反复用同一块内存，不用每次分配、清零。residual和has_baseline只在一个slice内部用
            static thread_local vector<T_data> reconstructed,residual;
            static thread_local vector<uint8_t> has_baseline;
            if(reconstructed.size()<value_num)
                reconstructed.resize(value_num);
            if(residual.size()<patch.point_num)
            {
                residual.resize(patch.point_num);
                has_baseline.resize(patch.point_num);
            }
            for(uint32_t slot=0;slot<plan.slices.size();slot++)
            {
                const slice_dag_trial_slice_c<T_data,T_calc>&slice=plan.slices[slot];
                const T_data*source_values[2]={nullptr,nullptr};
                const uint8_t*source_labels[2]={nullptr,nullptr};
                for(uint32_t source=0;slice.source_num>0&&source<2;source++)
                {
                    int32_t source_slot=slice.source_slots[source];
                    source_values[source]=source_slot>=0?reconstructed.data()+(uint64_t)source_slot*patch.point_num:
                        sample.values[slice.source_indices[source]].data()+begin;
                    if(two_labels)
                        source_labels[source]=sample.labels[slice.source_indices[source]].data()+begin;
                }
                uint64_t output=(uint64_t)max(slice.evaluated_index,0)*patch_num+patch_index;
                slice_dag_patch_result_c result;
                try_slice_dag_patch(patch,patch_index,sample.references(rbf_reference_num),
                    sample.eb_multipliers.data()+begin,sample.inverse_eb_multipliers.data()+begin,slice,two_labels,
                    sample.values[slice.slice_index].data()+begin,
                    two_labels?sample.labels[slice.slice_index].data()+begin:nullptr,source_values,source_labels,
                    plan.use_spatial_residual,reconstructed.data()+(uint64_t)slot*patch.point_num,
                    residual.data(),has_baseline.data(),
                    slice.evaluated_index>=0?plan.codes.data()+output*slice_dag_patch_core_num:nullptr,result);
                if(slice.evaluated_index>=0)
                    plan.results[output]=result;
            }
        });
    }

    // 汇总一个评估slice在各中心点的试压结果
    template<typename T_coord,typename T_data>
    slice_dag_trial_total_c param_c<T_coord,T_data>::total_slice_dag_trial(
        const slice_dag_sample_c<T_data,T_calc>&sample,const slice_dag_trial_plan_c<T_data,T_calc>&plan,
        uint32_t evaluated_index)
    {
        slice_dag_trial_total_c total;
        uint32_t structure_num=(uint32_t)prediction_structure_vec.size(),patch_num=(uint32_t)sample.patches.size();
        const slice_dag_patch_result_c*results=plan.results.data()+(uint64_t)evaluated_index*patch_num;
        const int32_t*codes=plan.codes.data()+(uint64_t)evaluated_index*patch_num*slice_dag_patch_core_num;
        for(uint32_t patch_index=0;patch_index<patch_num;patch_index++)
        {
            const slice_dag_patch_result_c&result=results[patch_index];
            total.squared_error+=result.squared_error;
            total.code_num+=result.code_num;
            total.unpredictable_num+=result.unpredictable_num;
            total.label_num+=result.label_num;
            total.label_error_num+=result.label_error_num;
        }
        // 标签：没有样本的partition按平均错误率算
        uint32_t patch_index=0;
        for(uint32_t structure_id=0;total.label_num>0&&structure_id<structure_num;structure_id++)
        {
            uint32_t label_error_num=0,label_num=0;
            for(;patch_index<patch_num&&sample.patches[patch_index].structure_id==structure_id;patch_index++)
            {
                label_error_num+=results[patch_index].label_error_num;
                label_num+=results[patch_index].label_num;
            }
            total.label_bits+=slice_dag_label_bits(label_num>0?label_error_num:total.label_error_num,
                label_num>0?label_num:total.label_num,sample.varying_fraction,
                prediction_structure_vec[structure_id].target_num);
        }
        if(value_codec!="rice"||total.code_num==0)
            return total;
        // 各片按码的总和排序，再接成一个partition那么长来数比特：每个partition的固定开销不会按样本比例放大，
        // 正式压缩时聚在少数partition里的非0码，样本里也聚在一起
        uint32_t piece_num=(uint32_t)sample.piece_offsets.size()-1;
        vector<pair<uint64_t,uint32_t>> order(piece_num);//{码的总和,第几片}
        auto symbol_at=[&](uint32_t index)
        {
            int32_t code=codes[sample.code_order[index]];
            return code==numeric_limits<int32_t>::min()?0:rice_zigzag(code);
        };
        for(uint32_t piece=0;piece<piece_num;piece++)
        {
            order[piece]={0,piece};
            for(uint32_t index=sample.piece_offsets[piece];index<sample.piece_offsets[piece+1];index++)
                if(codes[sample.code_order[index]]!=slice_dag_no_code)
                    order[piece].first+=symbol_at(index);
        }
        sort(order.begin(),order.end());
        vector<uint32_t> pool;
        for(uint32_t rank=0;rank<piece_num;rank++)
        {
            uint32_t piece=order[rank].second;
            for(uint32_t index=sample.piece_offsets[piece];index<sample.piece_offsets[piece+1];index++)
                if(codes[sample.code_order[index]]!=slice_dag_no_code)
                    pool.push_back(symbol_at(index));
            if(pool.empty()||(pool.size()<slice_dag_pool_code_num()&&rank+1<piece_num))
                continue;
            uint64_t pool_bit_num=0;
            rice_best_mode(pool.data(),(uint32_t)pool.size(),false,pool_bit_num);
            total.rice_bit_num+=pool_bit_num;
            pool.clear();
        }
        return total;
    }

    // 数Rice比特时，样本接到这么长：一个partition的平均点数
    template<typename T_coord,typename T_data>
    uint32_t param_c<T_coord,T_data>::slice_dag_pool_code_num() const
    {
        return max<uint32_t>(1,point_num/(uint32_t)prediction_structure_vec.size());
    }

    // 由一个评估slice的样本结果，估计整个slice压缩后多大、平方误差多少
    template<typename T_coord,typename T_data>
    slice_dag_estimate_c param_c<T_coord,T_data>::estimate_slice_dag_size(
        const slice_dag_sample_c<T_data,T_calc>&sample,const slice_dag_trial_plan_c<T_data,T_calc>&plan,
        uint32_t evaluated_index)
    {
        slice_dag_estimate_c estimate;
        const slice_dag_trial_total_c&total=plan.totals[evaluated_index];
        estimate.bytes=slice_dag_label_estimate_ratio*total.label_bits/8;
        if(total.code_num==0)
            return estimate;
        double scale=(double)slice_value_num_vec[plan.evaluated_slices[evaluated_index]]*sample.varying_fraction/
            total.code_num;
        double byte_num=(total.unpredictable_num*sizeof(T_data)+total.rice_bit_num/8.0)*scale;
        if(value_codec!="rice")
        {
            // 和正式压缩一样，编号连续的若干partition共用一张码表。码表单独用Zstd压，不按点数放大
            uint32_t structure_num=(uint32_t)prediction_structure_vec.size(),patch_num=(uint32_t)sample.patches.size();
            const int32_t*codes=plan.codes.data()+(uint64_t)evaluated_index*patch_num*slice_dag_patch_core_num;
            uint32_t group_structure_num=compression_group_structure_num(),sampled_group_num=0;
            uint32_t group_num=compression_group_num(structure_num,group_structure_num);
            double header_byte_num=0;
            vector<unsigned char> payload;
            for(uint32_t group_id=0;group_id<group_num;group_id++)
            {
                auto range=compression_group_range(group_id,structure_num,group_structure_num);
                uint32_t code_end=sample.structure_offsets[range.second];
                vector<int32_t> group_codes;
                for(uint32_t index=sample.structure_offsets[range.first];index<code_end;index++)
                    if(codes[sample.code_order[index]]!=slice_dag_no_code)
                        group_codes.push_back(codes[sample.code_order[index]]);
                if(group_codes.empty())
                    continue;
                uint64_t group_header_byte_num=0;
                vector<unsigned char> bytes=huffman_encode<int32_t>(group_codes,nullptr,nullptr,&group_header_byte_num);
                vector<unsigned char> header(bytes.begin(),bytes.begin()+group_header_byte_num);
                payload.insert(payload.end(),bytes.begin()+group_header_byte_num,bytes.end());
                header_byte_num+=zstd_compress(header,zstd_compression_level).size();
                sampled_group_num++;
            }
            byte_num+=header_byte_num*group_num/sampled_group_num+
                zstd_compress(payload,zstd_compression_level).size()*scale;
        }
        estimate.bytes+=slice_dag_value_estimate_ratio*byte_num;
        estimate.squared_error=total.squared_error*scale;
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
        summarize_slice_chunks();
        const array<uint32_t,2>&shape=current_tensor_shape;
        const array<vector<double>,2>&coordinates=current_tensor_axis_coordinates;
        slice_dag_sample_c<T_data,T_calc> sample;
        if(shape[0]>1&&shape[1]>1)
            sample.patch_num=slice_dag_two_axis_patch_num;
        // slice的点少时少取几块，一共试压的点不超过一个slice的点数
        sample.patch_num=min(sample.patch_num,max<uint32_t>(1,point_num/slice_dag_patch_target_num));
        sample.values.resize(slice_num);
        sample.labels.resize(slice_num);
        vector<pair<uint32_t,uint32_t>> centers=choose_slice_dag_centers(sample);
        vector<uint32_t> core_positions;
        struct task_c
        {
            const slice_dag_c*dag;
            const vector<double>*slice_weights;
            bool use_spatial_residual;
            double eb_ratio;
            slice_dag_estimate_c estimate;
        };
        vector<uint8_t> uploaded(slice_num,0);//样本点已经在显存里的slice
#ifdef UNSZ_CUDA
        // GPU上只有float和Rice编码的试压kernel，用预处理留在显存里的结果
        unique_ptr<gpu_slice_dag_trial_c> gpu_trial;
        if constexpr(is_same_v<T_data,float>&&is_same_v<T_calc,float>)
            if(ordering_device=="gpu"&&gpu_preprocessor&&value_codec=="rice"&&
                gpu_slice_dag_trial_c::supports(*gpu_preprocessor))
            {
                gpu_slice_dag_sample_c gpu_sample;
                gpu_sample.slice_num=slice_num;
                gpu_sample.upload_slice_num=max<uint32_t>(thread_num,1);
                gpu_sample.label_num=(uint32_t)label_config_vec.size();
                gpu_sample.pool_code_num=slice_dag_pool_code_num();
                gpu_sample.point_num=point_num;
                gpu_sample.varying_fraction=sample.varying_fraction;
                gpu_sample.centers=centers;
                if(label_config_vec.size()==2&&current_active_level_counts)
                {
                    gpu_sample.active_level_counts=current_active_level_counts->data();
                    for(uint32_t slice:slice_vec)
                        gpu_sample.height_limits.push_back((int64_t)(slice%current_tensor_shape[1])-
                            (int64_t)current_active_level_count_offset);
                }
                else if(label_config_vec.size()==2)
                {
                    gpu_sample.label_comparison=gpu_label_comparison();
                    gpu_sample.label_threshold=label_rule_vec[0].value;
                }
                gpu_trial=make_unique<gpu_slice_dag_trial_c>(*gpu_preprocessor,gpu_sample,sample.patches,
                    core_positions);
                sample.point_num=gpu_trial->sample_point_num;
            }
        // 每次读几个还没读过的slice，上传以后取出样本点。在GPU上的工作流里数据本来就在显存里，所以读取和上传都算作传输
        vector<vector<float>> upload_values(max<uint32_t>(thread_num,1));
        auto upload_slices=[&](const vector<uint8_t>&needed)
        {
            vector<uint32_t> slices;
            for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
                if(needed[slice_index]&&!uploaded[slice_index])
                    slices.push_back(slice_index);
            for(size_t begin=0;begin<slices.size();begin+=upload_values.size())
            {
                size_t end=min(slices.size(),begin+upload_values.size());
                vector<uint32_t> batch(slices.begin()+begin,slices.begin()+end);
                {
                    gpu_transfer_scope_c transfer;
                    parallel_for_tasks((uint32_t)batch.size(),thread_num,[&](uint32_t index)
                    {
                        upload_values[index].resize(point_num);
                        read_binary_file_exact(original_data_path_vec[batch[index]],upload_values[index].data(),
                            point_num);
                    });
                }
                gpu_trial->take_samples(batch,upload_values);
                for(uint32_t slice_index:batch)
                    uploaded[slice_index]=1;
            }
        };
#endif
        if(sample.patches.empty())
        {
            download_prediction_structures_if_needed();
            collect_slice_dag_patches(centers,sample,core_positions);
        }
        order_slice_dag_codes(sample,core_positions);
#ifdef UNSZ_CUDA
        if(gpu_trial)
            gpu_trial->set_code_order(sample.patches,sample.code_order,sample.piece_offsets);
#endif
        double patch_time=seconds_since(start_time),label_time=0,trial_time=0,kernel_time=0;
        // 几个估计一起做
        auto run_tasks=[&](vector<task_c>&tasks)
        {
            vector<slice_dag_trial_plan_c<T_data,T_calc>> plans;
            vector<uint8_t> needed(slice_num,0);
            vector<pair<uint32_t,uint32_t>> evaluated;//{估计,第几个评估slice}
            for(uint32_t task_id=0;task_id<tasks.size();task_id++)
            {
                const task_c&task=tasks[task_id];
                plans.push_back(plan_slice_dag_trial(*task.dag,*task.slice_weights,task.use_spatial_residual,
                    task.eb_ratio));
                slice_dag_trial_plan_c<T_data,T_calc>&plan=plans.back();
                for(const auto&slice:plan.slices)
                {
                    needed[slice.slice_index]=1;
                    for(uint32_t index=0;index<slice.source_num;index++)
                        needed[slice.source_indices[index]]=1;
                }
                plan.totals.resize(plan.evaluated_slices.size());
                for(uint32_t index=0;index<plan.evaluated_slices.size();index++)
                    evaluated.push_back({task_id,index});
            }
            auto load_start_time=timing_now();
            double previous_input_time=sample.input_time;
#ifdef UNSZ_CUDA
            if(gpu_trial)
                upload_slices(needed);
            else
#endif
                load_slice_dag_samples(sample,needed);
            label_time+=seconds_since(load_start_time)-(sample.input_time-previous_input_time);
            auto trial_start_time=timing_now();
#ifdef UNSZ_CUDA
            if(gpu_trial)
            {
                vector<gpu_slice_dag_plan_c> gpu_plans;
                if constexpr(is_same_v<T_data,float>&&is_same_v<T_calc,float>)
                    for(auto&plan:plans)
                        gpu_plans.push_back({&plan.slices,&plan.level_offsets,(uint32_t)plan.evaluated_slices.size(),
                            plan.use_spatial_residual,plan.totals.data()});
                gpu_trial->run(gpu_plans);
                kernel_time=gpu_trial->kernel_time;
            }
            else
#endif
            {
                try_slice_dag_plans_on_cpu(sample,plans);
                parallel_for_tasks((uint32_t)evaluated.size(),thread_num,[&](uint32_t index)
                {
                    auto [task_id,evaluated_index]=evaluated[index];
                    plans[task_id].totals[evaluated_index]=total_slice_dag_trial(sample,plans[task_id],evaluated_index);
                });
            }
            trial_time+=seconds_since(trial_start_time);
            vector<slice_dag_estimate_c> estimates(evaluated.size());
            parallel_for_tasks((uint32_t)evaluated.size(),thread_num,[&](uint32_t index)
            {
                estimates[index]=estimate_slice_dag_size(sample,plans[evaluated[index].first],evaluated[index].second);
            });
            for(uint32_t index=0;index<evaluated.size();index++)
            {
                auto [task_id,evaluated_index]=evaluated[index];
                double weight=(*tasks[task_id].slice_weights)[plans[task_id].evaluated_slices[evaluated_index]];
                tasks[task_id].estimate.bytes+=weight*estimates[index].bytes;
                tasks[task_id].estimate.squared_error+=weight*estimates[index].squared_error;
            }
        };
        slice_dag_c in_slice_dag=generate_slice_dag(shape,coordinates,{});
        double error_price=0;//平方误差每多1，相当于文件大多少字节
        // {两条轴的间隔,轴}那一层的估计：只用slice内预测，跨slice预测不加残差补偿，跨slice预测加残差补偿
        map<array<uint32_t,3>,array<slice_dag_estimate_c,3>> layer_estimates;
        // 估计从stride开始下一步可以选的各层。只剩一条轴可选时，后面每一步试哪一层已经知道，一起估计；
        // 两条轴都能选时，下一步要看这一步选了哪条
        auto estimate_layers=[&](array<uint32_t,2> stride)
        {
            struct layer_c
            {
                array<uint32_t,3> key;
                slice_dag_c dag;
                vector<double> slice_weights;
            };
            list<layer_c> layers;
            while(true)
            {
                vector<uint8_t> axes;
                for(uint8_t axis=0;axis<2;axis++)
                    if(stride[axis]<shape[axis])
                        axes.push_back(axis);
                for(uint8_t axis:axes)
                {
                    array<uint32_t,3> key{{stride[0],stride[1],axis}};
                    if(layer_estimates.count(key))
                        continue;
                    layers.push_back({key,in_slice_dag,vector<double>(slice_num,0)});
                    slice_dag_c&dag=layers.back().dag;
                    vector<uint8_t> in_layer(slice_num,0);
                    vector<uint32_t> layer;
                    for(const auto&target:slice_dag_step_targets(shape,coordinates,stride,axis))
                    {
                        dag.dependencies[target.first]=target.second;
                        in_layer[target.first]=1;
                        layer.push_back(target.first);
                    }
                    stable_partition(dag.processing_order.begin(),dag.processing_order.end(),
                        [&](uint32_t slice_index){return !in_layer[slice_index];});
                    pick_slice_dag_samples(shape,layer,slice_dag_evaluated_slice_num,slice_difficulty_vec,
                        layers.back().slice_weights);
                }
                if(axes.size()!=1)
                    break;
                stride[axes[0]]*=2;
            }
            if(layers.empty())
                return;
            vector<task_c> tasks;
            for(const layer_c&layer:layers)
            {
                tasks.push_back({&in_slice_dag,&layer.slice_weights,false,1,{}});
                tasks.push_back({&layer.dag,&layer.slice_weights,false,1,{}});
                if(spatial_residual_enabled)
                    tasks.push_back({&layer.dag,&layer.slice_weights,true,1,{}});
            }
            run_tasks(tasks);
            uint32_t task_index=0;
            for(const layer_c&layer:layers)
                for(uint32_t kind=0;kind<(spatial_residual_enabled?3u:2u);kind++)
                    layer_estimates[layer.key][kind]=tasks[task_index++].estimate;
        };
        // 从最后压的一层往前，一步一步地选。stride是最后剩下的slice在两条轴上的间隔，sum是选中的各层估计之和
        auto choose_steps=[&](bool use_spatial_residual,array<uint32_t,2>&stride,slice_dag_estimate_c&sum)
        {
            vector<uint8_t> steps;
            stride={{1,1}};
            sum={};
            while(true)
            {
                estimate_layers(stride);
                int best_axis=-1;
                double best_saving=0;
                slice_dag_estimate_c best;
                for(uint8_t axis=0;axis<2;axis++)
                {
                    if(stride[axis]>=shape[axis])
                        continue;
                    const array<slice_dag_estimate_c,3>&estimates=layer_estimates[{{stride[0],stride[1],axis}}];
                    const slice_dag_estimate_c&in_slice=estimates[0],&cross=estimates[use_spatial_residual?2:1];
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
                    return steps;
                steps.push_back((uint8_t)best_axis);
                sum.bytes+=best.bytes;
                sum.squared_error+=best.squared_error;
                stride[best_axis]*=2;
            }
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
        array<uint32_t,2> stride;
        array<vector<uint8_t>,2> steps;//0不加残差补偿，1加
        array<slice_dag_c,2> dags;
        array<vector<uint32_t>,2> layers;
        steps[1]=choose_steps(spatial_residual_enabled,stride,sum);
        dags[1]=generate_slice_dag(shape,coordinates,steps[1],&layers[1]);
        // 不加残差补偿的slice不收紧误差界，文件小、误差大，和只用slice内预测比时要把误差也折算成字节。
        // 在两个误差界下各试压一遍，量出误差变小时文件变大多少
        {
            vector<double> slice_weights=pick_whole_dag_samples({layers[1]}),first_layer_weights(slice_num,0);
            pick_slice_dag_samples(shape,slice_dag_first_layer(shape,stride),slice_dag_evaluated_slice_num,
                slice_difficulty_vec,first_layer_weights);
            vector<task_c> tasks{{&dags[1],&slice_weights,spatial_residual_enabled,1,{}},
                {&dags[1],&slice_weights,spatial_residual_enabled,slice_dag_tighter_eb_ratio,{}},
                {&in_slice_dag,&first_layer_weights,false,1,{}}};//剩下的slice只用slice内预测，补进各层之和
            run_tasks(tasks);
            sum.bytes+=tasks[2].estimate.bytes;
            sum.squared_error+=tasks[2].estimate.squared_error;
            if(sum.squared_error>0)
                error_price=slice_dag_rate_slope(tasks[0].estimate,tasks[1].estimate)*sum.bytes/sum.squared_error;
        }
        steps[0]=choose_steps(false,stride,sum);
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
        set_slice_dag(choice);
#ifdef UNSZ_CUDA
        if(gpu_trial)
        {
            gpu_trial.reset();
            gpu_transfer_scope_c transfer;
            upload_values.clear();
        }
#endif
        double selection_time=seconds_since(start_time)-sample.input_time;
        uint32_t read_slice_num=0;
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
            read_slice_num+=!sample.values[slice_index].empty()||uploaded[slice_index];
        printf("slice DAG selection: patches=%u,varying points=%.1f%%,sample points=%u,slices read=%u,"
            "input time excluded=%f s\n",sample.patch_num,100*sample.varying_fraction,sample.point_num,
            read_slice_num,sample.input_time);
        printf("slice DAG selection time: patches=%f s,labels=%f s,trials=%f s,of which GPU kernels=%f s\n",patch_time,
            label_time,trial_time,kernel_time);
        return selection_time;
    }
}
