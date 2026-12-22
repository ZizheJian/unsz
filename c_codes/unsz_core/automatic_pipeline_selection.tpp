#pragma once

// 自动pipeline选择：在DAG和RBF权重生成之后、正式压缩之前，为当前field选一种跨slice预测方案（pipeline）。
// 做法是在少量slice、少量点上把每个候选pipeline按正式流程试压缩一遍，估计它的标签和数值码流大小，选估计值最小的pipeline。
namespace unsz
{
    // 试压样本由几百个空间小块组成，每块在一个prediction structure里。CPU建的结构留着kd树，
    // 小块取包含一个伪随机点的、足够大的kd树节点，节点里离包围盒中心最近的automatic_pipeline_patch_core_num个点是核心，其余是外围；
    // GPU建的结构没有kd树，小块取离伪随机点最近的核心点数个点作为核心，再取接下来automatic_pipeline_patch_halo_ratio倍个点作为外围。
    // 核心和外围一起按预测顺序试压，只统计核心点。外围让核心点的参考点也带着量化误差，和正式压缩一致。
    // 块要多：有的field只有少数地方有数值（比如河口的径流），块少时抽不到，会选错。
    // 在只有一条张量轴的66个多slice field（每个partition最多4096个点、Rice、REL 1e-3）上，
    // 挑中的方案在同PSNR下比5个方案里最好的平均大多少：32块、每块64个核心点大2.7%，256块×16点大3.6%，512块×16点大0.2%
    // 有两条张量轴的field候选多（最多33个），每个候选还要试压几层参考slice，块多时试压太慢，而128块已经够准
    constexpr uint32_t automatic_pipeline_patch_num=512,automatic_pipeline_two_axis_patch_num=128;
    constexpr uint32_t automatic_pipeline_patch_core_num=16;
    constexpr uint32_t automatic_pipeline_patch_halo_ratio=3;
    constexpr uint32_t automatic_pipeline_evaluation_slice_num=32;
    // 有kd树时，样本块取包含中心点、至少这么多个点的最小kd树节点。kd树每层点数减半，节点大小在这个数和它的2倍之间，平均约为核心加外围的点数
    constexpr uint32_t automatic_pipeline_patch_node_min_point_num=automatic_pipeline_patch_core_num*(1+automatic_pipeline_patch_halo_ratio)*2/3;
    // 实际码流与试压估计之比，在Ocean、Tpost20、E3SM-h4、Katrina和Haiyan的14个多slice field、REL 1e-3和1e-4下，
    // 用Huffman加Zstd对所有候选做无截距最小二乘得到。用Rice时拟合出的比例略有不同，但换上去挑中的方案几乎不变，
    // 所以共用一组。
    // 标签码流按“n个标签中标出k个预测错的位置至少要多少比特”估计，实际编码记录错误位置之间的间隔再用Zstd压缩，错误成片时小得多
    constexpr double automatic_pipeline_label_estimate_ratio=0.733,automatic_pipeline_value_estimate_ratio=1.091;
    // 评估slice沿参考关系往上这么多层的slice也试压，见automatic_pipeline_trial_slices。
    // 在Ocean-large的37个有深度的field（REL 1e-3）上，挑中的方案在同PSNR下比33个方案里最好的平均大多少：
    // 不试压参考slice大12.6%，2层大4.9%，4层、8层和整条参考链都大1.4%
    constexpr uint32_t automatic_pipeline_source_level_num=4;
    // 估计比例是在REL 1e-3和1e-4上拟合的，更宽的REL EB统一按1e-3估算，正式压缩仍用用户指定的EB
    constexpr double automatic_pipeline_max_decision_rel_eb=1e-3;

    template<typename T_data>
    struct automatic_pipeline_slice_statistics_c
    {
        array<T_data,2> label_abs_eb{{0,0}};
        array<label_codec_e,2> label_codec{{label_codec_e::constant,label_codec_e::constant}};
        vector<array<uint32_t,2>> structure_label_point_num;
    };

    template<typename T_calc>
    struct automatic_pipeline_sample_target_c
    {
        uint32_t prediction_index=0,target_sample_id=0;
        bool counted=false;//核心点计入统计，外围点只试压
        vector<int> reference_sample_ids;
        vector<T_calc> reference_weights;
        bool has_rbf_weights=true;
    };

    struct automatic_pipeline_candidate_c
    {
        string label_pipeline,value_pipeline;
        const slice_dag_c*slice_dag=nullptr,*label_slice_dag=nullptr;
        tensor_pipeline_c tensor_pipeline;
        bool use_spatial_residual=false;
        double estimated_label_bytes=0,estimated_value_bytes=0,evaluation_time=0;

        // 估计的实际码流字节数：两部分试压估计各乘以实际/估计之比
        double predicted_bytes() const
        {
            return automatic_pipeline_label_estimate_ratio*estimated_label_bytes+automatic_pipeline_value_estimate_ratio*estimated_value_bytes;
        }
    };

    // 一个候选要试压的slice：评估slice，和从它们沿跨slice DAG往上level_num层以内的参考slice。
    // 参考slice用原始值时，跨slice预测显得比实际准，沿长参考链累积误差的候选会被低估。所以参考slice也试压，
    // 只为得到带着压缩误差的重建值，不计入码流。
    inline vector<uint8_t> automatic_pipeline_trial_slices(const slice_dag_c&slice_dag,
        const vector<uint8_t>&evaluate_slice,uint32_t level_num)
    {
        vector<uint8_t> trial_slice=evaluate_slice;
        vector<uint32_t> frontier,next_frontier;
        for(uint32_t slice_index=0;slice_index<trial_slice.size();slice_index++)
            if(trial_slice[slice_index])
                frontier.push_back(slice_index);
        for(uint32_t level=0;level<level_num&&!frontier.empty();level++)
        {
            next_frontier.clear();
            for(uint32_t slice_index:frontier)
            {
                const reference_slices_c&dependency=slice_dag.dependencies[slice_index];
                for(uint32_t source_id=0;source_id<dependency.source_num;source_id++)
                {
                    uint32_t source_slice_index=(uint32_t)dependency.source_indices[source_id];
                    if(trial_slice[source_slice_index])
                        continue;
                    trial_slice[source_slice_index]=1;
                    next_frontier.push_back(source_slice_index);
                }
            }
            frontier.swap(next_frontier);
        }
        return trial_slice;
    }

    // 自动pipeline选择各步骤之间共享的采样状态和计时累加器，由select_automatic_pipelines创建，依次交给各步骤函数填写和读取。
    template<typename T_data,typename T_calc>
    struct automatic_pipeline_sample_c
    {
        uint32_t slice_num=0,structure_num=0,patch_num=automatic_pipeline_patch_num;
        bool two_labels=false;
        double decision_eb_scale=1;//决策EB与用户EB之比
        vector<vector<uint32_t>> structure_patch_indices,structure_core_indices;//每个prediction structure的样本点和其中的核心点（预测序号，升序）
        vector<uint32_t> full_scan_slice_indices;//评估slice，按编号升序
        vector<double> evaluation_slice_weight;//每个slice的权重，非评估slice为0
        vector<uint8_t> evaluate_slice,read_sampled_slice;//是否评估、是否需要读取样本值
        uint32_t sampled_slice_num=0;
        vector<automatic_pipeline_slice_statistics_c<T_data>> slice_statistics;//每个评估slice的标签EB、编码方式和各structure的点数
        vector<vector<vector<uint32_t>>> selected_target_indices;//[slice][structure]的数值目标，先存预测序号，读样本后改存structure_targets中的下标
        vector<uint32_t> sample_original_ids;//样本点的原始编号，样本编号即它在这个数组中的下标
        vector<vector<automatic_pipeline_sample_target_c<T_calc>>> structure_targets;//每个structure的样本点及其参考点，按预测顺序
        vector<vector<uint32_t>> structure_label_target_indices;//核心点在structure_targets中的下标，用来估计标签码流
        uint64_t sampled_target_num=0,sampled_core_num=0;
        vector<vector<T_data>> sampled_values;//[slice][样本编号]
        vector<vector<uint8_t>> sampled_labels;
        unordered_map<string,double> estimated_label_bytes_by_pipeline;
        double excluded_input_time=0,file_statistics_time=0,sample_structure_time=0,sample_value_preparation_time=0,candidate_evaluation_time=0,shared_label_estimation_time=0;
    };

    // 只读取采样点的数值：采样点覆盖的1MiB块不到文件的30%时按块读取，否则整个文件读入更快。
    template<typename T_data>
    vector<T_data> read_automatic_pipeline_sample_values(const string&path,const vector<uint32_t>&sample_ids,uint32_t point_num,double&input_time)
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
            bool read_failed=fseek(file,(long)(value_begin*sizeof(T_data)),SEEK_SET)!=0||fread(block_data.data(),sizeof(T_data),value_num,file)!=value_num;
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
            throw runtime_error("自动pipeline采样值没有完整读取");
        return result;
    }

    // log2(C(n,k))：在n个标签中标出k个预测错误位置所需的最少比特数，用来估计标签码流大小。
    inline double automatic_pipeline_log2_combination(uint64_t n,uint64_t k)
    {
        if(k==0||k==n)
            return 0;
        return (lgamma((double)n+1)-lgamma((double)k+1)-lgamma((double)(n-k)+1))/log(2.0);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::validate_automatic_pipeline_selection() const
    {
        bool automatic_label=label_pipeline=="auto",automatic_value=value_pipeline=="auto";
        if(!automatic_label&&!automatic_value)
            return;
        if(label_config_vec.size()==1)
        {
            if(automatic_label||!automatic_value)
                throw runtime_error("单标签自动pipeline选择只支持将value设置为auto");
            if(label_config_vec[0].codec==label_codec_e::constant)
                throw runtime_error("单标签自动pipeline选择要求标签使用RBF");
        }
        else if(label_config_vec.size()==2)
        {
            if(!automatic_label||!automatic_value)
                throw runtime_error("两种标签自动pipeline选择要求label和value同时设置为auto");
            if(label_config_vec[0].codec==label_codec_e::constant||label_config_vec[1].codec!=label_codec_e::constant)
                throw runtime_error("两种标签自动pipeline选择要求标签0使用RBF、标签1使用constant");
        }
        else
            throw runtime_error("自动pipeline选择只支持一个或两个标签");
        if(slice_vec.size()<2)
            throw runtime_error("自动pipeline选择至少需要两个slice");
    }

    // 第1步：选出试压用的空间小块。每块先伪随机地选一个prediction structure，再在其中伪随机地选一个中心点。
    // 各partition的点数相近，所以直接均匀地选structure。伪随机数用splitmix64算，同样的输入总是选中同样的点。
    // 一个点可能落在两块里，只要它在其中一块里是核心点，就算核心点。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_automatic_pipeline_patches(automatic_pipeline_sample_c<T_data,T_calc>&sample)
    {
        auto&structure_num=sample.structure_num;
        auto sample_structure_start_time=timing_now();
        auto splitmix64=[](uint64_t value)
        {
            value+=0x9e3779b97f4a7c15ULL;
            value=(value^(value>>30))*0xbf58476d1ce4e5b9ULL;
            value=(value^(value>>27))*0x94d049bb133111ebULL;
            return value^(value>>31);
        };
        vector<uint32_t> nonempty_structure_ids;
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
            if(!prediction_structure_vec[structure_id].target_ids.empty())
                nonempty_structure_ids.push_back(structure_id);
        if(nonempty_structure_ids.empty())
            throw runtime_error("自动pipeline没有可以采样的点");
        vector<vector<uint32_t>> structure_centers(structure_num);
        for(uint32_t patch_id=0;patch_id<sample.patch_num;patch_id++)
        {
            uint32_t structure_id=nonempty_structure_ids[splitmix64(2*patch_id)%nonempty_structure_ids.size()];
            uint64_t target_num=prediction_structure_vec[structure_id].target_ids.size();
            structure_centers[structure_id].push_back((uint32_t)(splitmix64(2*patch_id+1)%target_num));
        }
        sample.structure_patch_indices.assign(structure_num,{});
        sample.structure_core_indices.assign(structure_num,{});
        // CPU建的预测结构留着kd树：从中心点所在的叶子往上找到够大的节点当样本块，不用搜索最近的点。
        // 块里离包围盒中心最近的点当块的中心，离它最近的automatic_pipeline_patch_core_num个点是核心，其余是外围，这样核心大致被外围包着
        bool has_trees=prediction_structure_tree_vec.size()==structure_num;
        // kd树必须和当前的预测结构对应，点数不同说明不是同一套结构，改用搜索最近的点
        for(uint32_t structure_id=0;has_trees&&structure_id<structure_num;structure_id++)
            if(!structure_centers[structure_id].empty())
                has_trees=prediction_structure_tree_vec[structure_id]&&prediction_structure_tree_vec[structure_id]->tree_id_to_original_id.size()==prediction_structure_vec[structure_id].target_ids.size();
        if(has_trees)
        {
            vector<int> prediction_index_of(point_num,-1);
            vector<pair<double,uint32_t>> node_points;
            vector<double> center(dim);
            for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
            {
                if(structure_centers[structure_id].empty())
                    continue;
                const vector<int>&target_ids=prediction_structure_vec[structure_id].target_ids;
                const block_tree_structure_c<T_coord>&tree=*prediction_structure_tree_vec[structure_id];
                for(uint32_t index=0;index<target_ids.size();index++)
                    prediction_index_of[target_ids[index]]=(int)index;
                vector<uint8_t> role(target_ids.size(),0);//0：不在样本里，1：外围，2：核心
                auto squared_distance=[&](int original_id)
                {
                    double result=0;
                    for(uint32_t d=0;d<dim;d++)
                    {
                        double difference=(double)coord_array[original_id][d]-center[d];
                        result+=difference*difference;
                    }
                    return result;
                };
                for(uint32_t center_index:structure_centers[structure_id])
                {
                    int block_id=tree.tree_id_to_block_vec_id[(*tree.original_id_to_tree_id)[target_ids[center_index]]];
                    while(tree.block_vec[block_id].parent_id>=0&&tree.block_vec[block_id].index_end-tree.block_vec[block_id].index_begin<automatic_pipeline_patch_node_min_point_num)
                        block_id=tree.block_vec[block_id].parent_id;
                    const block_c<T_coord>&block=tree.block_vec[block_id];
                    const T_coord*lower=tree.block_coord_bounds.data()+(uint64_t)block_id*dim*2,*upper=lower+dim;
                    for(uint32_t d=0;d<dim;d++)
                        center[d]=((double)lower[d]+(double)upper[d])/2;
                    node_points.clear();
                    for(uint32_t tree_id=block.index_begin;tree_id<block.index_end;tree_id++)
                    {
                        int original_id=tree.tree_id_to_original_id[tree_id];
                        node_points.push_back({squared_distance(original_id),(uint32_t)prediction_index_of[original_id]});
                    }
                    // 距离相同时按预测序号区分，结果是确定的
                    uint32_t middle_index=min_element(node_points.begin(),node_points.end())->second;
                    for(uint32_t d=0;d<dim;d++)
                        center[d]=(double)coord_array[target_ids[middle_index]][d];
                    for(pair<double,uint32_t>&node_point:node_points)
                        node_point.first=squared_distance(target_ids[node_point.second]);
                    uint32_t core_num=min<uint32_t>(automatic_pipeline_patch_core_num,(uint32_t)node_points.size());
                    nth_element(node_points.begin(),node_points.begin()+(core_num-1),node_points.end());
                    for(uint32_t rank=0;rank<node_points.size();rank++)
                        role[node_points[rank].second]=max<uint8_t>(role[node_points[rank].second],rank<core_num?2:1);
                }
                for(uint32_t index=0;index<target_ids.size();index++)
                {
                    if(role[index])
                        sample.structure_patch_indices[structure_id].push_back(index);
                    if(role[index]==2)
                        sample.structure_core_indices[structure_id].push_back(index);
                }
            }
            sample.sample_structure_time+=seconds_since(sample_structure_start_time);
            return;
        }
        vector<pair<double,uint32_t>> nearby;
        vector<double> coordinates,subsample_distances;
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
        {
            if(structure_centers[structure_id].empty())
                continue;
            const vector<int>&target_ids=prediction_structure_vec[structure_id].target_ids;
            uint32_t target_num=(uint32_t)target_ids.size();
            uint32_t core_num=min(automatic_pipeline_patch_core_num,target_num);
            uint32_t patch_point_num=min(automatic_pipeline_patch_core_num*(1+automatic_pipeline_patch_halo_ratio),target_num);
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
            auto bucket_of=[&](double value){return (uint32_t)min<double>(bucket_num-1,max(0.0,floor((value-lower[axis])/extent*bucket_num)));};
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
            uint32_t subsample_rank=min<uint64_t>((uint64_t)(target_num-1)/stride,2*((uint64_t)patch_point_num+stride-1)/stride);
            for(uint32_t center_index:structure_centers[structure_id])
            {
                vector<double> center(coordinates.begin()+(uint64_t)center_index*dim,coordinates.begin()+(uint64_t)(center_index+1)*dim);
                subsample_distances.clear();
                for(uint32_t index=0;index<target_num;index+=stride)
                    subsample_distances.push_back(squared_distance(index,center.data()));
                nth_element(subsample_distances.begin(),subsample_distances.begin()+subsample_rank,subsample_distances.end());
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
                // 先取出最近的patch_point_num个点，再在其中取出最近的core_num个点。距离相同时按预测序号区分，结果是确定的
                nth_element(nearby.begin(),nearby.begin()+(patch_point_num-1),nearby.end());
                nth_element(nearby.begin(),nearby.begin()+(core_num-1),nearby.begin()+patch_point_num);
                for(uint32_t rank=0;rank<patch_point_num;rank++)
                    role[nearby[rank].second]=max<uint8_t>(role[nearby[rank].second],rank<core_num?2:1);
            }
            for(uint32_t index=0;index<target_num;index++)
            {
                if(role[index])
                    sample.structure_patch_indices[structure_id].push_back(index);
                if(role[index]==2)
                    sample.structure_core_indices[structure_id].push_back(index);
            }
        }
        sample.sample_structure_time+=seconds_since(sample_structure_start_time);
    }

    // 第2步：选出约32个评估slice，并给每个评估slice一个权重，使权重之和等于slice总数，评估slice的估计值加权求和即为全部slice的估计值。
    // 二维tensor分层抽样：第0层是根slice，第1、2层是过根的两条轴线，第3层是内部。
    // 根slice没有跨slice参考，轴线上的slice在一些pipeline中只能沿一个轴预测，因此各层分开抽样，保证每层都被抽到，每层的权重为层大小/抽样数。
    // 内部用拉丁超立方抽样，两个轴的位置各分成同样多的区间，每个区间恰好抽一次。挑到已选过的slice时顺延到下一个没选过的内部slice。
    // 伪随机数由field名的FNV-1a哈希作种子，再经splitmix64混合得到，>>11后乘2^-53变成[0,1)内的小数。
    // 非tensor数据按slice编号均匀取最多32个slice，权重相同。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::choose_automatic_pipeline_evaluation_slices(automatic_pipeline_sample_c<T_data,T_calc>&sample)
    {
        auto&slice_num=sample.slice_num;
        auto&full_scan_slice_indices=sample.full_scan_slice_indices;
        auto&evaluation_slice_weight=sample.evaluation_slice_weight;
        auto&evaluate_slice=sample.evaluate_slice;
        auto&slice_statistics=sample.slice_statistics;
        slice_statistics.resize(slice_num);
        evaluation_slice_weight.assign(slice_num,0);
        if(current_field_uses_tensor&&current_tensor_shape[0]>1&&current_tensor_shape[1]>1)
        {
            constexpr uint32_t sample_budget=automatic_pipeline_evaluation_slice_num;
            uint64_t field_seed=1469598103934665603ULL;
            for(unsigned char character:field_name)
                field_seed=(field_seed^character)*1099511628211ULL;
            auto random_value=[&](uint32_t stratum_id,uint32_t sample_id)
            {
                uint64_t value=field_seed+(uint64_t)(stratum_id+1)*11400714819323198485ULL+(uint64_t)(sample_id+1)*7046029254386353131ULL;
                value=(value^(value>>30))*13787848793156543929ULL;
                value=(value^(value>>27))*10723151780598845931ULL;
                return value^(value>>31);
            };
            auto add_stratum=[&](uint32_t stratum_id,uint32_t stratum_size,uint32_t sample_num,const function<uint32_t(uint32_t)>&slice_index_from_offset)
            {
                if(stratum_size==0||sample_num==0)return;
                sample_num=min(sample_num,stratum_size);
                double weight=(double)stratum_size/sample_num;
                for(uint32_t sample_id=0;sample_id<sample_num;sample_id++)
                {
                    uint32_t region_begin=(uint64_t)stratum_size*sample_id/sample_num,region_end=(uint64_t)stratum_size*(sample_id+1)/sample_num;
                    uint32_t offset=region_begin+(uint32_t)(random_value(stratum_id,sample_id)%(region_end-region_begin));
                    uint32_t slice_index=slice_index_from_offset(offset);
                    full_scan_slice_indices.push_back(slice_index);
                    evaluation_slice_weight[slice_index]=weight;
                }
            };
            uint32_t axis0_num=current_tensor_shape[0],axis1_num=current_tensor_shape[1];
            array<uint32_t,4>stratum_sizes{{1,axis0_num-1,axis1_num-1,(axis0_num-1)*(axis1_num-1)}};
            array<uint32_t,4>sample_nums;
            for(uint32_t stratum_id=0;stratum_id<3;stratum_id++)
                sample_nums[stratum_id]=min<uint32_t>(stratum_sizes[stratum_id],max<uint32_t>(3,((uint64_t)sample_budget*stratum_sizes[stratum_id]+slice_num-1)/slice_num));
            uint32_t allocated_sample_num=sample_nums[0]+sample_nums[1]+sample_nums[2];
            sample_nums[3]=min<uint32_t>(stratum_sizes[3],sample_budget-min(sample_budget,allocated_sample_num));
            add_stratum(0,stratum_sizes[0],sample_nums[0],[&](uint32_t){return 0;});
            add_stratum(1,stratum_sizes[1],sample_nums[1],[&](uint32_t offset){return tensor_slice_id(current_tensor_shape,offset+1,0);});
            add_stratum(2,stratum_sizes[2],sample_nums[2],[&](uint32_t offset){return tensor_slice_id(current_tensor_shape,0,offset+1);});
            uint32_t interior_sample_num=sample_nums[3];
            vector<uint32_t>axis1_strata(interior_sample_num);
            iota(axis1_strata.begin(),axis1_strata.end(),0);
            for(uint32_t sample_num=interior_sample_num;sample_num>1;sample_num--)
                swap(axis1_strata[sample_num-1],axis1_strata[random_value(3,sample_num)%sample_num]);
            double interior_weight=(double)stratum_sizes[3]/interior_sample_num;
            constexpr double random_scale=1.0/9007199254740992.0;
            for(uint32_t sample_id=0;sample_id<interior_sample_num;sample_id++)
            {
                double axis0_fraction=(sample_id+(double)(random_value(4,sample_id)>>11)*random_scale)/interior_sample_num;
                double axis1_fraction=(axis1_strata[sample_id]+(double)(random_value(5,sample_id)>>11)*random_scale)/interior_sample_num;
                uint32_t axis0_position=1+min<uint32_t>(axis0_num-2,(uint32_t)(axis0_fraction*(axis0_num-1)));
                uint32_t axis1_position=1+min<uint32_t>(axis1_num-2,(uint32_t)(axis1_fraction*(axis1_num-1)));
                // 两个轴上的区间数相同，某个轴的位置比区间少时会挑到同一个slice，这时依次往后找没挑过的内部slice
                uint32_t interior_offset=(axis0_position-1)*(axis1_num-1)+(axis1_position-1);
                uint32_t slice_index=tensor_slice_id(current_tensor_shape,axis0_position,axis1_position);
                while(evaluation_slice_weight[slice_index]>0)
                {
                    interior_offset=(interior_offset+1)%stratum_sizes[3];
                    slice_index=tensor_slice_id(current_tensor_shape,1+interior_offset/(axis1_num-1),1+interior_offset%(axis1_num-1));
                }
                full_scan_slice_indices.push_back(slice_index);
                evaluation_slice_weight[slice_index]=interior_weight;
            }
            sort(full_scan_slice_indices.begin(),full_scan_slice_indices.end());
        }
        else
        {
            uint32_t full_scan_slice_num=min<uint32_t>(slice_num,automatic_pipeline_evaluation_slice_num);
            full_scan_slice_indices.reserve(full_scan_slice_num);
            for(uint32_t scan_id=0;scan_id<full_scan_slice_num;scan_id++)
            {
                uint32_t slice_index=full_scan_slice_num==1?0:(uint64_t)scan_id*(slice_num-1)/(full_scan_slice_num-1);
                if(full_scan_slice_indices.empty()||full_scan_slice_indices.back()!=slice_index)
                    full_scan_slice_indices.push_back(slice_index);
            }
            double weight=(double)slice_num/full_scan_slice_indices.size();
            for(uint32_t slice_index:full_scan_slice_indices)
                evaluation_slice_weight[slice_index]=weight;
        }
        if(full_scan_slice_indices.empty())
            throw runtime_error("自动pipeline没有生成评估slice");
        double evaluation_weight_sum=accumulate(evaluation_slice_weight.begin(),evaluation_slice_weight.end(),0.0);
        if(abs(evaluation_weight_sum-slice_num)>1e-9*max<uint32_t>(1,slice_num))
            throw runtime_error("自动pipeline评估slice权重之和不正确");
        for(uint32_t slice_index:full_scan_slice_indices)
            if(!(evaluation_slice_weight[slice_index]>0))
                throw runtime_error("自动pipeline评估slice缺少权重");
        evaluate_slice.assign(slice_num,0);
        for(uint32_t slice_index:full_scan_slice_indices)
        {
            if(evaluate_slice[slice_index])
                throw runtime_error("自动pipeline重复选择评估slice");
            evaluate_slice[slice_index]=1;
        }
    }

    // 第3步：列出候选pipeline。tensor数据枚举各轴的预测方式和顺序。
    // 其他数据的候选为independent（每个slice单独做空间预测）、extrapolation（用前一个slice）和anchor_interpolation，后两种各有带空间残差和不带的版本。
    // anchor_interpolation先处理每anchor_slice_spacing个slice一个的锚点（只用slice内预测），再按间距减半逐层在两侧已重建的slice之间线性插值，类似SZ3的分层插值。
    // 两种标签时标签pipeline跟随数值pipeline。
    template<typename T_coord,typename T_data>
    vector<automatic_pipeline_candidate_c> param_c<T_coord,T_data>::list_automatic_pipeline_candidates(automatic_pipeline_sample_c<T_data,T_calc>&sample)
    {
        auto&slice_num=sample.slice_num;
        auto&two_labels=sample.two_labels;
        vector<automatic_pipeline_candidate_c> candidates;
        auto add_candidate=[&](const string&candidate_label_pipeline,const string&candidate_value_pipeline)
        {
            automatic_pipeline_candidate_c candidate;
            candidate.label_pipeline=candidate_label_pipeline;
            candidate.value_pipeline=candidate_value_pipeline;
            candidate.slice_dag=&get_slice_dag(candidate_value_pipeline);
            candidate.label_slice_dag=&get_slice_dag(candidate_label_pipeline);
            candidate.use_spatial_residual=candidate_value_pipeline=="extrapolation_spatial_residual"||candidate_value_pipeline=="interpolation_spatial_residual"||candidate_value_pipeline=="anchor_interpolation_spatial_residual";
            candidates.push_back(move(candidate));
        };
        if(current_field_uses_tensor)
        {
            for(const tensor_pipeline_c&pipeline:generate_tensor_pipeline_candidates(current_tensor_shape))
            {
                if(pipeline.use_spatial_residual&&!spatial_residual_enabled)
                    continue;
                automatic_pipeline_candidate_c candidate;
                candidate.label_pipeline=tensor_pipeline_name(pipeline);
                candidate.value_pipeline=candidate.label_pipeline;
                candidate.slice_dag=&get_tensor_slice_dag(pipeline);
                candidate.label_slice_dag=candidate.slice_dag;
                candidate.tensor_pipeline=pipeline;
                candidate.use_spatial_residual=pipeline.use_spatial_residual;
                candidates.push_back(move(candidate));
            }
        }
        else
        {
            add_candidate("independent","independent");
            add_candidate(two_labels?"extrapolation":"independent","extrapolation");
            if(spatial_residual_enabled)
                add_candidate(two_labels?"extrapolation":"independent","extrapolation_spatial_residual");
            bool anchor_compatible=slice_vec.front()==0;
            for(uint32_t slice_index=1;slice_index<slice_num;slice_index++)
                anchor_compatible&=slice_vec[slice_index]==slice_vec[slice_index-1]+1;
            if(anchor_compatible)
            {
                add_candidate(two_labels?"anchor_interpolation":"independent","anchor_interpolation");
                if(spatial_residual_enabled)
                    add_candidate(two_labels?"anchor_interpolation":"independent","anchor_interpolation_spatial_residual");
            }
        }
        return candidates;
    }

    // 第4步：在每个评估slice上确定数值目标，即样本点中属于标签0的点，并统计每个structure中两个标签各有多少点（用于把样本估计放大到整个slice）。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::select_automatic_pipeline_value_targets(automatic_pipeline_sample_c<T_data,T_calc>&sample)
    {
        auto&slice_num=sample.slice_num;
        auto&structure_num=sample.structure_num;
        auto&two_labels=sample.two_labels;
        auto&full_scan_slice_indices=sample.full_scan_slice_indices;
        auto&slice_statistics=sample.slice_statistics;
        auto&selected_target_indices=sample.selected_target_indices;
        auto&excluded_input_time=sample.excluded_input_time;
        auto&file_statistics_time=sample.file_statistics_time;
        auto&sample_structure_time=sample.sample_structure_time;
        selected_target_indices.assign(slice_num,vector<vector<uint32_t>>(structure_num));
        if(two_labels)
            current_data.resize(point_num);
        for(uint32_t slice_index:full_scan_slice_indices)
        {
            current_slice=slice_vec[slice_index];
            const vector<uint64_t>*cached_label_bits=automatic_pipeline_label_bits.size()==slice_num?&automatic_pipeline_label_bits[slice_index]:nullptr;
            bool use_cached_labels=two_labels&&cached_label_bits&&!cached_label_bits->empty();
            if(two_labels&&!use_cached_labels)
            {
                auto input_start=timing_now();
                read_binary_file_exact(original_data_path_vec[slice_index],current_data.data(),point_num);
                excluded_input_time+=seconds_since(input_start);
                auto statistics_start_time=timing_now();
                compression_file_state_c state;
                classify_current_labels<true,false>(state);
                file_statistics_time+=seconds_since(statistics_start_time);
            }
            auto sample_structure_start_time=timing_now();
            automatic_pipeline_slice_statistics_c<T_data>&statistics=slice_statistics[slice_index];
            statistics.label_abs_eb=compression_file_label_abs_eb_vec[slice_index];
            statistics.label_codec=compression_file_label_codec_vec[slice_index];
            statistics.structure_label_point_num.resize(structure_num);
            for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
            {
                const vector<int>&target_ids=prediction_structure_vec[structure_id].target_ids;
                uint32_t first_label_num=two_labels?0:(uint32_t)target_ids.size();
                auto label_of=[&](uint32_t point_id)->uint32_t
                {
                    return use_cached_labels?(uint32_t)(((*cached_label_bits)[point_id/64]>>(point_id%64))&1):label_id_vec[point_id];
                };
                if(two_labels)
                    for(int target_id:target_ids)
                        first_label_num+=label_of(target_id)==0;
                statistics.structure_label_point_num[structure_id][0]=first_label_num;
                statistics.structure_label_point_num[structure_id][1]=(uint32_t)target_ids.size()-first_label_num;
                vector<uint32_t>&value_indices=selected_target_indices[slice_index][structure_id];
                if(statistics.label_codec[0]!=label_codec_e::constant)
                    for(uint32_t prediction_index:sample.structure_patch_indices[structure_id])
                        if(!two_labels||label_of(target_ids[prediction_index])==0)
                            value_indices.push_back(prediction_index);
            }
            sample_structure_time+=seconds_since(sample_structure_start_time);
        }
    }

    // 第5步：建立样本目标。每个structure的样本点按预测顺序排列，核心点和外围点都是目标，核心点同时用来估计标签码流。
    // 所有目标及其空间参考点合起来就是要读取数值的样本点，它们按点编号排序后重新编号为样本编号，之后的计算都在样本编号上进行。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::collect_automatic_pipeline_sample_targets(automatic_pipeline_sample_c<T_data,T_calc>&sample)
    {
        auto&structure_num=sample.structure_num;
        auto&sample_original_ids=sample.sample_original_ids;
        auto&structure_targets=sample.structure_targets;
        auto&structure_label_target_indices=sample.structure_label_target_indices;
        auto sample_structure_start_time=timing_now();
        auto reference_original_id=[&](const prediction_structure_c<T_calc>&structure,int reference_id)
        {
            if(!prediction_data_uses_prediction_order)
                return reference_id;
            int64_t local_reference_index=(int64_t)reference_id-structure.prediction_order_offset;
            if(local_reference_index<0||local_reference_index>=(int64_t)structure.target_ids.size())
                throw runtime_error("自动pipeline的空间参考点跨越prediction structure");
            return structure.target_ids[(uint32_t)local_reference_index];
        };
        structure_targets.assign(structure_num,{});
        structure_label_target_indices.assign(structure_num,{});
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
            bool standard_reference_layout=structure.uses_standard_reference_layout(rbf_reference_num);
            for(uint32_t prediction_index:sample.structure_patch_indices[structure_id])
            {
                sample_original_ids.push_back((uint32_t)structure.target_ids[prediction_index]);
                typename prediction_structure_c<T_calc>::reference_range_c reference_range=structure.get_reference_range(prediction_index,rbf_reference_num,standard_reference_layout);
                for(uint32_t ref_offset=0;ref_offset<reference_range.num;ref_offset++)
                    sample_original_ids.push_back((uint32_t)reference_original_id(structure,structure.reference_ids[reference_range.begin+ref_offset]));
            }
            sample.sampled_target_num+=sample.structure_patch_indices[structure_id].size();
            sample.sampled_core_num+=sample.structure_core_indices[structure_id].size();
        }
        sort(sample_original_ids.begin(),sample_original_ids.end());
        sample_original_ids.erase(unique(sample_original_ids.begin(),sample_original_ids.end()),sample_original_ids.end());
        auto find_sample_id=[&](uint32_t original_id)
        {
            auto iterator=lower_bound(sample_original_ids.begin(),sample_original_ids.end(),original_id);
            if(iterator==sample_original_ids.end()||*iterator!=original_id)
                throw runtime_error("自动pipeline采样编号映射不完整");
            return (uint32_t)(iterator-sample_original_ids.begin());
        };
        for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
            bool standard_reference_layout=structure.uses_standard_reference_layout(rbf_reference_num);
            const vector<uint32_t>&patch_indices=sample.structure_patch_indices[structure_id];
            const vector<uint32_t>&core_indices=sample.structure_core_indices[structure_id];
            uint32_t core_position=0;
            for(uint32_t target_index=0;target_index<patch_indices.size();target_index++)
            {
                uint32_t prediction_index=patch_indices[target_index];
                automatic_pipeline_sample_target_c<T_calc> target;
                target.prediction_index=prediction_index;
                target.target_sample_id=find_sample_id((uint32_t)structure.target_ids[prediction_index]);
                target.counted=core_position<core_indices.size()&&core_indices[core_position]==prediction_index;
                if(target.counted)
                {
                    core_position++;
                    structure_label_target_indices[structure_id].push_back(target_index);
                }
                typename prediction_structure_c<T_calc>::reference_range_c reference_range=structure.get_reference_range(prediction_index,rbf_reference_num,standard_reference_layout);
                target.reference_sample_ids.reserve(reference_range.num);
                target.reference_weights.reserve(reference_range.num);
                for(uint32_t ref_offset=0;ref_offset<reference_range.num;ref_offset++)
                {
                    uint64_t reference_index=reference_range.begin+ref_offset;
                    int reference_id=reference_original_id(structure,structure.reference_ids[reference_index]);
                    target.reference_sample_ids.push_back((int)find_sample_id((uint32_t)reference_id));
                    target.reference_weights.push_back(structure.prediction_weights[reference_index]);
                }
                target.has_rbf_weights=structure.rbf_fallback_flags.empty()||!structure.rbf_fallback_flags[prediction_index];
                structure_targets[structure_id].push_back(move(target));
            }
            if(core_position!=core_indices.size())
                throw runtime_error("自动pipeline的核心样本点映射不完整");
        }
        sample.sample_structure_time+=seconds_since(sample_structure_start_time);
    }

    // 第6步：确定需要读取样本值的slice，即任一候选要试压的slice和它们直接参考的slice，
    // 再稀疏读取样本点的数值并分类得到标签。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::load_automatic_pipeline_samples(automatic_pipeline_sample_c<T_data,T_calc>&sample,const vector<automatic_pipeline_candidate_c>&candidates)
    {
        auto&slice_num=sample.slice_num;
        auto&structure_num=sample.structure_num;
        auto&two_labels=sample.two_labels;
        auto&full_scan_slice_indices=sample.full_scan_slice_indices;
        auto&evaluate_slice=sample.evaluate_slice;
        auto&read_sampled_slice=sample.read_sampled_slice;
        auto&sampled_slice_num=sample.sampled_slice_num;
        auto&slice_statistics=sample.slice_statistics;
        auto&selected_target_indices=sample.selected_target_indices;
        auto&sample_original_ids=sample.sample_original_ids;
        auto&sampled_values=sample.sampled_values;
        auto&sampled_labels=sample.sampled_labels;
        auto&excluded_input_time=sample.excluded_input_time;
        auto&sample_structure_time=sample.sample_structure_time;
        auto&sample_value_preparation_time=sample.sample_value_preparation_time;
        read_sampled_slice=evaluate_slice;
        for(const automatic_pipeline_candidate_c&candidate:candidates)
        {
            const slice_dag_c&label_slice_dag=*candidate.label_slice_dag;
            vector<uint8_t> value_slices=automatic_pipeline_trial_slices(*candidate.slice_dag,evaluate_slice,
                automatic_pipeline_source_level_num+1);
            for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
                read_sampled_slice[slice_index]|=value_slices[slice_index];
            for(uint32_t slice_index:full_scan_slice_indices)
            {
                const reference_slices_c&label_dependency=label_slice_dag.dependencies[slice_index];
                for(uint32_t source_id=0;source_id<label_dependency.source_num;source_id++)
                    read_sampled_slice[(uint32_t)label_dependency.source_indices[source_id]]=1;
            }
        }
        sampled_slice_num=accumulate(read_sampled_slice.begin(),read_sampled_slice.end(),0U);
        sampled_values.resize(slice_num);
        sampled_labels.resize(slice_num);
        auto sample_value_start_time=timing_now();
        double sample_value_input_begin=excluded_input_time;
        for(uint32_t slice_index=0;slice_index<slice_num;slice_index++)
        {
            if(!read_sampled_slice[slice_index])
                continue;
            sampled_values[slice_index]=read_automatic_pipeline_sample_values<T_data>(original_data_path_vec[slice_index],sample_original_ids,point_num,excluded_input_time);
            sampled_labels[slice_index].resize(sample_original_ids.size());
            if(two_labels)
                for(uint32_t sample_id=0;sample_id<sample_original_ids.size();sample_id++)
                    sampled_labels[slice_index][sample_id]=classify_label(sampled_values[slice_index][sample_id],sample_original_ids[sample_id],slice_vec[slice_index]);
            automatic_pipeline_slice_statistics_c<T_data>&statistics=slice_statistics[slice_index];
            statistics.label_abs_eb=compression_file_label_abs_eb_vec[slice_index];
            statistics.label_codec=compression_file_label_codec_vec[slice_index];
        }
        sample_value_preparation_time=seconds_since(sample_value_start_time)-(excluded_input_time-sample_value_input_begin);
        auto sample_structure_start_time=timing_now();
        for(uint32_t slice_index:full_scan_slice_indices)
        {
            for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
            {
                const vector<uint32_t>&target_indices=sample.structure_patch_indices[structure_id];
                uint32_t target_index=0;
                for(uint32_t&prediction_index:selected_target_indices[slice_index][structure_id])
                {
                    while(target_index<target_indices.size()&&target_indices[target_index]<prediction_index)
                        target_index++;
                    if(target_index==target_indices.size()||target_indices[target_index]!=prediction_index)
                        throw runtime_error("自动pipeline的value采样目标映射不完整");
                    prediction_index=target_index;
                }
            }
        }
        sample_structure_time+=seconds_since(sample_structure_start_time);
    }

    // 第7步：估计标签码流。每种标签pipeline只估一次：有一个参考slice时沿用它的标签，有两个时一致则沿用、不一致则用空间预测，没有时用空间预测。
    // 预测错误数按样本比例放大到整个structure，码流大小取log2(C(n,k))/8字节，再按slice权重求和。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::estimate_automatic_pipeline_label_bytes(automatic_pipeline_sample_c<T_data,T_calc>&sample,const vector<automatic_pipeline_candidate_c>&candidates)
    {
        auto&structure_num=sample.structure_num;
        auto&two_labels=sample.two_labels;
        auto&evaluation_slice_weight=sample.evaluation_slice_weight;
        auto&evaluate_slice=sample.evaluate_slice;
        auto&structure_targets=sample.structure_targets;
        auto&structure_label_target_indices=sample.structure_label_target_indices;
        auto&sampled_labels=sample.sampled_labels;
        auto&estimated_label_bytes_by_pipeline=sample.estimated_label_bytes_by_pipeline;
        auto&candidate_evaluation_time=sample.candidate_evaluation_time;
        auto&shared_label_estimation_time=sample.shared_label_estimation_time;
        auto shared_label_start_time=timing_now();
        if(!two_labels)
            for(const automatic_pipeline_candidate_c&candidate:candidates)
                estimated_label_bytes_by_pipeline[candidate.label_pipeline]=0;
        else for(const automatic_pipeline_candidate_c&candidate:candidates)
        {
            if(estimated_label_bytes_by_pipeline.count(candidate.label_pipeline))
                continue;
            const slice_dag_c&label_slice_dag=*candidate.label_slice_dag;
            double estimated_label_bytes=0;
            for(uint32_t slice_index:label_slice_dag.processing_order)
            {
                if(!evaluate_slice[slice_index])
                    continue;
                const reference_slices_c&dependency=label_slice_dag.dependencies[slice_index];
                double slice_estimated_label_bytes=0;
                uint64_t covered_error_num=0,covered_target_num=0;
                for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
                {
                    const vector<automatic_pipeline_sample_target_c<T_calc>>&targets=structure_targets[structure_id];
                    const vector<uint32_t>&label_target_indices=structure_label_target_indices[structure_id];
                    uint64_t label_error_num=0;
                    for(uint32_t target_index:label_target_indices)
                    {
                        const automatic_pipeline_sample_target_c<T_calc>&target=targets[target_index];
                        array_view_c<int> reference_ids(target.reference_sample_ids);
                        uint32_t target_sample_id=target.target_sample_id,predicted_label;
                        if(dependency.source_num==1)
                            predicted_label=sampled_labels[(uint32_t)dependency.source_indices[0]][target_sample_id];
                        else if(dependency.source_num==2)
                        {
                            uint8_t left_label=sampled_labels[(uint32_t)dependency.source_indices[0]][target_sample_id],right_label=sampled_labels[(uint32_t)dependency.source_indices[1]][target_sample_id];
                            predicted_label=left_label==right_label?left_label:predict_label(0,reference_ids.size(),target.reference_sample_ids,target.reference_weights,sampled_labels[slice_index]);
                        }
                        else
                            predicted_label=predict_label(0,reference_ids.size(),target.reference_sample_ids,target.reference_weights,sampled_labels[slice_index]);
                        label_error_num+=predicted_label!=sampled_labels[slice_index][target_sample_id];
                    }
                    if(!label_target_indices.empty())
                    {
                        uint64_t actual_label_num=prediction_structure_vec[structure_id].target_ids.size();
                        uint64_t estimated_label_errors=(uint64_t)llround((double)label_error_num/label_target_indices.size()*actual_label_num);
                        estimated_label_errors=min<uint64_t>(estimated_label_errors,actual_label_num);
                        slice_estimated_label_bytes+=automatic_pipeline_log2_combination(actual_label_num,estimated_label_errors)/8;
                        covered_error_num+=label_error_num;
                        covered_target_num+=label_target_indices.size();
                    }
                }
                // partition多时，有的partition分不到样本块，按分到样本块的partition的平均错误率估计它们
                if(covered_target_num>0)
                    for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
                        if(structure_label_target_indices[structure_id].empty())
                        {
                            uint64_t actual_label_num=prediction_structure_vec[structure_id].target_ids.size();
                            uint64_t estimated_label_errors=min<uint64_t>(actual_label_num,(uint64_t)llround((double)covered_error_num/covered_target_num*actual_label_num));
                            slice_estimated_label_bytes+=automatic_pipeline_log2_combination(actual_label_num,estimated_label_errors)/8;
                        }
                estimated_label_bytes+=slice_estimated_label_bytes*evaluation_slice_weight[slice_index];
            }
            estimated_label_bytes_by_pipeline[candidate.label_pipeline]=estimated_label_bytes;
        }
        shared_label_estimation_time=seconds_since(shared_label_start_time);
        candidate_evaluation_time+=shared_label_estimation_time;
    }

    // 第8步：试压一个候选，估计数值码流大小。
    // 按候选pipeline的处理顺序逐个试压slice（评估slice和它们往上几层的参考slice），
    // 用正式的跨slice预测、空间预测和量化压缩样本目标，量化后的重建值供后续预测使用。只有评估slice计入码流。
    // 跨slice预测只用于自身和参考slice都属于标签0的样本点，其余样本点用空间预测。误差界是否收紧和正式压缩相同：
    // 单标签时，只用跨slice预测、不加slice内残差的点不收紧。外围点只试压，核心点才计入码流。
    // 量化码按正式压缩用的编码估大小，分法也和正式压缩相同，否则会低估码多而分散的候选：
    // Rice：每个structure的核心点各取最省的写法，数出比特数。
    // Huffman加Zstd：编号连续的partitions_per_group个structure共用一张码表，所以把一组的核心点接在一起做Huffman编码。
    // 码表不随点数成比例增长，单独用Zstd压缩后计入，不放大。样本的Huffman输出很短，单独用Zstd压缩时固定开销占比很大，
    // 所以把这个候选已评估的各slice的Huffman输出（不含码表）接在一起压缩，每个slice只计压缩后新增的字节。
    // 两种编码都再按实际点数/核心点数放大，按slice权重求和。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::estimate_automatic_pipeline_values(automatic_pipeline_sample_c<T_data,T_calc>&sample,automatic_pipeline_candidate_c&candidate)
    {
        auto&structure_num=sample.structure_num;
        auto&evaluation_slice_weight=sample.evaluation_slice_weight;
        auto&evaluate_slice=sample.evaluate_slice;
        auto&slice_statistics=sample.slice_statistics;
        auto&selected_target_indices=sample.selected_target_indices;
        auto&sample_original_ids=sample.sample_original_ids;
        auto&structure_targets=sample.structure_targets;
        auto&sampled_values=sample.sampled_values;
        auto&sampled_labels=sample.sampled_labels;
        auto candidate_start_time=timing_now();
        vector<vector<T_data>> reconstructed_sampled_values=sampled_values;
        bool use_spatial_residual=candidate.use_spatial_residual;
        vector<T_data> tensor_baseline(sample_original_ids.size()),tensor_residual(sample_original_ids.size());
        vector<uint8_t> tensor_valid(sample_original_ids.size());
        vector<int32_t> quantized_errors;
        vector<T_data> unpredictable_values,ignored_unpredictable_values;
        // 两种标签又不分partition时，正式压缩不用Rice（见uses_rice_value_codec）
        bool estimates_rice=value_codec=="rice"&&(!sample.two_labels||structure_num>1);
        uint32_t group_structure_num=compression_group_structure_num();
        vector<int32_t> group_codes;
        vector<uint32_t> zigzag_codes;
        vector<unsigned char> concatenated_huffman_payload;
        double concatenated_zstd_byte_num=0,estimated_value_bytes=0;
        vector<uint8_t> trial_slice=automatic_pipeline_trial_slices(*candidate.slice_dag,evaluate_slice,
            automatic_pipeline_source_level_num);
        vector<uint32_t> source_target_indices;//参考slice在一个structure里要试压的目标：标签0的样本点
        for(uint32_t slice_index:candidate.slice_dag->processing_order)
        {
            if(!trial_slice[slice_index])
                continue;
            bool counted_slice=evaluate_slice[slice_index];
            label_id_vec=sampled_labels[slice_index];
            const reference_slices_c&dependency=candidate.slice_dag->dependencies[slice_index];
            array<T_calc,2> slice_weights{{(T_calc)dependency.source_weights[0],(T_calc)dependency.source_weights[1]}};
            fill(tensor_valid.begin(),tensor_valid.end(),0);
            if(dependency.source_num>0)
            {
                for(uint32_t sample_id=0;sample_id<sample_original_ids.size();sample_id++)
                {
                    bool valid=true;
                    T_calc prediction=0;
                    for(uint32_t source_id=0;source_id<dependency.source_num;source_id++)
                    {
                        uint32_t source_slice_index=(uint32_t)dependency.source_indices[source_id];
                        if(sampled_labels[source_slice_index][sample_id]!=0)
                        {
                            valid=false;
                            break;
                        }
                        prediction+=slice_weights[source_id]*(T_calc)reconstructed_sampled_values[source_slice_index][sample_id];
                    }
                    if(valid&&sampled_labels[slice_index][sample_id]==0)
                    {
                        tensor_valid[sample_id]=1;
                        tensor_baseline[sample_id]=(T_data)prediction;
                        tensor_residual[sample_id]=reconstructed_sampled_values[slice_index][sample_id]-(T_data)prediction;
                    }
                }
            }
            T_data decision_base_abs_eb=slice_statistics[slice_index].label_abs_eb[0]*(T_data)sample.decision_eb_scale;
            double slice_header_bytes=0,slice_unpredictable_bytes=0;
            uint64_t slice_counted_num=0,slice_actual_num=0,slice_rice_bits=0;
            // 码表的字节数按点数放大到没有样本的组，covered_group_value_num是有样本的组的数值点数
            uint64_t group_value_num=0,covered_group_value_num=0;
            auto encode_group=[&]()
            {
                if(!group_codes.empty())
                {
                    uint64_t header_byte_num=0;
                    vector<unsigned char> bytes=huffman_encode<int32_t>(group_codes,nullptr,nullptr,&header_byte_num);
                    vector<unsigned char> header(bytes.begin(),bytes.begin()+header_byte_num);
                    vector<unsigned char>&payload=concatenated_huffman_payload;
                    payload.insert(payload.end(),bytes.begin()+header_byte_num,bytes.end());
                    slice_header_bytes+=zstd_compress(header,zstd_compression_level).size();
                    covered_group_value_num+=group_value_num;
                }
                group_codes.clear();
                group_value_num=0;
            };
            for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
            {
                if(structure_id%group_structure_num==0)
                    encode_group();
                if(counted_slice)
                    group_value_num+=slice_statistics[slice_index].structure_label_point_num[structure_id][0];
                const vector<automatic_pipeline_sample_target_c<T_calc>>&targets=structure_targets[structure_id];
                const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
                quantized_errors.clear();
                unpredictable_values.clear();
                source_target_indices.clear();
                for(uint32_t target_index=0;!counted_slice&&target_index<targets.size();target_index++)
                    if(sampled_labels[slice_index][targets[target_index].target_sample_id]==0)
                        source_target_indices.push_back(target_index);
                const vector<uint32_t>&target_indices=counted_slice?
                    selected_target_indices[slice_index][structure_id]:source_target_indices;
                for(uint32_t target_index:target_indices)
                {
                    const automatic_pipeline_sample_target_c<T_calc>&target=targets[target_index];
                    array_view_c<int> reference_ids(target.reference_sample_ids);
                    array_view_c<T_calc> reference_weights(target.reference_weights);
                    uint32_t target_sample_id=target.target_sample_id;
                    T_data prediction;
                    if(tensor_valid[target_sample_id])
                    {
                        prediction=tensor_baseline[target_sample_id];
                        if(use_spatial_residual)
                            prediction+=predict_value_with_labels_rbf(target.has_rbf_weights,reference_ids,reference_weights,tensor_residual,0,&tensor_valid);
                    }
                    else
                        prediction=predict_value_with_labels_rbf(target.has_rbf_weights,reference_ids,reference_weights,reconstructed_sampled_values[slice_index],0);
                    T_data abs_eb=decision_base_abs_eb,inverse_double_abs_eb=(T_data)0.5/decision_base_abs_eb;
                    if(sample.two_labels||!tensor_valid[target_sample_id]||use_spatial_residual)
                    {
                        abs_eb*=structure.eb_multiplier[target.prediction_index];
                        inverse_double_abs_eb*=structure.inverse_eb_multiplier[target.prediction_index];
                    }
                    T_data original=sampled_values[slice_index][target_sample_id],reconstructed;
                    if(target.counted)
                        quantized_errors.push_back(quantize_or_store_unpredictable(original,prediction,abs_eb,inverse_double_abs_eb,unpredictable_values,reconstructed));
                    else
                        quantize_or_store_unpredictable(original,prediction,abs_eb,inverse_double_abs_eb,ignored_unpredictable_values,reconstructed);
                    reconstructed_sampled_values[slice_index][target_sample_id]=reconstructed;
                    if(tensor_valid[target_sample_id])
                        tensor_residual[target_sample_id]=reconstructed-tensor_baseline[target_sample_id];
                }
                if(!counted_slice)
                    continue;
                uint32_t actual_value_num=slice_statistics[slice_index].structure_label_point_num[structure_id][0];
                if(quantized_errors.empty()||slice_statistics[slice_index].label_codec[0]==label_codec_e::constant)
                    continue;
                if(estimates_rice)
                {
                    zigzag_codes.clear();
                    for(int32_t code:quantized_errors)
                        zigzag_codes.push_back(code==numeric_limits<int32_t>::min()?0:rice_zigzag(code));
                    uint64_t bits;
                    rice_best_mode(zigzag_codes.data(),(uint32_t)zigzag_codes.size(),false,bits);
                    slice_rice_bits+=bits;
                }
                else
                    group_codes.insert(group_codes.end(),quantized_errors.begin(),quantized_errors.end());
                slice_unpredictable_bytes+=unpredictable_values.size()*sizeof(T_data);
                slice_counted_num+=quantized_errors.size();
                slice_actual_num+=actual_value_num;
            }
            encode_group();
            if(slice_counted_num==0)
                continue;
            // 分不到样本块的partition按已试压部分的平均码率估计，所以数值点数按整个slice算
            slice_actual_num=0;
            for(uint32_t structure_id=0;structure_id<structure_num;structure_id++)
                slice_actual_num+=slice_statistics[slice_index].structure_label_point_num[structure_id][0];
            double coded_bytes=slice_rice_bits/8.0;
            if(!estimates_rice)
            {
                slice_header_bytes*=(double)slice_actual_num/covered_group_value_num;
                double zstd_byte_num=(double)zstd_compress(concatenated_huffman_payload,zstd_compression_level).size();
                coded_bytes=max(0.0,zstd_byte_num-concatenated_zstd_byte_num);
                concatenated_zstd_byte_num=zstd_byte_num;
            }
            double scale=(double)slice_actual_num/slice_counted_num;
            double slice_bytes=slice_header_bytes+(coded_bytes+slice_unpredictable_bytes)*scale;
            estimated_value_bytes+=slice_bytes*evaluation_slice_weight[slice_index];
        }
        candidate.estimated_value_bytes=estimated_value_bytes;
        double evaluation_time=seconds_since(candidate_start_time);
        candidate.evaluation_time+=evaluation_time;
        sample.candidate_evaluation_time+=evaluation_time;
    }

    template<typename T_coord,typename T_data>
    double param_c<T_coord,T_data>::select_automatic_pipelines()
    {
        bool automatic_label=label_pipeline=="auto",automatic_value=value_pipeline=="auto";
        if(!automatic_label&&!automatic_value)
            return 0;
        validate_automatic_pipeline_selection();
        if(compression_file_label_abs_eb_vec.size()!=slice_vec.size()||compression_file_label_codec_vec.size()!=slice_vec.size())
            throw runtime_error("自动pipeline选择缺少逐slice预统计");
        auto selection_start_time=timing_now();
        automatic_pipeline_sample_c<T_data,T_calc> sample;
        sample.slice_num=(uint32_t)slice_vec.size();
        sample.structure_num=(uint32_t)prediction_structure_vec.size();
        sample.two_labels=label_config_vec.size()==2;
        if(current_field_uses_tensor&&current_tensor_shape[0]>1&&current_tensor_shape[1]>1)
            sample.patch_num=automatic_pipeline_two_axis_patch_num;
        if(label_config_vec[0].error_mode!=label_error_mode_e::absolute&&label_config_vec[0].eb>automatic_pipeline_max_decision_rel_eb)
            sample.decision_eb_scale=automatic_pipeline_max_decision_rel_eb/label_config_vec[0].eb;
        prepare_automatic_pipeline_patches(sample);
        choose_automatic_pipeline_evaluation_slices(sample);
        vector<automatic_pipeline_candidate_c> candidates=list_automatic_pipeline_candidates(sample);
        select_automatic_pipeline_value_targets(sample);
        collect_automatic_pipeline_sample_targets(sample);
        load_automatic_pipeline_samples(sample,candidates);
        // 下面复用正式压缩的空间预测函数，它们从成员变量读取参考点的标签编号。
        // 样本的参考点用样本编号表示，所以这里暂时关闭预测顺序编号，并在估计每个slice前把label_id_vec换成样本标签，结束后恢复。
        bool saved_prediction_order=prediction_data_uses_prediction_order;
        prediction_data_uses_prediction_order=false;
        estimate_automatic_pipeline_label_bytes(sample,candidates);
        for(automatic_pipeline_candidate_c&candidate:candidates)
        {
            candidate.estimated_label_bytes=sample.estimated_label_bytes_by_pipeline.at(candidate.label_pipeline);
            estimate_automatic_pipeline_values(sample,candidate);
        }
        // 第9步：选估计的实际码流最小的候选。这里比的是用户误差界下的大小：只用跨slice预测、不收紧的候选误差稍大，
        // 但在14个field上这样选最多大0.8%。按同PSNR比较时，估计的偏差会被码率-PSNR斜率放大，最多选错到大23.9%
        const automatic_pipeline_candidate_c&best=*min_element(candidates.begin(),candidates.end(),[](const automatic_pipeline_candidate_c&a,const automatic_pipeline_candidate_c&b){return a.predicted_bytes()<b.predicted_bytes();});
        prediction_data_uses_prediction_order=saved_prediction_order;
        if(current_field_uses_tensor)
        {
            selected_tensor_pipeline=best.tensor_pipeline;
            tensor_pipeline_selected=true;
        }
        else
        {
            label_pipeline=best.label_pipeline;
            value_pipeline=best.value_pipeline;
        }
        current_data.clear();
        label_id_vec.clear();
        double selection_time=seconds_since(selection_start_time)-sample.excluded_input_time;
        double other_time=selection_time-sample.file_statistics_time-sample.sample_structure_time-sample.sample_value_preparation_time-sample.candidate_evaluation_time;
        printf("automatic pipeline decision EB: configured_mode=%s,configured_eb=%.9g,decision_eb=%.9g\n",label_config_vec[0].error_mode==label_error_mode_e::relative?"REL":label_config_vec[0].error_mode==label_error_mode_e::field_relative?"FIELD_REL":"ABS",label_config_vec[0].eb,label_config_vec[0].eb*sample.decision_eb_scale);
        printf("automatic pipeline sampling: full_scan_slices=%u,read_slices=%u,structures=%u,patches=%u,"
               "sample_targets=%llu,core_targets=%llu,read_points=%llu\n",
               (uint32_t)sample.full_scan_slice_indices.size(),sample.sampled_slice_num,sample.structure_num,
               sample.patch_num,(unsigned long long)sample.sampled_target_num,
               (unsigned long long)sample.sampled_core_num,(unsigned long long)sample.sample_original_ids.size());
        double value_num=(double)point_num*sample.slice_num;
        for(const automatic_pipeline_candidate_c&candidate:candidates)
            printf("automatic pipeline candidate: label=%s,value=%s,estimated_label_bytes=%.3f,estimated_value_bytes=%.3f,predicted_bytes=%.3f,predicted_br=%.6f,evaluation_time=%.6f s\n",candidate.label_pipeline.c_str(),candidate.value_pipeline.c_str(),candidate.estimated_label_bytes,candidate.estimated_value_bytes,candidate.predicted_bytes(),candidate.predicted_bytes()*8/value_num,candidate.evaluation_time);
        if(current_field_uses_tensor)
            printf("automatic tensor pipeline selected: %s,predicted_bytes=%.3f\n",tensor_pipeline_name(selected_tensor_pipeline).c_str(),best.predicted_bytes());
        else
            printf("automatic pipeline selected: label=%s,value=%s,predicted_bytes=%.3f\n",label_pipeline.c_str(),value_pipeline.c_str(),best.predicted_bytes());
        printf("automatic pipeline selection breakdown: file_statistics=%.6f s,sample_structure=%.6f s,sample_value_preparation=%.6f s,candidate_evaluation=%.6f s,shared_label_estimation=%.6f s,other=%.6f s\n",sample.file_statistics_time,sample.sample_structure_time,sample.sample_value_preparation_time,sample.candidate_evaluation_time,sample.shared_label_estimation_time,other_time);
        printf("automatic pipeline selection time excluding data input= %f s\n",selection_time);
        vector<vector<uint64_t>>().swap(automatic_pipeline_label_bits);
        printf("automatic pipeline data input time excluded from reported time= %f s\n",sample.excluded_input_time);
        return selection_time;
    }
}
