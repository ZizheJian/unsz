// 生成global或local预测顺序、参考关系与预测权重。
#pragma once

namespace unsz
{
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_prediction_structures_and_weights()
    {
        if(point_num==0)
            throw runtime_error("point_num必须是正数");
        gpu_references_in_prediction_order=false;
        gpu_preprocessor.reset();
        gpu_compact_structures=false;
        if(prediction_round_num==0||prediction_round_num>63)
            throw runtime_error("prediction_round_num必须在[1,63]内");
        if(ordering_score_min_ref_num>ordering_score_max_ref_num)
            throw runtime_error("MSD排序缓存重查阈值不能大于MSD评分参考点数");
        if(ordering_scope!="global"&&ordering_scope!="local"&&ordering_scope!="forward")
            throw runtime_error("ordering_scope必须是global、local或forward");
        if(ordering_head_num>0)
        {
            if(ordering_scope!="global")
                throw runtime_error("多头反向构造只支持global排序");
            if((ordering_head_num&(ordering_head_num-1))!=0||ordering_head_num>ordering_candidate_num)
                throw runtime_error("-ordering-head-num必须是不超过候选点数的2的幂");
            if(ordering_score_max_ref_num!=1||ordering_score_min_ref_num!=1)
                throw runtime_error("多头反向构造只支持一个评分参考点");
        }
        if(ordering_device!="cpu"&&(ordering_head_num==0||partition_num==0))
            throw runtime_error("-ordering-device "+ordering_device+"需要同时给-ordering-head-num和partition选项");
        prediction_structure_tree_vec.clear();
        bool uses_rbf=any_of(label_config_vec.begin(),label_config_vec.end(),[](const label_config_c&config){return config.codec==label_codec_e::rbf;});
        if(!uses_rbf)
        {
            prediction_structure_vec.assign(1,{});
            prediction_structure_c<T_calc>&structure=prediction_structure_vec.front();
            structure.target_ids.resize(point_num);
            iota(structure.target_ids.begin(),structure.target_ids.end(),0);
            structure.reference_offsets.assign((uint64_t)point_num+1,0);
            printf("Generated identity prediction structure for constant field\n");
            return;
        }
        if(partition_num>0)
        {
            generate_partition_prediction_structures(uses_rbf);
            print_dag_depth();
            return;
        }
        prediction_structure_vec.clear();
        prediction_structure_vec.resize(1);
        printf("Building kd-tree\n");
        auto generation_start_time=timing_now();
        vector<int> point_ids(point_num);
        iota(point_ids.begin(),point_ids.end(),0);
        block_tree_c<T_coord> tree(coord_array,min_coord,max_coord,kd_tree_leaf_size);
        auto tree_end_time=timing_now();
        printf("KD-tree blocks: %llu, time: %f s\n",(unsigned long long)tree.get_block_num(),chrono::duration<double>(tree_end_time-generation_start_time).count());
        generate_prediction_structure_and_weights(tree,point_ids,min_coord,max_coord,prediction_structure_vec.front(),generation_start_time,uses_rbf);
        if(keeps_prediction_structure_trees)
        {
            keep_prediction_structure_tree(tree);
            prediction_structure_tree_vec.assign(1,tree.structure);
        }
        print_dag_depth();
    }

    // 预测结构建好以后留下它的kd树，给自动pipeline选择取样本块用。只要节点、包围盒和点的顺序，kd树里的坐标副本不再需要，释放掉
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::keep_prediction_structure_tree(block_tree_c<T_coord>&tree)
    {
        vector<T_coord>().swap(tree.structure->tree_order_coord_array.data);
    }

    // 统计预测DAG的深度。不参考任何点的点在第0层，其余点的层号是它的参考点里最大的层号加1。
    // 外部参考点的值事先已知，不计入。各partition互不参考、同时做，所以第l步能同时处理所有partition里第l层的点，
    // 总步数是最深的partition的层数。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::print_dag_depth() const
    {
        // GPU换好参考点时，参考点是全部结构连在一起的预测顺序下标，否则是点编号
        vector<uint32_t> layers(point_num,0);
        vector<uint64_t> step_widths;
        uint32_t min_depth=UINT32_MAX,max_depth=0;
        uint64_t prediction_order_offset=0;
        for(const prediction_structure_c<T_calc>&structure:prediction_structure_vec)
        {
            uint32_t depth=0;
            for(uint64_t prediction_index=0;prediction_index<structure.target_ids.size();prediction_index++)
            {
                uint32_t layer=0;
                uint64_t reference_end=structure.reference_offsets[prediction_index+1];
                for(uint64_t k=structure.reference_offsets[prediction_index];k<reference_end;k++)
                {
                    uint32_t reference_id=(uint32_t)structure.reference_ids[k];
                    if(reference_id<point_num)
                        layer=max(layer,layers[reference_id]+1);
                }
                if(gpu_references_in_prediction_order)
                    layers[prediction_order_offset+prediction_index]=layer;
                else
                    layers[structure.target_ids[prediction_index]]=layer;
                depth=max(depth,layer+1);
                if(step_widths.size()<=layer)
                    step_widths.resize(layer+1,0);
                step_widths[layer]++;
            }
            prediction_order_offset+=structure.target_ids.size();
            min_depth=min(min_depth,depth);
            max_depth=max(max_depth,depth);
        }
        vector<uint64_t> sorted_widths=step_widths;
        sort(sorted_widths.begin(),sorted_widths.end());
        printf("In-slice DAG depth: structures=%zu, min_depth=%u, max_depth=%u, mean_step_width=%.1f, "
            "median_step_width=%llu, min_step_width=%llu\n",prediction_structure_vec.size(),min_depth,max_depth,
            (double)point_num/max_depth,(unsigned long long)sorted_widths[sorted_widths.size()/2],
            (unsigned long long)sorted_widths.front());
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_prediction_structure_and_weights(block_tree_c<T_coord>&tree,const vector<int>&point_ids,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,prediction_structure_c<T_calc>&structure,chrono::steady_clock::time_point generation_start_time,bool uses_rbf)
    {
        if(point_ids.empty())
            throw runtime_error("预测标签不能为空");
        if(ordering_scope=="global")
            generate_global_prediction_structure_and_weights(tree,point_ids,active_min_coord,active_max_coord,structure,generation_start_time,uses_rbf);
        else if(ordering_scope=="forward")
            generate_forward_prediction_structure_and_weights(tree,point_ids,active_min_coord,active_max_coord,structure,generation_start_time,uses_rbf);
        else
            generate_local_prediction_structure_and_weights(tree,point_ids,active_min_coord,active_max_coord,structure,generation_start_time,uses_rbf);
        // 多个partition或标签会依次覆盖同一个文件，因此可视化时只使用一个partition、一个标签
        if(!coding_order_output_path.empty())
            write_binary_file(coding_order_output_path,structure.target_ids.data(),structure.target_ids.size());
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_global_prediction_structure_and_weights(block_tree_c<T_coord>&tree,const vector<int>&point_ids,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,prediction_structure_c<T_calc>&structure,chrono::steady_clock::time_point generation_start_time,bool uses_rbf)
    {
        vector<vector<int>> target_id_groups(1,point_ids);
        auto&target_ids=structure.target_ids;
        auto&reference_ids=structure.reference_ids;
        auto&reference_offsets=structure.reference_offsets;
        auto&prediction_weights=structure.prediction_weights;
        auto&rbf_fallback_flags=structure.rbf_fallback_flags;
        uint32_t active_point_num=point_ids.size();
        printf("Arranging global prediction order\n");
        // global排序会倒序写入参考关系，因此先为每个预测位置确定固定的连续数组区间。
        reference_offsets.resize((uint64_t)active_point_num+1);
        reference_offsets[0]=0;
        for(uint32_t prediction_index=0;prediction_index<active_point_num;prediction_index++)
            reference_offsets[prediction_index+1]=reference_offsets[prediction_index]+min<uint32_t>(prediction_index,rbf_reference_num);
        reference_ids.resize(reference_offsets.back());
        prediction_weights.clear();
        rbf_fallback_flags.clear();
        if(ordering_head_num>0)
        {
            // 分了partition时，生成预测序列和找参考点都在这个partition的整数网格上做（见canonical_math.hpp），和GPU版本相同。网格原点是partition包围盒的下角
            partition_grid_c grid;
            if(partition_num>0)
            {
                uint32_t bits=partition_grid_bit_num;
                if(bits==0)
                    throw runtime_error("分了partition但没有确定网格位数");
                block_tree_structure_c<T_coord>&tree_structure=*tree.structure;
                vector<float> lower(dim),upper(dim);
                for(uint32_t d=0;d<dim;d++)
                {
                    lower[d]=(float)tree.get_block_min_coord(0)[d];
                    upper[d]=(float)tree.get_block_max_coord(0)[d];
                }
                double spacing=partition_grid_spacing(lower.data(),upper.data(),dim,bits);
                grid.coords.resize((uint64_t)tree_structure.tree_order_coord_array.n0*dim);
                for(uint32_t tree_id=0;tree_id<tree_structure.tree_order_coord_array.n0;tree_id++)
                    for(uint32_t d=0;d<dim;d++)
                        grid.coords[(uint64_t)tree_id*dim+d]=(int32_t)partition_grid_cell((float)tree_structure.tree_order_coord_array[tree_id][d],lower[d],spacing,bits);
                grid.bounds.resize(tree_structure.block_coord_bounds.size());
                for(uint64_t index=0;index<grid.bounds.size();index++)
                    grid.bounds[index]=(int32_t)partition_grid_cell((float)tree_structure.block_coord_bounds[index],lower[index%dim],spacing,bits);
            }
            sort_targets_by_multi_head_reverse_construction(tree,active_min_coord,active_max_coord,target_id_groups.front(),structure,partition_num>0?&grid:nullptr);
        }
        else
            sort_targets_by_reverse_msd<true>(tree,tree,active_min_coord,active_max_coord,target_id_groups,structure);
        target_ids=move(target_id_groups.front());

        auto reference_generation_start_time=timing_now();
        printf("Preparing prediction weights from DAG coordinates\n");
        if(uses_rbf)
            generate_batched_rbf_weights(target_ids,reference_ids,reference_offsets,prediction_weights,rbf_fallback_flags);
        printf("Reused sorting candidate queries for prediction references: %llu targets, squared distances: %llu, additional kd-tree queries: 0\n",(unsigned long long)(active_point_num-1),(unsigned long long)reference_ids.size());
        auto end_time=timing_now();
        printf("Prediction reference generation time: %f s\n",chrono::duration<double>(end_time-reference_generation_start_time).count());
        printf("Generated %llu prediction entries, total time: %f s\n",(unsigned long long)target_ids.size(),chrono::duration<double>(end_time-generation_start_time).count());
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_local_prediction_structure_and_weights(block_tree_c<T_coord>&tree,const vector<int>&point_ids,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,prediction_structure_c<T_calc>&structure,chrono::steady_clock::time_point generation_start_time,bool uses_rbf)
    {
        vector<vector<int>> target_id_groups(prediction_round_num);
        auto&target_ids=structure.target_ids;
        auto&reference_ids=structure.reference_ids;
        auto&reference_offsets=structure.reference_offsets;
        auto&prediction_weights=structure.prediction_weights;
        auto&rbf_fallback_flags=structure.rbf_fallback_flags;
        uint32_t active_point_num=point_ids.size();
        printf("Arranging local prediction rounds\n");
        vector<int> shuffled_ids=point_ids;
        mt19937 rng(0);
        shuffle(shuffled_ids.begin(),shuffled_ids.end(),rng);
        uint64_t previous_end=0;
        vector<uint32_t> round_target_num_vec=get_round_target_num_vec(active_point_num);
        printf("Round size growth ratio: %.9g\n",round_size_growth_ratio_experimental);
        for(uint32_t round_id=0;round_id<prediction_round_num;round_id++)
        {
            uint64_t current_end=previous_end+round_target_num_vec[round_id];
            target_id_groups[round_id].assign(shuffled_ids.begin()+previous_end,shuffled_ids.begin()+current_end);
            previous_end=current_end;
            printf("Round %u target num: %llu\n",round_id,(unsigned long long)target_id_groups[round_id].size());
        }
        if(previous_end!=active_point_num)
            throw runtime_error("预测轮次没有覆盖所有点");

        target_ids.clear();
        reference_ids.clear();
        reference_offsets.clear();
        reference_offsets.push_back(0);
        prediction_weights.clear();
        rbf_fallback_flags.clear();
        target_ids.reserve(active_point_num);
        reference_ids.reserve((uint64_t)active_point_num*rbf_reference_num);
        reference_offsets.reserve((uint64_t)active_point_num+1);
        if(uses_rbf)
            prediction_weights.reserve((uint64_t)active_point_num*rbf_reference_num);
        block_tree_c<T_coord> reference_tree(tree);
        sort_targets_by_reverse_msd<false>(tree,reference_tree,active_min_coord,active_max_coord,target_id_groups,structure);

        // local排序阶段只确定目标顺序；按照正向轮次重新遍历，才能得到真正已经可用的参考点。
        auto reference_generation_start_time=timing_now();
        printf("Generating prediction references\n");
        tree.clear_all_valid_num();
        for(uint32_t round_id=0;round_id<prediction_round_num;round_id++)
            for(int pred_id:target_id_groups[round_id])
            {
                target_ids.push_back(pred_id);
                vector<int> ref_ids;
                nearest_queue_c<T_coord> nearest_queue;
                tree.find_original_nearest(nearest_queue,coord_array,rbf_reference_num,0,coord_array[pred_id],true);
                ref_ids.reserve(nearest_queue.size());
                while(!nearest_queue.empty())
                {
                    ref_ids.push_back(nearest_queue.top().second);
                    nearest_queue.pop();
                }
                reverse(ref_ids.begin(),ref_ids.end());
                reference_ids.insert(reference_ids.end(),ref_ids.begin(),ref_ids.end());
                reference_offsets.push_back(reference_ids.size());
                tree.update_point_valid_num_to_root(pred_id,1);
            }
        if(uses_rbf)
            generate_batched_rbf_weights(target_ids,reference_ids,reference_offsets,prediction_weights,rbf_fallback_flags);
        auto end_time=timing_now();
        printf("Prediction reference generation time: %f s\n",chrono::duration<double>(end_time-reference_generation_start_time).count());
        printf("Generated %llu prediction entries, total time: %f s\n",(unsigned long long)target_ids.size(),chrono::duration<double>(end_time-generation_start_time).count());
    }

    // 消融实验：正向构造DAG，即论文中先于反向消去的直观做法。每个预测目标需要两次kd-tree查询：
    // 一次在已编码点中找它的参考点（结果同时用于给候选打分），一次在未编码点中找下一个目标的候选。
    // 选点规则与反向MSD消去相同：候选是当前目标附近ordering_candidate_num个未编码点，选其中离最近已编码点最近的一个
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_forward_prediction_structure_and_weights(block_tree_c<T_coord>&tree,const vector<int>&point_ids,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,prediction_structure_c<T_calc>&structure,chrono::steady_clock::time_point generation_start_time,bool uses_rbf)
    {
        auto&target_ids=structure.target_ids;
        auto&reference_ids=structure.reference_ids;
        auto&reference_offsets=structure.reference_offsets;
        uint32_t active_point_num=point_ids.size();
        printf("Arranging forward prediction order\n");
        auto sorting_start_time=timing_now();
        target_ids.clear();
        target_ids.reserve(active_point_num);
        reference_ids.clear();
        reference_ids.reserve((uint64_t)active_point_num*rbf_reference_num);
        reference_offsets.assign(1,0);
        reference_offsets.reserve((uint64_t)active_point_num+1);
        structure.prediction_weights.clear();
        structure.rbf_fallback_flags.clear();
        // tree标记未编码点，compressed_tree标记已编码点，两者共用树结构
        tree.clear_all_valid_num();
        for(int point_id:point_ids)
            tree.set_point_valid(point_id,true);
        tree.update_all_valid_num(0);
        block_tree_c<T_coord> compressed_tree(tree);
        compressed_tree.clear_all_valid_num();
        compressed_tree.update_all_valid_num(0);
        vector<T_coord> center_coord(dim);
        for(uint32_t dimension=0;dimension<dim;dimension++)
            center_coord[dimension]=(active_min_coord[dimension]+active_max_coord[dimension])/2;
        uint32_t compressed_query_num=max(ordering_candidate_num,rbf_reference_num)+1;
        nearest_queue_c<T_coord> uncompressed_queue,compressed_queue,score_queue;
        vector<pair<T_coord,int>> compressed_neighbors;
        uint64_t query_num=1,fallback_query_num=0;
        // 第一个目标取离包围盒中心最近的点
        tree.find_original_nearest(uncompressed_queue,coord_array,1,0,center_coord.data(),true);
        int current_id=uncompressed_queue.top().second;
        uncompressed_queue.pop();
        while(true)
        {
            target_ids.push_back(current_id);
            tree.update_point_valid_num_to_root(current_id,-1);
            compressed_tree.update_point_valid_num_to_root(current_id,1);
            uint32_t compressed_num=(uint32_t)target_ids.size();
            // 第一次查询：当前目标附近的已编码点。除去它自身后，最近的rbf_reference_num个就是它的参考点
            compressed_tree.find_original_nearest(compressed_queue,coord_array,min(compressed_query_num,compressed_num),0,coord_array[current_id],true);
            query_num++;
            compressed_neighbors.clear();
            while(!compressed_queue.empty())
            {
                if(compressed_queue.top().second!=current_id)
                    compressed_neighbors.push_back(compressed_queue.top());
                compressed_queue.pop();
            }
            reverse(compressed_neighbors.begin(),compressed_neighbors.end());
            uint32_t ref_num=min<uint32_t>(rbf_reference_num,(uint32_t)compressed_neighbors.size());
            for(uint32_t ref_index=0;ref_index<ref_num;ref_index++)
                reference_ids.push_back(compressed_neighbors[ref_index].second);
            reference_offsets.push_back(reference_ids.size());
            if(compressed_num==active_point_num)
                break;
            // 第二次查询：当前目标附近的未编码点，作为下一个目标的候选
            tree.find_original_nearest(uncompressed_queue,coord_array,min(ordering_candidate_num,active_point_num-compressed_num),0,coord_array[current_id],true);
            query_num++;
            // 第一次查询结果以外的已编码点到当前目标的距离不小于query_radius，由三角不等式，它们到距当前目标r的候选的距离不小于query_radius-r
            bool all_compressed_known=compressed_neighbors.size()+1==compressed_num;
            T_coord query_radius=compressed_neighbors.empty()?0:sqrt(compressed_neighbors.back().first);
            int best_id=-1;
            T_coord best_score=numeric_limits<T_coord>::infinity(),best_route=numeric_limits<T_coord>::infinity();
            while(!uncompressed_queue.empty())
            {
                int candidate_id=uncompressed_queue.top().second;
                T_coord route=uncompressed_queue.top().first;
                uncompressed_queue.pop();
                T_coord score=route;
                for(const auto&neighbor:compressed_neighbors)
                    score=min(score,get_dist_to_coord(coord_array[candidate_id],coord_array[neighbor.second],dim));
                T_coord guaranteed_radius=all_compressed_known?numeric_limits<T_coord>::infinity():(query_radius-sqrt(route))*(T_coord)0.999;
                if(!(guaranteed_radius>0&&score<guaranteed_radius*guaranteed_radius))
                {
                    compressed_tree.find_original_nearest(score_queue,coord_array,1,0,coord_array[candidate_id],true);
                    score=score_queue.top().first;
                    score_queue.pop();
                    fallback_query_num++;
                }
                if(best_id==-1||score<best_score||(score==best_score&&route<best_route))
                {
                    best_id=candidate_id;
                    best_score=score;
                    best_route=route;
                }
            }
            current_id=best_id;
        }
        printf("Forward ordering kd-tree queries: %llu, score fallback queries: %llu\n",(unsigned long long)query_num,(unsigned long long)fallback_query_num);
        printf("Target sorting time: %f s\n",seconds_since(sorting_start_time));
        auto reference_generation_start_time=timing_now();
        if(uses_rbf)
            generate_batched_rbf_weights(target_ids,reference_ids,reference_offsets,structure.prediction_weights,structure.rbf_fallback_flags);
        auto end_time=timing_now();
        printf("Prediction reference generation time: %f s\n",chrono::duration<double>(end_time-reference_generation_start_time).count());
        printf("Generated %llu prediction entries, total time: %f s\n",(unsigned long long)target_ids.size(),chrono::duration<double>(end_time-generation_start_time).count());
    }

    // 反向MSD消去：从预测顺序的最后一个点开始，倒着确定预测顺序。
    // MSD（mean squared distance）指一个点到离它最近的ordering_score_max_ref_num个剩余点的平均平方距离，正式配置只用1个点，即到最近剩余点的平方距离。
    // 每一步在上一个被消去点附近取ordering_candidate_num个剩余点作为候选，把MSD最小的候选消去，作为剩余点中最后预测的点。MSD小说明它在剩余点中仍有很近的参考点。
    // 消去顺序倒过来就是预测顺序。一个点被消去时，所有剩余点都排在它前面，所以它的最近剩余点就是它在DAG中的参考点。
    // global_order=true时target_tree和reference_tree是同一棵树，全部点一起排序。
    // global_order=false用于local多轮排序：target_tree只含当前轮的目标，reference_tree还含更早的轮次，因此从最后一轮开始倒着排。
    template<typename T_coord,typename T_data>
    template<bool global_order>
    void param_c<T_coord,T_data>::sort_targets_by_reverse_msd(block_tree_c<T_coord>&target_tree,block_tree_c<T_coord>&reference_tree,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,vector<vector<int>>&target_id_groups,prediction_structure_c<T_calc>&structure)
    {
        auto&reference_ids=structure.reference_ids;
        auto&reference_offsets=structure.reference_offsets;
        uint32_t active_point_num=target_tree.structure->tree_id_to_original_id.size();
        uint32_t ordering_neighbor_query_num=max(ordering_candidate_num,rbf_reference_num);
        bool use_candidate_score_geometry_reuse=global_order&&ordering_score_max_ref_num==1&&ordering_score_min_ref_num==1&&ordering_neighbor_query_num>=2;
        bool share_validity_tree=&reference_tree==&target_tree;
        vector<T_coord> center_coord(dim);
        for(uint32_t dimension=0;dimension<dim;dimension++)
            center_coord[dimension]=(active_min_coord[dimension]+active_max_coord[dimension])/2;
        auto sorting_start_time=timing_now();
        if constexpr(global_order)
            printf("Sorting global prediction targets\n");
        else
            printf("Sorting targets in each local round\n");
        if(share_validity_tree)
            printf("Global MSD: target and scoring queries share one kd-tree validity state\n");
        printf("Using reverse MSD elimination with %u nearby candidates and %u references\n",ordering_candidate_num,rbf_reference_num);
        uint32_t score_query_neighbor_num=min<uint64_t>((uint64_t)ordering_score_max_ref_num+1,active_point_num);
        // MSD评分缓存按tree_id索引：cached_score_ref_ids保存每个点上次算MSD时用到的评分参考点，reference_is_valid标记一个点是否尚未被消去。
        {
            vector<T_coord> cached_msd_scores;
            vector<uint32_t> cached_ref_counts;
            vector<uint8_t> score_cache_initialized;
            vector<uint8_t> reference_is_valid;
            vector<int> cached_score_ref_ids;
            uint64_t score_cache_hit_num=0,score_cache_reduced_ref_hit_num=0,score_cache_miss_num=0;
            uint64_t candidate_kd_query_num=0;
            uint64_t score_candidate_geometry_certified_num=0,score_candidate_geometry_checked_num=0;
            uint64_t candidate_kd_sample_ns=0,candidate_kd_sample_num=0,score_kd_sample_ns=0,score_kd_sample_num=0;
            cached_msd_scores.resize(active_point_num);
            cached_ref_counts.resize(active_point_num);
            score_cache_initialized.assign(active_point_num,0);
            reference_is_valid.assign(active_point_num,1);
            cached_score_ref_ids.resize((uint64_t)active_point_num*score_query_neighbor_num);
            printf("MSD ordering candidates: %u, queried neighbors: %u, scoring references: %u, cache refill threshold: %u\n",ordering_candidate_num,ordering_neighbor_query_num,ordering_score_max_ref_num,ordering_score_min_ref_num);
            bool has_selected_initial_target=false;
            // local必须先排序后面的轮次，使评分参考集合包含所有更早的轮次。
            for(int round_id=(int)target_id_groups.size()-1;round_id>=0;round_id--)
            {
                auto &target_ids=target_id_groups[round_id];
                if(target_ids.empty())
                    continue;
                target_tree.clear_all_valid_num();
                for(int target_id:target_ids)
                    target_tree.set_point_valid(target_id,true);
                target_tree.update_all_valid_num(0);
                vector<int> reverse_order_target_ids;
                reverse_order_target_ids.reserve(target_ids.size());
                T_coord *candidate_query_coord=center_coord.data();
                int previous_selected_target_id=-1;
                nearest_queue_c<T_coord> candidate_queue;
                nearest_queue_c<T_coord> score_ref_queue;
                vector<pair<T_coord,int>> queried_neighbor_group;
                vector<T_coord> current_target_ref_squared_distances;
                if(use_candidate_score_geometry_reuse)
                    queried_neighbor_group.reserve(ordering_neighbor_query_num);
                // 开启print_compression_stage_time时，每256次kd-tree查询抽一次计时，用来估计平均查询耗时，不影响排序结果。
                auto query_score_references=[&](int candidate_id)
                {
                    auto execute_query=[&]()
                    {
                        reference_tree.find_original_nearest(score_ref_queue,coord_array,score_query_neighbor_num,0,coord_array[candidate_id],true);
                    };
                    if(print_compression_stage_time&&(score_cache_miss_num&255)==0)
                    {
                        auto query_start=timing_now();
                        execute_query();
                        score_kd_sample_ns+=chrono::duration_cast<chrono::nanoseconds>(timing_now()-query_start).count();
                        score_kd_sample_num++;
                    }
                    else
                        execute_query();
                };
                while(reverse_order_target_ids.size()<target_ids.size())
                {
                    uint32_t remaining_target_num=(uint32_t)(target_ids.size()-reverse_order_target_ids.size());
                    uint32_t queried_neighbor_num=min(ordering_neighbor_query_num,remaining_target_num);
                    if(print_compression_stage_time&&(candidate_kd_query_num&255)==0)
                    {
                        auto query_start=timing_now();
                        target_tree.find_original_nearest(candidate_queue,coord_array,queried_neighbor_num,0,candidate_query_coord,true);
                        candidate_kd_sample_ns+=chrono::duration_cast<chrono::nanoseconds>(timing_now()-query_start).count();
                        candidate_kd_sample_num++;
                    }
                    else
                        target_tree.find_original_nearest(candidate_queue,coord_array,queried_neighbor_num,0,candidate_query_coord,true);
                    candidate_kd_query_num++;
                    if(candidate_queue.empty())
                        throw runtime_error("无法找到尚未剔除的预测目标");
                    if constexpr(global_order)
                    {
                        // 这次候选查询以上一个被消去的点为中心，而它刚从树中删除，查询只返回排在它前面的剩余点。
                        // 因此查询结果中最近的rbf_reference_num个点正是它在DAG中的参考点，同一次查询既给出本轮候选，又给出上一个点的参考关系，不需要再查kd-tree。
                        // 它被消去前剩余remaining_target_num个点，所以它的预测序号是remaining_target_num。参考点按距离从近到远存放，第0个是最近点。
                        // queried_neighbor_group按距离从远到近记录这次查询的全部结果，供下面的三角不等式剪枝使用。
                        if(previous_selected_target_id>=0)
                        {
                            nearest_queue_c<T_coord> ref_queue=candidate_queue;
                            if(use_candidate_score_geometry_reuse)
                                queried_neighbor_group.clear();
                            uint32_t keep_num=min<uint32_t>(rbf_reference_num,ref_queue.size());
                            while(ref_queue.size()>keep_num)
                            {
                                if(use_candidate_score_geometry_reuse)
                                    queried_neighbor_group.push_back(ref_queue.top());
                                ref_queue.pop();
                            }
                            uint32_t prediction_index=remaining_target_num;
                            uint64_t ref_begin=reference_offsets[prediction_index];
                            if(reference_offsets[prediction_index+1]-ref_begin!=keep_num)
                                throw runtime_error("全局排序参考点数量与最终DAG位置不一致");
                            for(uint32_t ref_index=keep_num;ref_index>0;ref_index--)
                            {
                                if(use_candidate_score_geometry_reuse)
                                    queried_neighbor_group.push_back(ref_queue.top());
                                uint64_t ref_offset=ref_begin+ref_index-1;
                                int ref_id=ref_queue.top().second;
                                reference_ids[ref_offset]=ref_id;
                                ref_queue.pop();
                            }
                        }
                    }
                    while(candidate_queue.size()>ordering_candidate_num)
                        candidate_queue.pop();
                    int selected_target_id=-1;
                    T_coord best_path_squared_distance=numeric_limits<T_coord>::infinity();
                    if(!has_selected_initial_target)
                    {
                        // 第一个反向目标仅由包围盒中心确定，后续目标再使用MSD评分。
                        while(!candidate_queue.empty())
                        {
                            int candidate_id=candidate_queue.top().second;
                            T_coord path_squared_distance=candidate_queue.top().first;
                            candidate_queue.pop();
                            if(selected_target_id==-1||path_squared_distance<best_path_squared_distance)
                            {
                                selected_target_id=candidate_id;
                                best_path_squared_distance=path_squared_distance;
                            }
                        }
                        has_selected_initial_target=true;
                    }
                    else
                    {
                        T_coord best_msd=numeric_limits<T_coord>::infinity();
                        while(!candidate_queue.empty())
                        {
                            int candidate_id=candidate_queue.top().second;
                            T_coord path_squared_distance=candidate_queue.top().first;
                            candidate_queue.pop();
                            int candidate_tree_id=target_tree.get_tree_id(candidate_id);
                            if(candidate_tree_id<0)
                                throw runtime_error("MSD候选点不属于当前标签");
                            uint64_t cache_begin=(uint64_t)candidate_tree_id*score_query_neighbor_num;
                            uint32_t cached_ref_num=cached_ref_counts[candidate_tree_id],valid_cached_ref_num=0;
                            bool cache_was_initialized=score_cache_initialized[candidate_tree_id];
                            bool reference_list_unchanged=false;
                            if(cache_was_initialized)
                            {
                                for(uint32_t ref_index=0;ref_index<cached_ref_num;ref_index++)
                                {
                                    int cached_ref_id=cached_score_ref_ids[cache_begin+ref_index];
                                    int cached_ref_tree_id=reference_tree.get_tree_id(cached_ref_id);
                                    if(cached_ref_tree_id>=0&&reference_is_valid[cached_ref_tree_id])
                                    {
                                        cached_score_ref_ids[cache_begin+valid_cached_ref_num]=cached_ref_id;
                                        valid_cached_ref_num++;
                                    }
                                }
                                reference_list_unchanged=valid_cached_ref_num==cached_ref_num;
                            }
                            uint32_t required_cached_ref_num=min(ordering_score_min_ref_num,cached_ref_num);
                            bool cache_valid=score_cache_initialized[candidate_tree_id]&&cached_ref_num>0&&valid_cached_ref_num>=required_cached_ref_num;
                            T_coord candidate_msd;
                            // 优先复用仍然有效的评分参考点，避免再次查询kd-tree。
                            // 剩余点只会减少，所以缓存的参考点全部未被消去时，它们仍是最近的剩余点，MSD不变，可直接复用。
                            // 部分参考点被消去时，只要还剩至少ordering_score_min_ref_num个，就用剩下的参考点重算MSD，这时结果是近似值。
                            // 正式配置的评分参考点数和重查阈值都是1，缓存失效时一定重新查询，因此结果是精确的。
                            if(cache_valid)
                            {
                                if(reference_list_unchanged)
                                    candidate_msd=cached_msd_scores[candidate_tree_id];
                                else
                                {
                                    T_coord squared_distance_sum=0;
                                    for(uint32_t ref_index=0;ref_index<valid_cached_ref_num;ref_index++)
                                        squared_distance_sum+=get_dist_to_coord(coord_array[candidate_id],coord_array[cached_score_ref_ids[cache_begin+ref_index]],dim);
                                    candidate_msd=squared_distance_sum/valid_cached_ref_num;
                                    cached_msd_scores[candidate_tree_id]=candidate_msd;
                                    cached_ref_counts[candidate_tree_id]=valid_cached_ref_num;
                                    score_cache_reduced_ref_hit_num++;
                                }
                                score_cache_hit_num++;
                            }
                            else
                            {
                                // global一点MSD可先用本轮候选几何严格证明最近点；无法证明时才查询kd-tree。
                                // 记上一个被消去的点为q，本轮查询返回的点中离q最远的距离为R，候选点c到q的距离为r。
                                // 查询结果以外的剩余点p满足|pq|>=R，由三角不等式得|pc|>=|pq|-|qc|>=R-r。
                                // 所以如果查询结果中离c最近的点距离小于R-r，它就是c在全部剩余点中的最近点。
                                // 系数0.999为浮点误差留出余量。查询结果已包含全部剩余点时，不存在p，半径视为无穷大。
                                bool certified_nearest=false;
                                int certified_ref_id=-1;
                                T_coord certified_squared_dist=numeric_limits<T_coord>::infinity();
                                if(use_candidate_score_geometry_reuse&&queried_neighbor_group.size()>1)
                                {
                                    score_candidate_geometry_checked_num++;
                                    T_coord query_radius=sqrt(queried_neighbor_group.front().first);
                                    T_coord candidate_radius=sqrt(path_squared_distance);
                                    T_coord guaranteed_radius=(query_radius-candidate_radius)*(T_coord)0.999;
                                    if(queried_neighbor_group.size()==remaining_target_num)
                                        guaranteed_radius=numeric_limits<T_coord>::infinity();
                                    if(guaranteed_radius>0)
                                    {
                                        for(const auto&peer:queried_neighbor_group)
                                        {
                                            if(peer.second==candidate_id)
                                                continue;
                                            T_coord squared_dist=get_dist_to_coord(coord_array[candidate_id],coord_array[peer.second],dim);
                                            if(squared_dist<certified_squared_dist)
                                            {
                                                certified_squared_dist=squared_dist;
                                                certified_ref_id=peer.second;
                                            }
                                        }
                                        certified_nearest=certified_ref_id>=0&&certified_squared_dist<guaranteed_radius*guaranteed_radius;
                                    }
                                }
                                if(certified_nearest)
                                {
                                    candidate_msd=certified_squared_dist;
                                    cached_msd_scores[candidate_tree_id]=certified_squared_dist;
                                    cached_score_ref_ids[cache_begin]=certified_ref_id;
                                    cached_ref_counts[candidate_tree_id]=1;
                                    score_cache_initialized[candidate_tree_id]=1;
                                    score_candidate_geometry_certified_num++;
                                }
                                else
                                {
                                    query_score_references(candidate_id);
                                    T_coord squared_distance_sum=0;
                                    uint32_t ref_num=0;
                                    while(!score_ref_queue.empty())
                                    {
                                        int ref_id=score_ref_queue.top().second;
                                        T_coord squared_dist=score_ref_queue.top().first;
                                        score_ref_queue.pop();
                                        if(ref_id!=candidate_id)
                                        {
                                            squared_distance_sum+=squared_dist;
                                            cached_score_ref_ids[cache_begin+ref_num]=ref_id;
                                            ref_num++;
                                        }
                                    }
                                    candidate_msd=ref_num>0?squared_distance_sum/ref_num:numeric_limits<T_coord>::infinity();
                                    cached_msd_scores[candidate_tree_id]=candidate_msd;
                                    cached_ref_counts[candidate_tree_id]=ref_num;
                                    score_cache_initialized[candidate_tree_id]=1;
                                    score_cache_miss_num++;
                                }
                            }
                            bool path_is_shorter=path_squared_distance<best_path_squared_distance;
                            bool candidate_is_better=selected_target_id==-1||candidate_msd<best_msd||(candidate_msd==best_msd&&path_is_shorter);
                            if(candidate_is_better)
                            {
                                selected_target_id=candidate_id;
                                best_msd=candidate_msd;
                                best_path_squared_distance=path_squared_distance;
                            }
                        }
                    }
                    reverse_order_target_ids.push_back(selected_target_id);
                    target_tree.update_point_valid_num_to_root(selected_target_id,-1);
                    if(!share_validity_tree)
                        reference_tree.update_point_valid_num_to_root(selected_target_id,-1);
                    int selected_reference_tree_id=reference_tree.get_tree_id(selected_target_id);
                    if(selected_reference_tree_id<0)
                        throw runtime_error("MSD选中的目标不属于参考标签");
                    reference_is_valid[selected_reference_tree_id]=0;
                    previous_selected_target_id=selected_target_id;
                    candidate_query_coord=coord_array[selected_target_id];
                }
                reverse(reverse_order_target_ids.begin(),reverse_order_target_ids.end());
                target_ids.swap(reverse_order_target_ids);
                printf("Reverse-sorted round %u\n",round_id);
            }
            printf("MSD ordering score cache: %llu hits, %llu misses\n",(unsigned long long)score_cache_hit_num,(unsigned long long)score_cache_miss_num);
            if(print_compression_stage_time)
            {
                double candidate_kd_mean_us=candidate_kd_sample_num?0.001*(double)candidate_kd_sample_ns/candidate_kd_sample_num:0;
                double score_kd_mean_us=score_kd_sample_num?0.001*(double)score_kd_sample_ns/score_kd_sample_num:0;
                printf("MSD ordering KD query sample: candidate=%llu/%llu,mean=%.3f us; score=%llu/%llu,mean=%.3f us\n",(unsigned long long)candidate_kd_sample_num,(unsigned long long)candidate_kd_query_num,candidate_kd_mean_us,(unsigned long long)score_kd_sample_num,(unsigned long long)score_cache_miss_num,score_kd_mean_us);
            }
            if(use_candidate_score_geometry_reuse)
                printf("MSD candidate-geometry score reuse: checked=%llu,certified=%llu,candidate_kd_queries=%llu,score_kd_queries=%llu,total_kd_queries=%llu\n",(unsigned long long)score_candidate_geometry_checked_num,(unsigned long long)score_candidate_geometry_certified_num,(unsigned long long)candidate_kd_query_num,(unsigned long long)score_cache_miss_num,(unsigned long long)(candidate_kd_query_num+score_cache_miss_num));
            printf("MSD ordering reduced-reference cache hits: %llu\n",(unsigned long long)score_cache_reduced_ref_hit_num);
        }

        auto sorting_end_time=timing_now();
        printf("Target sorting time: %f s\n",chrono::duration<double>(sorting_end_time-sorting_start_time).count());
    }
}
