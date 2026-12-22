// 反向构造：从“全部点都已压缩”开始，每一步把一个已压缩点标记为未压缩，得到倒着的预测序列。
// 这份CPU实现是GPU版本的对照基准，所有选择都只取决于坐标和点编号，与遍历顺序无关，GPU版本应得到逐位相同的结果。
#pragma once

namespace unsz
{
    // 整数网格上的搜索：点坐标和节点包围盒都是整数格点坐标，距离平方用64位整数算，没有舍入，转成double也是精确的。
    // scale是查询坐标相对格点坐标的倍数：查询点是格点时为1；查询点是包围盒中心时传下角加上角、scale为2，
    // 格点和包围盒也乘2再比较，半整数的中心也能精确表示，距离都是实际的4倍，远近顺序不变
    template<typename T_coord,typename T_query>
    void find_nearest_on_grid(block_tree_c<T_coord>&tree,uint32_t nearest_num,const T_query*query,int64_t scale,
        const partition_grid_c&grid,vector<pair<double,int>>&result)
    {
        uint32_t dim=tree.dim;
        find_canonical_nearest(tree,nearest_num,[&](uint32_t tree_id)
        {
            const int32_t*coord=grid.coords.data()+(uint64_t)tree_id*dim;
            int64_t sum=0;
            for(uint32_t d=0;d<dim;d++)
            {
                int64_t difference=(int64_t)query[d]-scale*coord[d];
                sum+=difference*difference;
            }
            return (double)sum;
        },[&](int block_id)
        {
            const int32_t*lower=grid.bounds.data()+(uint64_t)block_id*2*dim,*upper=lower+dim;
            int64_t sum=0;
            for(uint32_t d=0;d<dim;d++)
            {
                int64_t value=query[d],scaled_lower=scale*lower[d],scaled_upper=scale*upper[d];
                int64_t difference=value<scaled_lower?scaled_lower-value:(value>scaled_upper?value-scaled_upper:0);
                sum+=difference*difference;
            }
            return (double)sum;
        },result);
    }

    // 输入target_ids是这棵kd树里的全部点，输出时改为预测序列。参考点按structure.reference_offsets的标准布局写进structure.reference_ids。
    // 每一步：
    // 1. 从当前预测目标出发，搜索ordering_candidate_num个最近的已压缩点作为候选点，
    //    其中最近的rbf_reference_num个是当前预测目标的参考点。
    // 2. 对每个候选点求它到最近的另一个已压缩点的距离：缓存仍有效时直接用，否则先用三角不等式证明，
    //    证明不了再做kd树搜索。三种办法得到的都是精确距离。
    // 3. 按canonical_math.hpp里的规则选一个候选点，标记为未压缩，它就是下一个预测目标。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::sort_targets_by_reverse_construction(block_tree_c<T_coord>&tree,
        vector<int>&target_ids,
        prediction_structure_c<T_calc>&structure,const partition_grid_c&grid)
    {
        auto sorting_start_time=timing_now();
        if(!tree.use_leaf_valid_mask)
            throw runtime_error("反向构造需要叶节点有效位图");
        vector<int>&reference_ids=structure.reference_ids;
        const auto&reference_offsets=structure.reference_offsets;
        uint32_t active_point_num=target_ids.size();
        uint32_t query_num=max(ordering_candidate_num,rbf_reference_num);
        tree.clear_all_valid_num();
        for(int target_id:target_ids)
            tree.set_point_valid(target_id,true);
        tree.update_all_valid_num(0);
        auto is_compressed=[&](int original_id){return tree.point_valid[tree.get_tree_id(original_id)]!=0;};
        auto point_grid=[&](int original_id){return grid.coords.data()+(uint64_t)tree.get_tree_id(original_id)*dim;};
        auto search_nearest=[&](uint32_t nearest_num,int original_id,vector<pair<double,int>>&result)
        {
            find_nearest_on_grid(tree,nearest_num,point_grid(original_id),1,grid,result);
        };
        auto grid_squared_distance=[&](int original_id1,int original_id2)
        {
            const int32_t*coord1=point_grid(original_id1),*coord2=point_grid(original_id2);
            int64_t sum=0;
            for(uint32_t d=0;d<dim;d++)
            {
                int64_t difference=coord1[d]-coord2[d];
                sum+=difference*difference;
            }
            return (double)sum;
        };
        // 每个点的缓存按tree_id存放：最近的已压缩点和到它的距离平方，cached_nearest_ids为-1表示没有缓存或者当时没有别的已压缩点
        vector<double> cached_distances(active_point_num);
        vector<int> cached_nearest_ids(active_point_num,-1),prediction_sequence(active_point_num);
        // 反向层号按tree_id存放，见canonical_math.hpp里的reverse_construction_layer_key
        vector<uint8_t> reverse_layers(active_point_num,0);
        uint32_t compressed_num=active_point_num;
        vector<pair<double,int>> candidates,search_result;
        vector<double> scores;
        uint64_t score_search_num=0,cache_hit_num=0,certified_num=0;
        // 起点是离包围盒中心最近的点。中心用下角加上角表示，是实际坐标的2倍，这样没有舍入
        vector<int64_t> doubled_center(dim);
        for(uint32_t d=0;d<dim;d++)
            doubled_center[d]=(int64_t)grid.bounds[d]+grid.bounds[dim+d];
        find_nearest_on_grid(tree,1,doubled_center.data(),2,grid,search_result);
        int target=search_result.front().second;
        while(true)
        {
            tree.update_point_valid_num_to_root(target,-1);
            compressed_num--;
            prediction_sequence[compressed_num]=target;
            // 1. 搜索候选点，最近的rbf_reference_num个是参考点，它们的反向层号至少是当前预测目标的层号加1
            search_nearest(min(query_num,compressed_num),target,candidates);
            uint8_t reference_layer=(uint8_t)min<uint32_t>(reverse_layers[tree.get_tree_id(target)]+1u,255u);
            for(uint32_t index=0;index<min<uint32_t>(rbf_reference_num,candidates.size());index++)
            {
                reference_ids[reference_offsets[compressed_num]+index]=candidates[index].second;
                uint8_t&layer=reverse_layers[tree.get_tree_id(candidates[index].second)];
                layer=max(layer,reference_layer);
            }
            if(compressed_num==0)
                break;
            if(candidates.size()>ordering_candidate_num)
                candidates.resize(ordering_candidate_num);
            // 2. 打分
            scores.resize(candidates.size());
            for(uint32_t candidate_index=0;candidate_index<candidates.size();candidate_index++)
            {
                int candidate_id=candidates[candidate_index].second;
                int candidate_tree_id=tree.get_tree_id(candidate_id);
                int cached_nearest_id=cached_nearest_ids[candidate_tree_id];
                // 缓存里的最近已压缩点还没被标记为未压缩时，它仍是最近的，因为已压缩点只会越来越少
                if(cached_nearest_id>=0&&is_compressed(cached_nearest_id))
                {
                    scores[candidate_index]=cached_distances[candidate_tree_id];
                    cache_hit_num++;
                    continue;
                }
                // 三角不等式：搜索结果以外的已压缩点p到当前预测目标的距离不小于R，候选点c到当前预测目标的距离是r，
                // 所以p到c的距离不小于R-r。搜索结果里离c最近的点比R-r近时，它就是c最近的已压缩点
                pair<double,int> nearest(numeric_limits<double>::infinity(),-1);
                bool certified=false;
                double guaranteed_radius=(sqrt(candidates.back().first)-sqrt(candidates[candidate_index].first))*0.999;
                if(candidates.size()==compressed_num)
                    guaranteed_radius=numeric_limits<double>::infinity();
                if(candidates.size()>1&&guaranteed_radius>0)
                {
                    for(const auto&peer:candidates)
                    {
                        if(peer.second==candidate_id)
                            continue;
                        pair<double,int> item(grid_squared_distance(candidate_id,peer.second),peer.second);
                        if(nearest.second<0||canonical_nearest_less(item,nearest))
                            nearest=item;
                    }
                    certified=nearest.first<guaranteed_radius*guaranteed_radius;
                }
                if(certified)
                    certified_num++;
                else
                {
                    // 搜索2个最近的已压缩点，其中一个通常是候选点自己
                    search_nearest(min<uint32_t>(2,compressed_num),candidate_id,search_result);
                    score_search_num++;
                    nearest={numeric_limits<double>::infinity(),-1};
                    for(const auto&item:search_result)
                        if(item.second!=candidate_id)
                        {
                            nearest=item;
                            break;
                        }
                }
                scores[candidate_index]=nearest.first;
                cached_distances[candidate_tree_id]=nearest.first;
                cached_nearest_ids[candidate_tree_id]=nearest.second;
            }
            // 3. 选点：先比层号，再比乘了随机数的分数，再比原分数、到当前预测目标的距离和点编号
            auto selection_key=[&](uint32_t index)
            {
                int point_id=candidates[index].second;
                return make_tuple(reverse_construction_layer_key(reverse_layers[tree.get_tree_id(point_id)]),
                    reverse_construction_score(scores[index],point_id),scores[index],candidates[index].first,point_id);
            };
            uint32_t best_index=0;
            for(uint32_t candidate_index=1;candidate_index<candidates.size();candidate_index++)
                if(selection_key(candidate_index)<selection_key(best_index))
                    best_index=candidate_index;
            target=candidates[best_index].second;
        }
        target_ids.swap(prediction_sequence);
        if(partition_num==0)
        {
            printf("Reverse construction searches: score=%llu,cache_hits=%llu,certified=%llu\n",
                (unsigned long long)score_search_num,
                (unsigned long long)cache_hit_num,(unsigned long long)certified_num);
            printf("Target sorting time: %f s\n",seconds_since(sorting_start_time));
        }
    }
}
