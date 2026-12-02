// 多头反向构造：H个头在同一棵kd树里同时做反向构造，每一步各把一个已压缩点标记为未压缩。
// 这份CPU实现是GPU版本的对照基准，所有选择都只取决于坐标和点编号，与遍历顺序无关，GPU版本应得到逐位相同的结果。
#pragma once

namespace unsz
{
    // 两点距离平方。逐维用fma累加，和GCC在-mfma下对get_dist_to_coord的编译结果一致，GPU上用fmaf可以得到逐位相同的值。
    template<typename T_coord>
    inline T_coord get_canonical_squared_distance(const T_coord*coord1,const T_coord*coord2,uint32_t dim)
    {
        T_coord dist=0;
        for(uint32_t d=0;d<dim;d++)
        {
            T_coord difference=coord1[d]-coord2[d];
            dist=fma(difference,difference,dist);
        }
        return dist;
    }

    // 点到包围盒的距离平方。包围盒的边界就是盒内某些点的坐标，舍入是单调的，所以算出的值不会大于盒内任何一点算出的距离，剪枝是安全的。
    template<typename T_coord>
    inline T_coord get_canonical_squared_distance_to_block(const T_coord*coord,const T_coord*min_coord,const T_coord*max_coord,uint32_t dim)
    {
        T_coord dist=0;
        for(uint32_t d=0;d<dim;d++)
        {
            T_coord difference=0;
            if(coord[d]<min_coord[d])
                difference=coord[d]-min_coord[d];
            else if(coord[d]>max_coord[d])
                difference=coord[d]-max_coord[d];
            dist=fma(difference,difference,dist);
        }
        return dist;
    }

    template<typename T_coord>
    inline bool canonical_nearest_less(const pair<T_coord,int>&a,const pair<T_coord,int>&b)
    {
        return a.first<b.first||(a.first==b.first&&a.second<b.second);
    }

    // kd树搜索：从start_block_id这棵子树里找离query_coord最近的nearest_num个已压缩点，结果按(距离平方,点编号)从小到大排列。
    // 只跳过包围盒距离严格大于当前第nearest_num近距离的子树，距离相同的点按编号取舍，所以结果和遍历顺序无关。
    // 用显式栈代替递归，和GPU上的写法一致。
    template<typename T_coord>
    void find_canonical_nearest(block_tree_c<T_coord>&tree,uint32_t nearest_num,int start_block_id,const T_coord*query_coord,vector<pair<T_coord,int>>&result)
    {
        result.clear();
        if(nearest_num==0)
            return;
        block_tree_structure_c<T_coord>&structure=*tree.structure;
        uint32_t dim=tree.dim;
        int block_stack[128];
        uint32_t stack_size=0;
        block_stack[stack_size++]=start_block_id;
        while(stack_size>0)
        {
            int block_id=block_stack[--stack_size];
            if(tree.valid_num[block_id]==0)
                continue;
            if(result.size()==nearest_num&&get_canonical_squared_distance_to_block(query_coord,(const T_coord*)tree.get_block_min_coord(block_id),(const T_coord*)tree.get_block_max_coord(block_id),dim)>result.back().first)
                continue;
            const block_c<T_coord>&block=structure.block_vec[block_id];
            if(block.left_child_id==-1&&block.right_child_id==-1)
            {
                uint64_t mask=tree.leaf_valid_mask[block_id];
                while(mask)
                {
                    uint32_t tree_id=block.index_begin+(uint32_t)__builtin_ctzll(mask);
                    mask&=mask-1;
                    pair<T_coord,int> item(get_canonical_squared_distance(query_coord,(const T_coord*)structure.tree_order_coord_array[tree_id],dim),structure.tree_id_to_original_id[tree_id]);
                    if(result.size()==nearest_num)
                    {
                        if(!canonical_nearest_less(item,result.back()))
                            continue;
                        result.pop_back();
                    }
                    auto position=upper_bound(result.begin(),result.end(),item,canonical_nearest_less<T_coord>);
                    result.insert(position,item);
                }
                continue;
            }
            // 先压远的子节点，再压近的，近的先出栈
            int near_child_id=block.left_child_id,far_child_id=block.right_child_id;
            if(near_child_id!=-1&&far_child_id!=-1)
            {
                T_coord near_dist=get_canonical_squared_distance_to_block(query_coord,(const T_coord*)tree.get_block_min_coord(near_child_id),(const T_coord*)tree.get_block_max_coord(near_child_id),dim);
                T_coord far_dist=get_canonical_squared_distance_to_block(query_coord,(const T_coord*)tree.get_block_min_coord(far_child_id),(const T_coord*)tree.get_block_max_coord(far_child_id),dim);
                if(near_dist>far_dist)
                    swap(near_child_id,far_child_id);
            }
            if(stack_size+2>sizeof(block_stack)/sizeof(block_stack[0]))
                throw runtime_error("kd树搜索栈溢出");
            if(far_child_id!=-1)
                block_stack[stack_size++]=far_child_id;
            if(near_child_id!=-1)
                block_stack[stack_size++]=near_child_id;
        }
    }

    // 输入target_ids是这棵kd树里的全部点，输出时改为预测序列。参考点按structure.reference_offsets的标准布局写进structure.reference_ids。
    // 每一步：
    // 1. 每个头从当前预测目标出发，搜索ordering_candidate_num个最近的已压缩点，其中最近的rbf_reference_num个是当前预测目标的参考点，全部都是这个头的候选点。
    // 2. 对每个候选点求它到最近已压缩点的距离：缓存仍有效时直接用，否则先用三角不等式证明，证明不了再做kd树搜索。三种办法得到的都是精确距离。
    // 3. 按头的编号依次选点：每个头在自己的候选点里，跳过本步已被编号更小的头选走的点，选(到最近已压缩点的距离,到当前预测目标的距离,点编号)最小的那个，立即标记为未压缩。
    // 同一步选中的点在预测序列里相邻，编号小的头排在后面。它们的参考点下一步才搜索，那时这些点都已是未压缩点，所以同一步的点互不参考，解压时可以同时处理。
    // 选完以后剩下的已压缩点少于rbf_reference_num个时，只保留0号头，这样每个点的参考点数和单头时相同，参考点仍是标准布局。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::sort_targets_by_multi_head_reverse_construction(block_tree_c<T_coord>&tree,const vector<T_coord>&active_min_coord,const vector<T_coord>&active_max_coord,vector<int>&target_ids,prediction_structure_c<T_calc>&structure)
    {
        auto sorting_start_time=chrono::steady_clock::now();
        const block_tree_structure_c<T_coord>&tree_structure=*tree.structure;
        if(!tree.use_leaf_valid_mask)
            throw runtime_error("多头反向构造需要叶节点有效位图");
        auto&reference_ids=structure.reference_ids;
        const auto&reference_offsets=structure.reference_offsets;
        uint32_t active_point_num=target_ids.size();
        uint32_t query_num=max(ordering_candidate_num,rbf_reference_num);
        uint32_t head_num=ordering_head_num;
        if(head_num>1&&active_point_num<head_num+query_num)
            head_num=1;
        tree.clear_all_valid_num();
        for(int target_id:target_ids)
            tree.set_point_valid(target_id,true);
        tree.update_all_valid_num(0);
        auto is_compressed=[&](int original_id){return tree.point_valid[tree_structure.original_id_to_tree_id[original_id]]!=0;};
        // 每个点的缓存按tree_id存放：最近的已压缩点和到它的距离平方，cached_nearest_ids为-1表示没有缓存或者当时没有别的已压缩点
        vector<T_coord> cached_distances(active_point_num);
        vector<int> cached_nearest_ids(active_point_num,-1);
        vector<uint8_t> cache_initialized(active_point_num,0);
        vector<int> prediction_sequence(active_point_num,-1);
        structure.head_ids.assign(active_point_num,0);
        uint32_t compressed_num=active_point_num;
        vector<int> current_targets(head_num,-1);
        vector<uint32_t> current_positions(head_num,0);
        vector<vector<pair<T_coord,int>>> candidate_groups(head_num);
        vector<vector<T_coord>> candidate_scores(head_num);
        vector<pair<T_coord,int>> search_result;
        uint64_t step_num=0,candidate_search_num=0,score_search_num=0,cache_hit_num=0,certified_num=0,conflict_num=0,full_tie_num=0;
        auto mark_uncompressed=[&](uint32_t head_id,int point_id)
        {
            uint32_t position=compressed_num-1;
            prediction_sequence[position]=point_id;
            structure.head_ids[position]=head_id;
            tree.update_point_valid_num_to_root(point_id,-1);
            compressed_num--;
            current_targets[head_id]=point_id;
            current_positions[head_id]=position;
        };
        // 起点：kd树第log2(H)层的H个节点，每个头取对应节点里离节点包围盒中心最近的点。H=1时就是离全部点包围盒中心最近的点。
        vector<int> start_block_ids(1,0);
        while(start_block_ids.size()<head_num)
        {
            vector<int> child_block_ids;
            for(int block_id:start_block_ids)
            {
                const block_c<T_coord>&block=tree_structure.block_vec[block_id];
                if(block.left_child_id==-1||block.right_child_id==-1)
                    throw runtime_error("kd树层数不够，无法给每个头分配起点");
                child_block_ids.push_back(block.left_child_id);
                child_block_ids.push_back(block.right_child_id);
            }
            start_block_ids.swap(child_block_ids);
        }
        for(uint32_t head_id=0;head_id<head_num;head_id++)
        {
            int block_id=start_block_ids[head_id];
            vector<T_coord> center_coord(dim);
            for(uint32_t d=0;d<dim;d++)
                center_coord[d]=block_id==0?(active_min_coord[d]+active_max_coord[d])/2:(tree.get_block_min_coord(block_id)[d]+tree.get_block_max_coord(block_id)[d])/2;
            find_canonical_nearest(tree,1,block_id,center_coord.data(),search_result);
            if(search_result.empty())
                throw runtime_error("起点所在的kd树节点里没有点");
            mark_uncompressed(head_id,search_result.front().second);
        }
        uint32_t active_head_num=head_num;
        while(true)
        {
            // 1. 搜索：每个头从当前预测目标出发，搜索最近的已压缩点，最近的rbf_reference_num个是当前预测目标的参考点
            for(uint32_t head_id=0;head_id<active_head_num;head_id++)
            {
                auto&group=candidate_groups[head_id];
                find_canonical_nearest(tree,min(query_num,compressed_num),0,coord_array[current_targets[head_id]],group);
                if(compressed_num>0)
                    candidate_search_num++;
                uint32_t keep_num=min<uint32_t>(rbf_reference_num,group.size());
                uint32_t position=current_positions[head_id];
                uint64_t reference_begin=reference_offsets[position];
                if(reference_offsets[position+1]-reference_begin!=keep_num)
                    throw runtime_error("多头反向构造的参考点数量与标准布局不一致");
                for(uint32_t reference_index=0;reference_index<keep_num;reference_index++)
                    reference_ids[reference_begin+reference_index]=group[reference_index].second;
                if(group.size()>ordering_candidate_num)
                    group.resize(ordering_candidate_num);
            }
            if(compressed_num==0)
                break;
            step_num++;
            if(active_head_num>1&&compressed_num<active_head_num+rbf_reference_num)
                active_head_num=1;
            // 2. 打分：所有头都用本步开始时的状态，期间不标记任何点
            for(uint32_t head_id=0;head_id<active_head_num;head_id++)
            {
                const auto&group=candidate_groups[head_id];
                auto&scores=candidate_scores[head_id];
                scores.resize(group.size());
                for(uint32_t candidate_index=0;candidate_index<group.size();candidate_index++)
                {
                    int candidate_id=group[candidate_index].second;
                    int candidate_tree_id=tree_structure.original_id_to_tree_id[candidate_id];
                    int cached_nearest_id=cached_nearest_ids[candidate_tree_id];
                    // 缓存里的最近已压缩点还没被标记为未压缩时，它仍是最近的，因为已压缩点只会越来越少
                    if(cache_initialized[candidate_tree_id]&&cached_nearest_id>=0&&is_compressed(cached_nearest_id))
                    {
                        scores[candidate_index]=cached_distances[candidate_tree_id];
                        cache_hit_num++;
                        continue;
                    }
                    // 三角不等式：搜索结果以外的已压缩点p满足|pt|>=R，所以|pc|>=R-r。搜索结果里离c最近的点比R-r近时，它就是c最近的已压缩点。
                    T_coord nearest_dist=numeric_limits<T_coord>::infinity();
                    int nearest_id=-1;
                    bool certified=false;
                    if(group.size()>1)
                    {
                        T_coord guaranteed_radius=(sqrt(group.back().first)-sqrt(group[candidate_index].first))*(T_coord)0.999;
                        if(group.size()==compressed_num)
                            guaranteed_radius=numeric_limits<T_coord>::infinity();
                        if(guaranteed_radius>0)
                        {
                            for(const auto&peer:group)
                            {
                                if(peer.second==candidate_id)
                                    continue;
                                pair<T_coord,int> item(get_canonical_squared_distance((const T_coord*)coord_array[candidate_id],(const T_coord*)coord_array[peer.second],dim),peer.second);
                                if(nearest_id<0||canonical_nearest_less(item,pair<T_coord,int>(nearest_dist,nearest_id)))
                                {
                                    nearest_dist=item.first;
                                    nearest_id=item.second;
                                }
                            }
                            certified=nearest_id>=0&&nearest_dist<guaranteed_radius*guaranteed_radius;
                        }
                    }
                    if(certified)
                        certified_num++;
                    else
                    {
                        // 搜索2个最近的已压缩点，其中一个通常是候选点自己
                        find_canonical_nearest(tree,min<uint32_t>(2,compressed_num),0,coord_array[candidate_id],search_result);
                        score_search_num++;
                        nearest_dist=numeric_limits<T_coord>::infinity();
                        nearest_id=-1;
                        for(const auto&item:search_result)
                            if(item.second!=candidate_id)
                            {
                                nearest_dist=item.first;
                                nearest_id=item.second;
                                break;
                            }
                    }
                    scores[candidate_index]=nearest_dist;
                    cached_distances[candidate_tree_id]=nearest_dist;
                    cached_nearest_ids[candidate_tree_id]=nearest_id;
                    cache_initialized[candidate_tree_id]=1;
                }
            }
            // 3. 选点：按头的编号依次选，选中后立即标记为未压缩，后面的头就会跳过它
            for(uint32_t head_id=0;head_id<active_head_num;head_id++)
            {
                const auto&group=candidate_groups[head_id];
                const auto&scores=candidate_scores[head_id];
                int best_index=-1,best_overall_index=-1;
                auto same_score_and_path=[&](int a,int b){return scores[a]==scores[b]&&group[a].first==group[b].first;};
                auto better=[&](int a,int b)
                {
                    if(b<0)
                        return true;
                    if(scores[a]!=scores[b])
                        return scores[a]<scores[b];
                    if(group[a].first!=group[b].first)
                        return group[a].first<group[b].first;
                    return group[a].second<group[b].second;
                };
                for(uint32_t candidate_index=0;candidate_index<group.size();candidate_index++)
                {
                    if(better(candidate_index,best_overall_index))
                        best_overall_index=candidate_index;
                    if(is_compressed(group[candidate_index].second)&&better(candidate_index,best_index))
                        best_index=candidate_index;
                }
                if(best_index<0)
                    throw runtime_error("多头反向构造中有头没有可选的候选点");
                if(best_index!=best_overall_index)
                    conflict_num++;
                // 统计最优候选点和别的候选点两种距离都相同、只能靠点编号区分的次数，这时单头结果可能和原来的实现不同
                for(uint32_t candidate_index=0;candidate_index<group.size();candidate_index++)
                    if((int)candidate_index!=best_overall_index&&same_score_and_path(candidate_index,best_overall_index))
                    {
                        full_tie_num++;
                        break;
                    }
                mark_uncompressed(head_id,group[best_index].second);
            }
        }
        for(int point_id:prediction_sequence)
            if(point_id<0)
                throw runtime_error("多头反向构造没有覆盖所有点");
        target_ids.swap(prediction_sequence);
        if(partition_num==0)
        {
            printf("Multi-head reverse construction: heads=%u,steps=%llu,conflicts=%llu,full_ties=%llu\n",head_num,(unsigned long long)step_num,(unsigned long long)conflict_num,(unsigned long long)full_tie_num);
            printf("Multi-head reverse construction searches: candidate=%llu,score=%llu,cache_hits=%llu,certified=%llu\n",(unsigned long long)candidate_search_num,(unsigned long long)score_search_num,(unsigned long long)cache_hit_num,(unsigned long long)certified_num);
            printf("Target sorting time: %f s\n",seconds_since(sorting_start_time));
        }
    }
}
