#pragma once

namespace unsz
{
    template<typename T_coord,typename T_data>
    vector<vector<int>> param_c<T_coord,T_data>::build_partitions()
    {
        if(partition_num==0)
            return {};
        uint32_t requested_partition_num=partition_num;
        if(requested_partition_num>point_num||(requested_partition_num&(requested_partition_num-1))!=0)
            throw runtime_error("partition数量必须是不超过点数的2的幂");

        vector<vector<int>> partition_point_ids_vec(1,vector<int>(point_num));
        iota(partition_point_ids_vec.front().begin(),partition_point_ids_vec.front().end(),0);
        while(partition_point_ids_vec.size()<requested_partition_num)
        {
            vector<vector<int>> child_point_ids_vec;
            child_point_ids_vec.reserve(partition_point_ids_vec.size()*2);
            for(vector<int>&point_ids:partition_point_ids_vec)
            {
                if(point_ids.size()<2)
                    throw runtime_error("点数不足，无法继续划分partition");
                vector<T_coord> partition_min_coord(dim,numeric_limits<T_coord>::infinity()),partition_max_coord(dim,-numeric_limits<T_coord>::infinity());
                for(int point_id:point_ids)
                    for(uint32_t dimension=0;dimension<dim;dimension++)
                    {
                        partition_min_coord[dimension]=min(partition_min_coord[dimension],coord_array[point_id][dimension]);
                        partition_max_coord[dimension]=max(partition_max_coord[dimension],coord_array[point_id][dimension]);
                    }
                uint32_t split_dimension=0;
                for(uint32_t dimension=1;dimension<dim;dimension++)
                    if(partition_max_coord[dimension]-partition_min_coord[dimension]>partition_max_coord[split_dimension]-partition_min_coord[split_dimension])
                        split_dimension=dimension;
                auto middle=point_ids.begin()+point_ids.size()/2;
                nth_element(point_ids.begin(),middle,point_ids.end(),[&](int left_id,int right_id){return coord_array[left_id][split_dimension]<coord_array[right_id][split_dimension]||(coord_array[left_id][split_dimension]==coord_array[right_id][split_dimension]&&left_id<right_id);});
                child_point_ids_vec.emplace_back(point_ids.begin(),middle);
                child_point_ids_vec.emplace_back(middle,point_ids.end());
            }
            partition_point_ids_vec.swap(child_point_ids_vec);
        }

        vector<uint8_t> point_was_assigned(point_num,0);
        uint32_t min_partition_point_num=point_num,max_partition_point_num=0;
        for(uint32_t partition_id=0;partition_id<partition_point_ids_vec.size();partition_id++)
        {
            const vector<int>&point_ids=partition_point_ids_vec[partition_id];
            min_partition_point_num=min<uint32_t>(min_partition_point_num,point_ids.size());
            max_partition_point_num=max<uint32_t>(max_partition_point_num,point_ids.size());
            for(int point_id:point_ids)
            {
                if(point_was_assigned[point_id])
                    throw runtime_error("partition包含重复点");
                point_was_assigned[point_id]=1;
            }
        }
        if(any_of(point_was_assigned.begin(),point_was_assigned.end(),[](uint8_t assigned){return !assigned;}))
            throw runtime_error("partition没有覆盖所有点");
        printf("Independent spatial partitions: %u, point_num_range=[%u,%u]\n",(uint32_t)partition_point_ids_vec.size(),min_partition_point_num,max_partition_point_num);
        return partition_point_ids_vec;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_partition_prediction_structures(bool uses_rbf)
    {
        auto generation_start_time=chrono::steady_clock::now();
        vector<vector<int>> partition_point_ids_vec=build_partitions();
        vector<vector<int>> external_ids_vec=load_external_references((uint32_t)partition_point_ids_vec.size());
        prediction_structure_vec.clear();
        prediction_structure_vec.resize(partition_point_ids_vec.size());
        printf("Generating independent partition prediction structures: partition_num=%u,thread_num=%u\n",(uint32_t)partition_point_ids_vec.size(),thread_num);
        parallel_for_tasks((uint32_t)partition_point_ids_vec.size(),thread_num,[&](uint32_t partition_id)
        {
            const vector<int>&point_ids=partition_point_ids_vec[partition_id];
            vector<T_coord> partition_min_coord(dim,numeric_limits<T_coord>::infinity()),partition_max_coord(dim,-numeric_limits<T_coord>::infinity());
            for(int point_id:point_ids)
                for(uint32_t dimension=0;dimension<dim;dimension++)
                {
                    partition_min_coord[dimension]=min(partition_min_coord[dimension],coord_array[point_id][dimension]);
                    partition_max_coord[dimension]=max(partition_max_coord[dimension],coord_array[point_id][dimension]);
                }
            auto partition_start_time=chrono::steady_clock::now();
            block_tree_c<T_coord> tree(coord_array,partition_min_coord,partition_max_coord,point_ids,kd_tree_leaf_size);
            generate_prediction_structure_and_weights(tree,point_ids,partition_min_coord,partition_max_coord,prediction_structure_vec[partition_id],partition_start_time,uses_rbf);
            if(!external_ids_vec.empty())
                add_external_references(prediction_structure_vec[partition_id],external_ids_vec[partition_id],uses_rbf);
        });
        partition_point_ids_vec.clear();
        uint64_t generated_target_num=0,generated_reference_num=0;
        for(const prediction_structure_c<T_calc>&structure:prediction_structure_vec)
        {
            generated_target_num+=structure.target_ids.size();
            generated_reference_num+=structure.reference_ids.size();
        }
        if(generated_target_num!=point_num)
            throw runtime_error("partition预测结构没有覆盖所有点");
        printf("Generated %llu partition prediction entries and %llu references, total time: %f s\n",(unsigned long long)generated_target_num,(unsigned long long)generated_reference_num,seconds_since(generation_start_time));
    }

    // 实验用：文件格式为点数V（uint64），然后是V个partition编号（int32）、V*dim个坐标（float32）、V个数值（float32）。
    // 外部点接在coord_array的末尾，编号从point_num开始，数值存在external_values里，压缩时放到重构数组的末尾
    template<typename T_coord,typename T_data>
    vector<vector<int>> param_c<T_coord,T_data>::load_external_references(uint32_t partition_count)
    {
        external_point_num=0;
        external_values.clear();
        if(external_reference_path.empty())
            return {};
        FILE*file=fopen(external_reference_path.c_str(),"rb");
        if(!file)
            throw runtime_error("无法读取外部参考点文件："+external_reference_path);
        uint64_t count=0;
        vector<int32_t> partition_ids;
        vector<float> coords,values;
        bool ok=fread(&count,sizeof(uint64_t),1,file)==1;
        partition_ids.resize(count);
        coords.resize(count*dim);
        values.resize(count);
        ok=ok&&fread(partition_ids.data(),sizeof(int32_t),count,file)==count&&fread(coords.data(),sizeof(float),count*dim,file)==count*dim&&fread(values.data(),sizeof(float),count,file)==count;
        fclose(file);
        if(!ok||(uint64_t)point_num+count>(uint64_t)numeric_limits<int>::max())
            throw runtime_error("外部参考点文件不完整："+external_reference_path);
        external_point_num=(uint32_t)count;
        coord_array.resize(point_num+external_point_num,dim);
        external_values.assign(values.begin(),values.end());
        vector<vector<int>> external_ids_vec(partition_count);
        for(uint32_t index=0;index<external_point_num;index++)
        {
            if(partition_ids[index]<0||(uint32_t)partition_ids[index]>=partition_count)
                throw runtime_error("外部参考点的partition编号无效");
            for(uint32_t dimension=0;dimension<dim;dimension++)
                coord_array[point_num+index][dimension]=(T_coord)coords[(uint64_t)index*dim+dimension];
            external_ids_vec[partition_ids[index]].push_back((int)(point_num+index));
        }
        printf("External reference points: %u\n",external_point_num);
        return external_ids_vec;
    }

    // 实验用：反向构造给出的参考点是目标之前已压缩的点中最近的rbf_reference_num个。把它们和这个partition的外部点合在一起，按距离（相同时按编号）重新取最近的rbf_reference_num个，再重算RBF权重。预测序列不变
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::add_external_references(prediction_structure_c<T_calc>&structure,const vector<int>&external_ids,bool uses_rbf)
    {
        if(external_ids.empty())
            return;
        vector<int> reference_ids;
        vector<uint64_t> reference_offsets(1,0);
        reference_ids.reserve((uint64_t)structure.target_ids.size()*rbf_reference_num);
        vector<pair<T_calc,int>> candidates;
        // 外部点可能有上千个，用一棵只含外部点的kd树找离目标最近的rbf_reference_num个
        vector<T_coord> external_min_coord(dim,numeric_limits<T_coord>::infinity()),external_max_coord(dim,-numeric_limits<T_coord>::infinity());
        for(int external_id:external_ids)
            for(uint32_t dimension=0;dimension<dim;dimension++)
            {
                external_min_coord[dimension]=min(external_min_coord[dimension],coord_array[external_id][dimension]);
                external_max_coord[dimension]=max(external_max_coord[dimension],coord_array[external_id][dimension]);
            }
        block_tree_c<T_coord> external_tree(coord_array,external_min_coord,external_max_coord,external_ids,kd_tree_leaf_size);
        nearest_queue_c<T_coord> nearest_queue;
        for(uint32_t prediction_index=0;prediction_index<structure.target_ids.size();prediction_index++)
        {
            int target_id=structure.target_ids[prediction_index];
            candidates.clear();
            auto add_candidate=[&](int reference_id)
            {
                T_calc squared_distance=0;
                for(uint32_t dimension=0;dimension<dim;dimension++)
                {
                    T_calc difference=(T_calc)coord_array[reference_id][dimension]-(T_calc)coord_array[target_id][dimension];
                    squared_distance+=difference*difference;
                }
                candidates.push_back({squared_distance,reference_id});
            };
            for(uint64_t index=structure.reference_offsets[prediction_index];index<structure.reference_offsets[prediction_index+1];index++)
                add_candidate(structure.reference_ids[index]);
            external_tree.find_original_nearest(nearest_queue,coord_array,rbf_reference_num,0,coord_array[target_id],false);
            for(;!nearest_queue.empty();nearest_queue.pop())
                add_candidate(nearest_queue.top().second);
            uint32_t keep_num=min<uint32_t>(rbf_reference_num,(uint32_t)candidates.size());
            partial_sort(candidates.begin(),candidates.begin()+keep_num,candidates.end());
            for(uint32_t rank=0;rank<keep_num;rank++)
                reference_ids.push_back(candidates[rank].second);
            reference_offsets.push_back(reference_ids.size());
        }
        structure.reference_ids=move(reference_ids);
        structure.reference_offsets=move(reference_offsets);
        if(uses_rbf)
            generate_batched_rbf_weights(structure.target_ids,structure.reference_ids,structure.reference_offsets,structure.prediction_weights,structure.rbf_fallback_flags);
    }
}
