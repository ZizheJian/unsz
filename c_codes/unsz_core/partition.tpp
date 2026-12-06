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

        // 所有点编号放在一个数组里，每一层把每一段原地沿中位数分成两段。同一层的各段互不相关，分给多个线程。每段的切法和逐段切时相同，所以结果和线程数无关
        vector<int> point_ids(point_num);
        iota(point_ids.begin(),point_ids.end(),0);
        vector<uint32_t> segment_offsets={0,point_num};//第s段是[segment_offsets[s],segment_offsets[s+1])
        vector<pair<T_coord,int>> keyed_buffer(point_num);//切分时放(切分方向的坐标,点编号)，各层共用，第s段用和自己相同的下标范围
        while(segment_offsets.size()-1<requested_partition_num)
        {
            uint32_t segment_num=segment_offsets.size()-1;
            vector<uint32_t> child_segment_offsets(2*segment_num+1,point_num);
            for(uint32_t segment_id=0;segment_id<segment_num;segment_id++)
            {
                if(segment_offsets[segment_id+1]-segment_offsets[segment_id]<2)
                    throw runtime_error("点数不足，无法继续划分partition");
                child_segment_offsets[2*segment_id]=segment_offsets[segment_id];
                child_segment_offsets[2*segment_id+1]=segment_offsets[segment_id]+(segment_offsets[segment_id+1]-segment_offsets[segment_id])/2;
            }
            if(segment_num>=thread_num)
                parallel_for_tasks(segment_num,thread_num,[&](uint32_t segment_id)
                {
                    auto id_begin=point_ids.begin()+segment_offsets[segment_id],id_end=point_ids.begin()+segment_offsets[segment_id+1];
                    vector<T_coord> partition_min_coord(dim),partition_max_coord(dim);
                    compute_bounding_box(coord_array,id_begin,id_end,partition_min_coord.data(),partition_max_coord.data());
                    split_ids_at_median(coord_array,id_begin,id_end,partition_min_coord.data(),partition_max_coord.data(),keyed_buffer.data()+segment_offsets[segment_id]);
                });
            else
            {
                // 段数少于线程数时，每段的点再分成chunk_num块：算包围盒、取切分方向的坐标、写回这三步按块分给线程，找中位数仍是每段一个线程。每段的切法和一个线程切时完全相同
                uint32_t chunk_num=(thread_num+segment_num-1)/segment_num,task_num=segment_num*chunk_num;
                auto chunk_begin=[&](uint32_t task_id){uint32_t segment_id=task_id/chunk_num,chunk_id=task_id%chunk_num;return segment_offsets[segment_id]+(uint32_t)((uint64_t)(segment_offsets[segment_id+1]-segment_offsets[segment_id])*chunk_id/chunk_num);};
                auto chunk_end=[&](uint32_t task_id){return task_id%chunk_num==chunk_num-1?segment_offsets[task_id/chunk_num+1]:chunk_begin(task_id+1);};
                vector<T_coord> chunk_min_coords((uint64_t)task_num*dim),chunk_max_coords((uint64_t)task_num*dim);
                parallel_for_tasks(task_num,thread_num,[&](uint32_t task_id)
                {
                    // 先算到各线程自己的数组里，各块的结果在同一个数组里挨着放，直接写会让多个线程反复争同一条缓存行
                    vector<T_coord> local_min_coord(dim),local_max_coord(dim);
                    compute_bounding_box(coord_array,point_ids.begin()+chunk_begin(task_id),point_ids.begin()+chunk_end(task_id),local_min_coord.data(),local_max_coord.data());
                    copy(local_min_coord.begin(),local_min_coord.end(),chunk_min_coords.begin()+(uint64_t)task_id*dim);
                    copy(local_max_coord.begin(),local_max_coord.end(),chunk_max_coords.begin()+(uint64_t)task_id*dim);
                });
                vector<uint32_t> split_dims(segment_num);
                for(uint32_t segment_id=0;segment_id<segment_num;segment_id++)
                {
                    vector<T_coord> segment_min_coord(dim,numeric_limits<T_coord>::infinity()),segment_max_coord(dim,-numeric_limits<T_coord>::infinity());
                    for(uint32_t task_id=segment_id*chunk_num;task_id<(segment_id+1)*chunk_num;task_id++)
                        for(uint32_t d=0;d<dim;d++)
                        {
                            segment_min_coord[d]=min(segment_min_coord[d],chunk_min_coords[(uint64_t)task_id*dim+d]);
                            segment_max_coord[d]=max(segment_max_coord[d],chunk_max_coords[(uint64_t)task_id*dim+d]);
                        }
                    split_dims[segment_id]=choose_split_dim(segment_min_coord.data(),segment_max_coord.data(),dim);
                }
                parallel_for_tasks(task_num,thread_num,[&](uint32_t task_id)
                {
                    uint32_t segment_id=task_id/chunk_num,split_dim=split_dims[segment_id],begin=chunk_begin(task_id),end=chunk_end(task_id);
                    pair<T_coord,int>*keyed_ids=keyed_buffer.data();
                    const int*ids=point_ids.data();
                    for(uint32_t index=begin;index<end;index++)
                        keyed_ids[index]={coord_array[ids[index]][split_dim],ids[index]};
                });
                parallel_for_tasks(segment_num,thread_num,[&](uint32_t segment_id)
                {
                    pair<T_coord,int>*keyed_begin=keyed_buffer.data()+segment_offsets[segment_id],*keyed_end=keyed_buffer.data()+segment_offsets[segment_id+1];
                    nth_element(keyed_begin,keyed_begin+(keyed_end-keyed_begin)/2,keyed_end,keyed_id_less<T_coord>);
                });
                parallel_for_tasks(task_num,thread_num,[&](uint32_t task_id)
                {
                    uint32_t begin=chunk_begin(task_id),end=chunk_end(task_id);
                    const pair<T_coord,int>*keyed_ids=keyed_buffer.data();
                    int*ids=point_ids.data();
                    for(uint32_t index=begin;index<end;index++)
                        ids[index]=keyed_ids[index].second;
                });
            }
            segment_offsets.swap(child_segment_offsets);
        }

        vector<vector<int>> partition_point_ids_vec(segment_offsets.size()-1);
        uint32_t smallest_partition_point_num=point_num,largest_partition_point_num=0;
        for(uint32_t partition_id=0;partition_id<partition_point_ids_vec.size();partition_id++)
        {
            partition_point_ids_vec[partition_id].assign(point_ids.begin()+segment_offsets[partition_id],point_ids.begin()+segment_offsets[partition_id+1]);
            smallest_partition_point_num=min<uint32_t>(smallest_partition_point_num,partition_point_ids_vec[partition_id].size());
            largest_partition_point_num=max<uint32_t>(largest_partition_point_num,partition_point_ids_vec[partition_id].size());
        }
        printf("Independent spatial partitions: %u, point_num_range=[%u,%u]\n",(uint32_t)partition_point_ids_vec.size(),smallest_partition_point_num,largest_partition_point_num);
        return partition_point_ids_vec;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_partition_prediction_structures(bool uses_rbf)
    {
        auto generation_start_time=chrono::steady_clock::now();
        vector<vector<int>> partition_point_ids_vec=build_partitions();
        printf("Partition build time: %f s\n",seconds_since(generation_start_time));
        vector<vector<int>> external_ids_vec=load_external_references((uint32_t)partition_point_ids_vec.size());
        prediction_structure_vec.clear();
        prediction_structure_vec.resize(partition_point_ids_vec.size());
        printf("Generating independent partition prediction structures: partition_num=%u,thread_num=%u,ordering_device=%s\n",(uint32_t)partition_point_ids_vec.size(),thread_num,ordering_device.c_str());
        // 各partition的点不相交，kd树共用一个按点编号查下标的数组，不必每棵树都开一个全部点数大小的数组
        auto original_id_to_tree_id=make_shared<vector<int>>(coord_array.n0,-1);
        if(ordering_device=="cpu")
            parallel_for_tasks((uint32_t)partition_point_ids_vec.size(),thread_num,[&](uint32_t partition_id)
            {
                const vector<int>&point_ids=partition_point_ids_vec[partition_id];
                vector<T_coord> partition_min_coord(dim),partition_max_coord(dim);
                compute_bounding_box(coord_array,point_ids.begin(),point_ids.end(),partition_min_coord.data(),partition_max_coord.data());
                auto partition_start_time=chrono::steady_clock::now();
                block_tree_c<T_coord> tree(coord_array,partition_min_coord,partition_max_coord,point_ids,kd_tree_leaf_size,original_id_to_tree_id);
                generate_prediction_structure_and_weights(tree,point_ids,partition_min_coord,partition_max_coord,prediction_structure_vec[partition_id],partition_start_time,uses_rbf);
                if(!external_ids_vec.empty())
                    add_external_references(prediction_structure_vec[partition_id],external_ids_vec[partition_id],uses_rbf);
            });
        else
            generate_gpu_partition_prediction_structures(partition_point_ids_vec,external_ids_vec,original_id_to_tree_id,uses_rbf);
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

    // CPU给每个partition建kd树，展开成平铺数组交给GPU做多头反向构造，CPU再算RBF权重。
    // check模式下CPU也做一遍多头反向构造，逐位比较两边的预测序列、头编号和参考点，有任何不同就报错
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_gpu_partition_prediction_structures(const vector<vector<int>>&partition_point_ids_vec,const vector<vector<int>>&external_ids_vec,shared_ptr<vector<int>> original_id_to_tree_id,bool uses_rbf)
    {
        if constexpr(!is_same_v<T_coord,float>)
            throw runtime_error("GPU反向构造只支持float坐标");
        uint32_t partition_count=partition_point_ids_vec.size();
        bool checks_cpu=ordering_device=="check";
        auto tree_start_time=chrono::steady_clock::now();
        vector<vector<float>> coords_vec(partition_count),block_bounds_vec(partition_count);
        vector<vector<int>> original_ids_vec(partition_count),block_children_vec(partition_count);
        vector<vector<uint32_t>> block_ranges_vec(partition_count);
        parallel_for_tasks(partition_count,thread_num,[&](uint32_t partition_id)
        {
            const vector<int>&point_ids=partition_point_ids_vec[partition_id];
            vector<T_coord> partition_min_coord(dim),partition_max_coord(dim);
            compute_bounding_box(coord_array,point_ids.begin(),point_ids.end(),partition_min_coord.data(),partition_max_coord.data());
            auto partition_start_time=chrono::steady_clock::now();
            block_tree_c<T_coord> tree(coord_array,partition_min_coord,partition_max_coord,point_ids,kd_tree_leaf_size,original_id_to_tree_id);
            const block_tree_structure_c<T_coord>&structure=*tree.structure;
            // GPU用根节点的包围盒算0号头的起点，CPU版本用partition的包围盒，两者应该相同
            if(!equal(partition_min_coord.begin(),partition_min_coord.end(),tree.get_block_min_coord(0))||!equal(partition_max_coord.begin(),partition_max_coord.end(),tree.get_block_max_coord(0)))
                throw runtime_error("kd树根节点的包围盒和partition的包围盒不一致");
            coords_vec[partition_id].assign(structure.tree_order_coord_array.data.begin(),structure.tree_order_coord_array.data.end());
            original_ids_vec[partition_id]=structure.tree_id_to_original_id;
            block_bounds_vec[partition_id].assign(structure.block_coord_bounds.begin(),structure.block_coord_bounds.end());
            for(const block_c<T_coord>&block:structure.block_vec)
            {
                block_children_vec[partition_id].insert(block_children_vec[partition_id].end(),{block.left_child_id,block.right_child_id});
                block_ranges_vec[partition_id].insert(block_ranges_vec[partition_id].end(),{block.index_begin,block.index_end});
            }
            if(checks_cpu)
                generate_prediction_structure_and_weights(tree,point_ids,partition_min_coord,partition_max_coord,prediction_structure_vec[partition_id],partition_start_time,uses_rbf);
        });
        gpu_reverse_construction_input_c input;
        input.dim=dim;
        input.head_num=ordering_head_num;
        input.candidate_num=ordering_candidate_num;
        input.reference_num=rbf_reference_num;
        input.point_offsets.assign(partition_count+1,0);
        input.block_offsets.assign(partition_count+1,0);
        input.reference_offsets.assign(partition_count+1,0);
        for(uint32_t partition_id=0;partition_id<partition_count;partition_id++)
        {
            uint64_t point_count=original_ids_vec[partition_id].size();
            input.point_offsets[partition_id+1]=input.point_offsets[partition_id]+point_count;
            input.block_offsets[partition_id+1]=input.block_offsets[partition_id]+block_children_vec[partition_id].size()/2;
            input.reference_offsets[partition_id+1]=input.reference_offsets[partition_id]+standard_reference_offset(point_count,rbf_reference_num);
        }
        input.coords.resize(input.point_offsets.back()*dim);
        input.original_ids.resize(input.point_offsets.back());
        input.block_bounds.resize(input.block_offsets.back()*2*dim);
        input.block_children.resize(input.block_offsets.back()*2);
        input.block_ranges.resize(input.block_offsets.back()*2);
        parallel_for_tasks(partition_count,thread_num,[&](uint32_t partition_id)
        {
            copy(coords_vec[partition_id].begin(),coords_vec[partition_id].end(),input.coords.begin()+input.point_offsets[partition_id]*dim);
            copy(original_ids_vec[partition_id].begin(),original_ids_vec[partition_id].end(),input.original_ids.begin()+input.point_offsets[partition_id]);
            copy(block_bounds_vec[partition_id].begin(),block_bounds_vec[partition_id].end(),input.block_bounds.begin()+input.block_offsets[partition_id]*2*dim);
            copy(block_children_vec[partition_id].begin(),block_children_vec[partition_id].end(),input.block_children.begin()+input.block_offsets[partition_id]*2);
            copy(block_ranges_vec[partition_id].begin(),block_ranges_vec[partition_id].end(),input.block_ranges.begin()+input.block_offsets[partition_id]*2);
            vector<float>().swap(coords_vec[partition_id]);
            vector<int>().swap(original_ids_vec[partition_id]);
            vector<float>().swap(block_bounds_vec[partition_id]);
            vector<int>().swap(block_children_vec[partition_id]);
            vector<uint32_t>().swap(block_ranges_vec[partition_id]);
        });
        double tree_time=seconds_since(tree_start_time);

        gpu_reverse_construction_output_c output;
#ifdef UNSZ_CUDA
        run_gpu_multi_head_reverse_construction(input,output);
#else
        throw runtime_error("这个版本编译时没有打开CUDA，不能用-ordering-device "+ordering_device);
#endif
        printf("GPU multi-head reverse construction: partitions=%u,heads=%u,blocks=%llu,shared_memory_per_block=%u bytes,active_blocks_per_sm=%u\n",partition_count,ordering_head_num,(unsigned long long)input.block_offsets.back(),output.shared_memory_byte_num,output.active_blocks_per_sm);
        printf("GPU reverse construction kd-tree build and packing time (CPU%s): %f s\n",checks_cpu?", including the CPU reverse construction for the check":"",tree_time);
        printf("GPU reverse construction CUDA initialization time: %f s, upload time: %f s, kernel time: %f s, download time: %f s\n",output.initialization_time,output.upload_time,output.kernel_time,output.download_time);

        auto weight_start_time=chrono::steady_clock::now();
        atomic<uint32_t> mismatch_num(0);
        parallel_for_tasks(partition_count,thread_num,[&](uint32_t partition_id)
        {
            auto sequence_begin=output.prediction_sequences.begin()+input.point_offsets[partition_id],sequence_end=output.prediction_sequences.begin()+input.point_offsets[partition_id+1];
            auto head_begin=output.head_ids.begin()+input.point_offsets[partition_id],head_end=output.head_ids.begin()+input.point_offsets[partition_id+1];
            auto reference_begin=output.reference_ids.begin()+input.reference_offsets[partition_id],reference_end=output.reference_ids.begin()+input.reference_offsets[partition_id+1];
            prediction_structure_c<T_calc>&structure=prediction_structure_vec[partition_id];
            if(checks_cpu)
            {
                if(!equal(sequence_begin,sequence_end,structure.target_ids.begin(),structure.target_ids.end())||!equal(head_begin,head_end,structure.head_ids.begin(),structure.head_ids.end())||!equal(reference_begin,reference_end,structure.reference_ids.begin(),structure.reference_ids.end()))
                    mismatch_num++;
            }
            else
            {
                uint32_t point_count=sequence_end-sequence_begin;
                structure.target_ids.assign(sequence_begin,sequence_end);
                structure.head_ids.assign(head_begin,head_end);
                structure.reference_offsets.resize((uint64_t)point_count+1);
                for(uint32_t prediction_index=0;prediction_index<=point_count;prediction_index++)
                    structure.reference_offsets[prediction_index]=standard_reference_offset(prediction_index,rbf_reference_num);
                structure.reference_ids.assign(reference_begin,reference_end);
                if(uses_rbf)
                    generate_batched_rbf_weights(structure.target_ids,structure.reference_ids,structure.reference_offsets,structure.prediction_weights,structure.rbf_fallback_flags);
            }
            if(!external_ids_vec.empty())
                add_external_references(structure,external_ids_vec[partition_id],uses_rbf);
        });
        if(checks_cpu)
        {
            printf("GPU reverse construction check: %u of %u partitions differ from the CPU version\n",mismatch_num.load(),partition_count);
            if(mismatch_num>0)
                throw runtime_error("GPU反向构造的结果和CPU版本不同");
        }
        else
            printf("RBF weight time after GPU reverse construction (CPU): %f s\n",seconds_since(weight_start_time));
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
        vector<T_coord> external_min_coord(dim),external_max_coord(dim);
        compute_bounding_box(coord_array,external_ids.begin(),external_ids.end(),external_min_coord.data(),external_max_coord.data());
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
