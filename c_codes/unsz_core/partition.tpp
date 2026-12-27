#pragma once

namespace unsz
{
    template<typename T_coord,typename T_data>
    vector<vector<int>> param_c<T_coord,T_data>::build_partitions()
    {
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
        auto generation_start_time=timing_now();
        prediction_structure_vec.clear();
        prediction_structure_vec.resize(partition_num);
        printf("Generating independent partition prediction structures: partition_num=%u,thread_num=%u,ordering_device=%s\n",partition_num,thread_num,ordering_device.c_str());
        // GPU放不下最大的partition时改在CPU上做，CPU和GPU的结果逐位相同
        if(ordering_device=="cpu"||!generate_gpu_partition_prediction_structures(uses_rbf))
        {
            auto partition_start_time=timing_now();
            vector<vector<int>> partition_point_ids_vec=build_partitions();
            printf("Partition build time: %f s\n",seconds_since(partition_start_time));
            generate_cpu_partition_prediction_structures(partition_point_ids_vec,uses_rbf);
        }
        uint64_t generated_target_num=0;
        for(const prediction_structure_c<T_calc>&structure:prediction_structure_vec)
            generated_target_num+=structure.target_num;
        if(generated_target_num!=point_num)
            throw runtime_error("partition预测结构没有覆盖所有点");
        printf("Generated %llu partition prediction entries, total time: %f s\n",
            (unsigned long long)generated_target_num,seconds_since(generation_start_time));
    }

    // CPU上给每个partition生成预测结构和权重。local和forward排序要用kd树
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_cpu_partition_prediction_structures(const vector<vector<int>>&partition_point_ids_vec,bool uses_rbf)
    {
        // 各partition的点不相交，kd树共用一个按点编号查下标的数组，不必每棵树都开一个全部点数大小的数组
        auto original_id_to_tree_id=make_shared<vector<int>>(ordering_scope=="global"?0:coord_array.n0,-1);
        parallel_for_tasks((uint32_t)partition_point_ids_vec.size(),thread_num,[&](uint32_t partition_id)
        {
            const vector<int>&point_ids=partition_point_ids_vec[partition_id];
            prediction_structure_vec[partition_id].target_num=(uint32_t)point_ids.size();
            if(ordering_scope=="global")
            {
                generate_global_prediction_structure_and_weights(point_ids,prediction_structure_vec[partition_id],uses_rbf);
                return;
            }
            vector<T_coord> partition_min_coord(dim),partition_max_coord(dim);
            compute_bounding_box(coord_array,point_ids.begin(),point_ids.end(),partition_min_coord.data(),partition_max_coord.data());
            auto partition_start_time=timing_now();
            block_tree_c<T_coord> tree(coord_array,partition_min_coord,partition_max_coord,point_ids,kd_tree_leaf_size,original_id_to_tree_id);
            generate_prediction_structure_and_weights(tree,point_ids,partition_min_coord,partition_max_coord,prediction_structure_vec[partition_id],partition_start_time,uses_rbf);
        });
    }

    // GPU上划分partition，按独立集分层、算RBF权重、换成预测顺序下标，结果直接下载到各partition的预测结构里。
    // check模式下CPU也从头做一遍，逐位比较两边的partition、预测序列、参考点和权重，有任何不同就报错。
    // GPU做不了时（不是float和RBF权重，或者最大的partition放不下）返回false，由调用方在CPU上做；
    // check模式下没法比较，报错
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::generate_gpu_partition_prediction_structures(bool uses_rbf)
    {
#ifndef UNSZ_CUDA
        throw runtime_error("这个版本编译时没有打开CUDA，不能用-ordering-device "+ordering_device);
#else
        bool checks_cpu=ordering_device=="check";
        if constexpr(!is_same_v<T_coord,float>||!is_same_v<T_calc,float>)
            throw runtime_error("GPU预处理只支持float坐标和float数值");
        else
        {
            if(!uses_rbf||weight_mode!="rbf")
            {
                if(checks_cpu)
                    throw runtime_error("check模式需要RBF权重");
                return false;
            }
            vector<vector<int>> cpu_partition_point_ids_vec;
            double cpu_time=0;
            if(checks_cpu)
            {
                auto cpu_start_time=timing_now();
                cpu_partition_point_ids_vec=build_partitions();
                generate_cpu_partition_prediction_structures(cpu_partition_point_ids_vec,uses_rbf);
                cpu_time=seconds_since(cpu_start_time);
            }
            gpu_spatial_preprocessing_input_c input;
            input.dim=dim;
            input.reference_num=rbf_reference_num;
            input.partition_num=partition_num;
            input.grid_bits=partition_grid_bit_num;
            input.point_coords=coord_array.data.data();
            input.point_num=point_num;
            input.rbf_shape=(float)rbf_shape;
            input.rbf_nugget=(float)rbf_nugget;
            input.thread_num=thread_num;
            auto preprocessor_pointer=make_shared<gpu_spatial_preprocessor_c>(input);
            gpu_spatial_preprocessor_c&preprocessor=*preprocessor_pointer;
            if(!preprocessor.output.limit_reason.empty())
            {
                if(checks_cpu)
                    throw runtime_error(preprocessor.output.limit_reason+"，check模式没法在GPU上做");
                printf("GPU cannot hold the largest partition (%s), so the spatial preprocessing runs on the CPU\n",preprocessor.output.limit_reason.c_str());
                return false;
            }
            const vector<uint64_t>&point_offsets=preprocessor.output.point_offsets,&reference_offsets=preprocessor.output.reference_offsets;
            uint32_t partition_count=partition_num;

            gpu_preprocessor=preprocessor_pointer;
            gpu_references_in_prediction_order=!checks_cpu;//check模式下用CPU的预测结构，参考点是点编号
            vector<int> check_point_ids,check_sequences,check_references;
            vector<uint8_t> check_fallback_flags;
            vector<float> check_weights;
            if(checks_cpu)
            {
                // 下载到临时数组，和CPU的结果比较
                check_point_ids.resize(point_offsets.back());
                check_sequences.resize(point_offsets.back());
                check_references.resize(reference_offsets.back());
                check_weights.resize(reference_offsets.back());
                check_fallback_flags.resize(point_offsets.back());
                gpu_spatial_preprocessing_destinations_c destinations;
                for(uint32_t partition_id=0;partition_id<partition_count;partition_id++)
                {
                    uint64_t point_begin=point_offsets[partition_id],reference_begin=reference_offsets[partition_id];
                    destinations.partition_point_ids.push_back(check_point_ids.data()+point_begin);
                    destinations.prediction_sequences.push_back(check_sequences.data()+point_begin);
                    destinations.reference_ids.push_back(check_references.data()+reference_begin);
                    destinations.rbf_weights.push_back(check_weights.data()+reference_begin);
                    destinations.rbf_fallback_flags.push_back(check_fallback_flags.data()+point_begin);
                }
                preprocessor.download(destinations);
            }
            else
            {
                for(uint32_t partition_id=0;partition_id<partition_count;partition_id++)
                    prediction_structure_vec[partition_id].target_num=
                        (uint32_t)(point_offsets[partition_id+1]-point_offsets[partition_id]);
                // 几个线程各压各的field时，别的线程没有显存里的这一份
                if(field_worker_num>1)
                    download_prediction_structures_if_needed();
            }
            const gpu_spatial_preprocessing_output_c&output=preprocessor.output;
            uint64_t smallest_partition_point_num=point_num,largest_partition_point_num=0;
            for(uint32_t partition_id=0;partition_id<partition_count;partition_id++)
            {
                smallest_partition_point_num=min(smallest_partition_point_num,point_offsets[partition_id+1]-point_offsets[partition_id]);
                largest_partition_point_num=max(largest_partition_point_num,point_offsets[partition_id+1]-point_offsets[partition_id]);
            }
            printf("Independent spatial partitions: %u, point_num_range=[%llu,%llu]\n",partition_count,(unsigned long long)smallest_partition_point_num,(unsigned long long)largest_partition_point_num);
            printf("GPU spatial preprocessing: partitions=%u,split levels=%u,shared_memory_per_block=%u bytes,"
                "active_blocks_per_sm=%u,max levels=%u\n",partition_count,output.split_level_num,
                output.shared_memory_byte_num,output.active_blocks_per_sm,output.max_level_num);
            printf("GPU spatial preprocessing time: CUDA initialization %f s, GPU memory allocation %f s, "
                "partition split %f s, preprocessing kernel %f s\n",output.initialization_time,output.allocation_time,
                output.partition_time,output.kernel_time);

            if(checks_cpu)
            {
                printf("CPU reference time for the check: %f s\n",cpu_time);
                // CPU版本的参考点是点编号，按CPU预测序列换成预测顺序下标后再和GPU比较
                vector<int> cpu_original_to_prediction_order(point_num,-1);
                for(uint32_t partition_id=0;partition_id<partition_count;partition_id++)
                {
                    const vector<int>&target_ids=prediction_structure_vec[partition_id].target_ids;
                    for(uint32_t prediction_index=0;prediction_index<target_ids.size();prediction_index++)
                        cpu_original_to_prediction_order[target_ids[prediction_index]]=
                            (int)(point_offsets[partition_id]+prediction_index);
                }
                atomic<uint32_t> partition_mismatch_num(0),structure_mismatch_num(0),weight_mismatch_num(0);
                parallel_for_tasks(partition_count,thread_num,[&](uint32_t partition_id)
                {
                    uint64_t point_begin=point_offsets[partition_id],point_end=point_offsets[partition_id+1];
                    uint64_t reference_begin=reference_offsets[partition_id],reference_end=reference_offsets[partition_id+1];
                    vector<int> cpu_ids=cpu_partition_point_ids_vec[partition_id],gpu_ids(check_point_ids.begin()+point_begin,check_point_ids.begin()+point_end);
                    sort(cpu_ids.begin(),cpu_ids.end());
                    sort(gpu_ids.begin(),gpu_ids.end());
                    if(cpu_ids!=gpu_ids)
                        partition_mismatch_num++;
                    const prediction_structure_c<T_calc>&structure=prediction_structure_vec[partition_id];
                    bool same_references=structure.reference_ids.size()==reference_end-reference_begin;
                    for(uint64_t index=0;same_references&&index<structure.reference_ids.size();index++)
                        same_references=cpu_original_to_prediction_order[structure.reference_ids[index]]==
                            check_references[reference_begin+index];
                    if(!same_references||!equal(check_sequences.begin()+point_begin,check_sequences.begin()+point_end,
                        structure.target_ids.begin(),structure.target_ids.end()))
                        structure_mismatch_num++;
                    bool same_weights=structure.prediction_weights.size()==reference_end-reference_begin&&
                        equal(check_fallback_flags.begin()+point_begin,check_fallback_flags.begin()+point_end,
                            structure.rbf_fallback_flags.begin(),structure.rbf_fallback_flags.end());
                    for(uint64_t index=0;same_weights&&index<structure.prediction_weights.size();index++)
                        same_weights=float_to_bits(structure.prediction_weights[index])==
                            float_to_bits(check_weights[reference_begin+index]);
                    if(!same_weights)
                        weight_mismatch_num++;
                });
                printf("GPU partition check: %u of %u partitions differ from the CPU version\n",partition_mismatch_num.load(),partition_count);
                printf("GPU independent set layer check: %u of %u partitions differ from the CPU version\n",structure_mismatch_num.load(),partition_count);
                printf("GPU RBF weight check: %u of %u partitions differ from the CPU version\n",
                    weight_mismatch_num.load(),partition_count);
                if(partition_mismatch_num>0||structure_mismatch_num>0||weight_mismatch_num>0)
                    throw runtime_error("GPU的结果和CPU版本不同");
                return true;
            }
            return true;
        }
#endif
    }

    // 预测、量化和重建都在GPU上做时，预测结构只留在显存里。CPU要用时调用这个函数，
    // 还没下载过就下载到各partition的预测结构里
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::download_prediction_structures_if_needed()
    {
#ifdef UNSZ_CUDA
        if(!gpu_preprocessor||!gpu_references_in_prediction_order||!prediction_structure_vec.front().target_ids.empty())
            return;
        if constexpr(is_same_v<T_calc,float>)
        {
            const gpu_spatial_preprocessing_output_c&output=gpu_preprocessor->output;
            uint32_t structure_num=(uint32_t)prediction_structure_vec.size();
            gpu_spatial_preprocessing_destinations_c destinations;
            destinations.prediction_sequences.resize(structure_num);
            destinations.reference_ids.resize(structure_num);
            destinations.rbf_weights.resize(structure_num);
            destinations.rbf_fallback_flags.resize(structure_num);
            original_to_prediction_order.resize(point_num);
            destinations.original_to_prediction_order=&original_to_prediction_order[0];
            parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_id)
            {
                prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
                uint64_t reference_num=output.reference_offsets[structure_id+1]-output.reference_offsets[structure_id];
                structure.target_ids.resize(structure.target_num);
                structure.reference_offsets.resize((uint64_t)structure.target_num+1);
                for(uint64_t prediction_index=0;prediction_index<=structure.target_num;prediction_index++)
                    structure.reference_offsets[prediction_index]=
                        standard_reference_offset(prediction_index,rbf_reference_num);
                structure.reference_ids.resize(reference_num);
                structure.prediction_weights.resize(reference_num);
                structure.rbf_fallback_flags.resize(structure.target_num);
                destinations.prediction_sequences[structure_id]=structure.target_ids.data();
                destinations.reference_ids[structure_id]=structure.reference_ids.data();
                destinations.rbf_weights[structure_id]=structure.prediction_weights.data();
                destinations.rbf_fallback_flags[structure_id]=structure.rbf_fallback_flags.data();
            });
            gpu_preprocessor->download(destinations);
        }
#endif
    }
}
