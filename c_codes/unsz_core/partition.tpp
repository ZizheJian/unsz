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
        auto generation_start_time=timing_now();
        // 外部点接在coord_array末尾，要在GPU读坐标之前载入
        vector<vector<int>> external_ids_vec=load_external_references(partition_num);
        prediction_structure_vec.clear();
        prediction_structure_vec.resize(partition_num);
        printf("Generating independent partition prediction structures: partition_num=%u,thread_num=%u,ordering_device=%s\n",partition_num,thread_num,ordering_device.c_str());
        // GPU放不下最大的partition时改在CPU上做，CPU和GPU的结果逐位相同
        if(ordering_device=="cpu"||!generate_gpu_partition_prediction_structures(external_ids_vec,uses_rbf))
        {
            auto partition_start_time=timing_now();
            vector<vector<int>> partition_point_ids_vec=build_partitions();
            printf("Partition build time: %f s\n",seconds_since(partition_start_time));
            generate_cpu_partition_prediction_structures(partition_point_ids_vec,external_ids_vec,uses_rbf);
        }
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

    // CPU上给每个partition建kd树、生成预测结构和权重
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::generate_cpu_partition_prediction_structures(const vector<vector<int>>&partition_point_ids_vec,const vector<vector<int>>&external_ids_vec,bool uses_rbf)
    {
        // 各partition的点不相交，kd树共用一个按点编号查下标的数组，不必每棵树都开一个全部点数大小的数组
        auto original_id_to_tree_id=make_shared<vector<int>>(coord_array.n0,-1);
        prediction_structure_tree_vec.assign(keeps_prediction_structure_trees?partition_point_ids_vec.size():0,nullptr);
        parallel_for_tasks((uint32_t)partition_point_ids_vec.size(),thread_num,[&](uint32_t partition_id)
        {
            const vector<int>&point_ids=partition_point_ids_vec[partition_id];
            vector<T_coord> partition_min_coord(dim),partition_max_coord(dim);
            compute_bounding_box(coord_array,point_ids.begin(),point_ids.end(),partition_min_coord.data(),partition_max_coord.data());
            auto partition_start_time=timing_now();
            block_tree_c<T_coord> tree(coord_array,partition_min_coord,partition_max_coord,point_ids,kd_tree_leaf_size,original_id_to_tree_id);
            generate_prediction_structure_and_weights(tree,point_ids,partition_min_coord,partition_max_coord,prediction_structure_vec[partition_id],partition_start_time,uses_rbf);
            if(keeps_prediction_structure_trees)
            {
                keep_prediction_structure_tree(tree);
                prediction_structure_tree_vec[partition_id]=tree.structure;
            }
            if(!external_ids_vec.empty())
                add_external_references(prediction_structure_vec[partition_id],external_ids_vec[partition_id],uses_rbf);
        });
    }

    // GPU上划分partition、建kd树、做多头反向构造，float、RBF权重、没有外部参考点时RBF权重和预测顺序下标也在GPU上算，结果直接下载到各partition的预测结构里。
    // check模式下CPU也从头做一遍，逐位比较两边的partition、预测序列、头编号、参考点和权重，有任何不同就报错。
    // 最大的partition放不进这块GPU时什么也不做，返回false，由调用方在CPU上做；check模式下没法比较，报错
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::generate_gpu_partition_prediction_structures(const vector<vector<int>>&external_ids_vec,bool uses_rbf)
    {
#ifndef UNSZ_CUDA
        throw runtime_error("这个版本编译时没有打开CUDA，不能用-ordering-device "+ordering_device);
#else
        if constexpr(!is_same_v<T_coord,float>)
            throw runtime_error("GPU预处理只支持float坐标");
        else
        {
            bool checks_cpu=ordering_device=="check";
            vector<vector<int>> cpu_partition_point_ids_vec;
            double cpu_time=0;
            if(checks_cpu)
            {
                auto cpu_start_time=timing_now();
                cpu_partition_point_ids_vec=build_partitions();
                generate_cpu_partition_prediction_structures(cpu_partition_point_ids_vec,external_ids_vec,uses_rbf);
                cpu_time=seconds_since(cpu_start_time);
            }
            bool gpu_weights=false;
            if constexpr(is_same_v<T_calc,float>)
                gpu_weights=uses_rbf&&weight_mode=="rbf"&&external_ids_vec.empty();
            gpu_spatial_preprocessing_input_c input;
            input.dim=dim;
            input.head_num=ordering_head_num;
            input.candidate_num=ordering_candidate_num;
            input.reference_num=rbf_reference_num;
            input.partition_num=partition_num;
            input.leaf_point_num=kd_tree_leaf_size;
            input.grid_bits=partition_grid_bit_num;
            input.point_coords=coord_array.data.data();
            input.point_num=point_num;
            input.compute_rbf_weights=gpu_weights;
            input.rbf_shape=(float)rbf_shape;
            input.rbf_nugget=(float)rbf_nugget;
            input.remap_to_prediction_order=gpu_weights;
            input.thread_num=thread_num;
            // 压缩或解压单field、单slice时，预测、量化和重建都在GPU上做，CPU只用预测序列，不用下载参考点和权重
            bool has_rbf_label=any_of(label_config_vec.begin(),label_config_vec.end(),[](const label_config_c&config){return config.codec==label_codec_e::rbf;});
            bool compact=gpu_weights&&!checks_cpu&&field_name_vec.size()==1&&field_worker_num==1&&configured_slice_vec.size()==1&&label_config_vec.size()<=2&&has_rbf_label&&partition_num>1&&!current_field_uses_tensor;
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

            // check模式下GPU的结果下载到临时数组；否则先在各partition的预测结构里分配好，直接下载进去。给下载准备的主机数组和下载本身都算作传输，不计时
            auto transfer=make_unique<gpu_transfer_scope_c>();
            gpu_spatial_preprocessing_destinations_c destinations;
            destinations.prediction_sequences.resize(partition_count);
            if(!compact)
            {
                destinations.head_ids.resize(partition_count);
                destinations.reference_ids.resize(partition_count);
            }
            if(gpu_weights&&!compact)
            {
                destinations.rbf_weights.resize(partition_count);
                destinations.rbf_fallback_flags.resize(partition_count);
            }
            vector<int> check_point_ids,check_sequences,check_references;
            vector<uint8_t> check_head_ids,check_fallback_flags;
            vector<float> check_weights;
            if(checks_cpu)
            {
                destinations.partition_point_ids.resize(partition_count);
                check_point_ids.resize(point_offsets.back());
                check_sequences.resize(point_offsets.back());
                check_head_ids.resize(point_offsets.back());
                check_references.resize(reference_offsets.back());
                if(gpu_weights)
                {
                    check_weights.resize(reference_offsets.back());
                    check_fallback_flags.resize(point_offsets.back());
                }
            }
            parallel_for_tasks(partition_count,thread_num,[&](uint32_t partition_id)
            {
                uint64_t point_begin=point_offsets[partition_id],point_count=point_offsets[partition_id+1]-point_begin;
                uint64_t reference_begin=reference_offsets[partition_id],reference_count=reference_offsets[partition_id+1]-reference_begin;
                if(checks_cpu)
                {
                    destinations.partition_point_ids[partition_id]=check_point_ids.data()+point_begin;
                    destinations.prediction_sequences[partition_id]=check_sequences.data()+point_begin;
                    destinations.head_ids[partition_id]=check_head_ids.data()+point_begin;
                    destinations.reference_ids[partition_id]=check_references.data()+reference_begin;
                    if(gpu_weights)
                    {
                        destinations.rbf_weights[partition_id]=check_weights.data()+reference_begin;
                        destinations.rbf_fallback_flags[partition_id]=check_fallback_flags.data()+point_begin;
                    }
                    return;
                }
                prediction_structure_c<T_calc>&structure=prediction_structure_vec[partition_id];
                structure.target_ids.resize(point_count);
                destinations.prediction_sequences[partition_id]=structure.target_ids.data();
                if(compact)
                    return;
                structure.head_ids.resize(point_count);
                structure.reference_offsets.resize(point_count+1);
                for(uint64_t prediction_index=0;prediction_index<=point_count;prediction_index++)
                    structure.reference_offsets[prediction_index]=standard_reference_offset(prediction_index,rbf_reference_num);
                structure.reference_ids.resize(reference_count);
                destinations.head_ids[partition_id]=structure.head_ids.data();
                destinations.reference_ids[partition_id]=structure.reference_ids.data();
                if constexpr(is_same_v<T_calc,float>)
                    if(gpu_weights)
                    {
                        structure.prediction_weights.resize(reference_count);
                        structure.rbf_fallback_flags.resize(point_count);
                        destinations.rbf_weights[partition_id]=structure.prediction_weights.data();
                        destinations.rbf_fallback_flags[partition_id]=structure.rbf_fallback_flags.data();
                    }
            });
            if(gpu_weights&&!checks_cpu&&!compact)
            {
                original_to_prediction_order.resize(point_num);
                destinations.original_to_prediction_order=&original_to_prediction_order[0];
            }
            preprocessor.download(destinations);
            transfer.reset();
            if(gpu_weights)
                gpu_preprocessor=preprocessor_pointer;
            gpu_compact_structures=compact;
            const gpu_spatial_preprocessing_output_c&output=preprocessor.output;
            uint64_t smallest_partition_point_num=point_num,largest_partition_point_num=0;
            for(uint32_t partition_id=0;partition_id<partition_count;partition_id++)
            {
                smallest_partition_point_num=min(smallest_partition_point_num,point_offsets[partition_id+1]-point_offsets[partition_id]);
                largest_partition_point_num=max(largest_partition_point_num,point_offsets[partition_id+1]-point_offsets[partition_id]);
            }
            printf("Independent spatial partitions: %u, point_num_range=[%llu,%llu]\n",partition_count,(unsigned long long)smallest_partition_point_num,(unsigned long long)largest_partition_point_num);
            printf("GPU spatial preprocessing: partitions=%u,heads=%u,kd-tree blocks=%llu,split levels=%u,shared_memory_per_block=%u bytes,active_blocks_per_sm=%u,rbf_weights=%s,downloaded=%s\n",partition_count,ordering_head_num,(unsigned long long)output.block_num,output.split_level_num,output.shared_memory_byte_num,output.active_blocks_per_sm,gpu_weights?"gpu":"cpu",compact?"prediction sequences only":"all");
            printf("GPU spatial preprocessing time: CUDA initialization %f s, GPU memory allocation %f s, partitions and kd-trees %f s, reverse construction kernel %f s, RBF weights %f s, prediction order %f s\n",output.initialization_time,output.allocation_time,output.partition_time,output.kernel_time,output.rbf_time,output.remap_time);

            if(checks_cpu)
            {
                printf("CPU reference time for the check: %f s\n",cpu_time);
                // CPU版本的参考点是点编号，按CPU预测序列换成预测顺序下标后再和GPU比较
                vector<int> cpu_original_to_prediction_order;
                if(gpu_weights)
                {
                    cpu_original_to_prediction_order.assign(point_num,-1);
                    for(uint32_t partition_id=0;partition_id<partition_count;partition_id++)
                    {
                        const vector<int>&target_ids=prediction_structure_vec[partition_id].target_ids;
                        for(uint32_t prediction_index=0;prediction_index<target_ids.size();prediction_index++)
                            cpu_original_to_prediction_order[target_ids[prediction_index]]=(int)(point_offsets[partition_id]+prediction_index);
                    }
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
                    {
                        int cpu_reference=gpu_weights?cpu_original_to_prediction_order[structure.reference_ids[index]]:structure.reference_ids[index];
                        same_references=cpu_reference==check_references[reference_begin+index];
                    }
                    if(!same_references||!equal(check_sequences.begin()+point_begin,check_sequences.begin()+point_end,structure.target_ids.begin(),structure.target_ids.end())||!equal(check_head_ids.begin()+point_begin,check_head_ids.begin()+point_end,structure.head_ids.begin(),structure.head_ids.end()))
                        structure_mismatch_num++;
                    if(gpu_weights)
                    {
                        bool same_weights=structure.prediction_weights.size()==reference_end-reference_begin&&equal(check_fallback_flags.begin()+point_begin,check_fallback_flags.begin()+point_end,structure.rbf_fallback_flags.begin(),structure.rbf_fallback_flags.end());
                        for(uint64_t index=0;same_weights&&index<structure.prediction_weights.size();index++)
                            same_weights=float_to_bits((float)structure.prediction_weights[index])==float_to_bits(check_weights[reference_begin+index]);
                        if(!same_weights)
                            weight_mismatch_num++;
                    }
                });
                printf("GPU partition check: %u of %u partitions differ from the CPU version\n",partition_mismatch_num.load(),partition_count);
                printf("GPU reverse construction check: %u of %u partitions differ from the CPU version\n",structure_mismatch_num.load(),partition_count);
                if(gpu_weights)
                    printf("GPU RBF weight check: %u of %u partitions differ from the CPU version\n",weight_mismatch_num.load(),partition_count);
                if(partition_mismatch_num>0||structure_mismatch_num>0||weight_mismatch_num>0)
                    throw runtime_error("GPU的结果和CPU版本不同");
                return true;
            }
            gpu_references_in_prediction_order=gpu_weights;
            auto weight_start_time=timing_now();
            parallel_for_tasks(partition_count,thread_num,[&](uint32_t partition_id)
            {
                prediction_structure_c<T_calc>&structure=prediction_structure_vec[partition_id];
                if(uses_rbf&&!gpu_weights)
                    generate_batched_rbf_weights(structure.target_ids,structure.reference_ids,structure.reference_offsets,structure.prediction_weights,structure.rbf_fallback_flags);
                if(!external_ids_vec.empty())
                    add_external_references(structure,external_ids_vec[partition_id],uses_rbf);
            });
            if(uses_rbf&&!gpu_weights)
                printf("RBF weight time after GPU reverse construction (CPU): %f s\n",seconds_since(weight_start_time));
            return true;
        }
#endif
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
