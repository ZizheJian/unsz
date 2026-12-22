#pragma once

namespace unsz
{
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_current_spatial_prediction_state(bool for_decompression)
    {
        bool uses_spatial_prediction=any_of(label_config_vec.begin(),label_config_vec.end(),[](const label_config_c&config){return config.codec!=label_codec_e::constant;});
        // 自动pipeline选择要用kd树取样本块，只有压缩时才可能做
        keeps_prediction_structure_trees=!for_decompression&&(configured_label_pipeline=="auto"||configured_value_pipeline=="auto");
        if(uses_spatial_prediction&&!use_coordinate_rescaling)
        {
            bool generated_shared_state=false;
            call_once(shared_spatial_prediction_cache->initialization_flag,[&]()
            {
                generated_shared_state=true;
                prediction_structure_vec.reset();
                original_to_prediction_order.reset();
                generate_prediction_structures_and_weights();
                finalize_current_spatial_prediction_state(for_decompression);
                auto state=make_shared<spatial_prediction_state_c<T_calc,T_coord>>();
                state->structures=prediction_structure_vec;
                state->structure_trees=prediction_structure_tree_vec;
                state->original_to_prediction_order=original_to_prediction_order;
                state->uses_prediction_order=prediction_data_uses_prediction_order;
                if(field_worker_num==1)
                    state->gpu_preprocessor=gpu_preprocessor;
                shared_spatial_prediction_cache->state=move(state);
            });
            if(!activate_shared_spatial_prediction_state())
                throw runtime_error("公共空间预测DAG初始化失败");
            if(!generated_shared_state)
                printf("Reusing shared spatial prediction DAG and weights\n");
            return;
        }
        prediction_structure_vec.reset();
        original_to_prediction_order.reset();
        generate_prediction_structures_and_weights();
        finalize_current_spatial_prediction_state(for_decompression);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::finalize_current_spatial_prediction_state(bool for_decompression)
    {
        // 误差界倍数只和目标数有关，partition的点数通常只有一两种，每种点数算一次，各结构拷一份
        map<uint32_t,pair<vector<T_calc>,vector<T_calc>>> multiplier_cache;
        for(uint32_t structure_id=0;structure_id<prediction_structure_vec.size();structure_id++)
        {
            const prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
            uint32_t target_num=(uint32_t)structure.target_ids.size();
            if(structure.eb_multiplier.size()!=target_num&&!multiplier_cache.count(target_num))
            {
                vector<T_calc> eb_multiplier=generate_pred_eb_multiplier_vec(target_num,multiplier_cache.empty());
                vector<T_calc> inverse_eb_multiplier(eb_multiplier.size());
                for(uint32_t prediction_index=0;prediction_index<eb_multiplier.size();prediction_index++)
                    inverse_eb_multiplier[prediction_index]=1/eb_multiplier[prediction_index];
                multiplier_cache.emplace(target_num,make_pair(move(eb_multiplier),move(inverse_eb_multiplier)));
            }
        }
        parallel_for_tasks((uint32_t)prediction_structure_vec.size(),thread_num,[&](uint32_t structure_id)
        {
            prediction_structure_c<T_calc>&structure=prediction_structure_vec[structure_id];
            if(structure.eb_multiplier.size()!=structure.target_ids.size())
            {
                const auto&cached=multiplier_cache.at((uint32_t)structure.target_ids.size());
                structure.eb_multiplier=cached.first;
                structure.inverse_eb_multiplier=cached.second;
                return;
            }
            structure.inverse_eb_multiplier.resize(structure.eb_multiplier.size());
            for(uint32_t prediction_index=0;prediction_index<structure.eb_multiplier.size();prediction_index++)
                structure.inverse_eb_multiplier[prediction_index]=1/structure.eb_multiplier[prediction_index];
        });
        remap_prediction_data_to_prediction_order(for_decompression);
#ifdef UNSZ_CUDA
        // 要用Rice编码时（解压时还不知道文件用哪种编码，也准备好），预处理阶段就分配好GPU上的显存、上传误差界倍数。
        // 多slice时一批最多放gpu_batch_point_limit个点，凑满一批要的slice数也在这里分配好
        if((value_codec=="rice"||for_decompression)&&gpu_preprocessor&&gpu_preprocessor->supports_rice_codec())
        {
            gpu_value_codec_input_c input;
            fill_gpu_eb_multipliers(input);
            gpu_preprocessor->prepare_rice_workspace(input,gpu_batch_slice_num());
        }
#endif
    }

    // 当前field在GPU上一批最多放几个slice
    template<typename T_coord,typename T_data>
    uint32_t param_c<T_coord,T_data>::gpu_batch_slice_num() const
    {
        uint64_t slice_limit=(gpu_batch_point_limit+point_num-1)/point_num;
        return (uint32_t)max<uint64_t>(min<uint64_t>(original_data_path_vec.size(),slice_limit),1);
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::activate_shared_spatial_prediction_state()
    {
        const shared_ptr<const spatial_prediction_state_c<T_calc,T_coord>>&state=shared_spatial_prediction_cache->state;
        if(!state)
            return false;
        prediction_structure_vec=state->structures;
        prediction_structure_tree_vec=state->structure_trees;
        original_to_prediction_order=state->original_to_prediction_order;
        prediction_data_uses_prediction_order=state->uses_prediction_order;
#ifdef UNSZ_CUDA
        if(state->gpu_preprocessor)
        {
            gpu_preprocessor=state->gpu_preprocessor;
            gpu_preprocessor->begin_field(gpu_batch_slice_num());
        }
#endif
        return true;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::release_current_spatial_prediction_state()
    {
        prediction_structure_vec.reset();
        prediction_structure_tree_vec.clear();
        original_to_prediction_order.reset();
        prediction_data_uses_prediction_order=false;
        gpu_preprocessor.reset();
    }
}
