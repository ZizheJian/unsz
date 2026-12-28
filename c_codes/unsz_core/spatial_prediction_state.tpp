#pragma once

namespace unsz
{
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_current_spatial_prediction_state(bool for_decompression)
    {
        bool uses_spatial_prediction=any_of(label_config_vec.begin(),label_config_vec.end(),[](const label_config_c&config){return config.codec!=label_codec_e::constant;});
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
                state->original_to_prediction_order=original_to_prediction_order;
                state->uses_prediction_order=prediction_data_uses_prediction_order;
                state->gpu_references_in_prediction_order=gpu_references_in_prediction_order;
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
        // 误差界倍数只和目标数有关，partition的点数通常只有一两种，每种点数算一次，各结构共用
        using multipliers_c=shared_ptr<const vector<T_calc>>;
        map<uint32_t,pair<multipliers_c,multipliers_c>> multiplier_cache;
        for(prediction_structure_c<T_calc>&structure:prediction_structure_vec)
        {
            if(is_constant_field())
                break;
            uint32_t target_num=(uint32_t)structure.target_num;
            auto found=multiplier_cache.find(target_num);
            if(found==multiplier_cache.end())
            {
                auto multipliers=make_shared<vector<T_calc>>(
                    generate_pred_eb_multiplier_vec(target_num,multiplier_cache.empty()));
                auto inverse_multipliers=make_shared<vector<T_calc>>(target_num);
                for(uint32_t prediction_index=0;prediction_index<target_num;prediction_index++)
                    (*inverse_multipliers)[prediction_index]=1/(*multipliers)[prediction_index];
                found=multiplier_cache.emplace(target_num,
                    pair<multipliers_c,multipliers_c>(multipliers,inverse_multipliers)).first;
            }
            structure.eb_multiplier=found->second.first;
            structure.inverse_eb_multiplier=found->second.second;
        }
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
        // 中间的field（比如常量的）可能单独生成过预测结构，把它改掉了
        gpu_references_in_prediction_order=state->gpu_references_in_prediction_order;
        // 几个field同时做时，每个field的线程各拷一份。内存放在第一次写它的CPU核旁边，都读同一份时会抢那一块内存的带宽：
        // Ocean-large上16个有深度的field同时做，共用一份时压缩慢四分之一，解压慢一倍
        if(field_worker_num>1&&!gpu_references_in_prediction_order)
        {
            const auto&shared_structures=state->structures;
            prediction_structure_vec.reset();
            prediction_structure_vec.resize(shared_structures.size());
            parallel_for_tasks((uint32_t)shared_structures.size(),thread_num,[&](uint32_t structure_id)
                {prediction_structure_vec[structure_id]=shared_structures[structure_id];});
        }
        else
            prediction_structure_vec=state->structures;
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
        original_to_prediction_order.reset();
        prediction_data_uses_prediction_order=false;
        gpu_preprocessor.reset();
    }
}
