#pragma once

namespace unsz
{
    // 定下当前field的跨slice DAG
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::set_slice_dag(const slice_dag_choice_c&choice)
    {
        slice_dag_choice=choice;
        // 没有slice用跨slice预测时，也就没有残差补偿
        slice_dag_choice.use_spatial_residual&=!choice.steps.empty();
        current_slice_dag=generate_slice_dag(current_tensor_shape,current_tensor_axis_coordinates,choice.steps);
    }

    // 按跨slice DAG的处理顺序排列各slice，以及压缩前按slice统计好的结果
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_slice_order()
    {
        const vector<uint32_t>&processing_order=current_slice_dag.processing_order;
        if(processing_order.size()!=slice_vec.size())
            throw runtime_error("跨slice DAG的slice数和field的slice数不一致");
        auto reorder=[&](auto&values)
        {
            if(values.empty())
                return;
            auto ordered_values=values;
            for(uint32_t index=0;index<processing_order.size();index++)
                ordered_values[index]=values[processing_order[index]];
            values=move(ordered_values);
        };
        reorder(compression_file_label_min_data_vec);
        reorder(compression_file_label_max_data_vec);
        reorder(compression_file_label_abs_eb_vec);
        reorder(compression_file_label_codec_vec);
        reorder(slice_vec);
        reorder(original_data_path_vec);
        printf("Cross-slice DAG: %s, grid=%ux%u\n",slice_dag_name(slice_dag_choice).c_str(),current_tensor_shape[0],
            current_tensor_shape[1]);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::load_slice_coordinates()
    {
        slice_coordinate_vec.clear();
        if(slice_coordinate_path.empty())
            return;
        FILE *file=fopen(slice_coordinate_path.c_str(),"rb");
        if(!file)
            throw runtime_error("找不到slice坐标文件："+slice_coordinate_path);
        if(fseek(file,0,SEEK_END)!=0)
        {
            fclose(file);
            throw runtime_error("无法定位到slice坐标文件末尾："+slice_coordinate_path);
        }
        long byte_num_signed=ftell(file);
        if(byte_num_signed<0)
        {
            fclose(file);
            throw runtime_error("无法读取slice坐标文件大小："+slice_coordinate_path);
        }
        if((uint64_t)byte_num_signed%sizeof(double)!=0)
        {
            fclose(file);
            throw runtime_error("slice坐标文件必须是连续float64数组："+slice_coordinate_path);
        }
        vector<double> file_coordinate_vec((uint64_t)byte_num_signed/sizeof(double));
        if(fseek(file,0,SEEK_SET)!=0||fread(file_coordinate_vec.data(),sizeof(double),file_coordinate_vec.size(),file)!=file_coordinate_vec.size())
        {
            fclose(file);
            throw runtime_error("读取slice坐标文件失败："+slice_coordinate_path);
        }
        if(fclose(file)!=0)
            throw runtime_error("关闭slice坐标文件失败："+slice_coordinate_path);
        if(file_coordinate_vec.empty()||any_of(file_coordinate_vec.begin(),file_coordinate_vec.end(),[](double value){return !isfinite(value);}))
            throw runtime_error("slice坐标文件不能为空且只能包含有限值："+slice_coordinate_path);
        slice_coordinate_vec.assign(file_coordinate_vec.begin(),file_coordinate_vec.end());
        if(any_of(slice_coordinate_vec.begin(),slice_coordinate_vec.end(),[](T_coord value){return !isfinite(value);}))
            throw runtime_error("slice坐标无法用当前坐标类型表示："+slice_coordinate_path);
        uint32_t maximum_slice=*max_element(slice_vec.begin(),slice_vec.end());
        if(maximum_slice>=slice_coordinate_vec.size())
            throw runtime_error("slice坐标文件没有覆盖slice "+to_string(maximum_slice));
        if(slice_coordinate_vec.size()>1)
        {
            if(slice_coordinate_vec[1]==slice_coordinate_vec[0])
                throw runtime_error("slice坐标必须严格单调");
            bool increasing=slice_coordinate_vec[1]>slice_coordinate_vec[0];
            for(uint64_t i=2;i<slice_coordinate_vec.size();i++)
                if(slice_coordinate_vec[i]==slice_coordinate_vec[i-1]||(slice_coordinate_vec[i]>slice_coordinate_vec[i-1])!=increasing)
                    throw runtime_error("slice坐标必须严格单调");
        }
        printf("Loaded %llu slice coordinates from %s\n",(unsigned long long)slice_coordinate_vec.size(),slice_coordinate_path.c_str());
    }

    template<typename T_coord, typename T_data>
    void param_c<T_coord,T_data>::init()
    {
        load_slice_coordinates();
        if (dim==0)
            throw runtime_error("坐标维数不能为0");
        error_code coord_file_error;
        uint64_t coord_file_bytes=filesystem::file_size(coord_path,coord_file_error);
        if(coord_file_error)
            throw runtime_error("无法读取坐标文件大小："+coord_path+"："+coord_file_error.message());
        uint64_t point_bytes=(uint64_t)dim*sizeof(T_coord);
        if (coord_file_bytes%point_bytes!=0)
            throw runtime_error("坐标文件大小不能被单个点的坐标大小整除");
        uint64_t point_num64=coord_file_bytes/point_bytes;
        if(point_num64==0)
            throw runtime_error("坐标文件不能为空："+coord_path);
        if (point_num64>numeric_limits<uint32_t>::max())
            throw runtime_error("点数超过uint32_t的表示范围");
        point_num=(uint32_t)point_num64;
        printf("point_num=%u\n",point_num);
        // partition按点数中位数逐层二分，2^k个partition时每个最多ceil(point_num/2^k)个点
        if(max_partition_point_num>0)
        {
            partition_num=1;
            while((uint64_t)partition_num*max_partition_point_num<point_num)
                partition_num*=2;
            printf("max_partition_point_num=%u, partition_num=%u\n",max_partition_point_num,partition_num);
        }
        // 网格位数按partition的点数上限定；只给了partition数时，上限是最大partition的点数；不分partition时是全部点数。解压时以文件头为准
        uint64_t partition_point_limit=point_num;
        if(partition_num>0)
            partition_point_limit=max_partition_point_num>0?max_partition_point_num:((uint64_t)point_num+partition_num-1)/partition_num;
        partition_grid_bit_num=partition_grid_bits(dim,partition_point_limit);
        coord_array.resize(point_num,dim);
        uint64_t coord_value_num=(uint64_t)point_num*dim;
        read_binary_file_exact(coord_path,coord_array.data.data(),coord_value_num);

        min_coord.resize(dim,numeric_limits<T_coord>::infinity());
        max_coord.resize(dim,-numeric_limits<T_coord>::infinity());
        for (uint32_t i=0;i<point_num;i++)
            for (uint32_t d=0;d<dim;d++)
            {
                if(!isfinite(coord_array[i][d]))
                    throw runtime_error("坐标文件包含非有限坐标：点"+to_string(i)+"，维度"+to_string(d));
                max_coord[d]=max(max_coord[d],coord_array[i][d]);
                min_coord[d]=min(min_coord[d],coord_array[i][d]);
            }
        original_coord_array=coord_array;
        original_min_coord=min_coord;
        original_max_coord=max_coord;
        printf("Coord range: [");
        for (uint32_t d=0;d<dim;d++)
            printf("%s[%f, %f]",d==0?"":", ",(double)min_coord[d],(double)max_coord[d]);
        printf("]\n");
    }
}
