#pragma once

// 坐标缩放：为每个坐标轴学习一个缩放系数s_d，把坐标x换成x⊙s后再建kd-tree、生成DAG和RBF权重，数据值本身不变。
// 目标是让缩放后的距离与数值差成正比，即|Δv|≈‖Δx⊙s‖，这样沿不同坐标轴“近”的含义在数值上一致。
// 是否启用由点云形状决定，形状用flatness=sqrt(λmax/λmin)衡量，λ是坐标协方差矩阵的特征值。
// flatness与论文中的定义相同：等于1时各方向同样分散，越大点云越扁。
namespace unsz
{
    // 自动模式的经验阈值，由多个数据集上显式off/on的率失真和耗时对比确定（见README 2.3节）：
    // 原始flatness>=20：点云极扁，一定启用。原始flatness<=4/3：点云接近各向同性，不训练直接关闭。
    // 其余情况先训练，缩放后flatness至多变为原来的1/1.21才启用，否则收益抵不上单独生成DAG的成本。
    inline constexpr double coordinate_rescaling_original_flatness_enable_threshold=20;
    inline constexpr double coordinate_rescaling_original_flatness_reject_threshold=4.0/3;
    inline constexpr double coordinate_rescaling_relative_flatness_enable_threshold=1.21;
    inline constexpr double coordinate_rescaling_difficult_group_loss_power=3;//各组损失取3次方再求和，使拟合较差的组不会被其他组平均掉
    inline constexpr uint32_t coordinate_rescaling_sample_file_num=3;//最多用3个均匀分布的slice训练
    inline constexpr uint32_t coordinate_rescaling_target_num=10000;//所有训练slice合计最多1万个目标点。3000个时不同的随机抽样会让判定在启用和不启用之间变来变去

    // 用Jacobi旋转求对称矩阵的最小和最大特征值：每次选绝对值最大的非对角元，旋转把它消为0，直到非对角元可以忽略。
    inline pair<double,double> coordinate_covariance_eigenvalue_range(vector<double> covariance,uint32_t dim)
    {
        if(dim==0||covariance.size()!=(uint64_t)dim*dim)
            throw runtime_error("坐标协方差矩阵维数不正确");
        for(uint32_t iteration=0;iteration<64*dim*dim;iteration++)
        {
            uint32_t row=0,col=0;
            double largest_off_diagonal=0,largest_diagonal=0;
            for(uint32_t i=0;i<dim;i++)
            {
                largest_diagonal=max(largest_diagonal,abs(covariance[(uint64_t)i*dim+i]));
                for(uint32_t j=i+1;j<dim;j++)
                {
                    double value=abs(covariance[(uint64_t)i*dim+j]);
                    if(value>largest_off_diagonal)
                    {
                        largest_off_diagonal=value;
                        row=i;
                        col=j;
                    }
                }
            }
            if(largest_off_diagonal<=numeric_limits<double>::epsilon()*max(1.0,largest_diagonal)*16)
                break;
            double row_value=covariance[(uint64_t)row*dim+row],col_value=covariance[(uint64_t)col*dim+col],cross_value=covariance[(uint64_t)row*dim+col];
            double angle=0.5*atan2(2*cross_value,col_value-row_value);
            double cosine=cos(angle),sine=sin(angle);
            for(uint32_t i=0;i<dim;i++)
            {
                if(i==row||i==col)
                    continue;
                double row_cross=covariance[(uint64_t)i*dim+row],col_cross=covariance[(uint64_t)i*dim+col];
                covariance[(uint64_t)i*dim+row]=covariance[(uint64_t)row*dim+i]=cosine*row_cross-sine*col_cross;
                covariance[(uint64_t)i*dim+col]=covariance[(uint64_t)col*dim+i]=sine*row_cross+cosine*col_cross;
            }
            covariance[(uint64_t)row*dim+row]=cosine*cosine*row_value-2*sine*cosine*cross_value+sine*sine*col_value;
            covariance[(uint64_t)col*dim+col]=sine*sine*row_value+2*sine*cosine*cross_value+cosine*cosine*col_value;
            covariance[(uint64_t)row*dim+col]=covariance[(uint64_t)col*dim+row]=0;
        }
        double minimum=covariance[0],maximum=covariance[0];
        for(uint32_t d=1;d<dim;d++)
        {
            minimum=min(minimum,covariance[(uint64_t)d*dim+d]);
            maximum=max(maximum,covariance[(uint64_t)d*dim+d]);
        }
        return {minimum,maximum};
    }

    // 由一个64位整数算出另一个看起来随机的64位整数（splitmix64），相邻的输入给出互不相关的输出
    inline uint64_t mix_random_bits(uint64_t value)
    {
        value+=0x9e3779b97f4a7c15ull;
        value=(value^(value>>30))*0xbf58476d1ce4e5b9ull;
        value=(value^(value>>27))*0x94d049bb133111ebull;
        return value^(value>>31);
    }

    // 把64位随机数均匀地变成[0,bound)里的整数
    inline uint64_t random_below(uint64_t random_bits,uint64_t bound)
    {
        return (uint64_t)(((unsigned __int128)random_bits*bound)>>64);
    }

    // 从位置[0,position_num)里均匀地随机抽selected_num个：位置平均分成selected_num段，每段随机取一个，结果按位置从小到大排列。
    // 每段的随机数只由种子和段号算出，各段互不依赖，可以并行，在哪个平台上算都一样
    inline vector<uint32_t> select_stratified_positions(uint64_t position_num,uint64_t selected_num,uint64_t seed)
    {
        selected_num=min(selected_num,position_num);
        vector<uint32_t> positions(selected_num);
        for(uint64_t index=0;index<selected_num;index++)
        {
            uint64_t begin=index*position_num/selected_num,end=(index+1)*position_num/selected_num;
            positions[index]=(uint32_t)(begin+random_below(mix_random_bits(seed^mix_random_bits(index)),end-begin));
        }
        return positions;
    }

    // 求坐标协方差矩阵（未除以点数，不影响特征值之比）。点按固定的256块分开，每块用Welford在线算法求均值和偏差积之和，
    // 再按块的顺序用Chan等人的公式合并。块数固定，所以结果和线程数无关
    template<typename T_coord>
    vector<double> calculate_coordinate_covariance(const Array2D<T_coord>&coordinates,uint32_t dim,uint32_t thread_num)
    {
        constexpr uint32_t chunk_num=256;
        uint64_t point_num=coordinates.n0;
        vector<double> chunk_means((uint64_t)chunk_num*dim,0),chunk_covariances((uint64_t)chunk_num*dim*dim,0);
        parallel_for_tasks(chunk_num,thread_num,[&](uint32_t chunk_id)
        {
            uint64_t begin=point_num*chunk_id/chunk_num,end=point_num*(chunk_id+1)/chunk_num;
            vector<double> mean(dim,0),delta(dim),covariance((uint64_t)dim*dim,0);
            for(uint64_t point_id=begin;point_id<end;point_id++)
            {
                double count=point_id-begin+1;
                for(uint32_t d=0;d<dim;d++)
                {
                    delta[d]=(double)coordinates.data[point_id*dim+d]-mean[d];
                    mean[d]+=delta[d]/count;
                }
                for(uint32_t row=0;row<dim;row++)
                    for(uint32_t col=0;col<dim;col++)
                        covariance[(uint64_t)row*dim+col]+=delta[row]*((double)coordinates.data[point_id*dim+col]-mean[col]);
            }
            copy(mean.begin(),mean.end(),chunk_means.begin()+(uint64_t)chunk_id*dim);
            copy(covariance.begin(),covariance.end(),chunk_covariances.begin()+(uint64_t)chunk_id*dim*dim);
        });
        vector<double> mean(dim,0),covariance((uint64_t)dim*dim,0),delta(dim);
        double count=0;
        for(uint32_t chunk_id=0;chunk_id<chunk_num;chunk_id++)
        {
            double chunk_count=(double)(point_num*(chunk_id+1)/chunk_num-point_num*chunk_id/chunk_num);
            if(chunk_count==0)
                continue;
            double total=count+chunk_count;
            for(uint32_t d=0;d<dim;d++)
                delta[d]=chunk_means[(uint64_t)chunk_id*dim+d]-mean[d];
            for(uint32_t row=0;row<dim;row++)
                for(uint32_t col=0;col<dim;col++)
                    covariance[(uint64_t)row*dim+col]+=chunk_covariances[((uint64_t)chunk_id*dim+row)*dim+col]+delta[row]*delta[col]*count*chunk_count/total;
            for(uint32_t d=0;d<dim;d++)
                mean[d]+=delta[d]*chunk_count/total;
            count=total;
        }
        for(uint32_t row=0;row<dim;row++)
            for(uint32_t col=row+1;col<dim;col++)
            {
                double symmetric_value=(covariance[(uint64_t)row*dim+col]+covariance[(uint64_t)col*dim+row])/2;
                covariance[(uint64_t)row*dim+col]=covariance[(uint64_t)col*dim+row]=symmetric_value;
            }
        return covariance;
    }

    // 返回sqrt(λmax/λmin)，λmin不为正时返回无穷大。给出diagonal时计算缩放后坐标的flatness，缩放后的协方差为D·C·D，D=diag(s)。
    inline double calculate_coordinate_flatness(const vector<double>&covariance,uint32_t dim,const vector<double>*diagonal=nullptr)
    {
        vector<double> rescaled_covariance=covariance;
        if(diagonal)
        {
            if(diagonal->size()!=dim)
                throw runtime_error("坐标缩放对角元素数量与坐标维数不一致");
            for(uint32_t row=0;row<dim;row++)
                for(uint32_t col=0;col<dim;col++)
                    rescaled_covariance[(uint64_t)row*dim+col]*=(*diagonal)[row]*(*diagonal)[col];
        }
        auto [minimum,maximum]=coordinate_covariance_eigenvalue_range(move(rescaled_covariance),dim);
        if(!(maximum>0)||!isfinite(minimum)||!isfinite(maximum))
            return 1;
        if(!(minimum>0))
            return numeric_limits<double>::infinity();
        return sqrt(maximum/minimum);
    }

    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::coordinate_rescaling_value_is_trainable(T_data value) const
    {
        if(!isfinite(value))
            return false;
        if(label_rule_vec.empty())
            return label_config_vec.front().codec!=label_codec_e::constant;
        const label_rule_c&rule=label_rule_vec.front();
        bool matches=false;
        switch(rule.operator_type)
        {
            case label_rule_operator_e::less:matches=value<rule.value;break;
            case label_rule_operator_e::less_equal:matches=value<=rule.value;break;
            case label_rule_operator_e::greater:matches=value>rule.value;break;
            case label_rule_operator_e::greater_equal:matches=value>=rule.value;break;
            case label_rule_operator_e::equal:matches=value==rule.value;break;
            case label_rule_operator_e::not_equal:matches=value!=rule.value;break;
        }
        uint32_t label_id=matches?0:1;
        return label_config_vec[label_id].codec!=label_codec_e::constant;
    }

    // 训练点对的几何部分只依赖坐标，因此同一组坐标的多个field共用。
    // 先均匀地随机保留30%的点，再在其中给每个训练slice抽目标点，每个目标取10个最近邻组成训练点对。抽样方式见select_stratified_positions
    // 最近邻按(距离平方,点编号)取，和遍历顺序无关。-ordering-device是gpu或check时在GPU上给保留的点建kd树找，否则在CPU上建kd树找，两边结果相同。
    // 每个目标的参考点按从远到近存放
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_coordinate_rescaling_sample_geometry(uint32_t sample_file_num)
    {
        if(coordinate_rescaling_sample_target_offsets.size()==sample_file_num+1)
            return;
        auto sampling_start_time=timing_now();
        uint32_t first_sample_num=max<uint32_t>(1,(uint32_t)ceil(point_num*coordinate_rescaling_first_sample_ratio));
        // 第一次抽样和每个训练slice的抽样各用一个固定的种子
        vector<uint32_t> first_positions=select_stratified_positions(point_num,first_sample_num,mix_random_bits(0));
        vector<int>first_sample_ids(first_positions.begin(),first_positions.end());
        coordinate_rescaling_sample_target_offsets.assign(sample_file_num+1,0);
        coordinate_rescaling_sample_target_ids.clear();
        coordinate_rescaling_sample_reference_ids.clear();
        uint32_t remaining_target_num=coordinate_rescaling_target_num;
        for(uint32_t sample_file_id=0;sample_file_id<sample_file_num;sample_file_id++)
        {
            uint32_t remaining_file_num=sample_file_num-sample_file_id;
            uint32_t target_num=min<uint32_t>(first_sample_ids.size(),(remaining_target_num+remaining_file_num-1)/remaining_file_num);
            vector<uint32_t> target_positions=select_stratified_positions(first_sample_ids.size(),target_num,mix_random_bits(mix_random_bits(sample_file_id+1)));
            remaining_target_num-=target_num;
            for(uint32_t position:target_positions)
                coordinate_rescaling_sample_target_ids.push_back(first_sample_ids[position]);
            coordinate_rescaling_sample_target_offsets[sample_file_id+1]=(uint32_t)coordinate_rescaling_sample_target_ids.size();
        }
        double sampling_time=seconds_since(sampling_start_time);
        // 每个目标找rbf_reference_num+1个最近的保留点（包括它自己），按从近到远排列
        auto nearest_start_time=timing_now();
        const vector<int>&target_ids=coordinate_rescaling_sample_target_ids;
        uint32_t nearest_num=rbf_reference_num+1;
        vector<int> nearest_ids,gpu_nearest_ids;
        bool uses_gpu=ordering_device!="cpu",checks_cpu=ordering_device=="check";
        if(uses_gpu)
        {
#ifdef UNSZ_CUDA
            if constexpr(is_same_v<T_coord,float>)
            {
                gpu_exact_nearest_time_c gpu_time;
                gpu_find_exact_nearest(coord_array.data.data(),point_num,dim,first_sample_ids,target_ids,nearest_num,gpu_nearest_ids,gpu_time);
                printf("coordinate rescaling GPU nearest search: CUDA initialization %f s, kd-tree planning and GPU memory allocation %f s, kd-tree %f s, search kernel %f s\n",gpu_time.initialization_time,gpu_time.allocation_time,gpu_time.tree_time,gpu_time.kernel_time);
            }
            else
                throw runtime_error("GPU近邻搜索只支持float坐标");
#else
            throw runtime_error("这个版本编译时没有打开CUDA，不能用-ordering-device "+ordering_device);
#endif
        }
        if(!uses_gpu||checks_cpu)
        {
            vector<T_coord>active_min_coord(dim),active_max_coord(dim);
            compute_bounding_box(coord_array,first_sample_ids.begin(),first_sample_ids.end(),active_min_coord.data(),active_max_coord.data());
            block_tree_c<T_coord>tree(coord_array,active_min_coord,active_max_coord,first_sample_ids,kd_tree_leaf_size);
            nearest_ids.assign((uint64_t)target_ids.size()*nearest_num,-1);
            vector<pair<double,int>> result;
            for(uint32_t target_index=0;target_index<target_ids.size();target_index++)
            {
                const T_coord*query=coord_array[target_ids[target_index]];
                find_canonical_nearest(tree,nearest_num,[&](uint32_t tree_id)
                {
                    const T_coord*coord=tree.structure->tree_order_coord_array[tree_id];
                    return (double)canonical_squared_distance(query,coord,dim);
                },[&](int block_id)
                {
                    const T_coord*lower=tree.get_block_min_coord(block_id),*upper=tree.get_block_max_coord(block_id);
                    return (double)canonical_squared_distance_to_block(query,lower,upper,dim);
                },result);
                for(uint32_t rank=0;rank<result.size();rank++)
                    nearest_ids[(uint64_t)target_index*nearest_num+rank]=result[rank].second;
            }
        }
        if(checks_cpu)
        {
            printf("coordinate rescaling GPU nearest check: %s\n",nearest_ids==gpu_nearest_ids?"identical to the CPU version":"differs from the CPU version");
            if(nearest_ids!=gpu_nearest_ids)
                throw runtime_error("坐标缩放的GPU近邻搜索结果和CPU版本不同");
        }
        if(uses_gpu)
            nearest_ids.swap(gpu_nearest_ids);
        // 去掉目标自己，取最近的rbf_reference_num个，从远到近存放
        vector<int> reference_ids;
        for(uint32_t target_index=0;target_index<target_ids.size();target_index++)
        {
            reference_ids.clear();
            for(uint32_t rank=0;rank<nearest_num&&reference_ids.size()<rbf_reference_num;rank++)
            {
                int reference_id=nearest_ids[(uint64_t)target_index*nearest_num+rank];
                if(reference_id>=0&&reference_id!=target_ids[target_index])
                    reference_ids.push_back(reference_id);
            }
            if(reference_ids.size()!=rbf_reference_num)
                throw runtime_error("坐标缩放目标点没有找到足够的非自身几何参考点");
            coordinate_rescaling_sample_reference_ids.insert(coordinate_rescaling_sample_reference_ids.end(),reference_ids.rbegin(),reference_ids.rend());
        }
        printf("coordinate rescaling shared sample geometry: first_sample_points=%u/%u,targets=%llu,references=%llu,sampling time=%f s,nearest search time=%f s\n",first_sample_num,point_num,(unsigned long long)coordinate_rescaling_sample_target_ids.size(),(unsigned long long)coordinate_rescaling_sample_reference_ids.size(),sampling_time,seconds_since(nearest_start_time));
    }

    // 读取训练slice的数值，把每个点对展开成坐标差Δx和数值差Δv，跳过属于常量标签（如异常值）的点。
    // 每个训练slice是一组，Δv除以该slice的绝对误差界（见下面的注释）。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_coordinate_rescaling_training_data()
    {
        if(coordinate_rescaling_mode=="off")
            return;
        coordinate_rescaling_training_input_time=0;
        struct training_file_c{string path;uint32_t slice_index;};
        vector<training_file_c>training_files;
        uint32_t sample_file_num=min<uint32_t>(coordinate_rescaling_sample_file_num,configured_slice_vec.size());
        for(uint32_t sample_file_id=0;sample_file_id<sample_file_num;sample_file_id++)
        {
            double position=(sample_file_id+0.5)*(configured_slice_vec.size()-1)/sample_file_num;
            uint32_t slice_id=(uint32_t)llround(position);
            uint32_t slice=configured_slice_vec[slice_id];
            training_files.push_back({data_dir+field_name+".dat."+to_string(slice),slice_id});
        }
        if(training_files.empty())
            throw runtime_error("坐标缩放缺少训练文件");
        auto sample_geometry_start_time=timing_now();
        prepare_coordinate_rescaling_sample_geometry((uint32_t)training_files.size());
        double sample_geometry_time=seconds_since(sample_geometry_start_time);
        printf("coordinate rescaling first sample ratio=%.6f,planned second targets=%llu\n",coordinate_rescaling_first_sample_ratio,(unsigned long long)coordinate_rescaling_sample_target_ids.size());
        vector<double>&coordinate_differences=coordinate_rescaling_training_coordinate_differences;
        vector<double>&value_differences=coordinate_rescaling_training_value_differences;
        vector<uint32_t>&pair_group_ids=coordinate_rescaling_training_pair_group_ids;
        coordinate_differences.clear();
        value_differences.clear();
        pair_group_ids.clear();
        coordinate_rescaling_training_group_num=(uint32_t)training_files.size();
        coordinate_differences.reserve((uint64_t)coordinate_rescaling_target_num*rbf_reference_num*dim);
        value_differences.reserve((uint64_t)coordinate_rescaling_target_num*rbf_reference_num);
        pair_group_ids.reserve((uint64_t)coordinate_rescaling_target_num*rbf_reference_num);
        // 每个训练slice是一组，数值差除以这个slice的绝对误差界，各slice的残差都以各自的误差界为单位。
        // 有两个预测标签时取较小的误差界，没有预测标签的slice不缩放
        if(compression_file_label_abs_eb_vec.size()!=slice_vec.size())
            throw runtime_error("坐标缩放缺少当前field的预计算误差界");
        vector<double> value_scale_by_group(training_files.size(),1);
        for(uint32_t sample_file_id=0;sample_file_id<training_files.size();sample_file_id++)
        {
            double abs_eb=numeric_limits<double>::infinity();
            for(uint32_t label_id=0;label_id<label_config_vec.size();label_id++)
                if(label_config_vec[label_id].codec!=label_codec_e::constant)
                {
                    uint32_t slice_index=training_files[sample_file_id].slice_index;
                    abs_eb=min(abs_eb,(double)compression_file_label_abs_eb_vec[slice_index][label_id]);
                }
            if(abs_eb>0&&isfinite(abs_eb))
                value_scale_by_group[sample_file_id]=1/abs_eb;
        }
        vector<T_data> data;
        uint32_t sampled_target_num=0,retained_target_num=0,complete_target_num=0;
        auto pair_assembly_start_time=timing_now();
        for(uint32_t sample_file_id=0;sample_file_id<training_files.size();sample_file_id++)
        {
            auto input_start_time=timing_now();
            data.resize(point_num);
            read_binary_file_exact(training_files[sample_file_id].path,data.data(),point_num);
            coordinate_rescaling_training_input_time+=seconds_since(input_start_time);
            double value_scale=value_scale_by_group[sample_file_id];
            uint32_t target_begin=coordinate_rescaling_sample_target_offsets[sample_file_id],target_end=coordinate_rescaling_sample_target_offsets[sample_file_id+1];
            for(uint32_t target_index=target_begin;target_index<target_end;target_index++)
            {
                int target_id=coordinate_rescaling_sample_target_ids[target_index];
                sampled_target_num++;
                if(!coordinate_rescaling_value_is_trainable(data[target_id]))
                    continue;
                uint32_t retained_ref_num=0;
                for(uint32_t ref_offset=0;ref_offset<rbf_reference_num;ref_offset++)
                {
                    int reference_id=coordinate_rescaling_sample_reference_ids[(uint64_t)target_index*rbf_reference_num+ref_offset];
                    if(!coordinate_rescaling_value_is_trainable(data[reference_id]))
                        continue;
                    for(uint32_t d=0;d<dim;d++)
                        coordinate_differences.push_back((double)coord_array[target_id][d]-(double)coord_array[reference_id][d]);
                    value_differences.push_back(((double)data[target_id]-(double)data[reference_id])*value_scale);
                    pair_group_ids.push_back(sample_file_id);
                    retained_ref_num++;
                }
                retained_target_num+=retained_ref_num>0;
                complete_target_num+=retained_ref_num==rbf_reference_num;
            }
        }
        if(value_differences.empty())
            throw runtime_error("坐标缩放过滤后没有保留训练点对");
        double minimum_value_scale=*min_element(value_scale_by_group.begin(),value_scale_by_group.end());
        double maximum_value_scale=*max_element(value_scale_by_group.begin(),value_scale_by_group.end());
        printf("coordinate rescaling training normalization=per-slice absolute error bound,sample_files=%llu,"
            "value_scale_range=[%.12g,%.12g]\n",(unsigned long long)training_files.size(),minimum_value_scale,
            maximum_value_scale);
        printf("coordinate rescaling sampled targets=%u,retained targets=%u,complete targets=%u,pairs=%llu\n",sampled_target_num,retained_target_num,complete_target_num,(unsigned long long)value_differences.size());
        double pair_assembly_time=seconds_since(pair_assembly_start_time)-coordinate_rescaling_training_input_time;
        printf("coordinate rescaling training-data breakdown: shared_geometry=%.6f s,pair_assembly=%.6f s,input_excluded=%.6f s\n",sample_geometry_time,pair_assembly_time,coordinate_rescaling_training_input_time);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::restore_original_coordinates()
    {
        if(coordinates_are_original)
            return;
        coord_array=original_coord_array;
        min_coord=original_min_coord;
        max_coord=original_max_coord;
        coordinates_are_original=true;
    }

    // 用列主元高斯消元解dim×dim的正规方程，主元过小或结果非有限时返回false。
    inline bool solve_coordinate_rescaling_normal_equation(vector<double> matrix,vector<double> right_hand_side,vector<double>&solution)
    {
        uint32_t n=(uint32_t)right_hand_side.size();
        solution=move(right_hand_side);
        for(uint32_t pivot=0;pivot<n;pivot++)
        {
            uint32_t best_row=pivot;
            for(uint32_t row=pivot+1;row<n;row++)
                if(abs(matrix[(uint64_t)row*n+pivot])>abs(matrix[(uint64_t)best_row*n+pivot]))
                    best_row=row;
            double pivot_value=matrix[(uint64_t)best_row*n+pivot];
            if(!isfinite(pivot_value)||abs(pivot_value)<=numeric_limits<double>::epsilon())
                return false;
            if(best_row!=pivot)
            {
                for(uint32_t col=pivot;col<n;col++)
                    swap(matrix[(uint64_t)pivot*n+col],matrix[(uint64_t)best_row*n+col]);
                swap(solution[pivot],solution[best_row]);
            }
            for(uint32_t row=pivot+1;row<n;row++)
            {
                double ratio=matrix[(uint64_t)row*n+pivot]/matrix[(uint64_t)pivot*n+pivot];
                for(uint32_t col=pivot+1;col<n;col++)
                    matrix[(uint64_t)row*n+col]-=ratio*matrix[(uint64_t)pivot*n+col];
                solution[row]-=ratio*solution[pivot];
            }
        }
        for(int row=(int)n-1;row>=0;row--)
        {
            for(uint32_t col=row+1;col<n;col++)
                solution[row]-=matrix[(uint64_t)row*n+col]*solution[col];
            solution[row]/=matrix[(uint64_t)row*n+row];
            if(!isfinite(solution[row]))
                return false;
        }
        return true;
    }

    // 各点对缩放后的距离‖Δx_i⊙s‖，和残差r_i=|Δv_i|-‖Δx_i⊙s‖，Δv_i已除以所在slice的误差界。
    // 每个点对各算各的，编译器能向量化；累加留给调用者按点对的顺序做，结果和逐个算逐位相同
    inline void coordinate_rescaling_residuals(const vector<double>&coordinate_differences,
        const vector<double>&value_differences,const vector<double>&diagonal,vector<double>&distances,
        vector<double>&residuals)
    {
        uint32_t dim=(uint32_t)diagonal.size();
        uint64_t pair_num=value_differences.size();
        distances.assign(pair_num,0);
        residuals.resize(pair_num);
        const double*differences=coordinate_differences.data(),*values=value_differences.data();
        double*distance=distances.data(),*residual=residuals.data();
        // coordinate_differences按[第几维][点对]存放
        for(uint32_t d=0;d<dim;d++)
        {
            const double*dimension_differences=differences+d*pair_num;
            double scale=diagonal[d];
            for(uint64_t pair_id=0;pair_id<pair_num;pair_id++)
            {
                double rescaled_difference=dimension_differences[pair_id]*scale;
                distance[pair_id]+=rescaled_difference*rescaled_difference;
            }
        }
        for(uint64_t pair_id=0;pair_id<pair_num;pair_id++)
        {
            distance[pair_id]=sqrt(distance[pair_id]);
            residual[pair_id]=abs(values[pair_id])-distance[pair_id];
        }
    }

    // 各组的平均r_i²。同一组的点对是连续的，第g组从group_begins[g]开始。没有点对的组是-1
    inline vector<double> coordinate_rescaling_group_losses(const vector<double>&residuals,
        const vector<uint64_t>&group_begins)
    {
        vector<double> losses;
        for(uint32_t group_id=0;group_id+1<group_begins.size();group_id++)
        {
            double squared_loss=0;
            for(uint64_t pair_id=group_begins[group_id];pair_id<group_begins[group_id+1];pair_id++)
                squared_loss+=residuals[pair_id]*residuals[pair_id];
            uint64_t pair_num=group_begins[group_id+1]-group_begins[group_id];
            losses.push_back(pair_num>0?squared_loss/pair_num:-1);
        }
        return losses;
    }

    // 把第begin到end个点对加进正规方程，顺序不变。fixed_dim是维数，编译时知道维数能快几倍，0表示维数是diagonal.size()
    template<uint32_t fixed_dim>
    void add_coordinate_rescaling_normal_equation(const vector<double>&dimension_differences,
        const vector<double>&distances,const vector<double>&residuals,const vector<double>&diagonal,uint64_t begin,
        uint64_t end,double pair_weight,vector<double>&normal_matrix,vector<double>&normal_gradient)
    {
        const uint32_t dim=fixed_dim>0?fixed_dim:(uint32_t)diagonal.size();
        uint64_t pair_num=distances.size();
        // 累加在局部变量里做，编译器才知道它们和点对的数组不重叠
        typename conditional<(fixed_dim>0),array<double,fixed_dim*fixed_dim+1>,vector<double>>::type matrix,gradient,
            jacobian,scales;
        if constexpr(fixed_dim==0)
        {
            matrix.resize((uint64_t)dim*dim);
            gradient.resize(dim);
            jacobian.resize(dim);
            scales.resize(dim);
        }
        copy(normal_matrix.begin(),normal_matrix.end(),matrix.begin());
        copy(normal_gradient.begin(),normal_gradient.end(),gradient.begin());
        copy(diagonal.begin(),diagonal.end(),scales.begin());
        for(uint64_t pair_id=begin;pair_id<end;pair_id++)
        {
            double distance=distances[pair_id],residual=residuals[pair_id];
            if(distance==0)
                continue;
            for(uint32_t d=0;d<dim;d++)
            {
                double difference=dimension_differences[d*pair_num+pair_id];
                jacobian[d]=-difference*difference*scales[d]/distance;
                gradient[d]+=pair_weight*jacobian[d]*residual;
            }
            for(uint32_t row=0;row<dim;row++)
                for(uint32_t col=0;col<dim;col++)
                    matrix[(uint64_t)row*dim+col]+=pair_weight*jacobian[row]*jacobian[col];
        }
        copy_n(matrix.begin(),(uint64_t)dim*dim,normal_matrix.begin());
        copy_n(gradient.begin(),dim,normal_gradient.begin());
    }

    // 损失为Σ_g(m_g)^p，m_g是第g组的平均r_i²
    inline double coordinate_rescaling_squared_loss(const vector<double>&group_losses,double group_loss_power)
    {
        double squared_loss=0;
        for(double group_loss:group_losses)
            if(group_loss>=0)
                squared_loss+=pow(group_loss,group_loss_power);
        return squared_loss;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::train_coordinate_rescaling()
    {
        vector<double>&coordinate_differences=coordinate_rescaling_training_coordinate_differences;
        vector<double>&value_differences=coordinate_rescaling_training_value_differences;
        vector<uint32_t>&pair_group_ids=coordinate_rescaling_training_pair_group_ids;
        uint32_t group_num=coordinate_rescaling_training_group_num;
        if(value_differences.empty())
            throw runtime_error("坐标缩放缺少训练数据");
        if(group_num==0||pair_group_ids.size()!=value_differences.size())
            throw runtime_error("坐标缩放训练点对分组数量错误");
        uint64_t pair_num=value_differences.size();
        // 点对是一组一组放的
        vector<uint64_t> group_begins(group_num+1,pair_num);
        for(uint64_t pair_id=pair_num;pair_id-->0;)
            group_begins[pair_group_ids[pair_id]]=pair_id;
        for(uint32_t group_id=group_num;group_id-->0;)
            group_begins[group_id]=min(group_begins[group_id],group_begins[group_id+1]);
        // 换成按[第几维][点对]存放
        vector<double> dimension_differences(pair_num*dim),distances,residuals;
        for(uint64_t pair_id=0;pair_id<pair_num;pair_id++)
            for(uint32_t d=0;d<dim;d++)
                dimension_differences[d*pair_num+pair_id]=coordinate_differences[pair_id*dim+d];
        // 用Gauss-Newton法最小化coordinate_rescaling_squared_loss，从s=1出发。
        // 分组损失Σ_g(m_g)^p对s求导后，第g组每个点对的权重为m_g^(p-1)/N_g（常数因子不影响步长），每轮按当前s更新权重。
        // 正规方程为(Σw·J·Jᵀ)Δs=-Σw·J·r，其中J_d=∂r/∂s_d=-Δx_d²·s_d/‖Δx⊙s‖。
        // 每一步做回溯线搜索：步长从1开始减半，直到损失下降，最小到1/256。总共最多计算100次损失。
        // 收敛后取绝对值，并归一化使Σs_d²=dim，因为只有各轴之间的相对比例影响最近邻关系。
        auto fit_diagonal=[&](double group_loss_power)
        {
            vector<double>diagonal(dim,1);
            uint32_t function_evaluation_num=0,accepted_step_num=0;
            for(uint32_t iteration=0;iteration<100&&function_evaluation_num<100;iteration++)
            {
                vector<double>normal_matrix((uint64_t)dim*dim,0),normal_gradient(dim,0);
                coordinate_rescaling_residuals(dimension_differences,value_differences,diagonal,distances,residuals);
                vector<double> group_losses=coordinate_rescaling_group_losses(residuals,group_begins);
                double squared_loss=coordinate_rescaling_squared_loss(group_losses,group_loss_power);
                for(uint32_t group_id=0;group_id<group_num;group_id++)
                {
                    uint64_t begin=group_begins[group_id],end=group_begins[group_id+1];
                    if(begin==end)
                        continue;
                    double pair_weight=pow(max(group_losses[group_id],numeric_limits<double>::min()),
                        group_loss_power-1)/(end-begin);
                    auto add=dim==1?add_coordinate_rescaling_normal_equation<1>:
                        dim==2?add_coordinate_rescaling_normal_equation<2>:
                        dim==3?add_coordinate_rescaling_normal_equation<3>:add_coordinate_rescaling_normal_equation<0>;
                    add(dimension_differences,distances,residuals,diagonal,begin,end,pair_weight,normal_matrix,
                        normal_gradient);
                }
                function_evaluation_num++;
                for(double&value:normal_gradient)
                    value=-value;
                vector<double>step;
                if(!solve_coordinate_rescaling_normal_equation(move(normal_matrix),move(normal_gradient),step))
                    break;
                double step_norm=0,parameter_norm=0;
                for(uint32_t d=0;d<dim;d++)
                {
                    step_norm+=step[d]*step[d];
                    parameter_norm+=diagonal[d]*diagonal[d];
                }
                if(sqrt(step_norm)<=1e-10*(sqrt(parameter_norm)+1e-10))
                    break;
                bool accepted=false;
                double step_ratio=1;
                while(function_evaluation_num<100&&step_ratio>=1.0/256)
                {
                    vector<double>candidate=diagonal;
                    for(uint32_t d=0;d<dim;d++)
                        candidate[d]+=step_ratio*step[d];
                    coordinate_rescaling_residuals(dimension_differences,value_differences,candidate,distances,
                        residuals);
                    double candidate_loss=coordinate_rescaling_squared_loss(
                        coordinate_rescaling_group_losses(residuals,group_begins),group_loss_power);
                    function_evaluation_num++;
                    if(candidate_loss<squared_loss)
                    {
                        double relative_reduction=(squared_loss-candidate_loss)/max(squared_loss,numeric_limits<double>::min());
                        diagonal=move(candidate);
                        accepted_step_num++;
                        accepted=true;
                        if(relative_reduction<=1e-10)
                            iteration=100;
                        break;
                    }
                    step_ratio/=2;
                }
                if(!accepted)
                    break;
            }
            printf("coordinate rescaling optimization group loss power=%.6g,accepted steps=%u,function evaluations=%u\n",group_loss_power,accepted_step_num,function_evaluation_num);
            for(double&value:diagonal)
                value=abs(value);
            double diagonal_squared_norm=inner_product(diagonal.begin(),diagonal.end(),diagonal.begin(),0.0);
            if(!(diagonal_squared_norm>0)||!isfinite(diagonal_squared_norm))
                throw runtime_error("坐标缩放训练得到无效的对角矩阵");
            double normalization=sqrt(dim/diagonal_squared_norm);
            for(double&value:diagonal)
                value*=normalization;
            return diagonal;
        };
        vector<double>diagonal=fit_diagonal(coordinate_rescaling_difficult_group_loss_power);
        coordinate_rescaling_diagonal=diagonal;
        coordinate_rescaling_training_coordinate_differences.clear();
        coordinate_rescaling_training_coordinate_differences.shrink_to_fit();
        coordinate_rescaling_training_value_differences.clear();
        coordinate_rescaling_training_value_differences.shrink_to_fit();
        coordinate_rescaling_training_pair_group_ids.clear();
        coordinate_rescaling_training_pair_group_ids.shrink_to_fit();
        coordinate_rescaling_training_group_num=0;

        printf("coordinate rescaling diagonal=[");
        for(uint32_t d=0;d<dim;d++)
            printf("%s%.12g",d==0?"":",",coordinate_rescaling_diagonal[d]);
        printf("]\n");
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::apply_coordinate_rescaling()
    {
        if(!use_coordinate_rescaling)
            return;
        if(coordinate_rescaling_diagonal.size()!=dim)
            throw runtime_error("坐标缩放对角元素数量与坐标维数不一致");
        auto start_time=timing_now();
        // 点分成固定的256块并行缩放，每块各求最小、最大坐标，再按块的顺序合并
        constexpr uint32_t chunk_num=256;
        vector<T_coord> scales(dim),chunk_min_coords((uint64_t)chunk_num*dim),chunk_max_coords((uint64_t)chunk_num*dim);
        for(uint32_t d=0;d<dim;d++)
            scales[d]=(T_coord)coordinate_rescaling_diagonal[d];
        parallel_for_tasks(chunk_num,thread_num,[&](uint32_t chunk_id)
        {
            uint64_t begin=(uint64_t)point_num*chunk_id/chunk_num,end=(uint64_t)point_num*(chunk_id+1)/chunk_num;
            vector<T_coord> local_min_coord(dim,numeric_limits<T_coord>::infinity()),local_max_coord(dim,-numeric_limits<T_coord>::infinity());
            T_coord*coords=coord_array.data.data();
            for(uint64_t point_id=begin;point_id<end;point_id++)
                for(uint32_t d=0;d<dim;d++)
                {
                    coords[point_id*dim+d]*=scales[d];
                    local_min_coord[d]=min(local_min_coord[d],coords[point_id*dim+d]);
                    local_max_coord[d]=max(local_max_coord[d],coords[point_id*dim+d]);
                }
            copy(local_min_coord.begin(),local_min_coord.end(),chunk_min_coords.begin()+(uint64_t)chunk_id*dim);
            copy(local_max_coord.begin(),local_max_coord.end(),chunk_max_coords.begin()+(uint64_t)chunk_id*dim);
        });
        min_coord.assign(dim,numeric_limits<T_coord>::infinity());
        max_coord.assign(dim,-numeric_limits<T_coord>::infinity());
        for(uint32_t chunk_id=0;chunk_id<chunk_num;chunk_id++)
            for(uint32_t d=0;d<dim;d++)
            {
                min_coord[d]=min(min_coord[d],chunk_min_coords[(uint64_t)chunk_id*dim+d]);
                max_coord[d]=max(max_coord[d],chunk_max_coords[(uint64_t)chunk_id*dim+d]);
            }
        coordinates_are_original=false;
        printf("coordinate rescaling apply time= %f s\n",seconds_since(start_time));
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::write_coordinate_rescaling_file() const
    {
        if(coordinate_rescaling_mode=="off")
            return;
        string path=coordinate_rescaling_file_path();
        ofstream file(path);
        if(!file)
            throw runtime_error("无法写入坐标缩放文件："+path);
        file<<"UNSZ_COORDINATE_RESCALING 3\n";
        file<<"dimension "<<dim<<"\n";
        file<<"enabled "<<(uint32_t)use_coordinate_rescaling<<"\n";
        file<<"diagonal";
        for(double value:coordinate_rescaling_diagonal)
            file<<" "<<setprecision(17)<<value;
        file<<"\n";
    }

    // 解压要用坐标缩放文件，所以它的大小也算进一个field压缩后的字节数
    template<typename T_coord,typename T_data>
    uint64_t param_c<T_coord,T_data>::coordinate_rescaling_file_byte_num() const
    {
        return coordinate_rescaling_mode=="off"?0:filesystem::file_size(coordinate_rescaling_file_path());
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::read_coordinate_rescaling_file()
    {
        if(coordinate_rescaling_mode=="off")
        {
            use_coordinate_rescaling=false;
            coordinate_rescaling_diagonal.assign(dim,1);
            return;
        }
        string path=coordinate_rescaling_file_path();
        ifstream file(path);
        if(!file)
            throw runtime_error("找不到坐标缩放文件："+path);
        string magic,key;
        uint32_t version,file_dim,enabled;
        if(!(file>>magic>>version)||magic!="UNSZ_COORDINATE_RESCALING"||version!=3)
            throw runtime_error("坐标缩放文件格式不正确："+path);
        if(!(file>>key>>file_dim)||key!="dimension"||file_dim!=dim)
            throw runtime_error("坐标缩放文件维数不正确："+path);
        if(!(file>>key>>enabled)||key!="enabled"||enabled>1)
            throw runtime_error("坐标缩放文件enabled字段不正确："+path);
        if(!(file>>key)||key!="diagonal")
            throw runtime_error("坐标缩放文件缺少diagonal字段："+path);
        vector<double> diagonal(dim);
        for(double&value:diagonal)
            if(!(file>>value)||!isfinite(value))
                throw runtime_error("坐标缩放文件的对角元素不正确："+path);
        if(file>>key)
            throw runtime_error("坐标缩放文件末尾存在多余内容："+path);
        use_coordinate_rescaling=enabled;
        coordinate_rescaling_diagonal=move(diagonal);
    }
}
