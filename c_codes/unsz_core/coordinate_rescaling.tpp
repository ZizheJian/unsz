#pragma once

// 坐标缩放：为每个坐标轴学习一个缩放系数s_d，把坐标x换成x⊙s后再建kd-tree、生成DAG和RBF权重，数据值本身不变。
// 目标是让缩放后的距离与数值差成正比，即|Δv|≈‖Δx⊙s‖，这样沿不同坐标轴“近”的含义在数值上一致。
// 是否启用由点云形状决定，形状用flatness=sqrt(λmax/λmin)衡量，λ是坐标协方差矩阵的特征值。
// flatness与论文中的定义相同：等于1时各方向同样分散，越大点云越扁。
namespace unsz
{
    // 自动模式的经验阈值，由多个数据集上显式off/on的率失真和耗时对比确定：
    // 原始flatness>=20：点云极扁，一定启用。原始flatness<=2：点云接近各向同性，不训练直接关闭。
    // Ocean（1.40）和Ocean-large（1.54）的98个不是常量的field里，训练后只有1个会启用，
    // 它在REL 1e-2、1e-3、1e-4时文件反而大2.4%、3.0%、1.7%。
    // 启用后文件变小的TAPS是2.92，Katrina是168.5。
    // 其余情况先训练，缩放后flatness至多变为原来的1/1.21才启用，否则收益抵不上单独生成DAG的成本。
    inline constexpr double coordinate_rescaling_original_flatness_enable_threshold=20;
    inline constexpr double coordinate_rescaling_original_flatness_reject_threshold=2;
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

    // 求坐标协方差矩阵（未除以点数，不影响特征值之比）。坐标都减去第0个点的坐标再累加，避免大数相减。
    // 点按固定的256块分开，各块求和，再按块的顺序加起来。块数固定，所以结果和线程数无关
    template<typename T_coord>
    vector<double> calculate_coordinate_covariance(const Array2D<T_coord>&coordinates,uint32_t dim,uint32_t thread_num)
    {
        constexpr uint32_t chunk_num=256;
        uint64_t point_num=coordinates.n0;
        const T_coord*coords=coordinates.data.data();
        // 每块依次放各维的和，再放各对维度乘积的和
        uint32_t sum_num=dim+dim*dim;
        vector<double> chunk_sums((uint64_t)chunk_num*sum_num,0),sums(sum_num,0),covariance((uint64_t)dim*dim);
        parallel_for_tasks(chunk_num,thread_num,[&](uint32_t chunk_id)
        {
            uint64_t begin=point_num*chunk_id/chunk_num,end=point_num*(chunk_id+1)/chunk_num;
            double*chunk=chunk_sums.data()+(uint64_t)chunk_id*sum_num;
            for(uint32_t row=0;row<dim;row++)
            {
                double row_origin=coords[row],sum=0;
                for(uint64_t point_id=begin;point_id<end;point_id++)
                    sum+=(double)coords[point_id*dim+row]-row_origin;
                chunk[row]=sum;
                for(uint32_t col=row;col<dim;col++)
                {
                    double col_origin=coords[col],product_sum=0;
                    for(uint64_t point_id=begin;point_id<end;point_id++)
                        product_sum+=((double)coords[point_id*dim+row]-row_origin)*
                            ((double)coords[point_id*dim+col]-col_origin);
                    chunk[dim+row*dim+col]=product_sum;
                }
            }
        });
        for(uint32_t chunk_id=0;chunk_id<chunk_num;chunk_id++)
            for(uint32_t index=0;index<sum_num;index++)
                sums[index]+=chunk_sums[(uint64_t)chunk_id*sum_num+index];
        for(uint32_t row=0;row<dim;row++)
            for(uint32_t col=row;col<dim;col++)
                covariance[(uint64_t)row*dim+col]=covariance[(uint64_t)col*dim+row]=
                    sums[dim+row*dim+col]-sums[row]*sums[col]/point_num;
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
    // 先均匀地随机保留30%的点，再在其中给每个训练slice抽目标点，每个目标取10个最近邻组成训练点对。抽样方式见stratified_position
    // 最近邻按(距离平方,点编号)取，和遍历顺序无关。-ordering-device是gpu或check时在GPU上找，否则在CPU上建kd树找，两边结果相同。
    // 每个目标的参考点按从远到近存放
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::prepare_coordinate_rescaling_sample_geometry(uint32_t sample_file_num)
    {
        if(coordinate_rescaling_sample_target_offsets.size()==sample_file_num+1)
            return;
        auto sampling_start_time=timing_now();
        // 点很少时多留一些，保证每个目标点找得到rbf_reference_num个别的点
        uint32_t first_sample_num=max<uint32_t>(min(point_num,rbf_reference_num+1),
            (uint32_t)ceil(point_num*coordinate_rescaling_first_sample_ratio));
        // 第一次抽样和每个训练slice的抽样各用一个固定的种子。抽样方式见stratified_position
        uint64_t first_sample_seed=mix_random_bits(0);
        coordinate_rescaling_sample_target_offsets.assign(sample_file_num+1,0);
        coordinate_rescaling_sample_target_ids.clear();
        coordinate_rescaling_sample_reference_ids.clear();
        uint32_t remaining_target_num=coordinate_rescaling_target_num;
        for(uint32_t sample_file_id=0;sample_file_id<sample_file_num;sample_file_id++)
        {
            uint32_t remaining_file_num=sample_file_num-sample_file_id;
            uint32_t target_num=min<uint32_t>(first_sample_num,
                (remaining_target_num+remaining_file_num-1)/remaining_file_num);
            uint64_t seed=mix_random_bits(mix_random_bits(sample_file_id+1));
            remaining_target_num-=target_num;
            for(uint32_t index=0;index<target_num;index++)
                coordinate_rescaling_sample_target_ids.push_back((int)stratified_position(
                    stratified_position(index,first_sample_num,target_num,seed),point_num,first_sample_num,
                    first_sample_seed));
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
                gpu_find_exact_nearest(coord_array.data.data(),point_num,dim,first_sample_num,first_sample_seed,
                    target_ids,nearest_num,gpu_nearest_ids);
            }
            else
                throw runtime_error("GPU近邻搜索只支持float坐标");
#else
            throw runtime_error("这个版本编译时没有打开CUDA，不能用-ordering-device "+ordering_device);
#endif
        }
        if(!uses_gpu||checks_cpu)
        {
            vector<int> first_sample_ids(first_sample_num);
            for(uint32_t index=0;index<first_sample_num;index++)
                first_sample_ids[index]=(int)stratified_position(index,point_num,first_sample_num,first_sample_seed);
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
        // 各点对每一维坐标差的平方，也只依赖坐标
        coordinate_rescaling_sample_squared_differences.clear();
        for(uint32_t target_index=0;target_index<target_ids.size();target_index++)
            for(uint32_t ref_offset=0;ref_offset<rbf_reference_num;ref_offset++)
            {
                uint64_t pair_id=(uint64_t)target_index*rbf_reference_num+ref_offset;
                int reference_id=coordinate_rescaling_sample_reference_ids[pair_id];
                for(uint32_t d=0;d<dim;d++)
                {
                    double difference=(double)coord_array[target_ids[target_index]][d]-
                        (double)coord_array[reference_id][d];
                    coordinate_rescaling_sample_squared_differences.push_back(difference*difference);
                }
            }
        printf("coordinate rescaling shared sample geometry: first_sample_points=%u/%u,targets=%llu,references=%llu,sampling time=%f s,nearest search time=%f s\n",first_sample_num,point_num,(unsigned long long)coordinate_rescaling_sample_target_ids.size(),(unsigned long long)coordinate_rescaling_sample_reference_ids.size(),sampling_time,seconds_since(nearest_start_time));
    }

    // 读取训练slice的数值，把每个点对展开成坐标差Δx和数值差Δv，跳过属于常量标签（如异常值）的点。
    // 每个训练slice是一组，Δv除以该slice的绝对误差界（见下面的注释）。
    // 抽到的点对没有一对都属于要预测的标签时返回false，这时没法训练
    template<typename T_coord,typename T_data>
    bool param_c<T_coord,T_data>::prepare_coordinate_rescaling_training_data()
    {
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
        vector<double>&value_differences=coordinate_rescaling_training_value_differences;
        vector<uint32_t>&kept_pairs=coordinate_rescaling_training_pairs;
        value_differences.clear();
        kept_pairs.clear();
        coordinate_rescaling_training_group_begins.assign(1,0);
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
            // 样本点在整个slice里很分散，取值的时间几乎都在等内存，所以多线程一起取。各目标依次放它自己和参考点的值
            uint32_t value_num=rbf_reference_num+1;
            vector<T_data> values((uint64_t)(target_end-target_begin)*value_num);
#pragma omp parallel for schedule(static) num_threads(thread_num) if(thread_num>1)
            for(uint32_t target_index=target_begin;target_index<target_end;target_index++)
            {
                T_data*target_values=values.data()+(uint64_t)(target_index-target_begin)*value_num;
                target_values[0]=data[coordinate_rescaling_sample_target_ids[target_index]];
                for(uint32_t ref_offset=0;ref_offset<rbf_reference_num;ref_offset++)
                    target_values[1+ref_offset]=data[coordinate_rescaling_sample_reference_ids[
                        (uint64_t)target_index*rbf_reference_num+ref_offset]];
            }
            for(uint32_t target_index=target_begin;target_index<target_end;target_index++)
            {
                const T_data*target_values=values.data()+(uint64_t)(target_index-target_begin)*value_num;
                sampled_target_num++;
                if(!coordinate_rescaling_value_is_trainable(target_values[0]))
                    continue;
                uint32_t retained_ref_num=0;
                for(uint32_t ref_offset=0;ref_offset<rbf_reference_num;ref_offset++)
                {
                    T_data reference_value=target_values[1+ref_offset];
                    if(!coordinate_rescaling_value_is_trainable(reference_value))
                        continue;
                    kept_pairs.push_back(target_index*rbf_reference_num+ref_offset);
                    value_differences.push_back(abs(((double)target_values[0]-(double)reference_value)*value_scale));
                    retained_ref_num++;
                }
                retained_target_num+=retained_ref_num>0;
                complete_target_num+=retained_ref_num==rbf_reference_num;
            }
            coordinate_rescaling_training_group_begins.push_back(value_differences.size());
        }
        if(value_differences.empty())
            return false;
        double minimum_value_scale=*min_element(value_scale_by_group.begin(),value_scale_by_group.end());
        double maximum_value_scale=*max_element(value_scale_by_group.begin(),value_scale_by_group.end());
        printf("coordinate rescaling training normalization=per-slice absolute error bound,sample_files=%llu,"
            "value_scale_range=[%.12g,%.12g]\n",(unsigned long long)training_files.size(),minimum_value_scale,
            maximum_value_scale);
        printf("coordinate rescaling sampled targets=%u,retained targets=%u,complete targets=%u,pairs=%llu\n",sampled_target_num,retained_target_num,complete_target_num,(unsigned long long)value_differences.size());
        double pair_assembly_time=seconds_since(pair_assembly_start_time)-coordinate_rescaling_training_input_time;
        printf("coordinate rescaling training-data breakdown: shared_geometry=%.6f s,pair_assembly=%.6f s,input_excluded=%.6f s\n",sample_geometry_time,pair_assembly_time,coordinate_rescaling_training_input_time);
        return true;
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

    // 一组训练点对在某组缩放系数下的损失、梯度和正规方程的矩阵，都还没有乘这一组的权重
    struct coordinate_rescaling_sums_c
    {
        double squared_residual=0;//Σr_i²
        vector<double> gradient,matrix;//Σr·J，ΣJ·Jᵀ

        void add(const coordinate_rescaling_sums_c&other)
        {
            squared_residual+=other.squared_residual;
            for(uint32_t index=0;index<gradient.size();index++)
                gradient[index]+=other.gradient[index];
            for(uint32_t index=0;index<matrix.size();index++)
                matrix[index]+=other.matrix[index];
        }
    };

    // 训练：找各维的缩放系数s_d，让每个点对的距离‖Δx_i⊙s‖接近|Δv_i|（已除以所在slice的误差界）。
    // 残差r_i=|Δv_i|-‖Δx_i⊙s‖，损失为Σ_g(m_g)^p，m_g是第g个训练slice的平均r_i²，用Gauss-Newton法求最小。
    // 变量取u_d=s_d²：有的field在某一维上数值几乎不变，最好的s_d接近0，这时r对s_d的导数也趋于0，
    // 用s_d当变量要走很多步，用u_d不会。
    // 对u求导后，第g组每个点对的权重为m_g^(p-1)/N_g（常数因子不影响步长），每轮按当前u更新权重。
    // 正规方程为(Σw·J·Jᵀ)Δu=-Σw·J·r，其中J_d=∂r/∂u_d=-Δx_d²/(2‖Δx⊙s‖)。
    // u_d不小于最大一维的1e-12倍（s_d不小于1e-6倍），到了下限又还想变小的维这一步不动。
    // 每一步做回溯线搜索：步长从1开始减半，直到损失下降，最小到1/256。损失下降不到百万分之一时停下。
    // 最后归一化使Σs_d²=dim，因为只有各轴之间的相对比例影响最近邻关系。
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::train_coordinate_rescaling()
    {
        const vector<double>&value_differences=coordinate_rescaling_training_value_differences;
        const vector<uint64_t>&group_begins=coordinate_rescaling_training_group_begins;
        if(value_differences.empty())
            throw runtime_error("坐标缩放缺少训练数据");
        // 每组的点对按固定的个数分块，各块并行求和，再按块的顺序加起来，所以结果和线程数无关
        constexpr uint64_t chunk_pair_num=4096;
        uint32_t group_num=(uint32_t)group_begins.size()-1;
        vector<array<uint64_t,3>> chunks;//{第几组,从第几个点对开始,到第几个为止}
        for(uint32_t group_id=0;group_id<group_num;group_id++)
            for(uint64_t begin=group_begins[group_id];begin<group_begins[group_id+1];begin+=chunk_pair_num)
                chunks.push_back({group_id,begin,min(begin+chunk_pair_num,group_begins[group_id+1])});
        vector<double> group_losses(group_num);
        vector<coordinate_rescaling_sums_c> group_sums;
        const coordinate_rescaling_sums_c empty_sums{0,vector<double>(dim,0),vector<double>((uint64_t)dim*dim,0)};
        auto calculate_loss=[&](const vector<double>&squared_scales)
        {
            vector<coordinate_rescaling_sums_c> chunk_sums(chunks.size(),empty_sums);
            parallel_for_tasks((uint32_t)chunks.size(),thread_num,[&](uint32_t chunk_id)
            {
                coordinate_rescaling_sums_c sums=empty_sums;
                for(uint64_t pair_id=chunks[chunk_id][1];pair_id<chunks[chunk_id][2];pair_id++)
                {
                    const double*squared_differences=coordinate_rescaling_sample_squared_differences.data()+
                        (uint64_t)coordinate_rescaling_training_pairs[pair_id]*dim;
                    double squared_distance=0;
                    for(uint32_t d=0;d<dim;d++)
                        squared_distance+=squared_differences[d]*squared_scales[d];
                    double distance=sqrt(squared_distance),residual=value_differences[pair_id]-distance;
                    sums.squared_residual+=residual*residual;
                    if(distance==0)
                        continue;
                    double gradient_factor=-residual/(2*distance),matrix_factor=1/(4*squared_distance);
                    for(uint32_t row=0;row<dim;row++)
                    {
                        sums.gradient[row]+=gradient_factor*squared_differences[row];
                        double row_factor=matrix_factor*squared_differences[row];
                        for(uint32_t col=0;col<dim;col++)
                            sums.matrix[(uint64_t)row*dim+col]+=row_factor*squared_differences[col];
                    }
                }
                chunk_sums[chunk_id]=move(sums);
            });
            group_sums.assign(group_num,empty_sums);
            for(size_t chunk_id=0;chunk_id<chunks.size();chunk_id++)
                group_sums[chunks[chunk_id][0]].add(chunk_sums[chunk_id]);
            double loss=0;
            for(uint32_t group_id=0;group_id<group_num;group_id++)
            {
                uint64_t pair_num=group_begins[group_id+1]-group_begins[group_id];
                group_losses[group_id]=pair_num>0?group_sums[group_id].squared_residual/pair_num:0;
                loss+=pow(group_losses[group_id],coordinate_rescaling_difficult_group_loss_power);
            }
            return loss;
        };
        // 起点：各维系数相同，取让Σr_i²最小的那个
        vector<double> squared_scales(dim,1);
        double product_sum=0,square_sum=0;
        for(uint64_t pair_id=0;pair_id<value_differences.size();pair_id++)
        {
            const double*squared_differences=coordinate_rescaling_sample_squared_differences.data()+
                (uint64_t)coordinate_rescaling_training_pairs[pair_id]*dim;
            double squared_distance=accumulate(squared_differences,squared_differences+dim,0.0);
            product_sum+=value_differences[pair_id]*sqrt(squared_distance);
            square_sum+=squared_distance;
        }
        if(product_sum>0&&square_sum>0)
            squared_scales.assign(dim,(product_sum/square_sum)*(product_sum/square_sum));
        double loss=calculate_loss(squared_scales);
        uint32_t function_evaluation_num=1,accepted_step_num=0;
        for(bool finished=false;!finished&&function_evaluation_num<100;)
        {
            coordinate_rescaling_sums_c weighted_sums=empty_sums;
            for(uint32_t group_id=0;group_id<group_num;group_id++)
            {
                uint64_t pair_num=group_begins[group_id+1]-group_begins[group_id];
                if(pair_num==0)
                    continue;
                double weight=pow(max(group_losses[group_id],numeric_limits<double>::min()),
                    coordinate_rescaling_difficult_group_loss_power-1)/pair_num;
                for(double&value:group_sums[group_id].gradient)
                    value*=weight;
                for(double&value:group_sums[group_id].matrix)
                    value*=weight;
                weighted_sums.add(group_sums[group_id]);
            }
            double lower_limit=1e-12**max_element(squared_scales.begin(),squared_scales.end());
            vector<double> step;
            vector<uint8_t> is_fixed(dim,0);
            bool solvable=true;
            for(bool solved=false;!solved&&solvable;)
            {
                vector<double> matrix=weighted_sums.matrix,right_hand_side(dim);
                for(uint32_t row=0;row<dim;row++)
                {
                    right_hand_side[row]=is_fixed[row]?0:-weighted_sums.gradient[row];
                    for(uint32_t col=0;col<dim;col++)
                        if(is_fixed[row]||is_fixed[col])
                            matrix[(uint64_t)row*dim+col]=row==col;
                }
                solvable=solve_coordinate_rescaling_normal_equation(move(matrix),move(right_hand_side),step);
                solved=true;
                for(uint32_t d=0;solvable&&d<dim;d++)
                    if(!is_fixed[d]&&step[d]<0&&squared_scales[d]<=lower_limit)
                    {
                        is_fixed[d]=1;
                        solved=false;
                    }
            }
            if(!solvable)
                break;
            finished=true;
            for(double step_ratio=1;function_evaluation_num<100&&step_ratio>=1.0/256;step_ratio/=2)
            {
                vector<double> candidate=squared_scales;
                for(uint32_t d=0;d<dim;d++)
                    candidate[d]=max(candidate[d]+step_ratio*step[d],lower_limit);
                double candidate_loss=calculate_loss(candidate);
                function_evaluation_num++;
                if(candidate_loss<loss)
                {
                    finished=loss-candidate_loss<=1e-6*loss;
                    loss=candidate_loss;
                    squared_scales=move(candidate);
                    accepted_step_num++;
                    break;
                }
            }
        }
        printf("coordinate rescaling optimization group loss power=%.6g,accepted steps=%u,function evaluations=%u\n",
            coordinate_rescaling_difficult_group_loss_power,accepted_step_num,function_evaluation_num);
        double squared_norm=accumulate(squared_scales.begin(),squared_scales.end(),0.0);
        if(!(squared_norm>0)||!isfinite(squared_norm))
            throw runtime_error("坐标缩放训练得到无效的对角矩阵");
        for(uint32_t d=0;d<dim;d++)
            coordinate_rescaling_diagonal[d]=sqrt(squared_scales[d]*dim/squared_norm);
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
            T_coord*coords=coord_array.data.data();
            for(uint32_t d=0;d<dim;d++)
            {
                T_coord scale=scales[d],lower=numeric_limits<T_coord>::infinity(),upper=-lower;
                for(uint64_t point_id=begin;point_id<end;point_id++)
                {
                    T_coord value=coords[point_id*dim+d]*scale;
                    coords[point_id*dim+d]=value;
                    lower=min(lower,value);
                    upper=max(upper,value);
                }
                chunk_min_coords[(uint64_t)chunk_id*dim+d]=lower;
                chunk_max_coords[(uint64_t)chunk_id*dim+d]=upper;
            }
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
}
