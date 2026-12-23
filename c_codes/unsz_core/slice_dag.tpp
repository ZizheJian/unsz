#pragma once

// 跨slice DAG：每个slice用哪几个slice预测、按什么顺序压。
// 一个field的全部slice排成二维网格，形状是{第0轴长度,第1轴长度}，例如{12个时间,80个深度}；没有张量信息时是{slice数,1}。
// slice在网格里的编号是“第0轴下标×第1轴长度+第1轴下标”。
// DAG从最后压的一层往前定：开始时所有slice都留着，第k步沿steps[k]这条轴，从留着的slice里每隔一个取出一个，
// 作为倒数第k+1层。
// 取出的slice由同一条轴上左右相邻的两个留着的slice插值预测，右边没有时只用左边那个。
// 做完所有步还留着的slice只用slice内预测，互不依赖，最先压；然后从最后一步取出的那层压到第一步取出的那层。
// 同一层的slice互不依赖。标签和数值用同一个DAG
namespace unsz
{
    inline uint32_t tensor_slice_id(const array<uint32_t,2>&shape,uint32_t axis0_index,uint32_t axis1_index)
    {
        return axis0_index*shape[1]+axis1_index;
    }

    // 例如“0,0,1+residual”：先沿第0轴取两次，再沿第1轴取一次，跨slice预测再加残差补偿。没有步骤时是none
    inline string slice_dag_name(const slice_dag_choice_c&choice)
    {
        if(choice.steps.empty())
            return "none";
        string name;
        for(uint8_t axis:choice.steps)
            name+=(name.empty()?"":",")+to_string(axis);
        return name+(choice.use_spatial_residual?"+residual":"");
    }

    inline slice_dag_choice_c parse_slice_dag(const string&text)
    {
        slice_dag_choice_c choice;
        if(text=="none")
            return choice;
        const string suffix="+residual";
        string steps=text;
        if(steps.size()>suffix.size()&&steps.compare(steps.size()-suffix.size(),suffix.size(),suffix)==0)
        {
            choice.use_spatial_residual=true;
            steps.resize(steps.size()-suffix.size());
        }
        for(size_t position=0;position<steps.size();position++)
            if(position%2==0?steps[position]!='0'&&steps[position]!='1':steps[position]!=',')
                throw runtime_error("-slice-dag必须是auto、none，或者用逗号隔开的0和1，后面可以加+residual："+text);
            else if(position%2==0)
                choice.steps.push_back((uint8_t)(steps[position]-'0'));
        if(steps.empty()||steps.size()%2==0)
            throw runtime_error("-slice-dag的步骤写得不完整："+text);
        return choice;
    }

    // 沿axis取一次：stride是两条轴上留着的slice的间隔。返回取出的slice和它们的参考slice，slice编号从小到大
    inline vector<pair<uint32_t,reference_slices_c>> slice_dag_step_targets(const array<uint32_t,2>&shape,
        const array<vector<double>,2>&axis_coordinates,const array<uint32_t,2>&stride,uint8_t axis)
    {
        vector<pair<uint32_t,reference_slices_c>> targets;
        array<uint32_t,2> begin{{0,0}},increment=stride;
        begin[axis]=stride[axis];
        increment[axis]=2*stride[axis];
        const vector<double>&coordinates=axis_coordinates[axis];
        auto coordinate=[&](uint32_t index){return coordinates.empty()?(double)index:coordinates[index];};
        for(uint32_t index0=begin[0];index0<shape[0];index0+=increment[0])
            for(uint32_t index1=begin[1];index1<shape[1];index1+=increment[1])
            {
                uint32_t position=axis==0?index0:index1,left=position-stride[axis],right=position+stride[axis];
                auto slice_id=[&](uint32_t index)
                {
                    return (int32_t)(axis==0?tensor_slice_id(shape,index,index1):tensor_slice_id(shape,index0,index));
                };
                reference_slices_c dependency;
                dependency.source_indices[0]=slice_id(left);
                dependency.source_weights[0]=1;
                dependency.source_num=1;
                if(right<shape[axis])
                {
                    double right_weight=(coordinate(position)-coordinate(left))/(coordinate(right)-coordinate(left));
                    dependency.source_indices[1]=slice_id(right);
                    dependency.source_weights={{1-right_weight,right_weight}};
                    dependency.source_num=2;
                }
                targets.push_back({tensor_slice_id(shape,index0,index1),dependency});
            }
        return targets;
    }

    // 做完各步以后还留着的slice
    inline vector<uint32_t> slice_dag_first_layer(const array<uint32_t,2>&shape,const array<uint32_t,2>&stride)
    {
        vector<uint32_t> slices;
        for(uint32_t index0=0;index0<shape[0];index0+=stride[0])
            for(uint32_t index1=0;index1<shape[1];index1+=stride[1])
                slices.push_back(tensor_slice_id(shape,index0,index1));
        return slices;
    }

    inline void validate_slice_dag(const slice_dag_c&dag,uint32_t slice_num)
    {
        if(dag.processing_order.size()!=slice_num||dag.dependencies.size()!=slice_num)
            throw runtime_error("跨slice DAG没有覆盖全部slice");
        vector<uint8_t> processed(slice_num,0);
        for(uint32_t slice_id:dag.processing_order)
        {
            if(slice_id>=slice_num||processed[slice_id])
                throw runtime_error("跨slice DAG里有重复或越界的slice");
            const reference_slices_c&dependency=dag.dependencies[slice_id];
            for(uint32_t source_index=0;source_index<dependency.source_num;source_index++)
            {
                int32_t source_id=dependency.source_indices[source_index];
                if(source_id<0||(uint32_t)source_id>=slice_num||!processed[source_id])
                    throw runtime_error("跨slice DAG引用了还没压的slice");
                if(!isfinite(dependency.source_weights[source_index]))
                    throw runtime_error("跨slice预测的权重不是有限值");
            }
            processed[slice_id]=1;
        }
    }

    // slice_layers非空时，写出每个slice是第几步取出的，一直留着的记成步数
    inline slice_dag_c generate_slice_dag(const array<uint32_t,2>&shape,const array<vector<double>,2>&axis_coordinates,
        const vector<uint8_t>&steps,vector<uint32_t>*slice_layers=nullptr)
    {
        uint32_t slice_num=shape[0]*shape[1];
        array<uint32_t,2> stride{{1,1}};
        slice_dag_c dag;
        dag.dependencies.assign(slice_num,{});
        if(slice_layers)
            slice_layers->assign(slice_num,(uint32_t)steps.size());
        vector<vector<uint32_t>> layers;
        for(uint8_t axis:steps)
        {
            if(axis>1||stride[axis]>=shape[axis])
                throw runtime_error("跨slice DAG的步骤超出了这个field的slice数");
            layers.push_back({});
            for(const auto&target:slice_dag_step_targets(shape,axis_coordinates,stride,axis))
            {
                layers.back().push_back(target.first);
                dag.dependencies[target.first]=target.second;
                if(slice_layers)
                    (*slice_layers)[target.first]=(uint32_t)layers.size()-1;
            }
            stride[axis]*=2;
        }
        layers.push_back(slice_dag_first_layer(shape,stride));
        for(auto layer=layers.rbegin();layer!=layers.rend();++layer)
            dag.processing_order.insert(dag.processing_order.end(),layer->begin(),layer->end());
        validate_slice_dag(dag,slice_num);
        return dag;
    }
}
