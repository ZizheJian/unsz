#pragma once

namespace unsz
{
    inline constexpr unsigned char compression_file_magic[8]={'U','N','S','Z','P','S','1','1'};
    // 23：单头反向构造排序时给坐标加扰动，DAG和旧版本不同
    // 24：global排序都用整数网格上的反向构造（不分partition时整个数据一个网格），挑点时加反向层号上限和分数乘随机数，去掉坐标扰动
    // 25：文件头加数值码流的编码方式，单标签时可以用分partition Rice编码
    // 26：跨slice DAG改成逐层决定，文件头记录每一步沿哪条轴取，代替原来的固定方案编号
    // 28：反向构造挑点时，层号门槛从31改成15，分数还要乘(16+层号)，DAG和旧版本不同
    // 30：反向构造挑点时去掉分数乘随机数，DAG和旧版本不同
    inline constexpr uint32_t compression_file_version=30;
    // 两种标签时，只有第一个要预测的标签记录组内各结构的量化码数。常量标签没有量化码；两个标签都要预测时每个目标正好有一个量化码，
    // 第二个标签的量化码数等于结构的目标数减去第一个标签的
    inline bool records_structure_code_nums(const vector<label_codec_e>&codecs,uint32_t label_id)
    {
        return codecs[label_id]!=label_codec_e::constant&&(label_id==0||codecs[0]==label_codec_e::constant);
    }

    // 编号连续的group_structure_num个预测结构组成一组，每组一个payload
    inline uint32_t compression_group_num(uint32_t structure_num,uint32_t group_structure_num)
    {
        return (structure_num+group_structure_num-1)/group_structure_num;
    }

    inline pair<uint32_t,uint32_t> compression_group_range(uint32_t group_id,uint32_t structure_num,uint32_t group_structure_num)
    {
        uint32_t structure_begin=group_id*group_structure_num;
        return {structure_begin,min(structure_num,structure_begin+group_structure_num)};
    }

    // 变长整数：每字节低7位是数据，从低位到高位，最高位为1表示后面还有
    inline void append_varint(vector<unsigned char>&bytes,uint32_t value)
    {
        for(;value>=128;value>>=7)
            bytes.push_back((unsigned char)(value|128));
        bytes.push_back((unsigned char)value);
    }

    template<typename T>
    void append_binary(vector<unsigned char> &bytes,const T &value)
    {
        uint64_t begin=bytes.size();
        bytes.resize(begin+sizeof(T));
        memcpy(bytes.data()+begin,&value,sizeof(T));
    }

    template<typename T>
    T read_binary(const unsigned char *&cursor,const unsigned char *end)
    {
        if ((uint64_t)(end-cursor)<sizeof(T))
            throw runtime_error("压缩文件头不完整");
        T value;
        memcpy(&value,cursor,sizeof(T));
        cursor+=sizeof(T);
        return value;
    }

    template<typename T>
    vector<unsigned char> huffman_encode(vector<T> &value_vec,T *min_value=nullptr,T *max_value=nullptr,uint64_t *header_byte_num=nullptr)
    {
        if (value_vec.empty())
            return {};
        huffman_encoder_class<T> encoder;
        encoder.preprocess_encode(value_vec.data(),value_vec.size());
        if(min_value)
            *min_value=encoder.get_min_value();
        if(max_value)
            *max_value=encoder.get_max_value();
        uint64_t max_byte_num=(uint64_t)value_vec.size()*(2*sizeof(T)+1)+64;
        vector<unsigned char> bytes(max<uint64_t>(4096,max_byte_num));
        unsigned char *cursor=bytes.data();
        encoder.save(cursor);
        if(header_byte_num)
            *header_byte_num=cursor-bytes.data();
        encoder.encode(value_vec.data(),value_vec.size(),cursor);
        bytes.resize(cursor-bytes.data());
        return bytes;
    }

    template<typename T>
    vector<T> huffman_decode(const unsigned char *bytes,uint64_t byte_num,uint64_t value_num)
    {
        if (value_num==0)
        {
            if (byte_num!=0)
                throw runtime_error("空数据流具有非空Huffman字节流");
            return {};
        }
        if (byte_num==0)
            throw runtime_error("Huffman字节流为空");
        const unsigned char *cursor=bytes;
        huffman_encoder_class<T> decoder;
        decoder.load(cursor);
        vector<T> result(value_num);
        decoder.decode(cursor,result.data(),value_num);
        if ((uint64_t)(cursor-bytes)!=byte_num)
            throw runtime_error("Huffman解码消耗的字节数与数据流长度不一致");
        return result;
    }

    inline vector<unsigned char> zstd_compress(const vector<unsigned char> &source,int compression_level=3)
    {
        vector<unsigned char> result(ZSTD_compressBound(source.size()));
        uint64_t result_size=ZSTD_compress(result.data(),result.size(),source.data(),source.size(),compression_level);
        if (ZSTD_isError(result_size))
            throw runtime_error("Zstd压缩失败："+string(ZSTD_getErrorName(result_size)));
        result.resize(result_size);
        return result;
    }

    inline vector<unsigned char> zstd_decompress(const unsigned char *source,uint64_t source_size)
    {
        uint64_t result_size=ZSTD_getFrameContentSize(source,source_size);
        if (result_size==ZSTD_CONTENTSIZE_ERROR || result_size==ZSTD_CONTENTSIZE_UNKNOWN)
            throw runtime_error("无法从Zstd帧中读取解压大小");
        vector<unsigned char> result(result_size);
        uint64_t actual_size=ZSTD_decompress(result.data(),result.size(),source,source_size);
        if (ZSTD_isError(actual_size))
            throw runtime_error("Zstd解压失败："+string(ZSTD_getErrorName(actual_size)));
        if (actual_size!=result_size)
            throw runtime_error("Zstd解压后的大小与帧记录不一致");
        return result;
    }

    inline void append_varuint(vector<unsigned char> &bytes,uint64_t value)
    {
        while (value>=128)
        {
            bytes.push_back((value&127)|128);
            value>>=7;
        }
        bytes.push_back(value);
    }

    // 两种标签时，标签预测错了的位置写成：个数，然后各个位置加1后和前一个的差，都是变长整数。positions从小到大，先减去base
    inline vector<unsigned char> label_error_position_bytes(const uint32_t*positions,uint64_t position_num,uint64_t base)
    {
        vector<unsigned char> result;
        append_varuint(result,position_num);
        uint64_t previous_position_plus_one=0;
        for(uint64_t index=0;index<position_num;index++)
        {
            uint64_t position_plus_one=positions[index]-base+1;
            append_varuint(result,position_plus_one-previous_position_plus_one);
            previous_position_plus_one=position_plus_one;
        }
        return result;
    }

    // 按标签符号（预测错了是1）找出预测错了的位置，再按label_error_position_bytes写成字节
    inline vector<unsigned char> label_symbol_bytes(const vector<uint8_t>&symbols)
    {
        vector<uint32_t> positions;
        for(uint64_t index=0;index<symbols.size();index++)
            if(symbols[index])
                positions.push_back(index);
        return label_error_position_bytes(positions.data(),positions.size(),0);
    }

    inline uint64_t read_varuint(const unsigned char *&cursor,const unsigned char *end)
    {
        uint64_t result=0;
        uint32_t shift=0;
        while (cursor<end && shift<=63)
        {
            uint8_t byte=*cursor++;
            result|=(uint64_t)(byte&127)<<shift;
            if ((byte&128)==0)
                return result;
            shift+=7;
        }
        throw runtime_error("变长无符号整数不完整或超出uint64_t范围");
    }

    // label_error_position_bytes的逆过程：value_num个符号里预测错了的位置，加上base以后依次追加到positions
    inline void decode_label_error_positions(const vector<unsigned char>&bytes,uint64_t value_num,uint64_t base,vector<uint32_t>&positions)
    {
        const unsigned char *cursor=bytes.data(),*end=bytes.data()+bytes.size();
        uint64_t error_num=read_varuint(cursor,end);
        if (error_num>value_num)
            throw runtime_error("标签预测错了的个数超过标签总数");
        uint64_t position_plus_one=0;
        for (uint64_t i=0;i<error_num;i++)
        {
            uint64_t delta=read_varuint(cursor,end);
            if (delta==0 || delta>value_num-position_plus_one)
                throw runtime_error("标签预测错了的位置差分越界");
            position_plus_one+=delta;
            positions.push_back(base+position_plus_one-1);
        }
        if (cursor!=end)
            throw runtime_error("标签预测错了的位置差分流末尾存在未解析数据");
    }

    // 压缩文件头：magic、版本、点数、partition数、网格每维位数、数据类型字节数、标签数，然后是跨slice DAG、
    // slice网格的形状和数值码流的编码方式，最后是每个标签的元数据。
    // 写文件和三处读文件都用它，文件头加字段时只改这里
    template<typename T_data>
    struct compression_file_header_c
    {
        uint32_t point_num=0,partition_num=0,data_type_byte_num=sizeof(T_data),label_num=0;
        uint8_t partition_grid_bit_num=0;//反向构造的网格每维位数，见canonical_math.hpp
        uint8_t value_codec=0;//0：Huffman加Zstd，按组；1：分partition Rice编码，见rice_codec.hpp
        // 跨slice DAG。先写一个字节：步数乘2，加残差补偿时再加1；再写网格形状（两个变长整数）；
        // 两条轴都超过1时，每步再写1比特表示沿哪条轴
        slice_dag_choice_c slice_dag_choice;
        array<uint32_t,2> tensor_shape{{0,0}};
        vector<uint8_t> label_source_ids,label_effective_codecs,label_codecs;
        vector<uint32_t> label_point_nums;
        vector<T_data> label_min_data,label_max_data;
        // 文件头字节数的上限，读文件头时先读这么多字节
        static constexpr uint64_t maximum_byte_num=8+5*sizeof(uint32_t)+3*sizeof(uint8_t)+2*5+8+
            2*(3*sizeof(uint8_t)+sizeof(uint32_t)+2*sizeof(T_data));

        void append(vector<unsigned char>&bytes) const
        {
            bytes.insert(bytes.end(),compression_file_magic,compression_file_magic+8);
            append_binary<uint32_t>(bytes,compression_file_version);
            append_binary(bytes,point_num);
            append_binary(bytes,partition_num);
            append_binary(bytes,partition_grid_bit_num);
            append_binary(bytes,data_type_byte_num);
            append_binary(bytes,label_num);
            const vector<uint8_t>&steps=slice_dag_choice.steps;
            append_binary<uint8_t>(bytes,(uint8_t)(steps.size()*2+slice_dag_choice.use_spatial_residual));
            append_varint(bytes,tensor_shape[0]);
            append_varint(bytes,tensor_shape[1]);
            if(tensor_shape[0]>1&&tensor_shape[1]>1)
                for(uint32_t begin=0;begin<steps.size();begin+=8)
                {
                    uint8_t axis_bits=0;
                    for(uint32_t step=begin;step<min<size_t>(steps.size(),begin+8);step++)
                        axis_bits|=(uint8_t)(steps[step]<<(step-begin));
                    append_binary(bytes,axis_bits);
                }
            append_binary(bytes,value_codec);
            for(uint32_t label_id=0;label_id<label_num;label_id++)
            {
                append_binary(bytes,label_source_ids[label_id]);
                append_binary(bytes,label_effective_codecs[label_id]);
                append_binary(bytes,label_codecs[label_id]);
                append_binary(bytes,label_point_nums[label_id]);
                append_binary(bytes,label_min_data[label_id]);
                append_binary(bytes,label_max_data[label_id]);
            }
        }

        void read(const unsigned char*&cursor,const unsigned char*end)
        {
            if((uint64_t)(end-cursor)<8||memcmp(cursor,compression_file_magic,8)!=0)
                throw runtime_error("不是受支持的UNSZ标签文件");
            cursor+=8;
            uint32_t version=read_binary<uint32_t>(cursor,end);
            if(version!=compression_file_version)
                throw runtime_error("不支持的UNSZ文件版本："+to_string(version));
            point_num=read_binary<uint32_t>(cursor,end);
            partition_num=read_binary<uint32_t>(cursor,end);
            partition_grid_bit_num=read_binary<uint8_t>(cursor,end);
            data_type_byte_num=read_binary<uint32_t>(cursor,end);
            label_num=read_binary<uint32_t>(cursor,end);
            if(label_num==0||label_num>2)
                throw runtime_error("压缩文件包含无效标签数量");
            uint8_t step_code=read_binary<uint8_t>(cursor,end);
            slice_dag_choice.use_spatial_residual=step_code&1;
            slice_dag_choice.steps.assign(step_code/2,0);
            for(uint32_t axis=0;axis<2;axis++)
            {
                uint64_t length=0;
                uint8_t byte=128;
                for(uint32_t shift=0;byte&128;shift+=7)
                {
                    byte=read_binary<uint8_t>(cursor,end);
                    length|=(uint64_t)(byte&127)<<min<uint32_t>(shift,56);
                }
                if(length==0||length>numeric_limits<uint32_t>::max())
                    throw runtime_error("压缩文件的slice网格形状无效");
                tensor_shape[axis]=(uint32_t)length;
            }
            // 只有一条轴时每一步都沿这条轴
            if(tensor_shape[0]==1)
                fill(slice_dag_choice.steps.begin(),slice_dag_choice.steps.end(),1);
            else if(tensor_shape[1]>1)
                for(uint32_t step=0,axis_bits=0;step<slice_dag_choice.steps.size();step++)
                {
                    if(step%8==0)
                        axis_bits=read_binary<uint8_t>(cursor,end);
                    slice_dag_choice.steps[step]=(uint8_t)((axis_bits>>(step%8))&1);
                }
            value_codec=read_binary<uint8_t>(cursor,end);
            if(value_codec>1)
                throw runtime_error("压缩文件的数值码流编码方式无效");
            label_source_ids.resize(label_num);
            label_effective_codecs.resize(label_num);
            label_codecs.resize(label_num);
            label_point_nums.resize(label_num);
            label_min_data.resize(label_num);
            label_max_data.resize(label_num);
            for(uint32_t label_id=0;label_id<label_num;label_id++)
            {
                label_source_ids[label_id]=read_binary<uint8_t>(cursor,end);
                label_effective_codecs[label_id]=read_binary<uint8_t>(cursor,end);
                label_codecs[label_id]=read_binary<uint8_t>(cursor,end);
                label_point_nums[label_id]=read_binary<uint32_t>(cursor,end);
                label_min_data[label_id]=read_binary<T_data>(cursor,end);
                label_max_data[label_id]=read_binary<T_data>(cursor,end);
            }
        }
    };

    template<typename T_coord,typename T_data>
    template<bool two_labels>
    void param_c<T_coord,T_data>::decode_current_compression_streams(decompression_file_state_c<T_data>&state)
    {
        uint32_t &label_num=state.label_num;
        bool &has_label=state.has_label;
        uint64_t &label_target_num=state.label_target_num;
        vector<const unsigned char*>&structure_unpredictable_value_begin_vec=state.structure_unpredictable_value_begin_vec,&structure_unpredictable_value_end_vec=state.structure_unpredictable_value_end_vec;
        vector<unsigned char> &container=current_compressed_bytes;
        const unsigned char *cursor=container.data(),*end=container.data()+container.size();
        compression_file_header_c<T_data> header;
        header.read(cursor,end);
        if(header.partition_num!=partition_num||header.partition_grid_bit_num!=partition_grid_bit_num)
            throw runtime_error("压缩文件的partition数或网格位数与同一field第一个文件不一致");
        if(header.tensor_shape!=current_tensor_shape||header.slice_dag_choice.steps!=slice_dag_choice.steps||
            header.slice_dag_choice.use_spatial_residual!=slice_dag_choice.use_spatial_residual)
            throw runtime_error("压缩文件的跨slice DAG与同一field第一个文件不一致");
        if (header.point_num!=point_num)
            throw runtime_error("压缩文件点数与坐标点数不一致");
        if (header.data_type_byte_num!=sizeof(T_data))
            throw runtime_error("压缩文件的数据类型大小与解压程序不一致");
        label_num=header.label_num;
        if(label_num!=(two_labels?2u:1u))
            throw runtime_error(two_labels?"两种标签field配置要求码流包含两个标签":"单标签field配置要求码流包含一个标签");
        has_label=label_num==2;
        label_target_num=0;
        label_abs_eb_vec.resize(label_num);
        label_codec_vec.resize(label_num);
        if(prediction_structure_vec.empty())
            throw runtime_error("UNSZ payload码流缺少预测结构");
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            if(label_id>=label_source_id_vec.size()||header.label_source_ids[label_id]!=label_source_id_vec[label_id])
                throw runtime_error("压缩文件的原始标签编号与当前field配置不一致");
            if(header.label_effective_codecs[label_id]!=(uint8_t)label_config_vec[label_id].codec)
                throw runtime_error("压缩文件的effective codec与当前field配置不一致");
            uint8_t codec=header.label_codecs[label_id];
            if(codec!=(uint8_t)label_codec_e::constant&&codec!=(uint8_t)label_codec_e::rbf)
                throw runtime_error("压缩文件包含未知的标签编码方式");
            label_codec_vec[label_id]=(label_codec_e)codec;
        }
        label_point_num_vec=header.label_point_nums;
        label_min_data_vec=header.label_min_data;
        label_max_data_vec=header.label_max_data;
        if(accumulate(label_point_num_vec.begin(),label_point_num_vec.end(),(uint64_t)0)!=point_num)
            throw runtime_error("压缩文件中的各标签点数之和与总点数不一致");
        uint32_t structure_num=prediction_structure_vec.size();
        // 解压时数值码流的编码由文件头决定，不看命令行
        value_codec=header.value_codec==1?"rice":"huffman";
        if(state.only_header)
            return;
        if(header.value_codec==1)
        {
            decode_rice_streams(state,cursor,end);
            return;
        }
        uint32_t group_structure_num=read_binary<uint32_t>(cursor,end);
        if(group_structure_num==0)
            throw runtime_error("压缩文件的分组参数无效");
        uint32_t payload_num=read_binary<uint32_t>(cursor,end);
        if(payload_num!=compression_group_num(structure_num,group_structure_num))
            throw runtime_error("压缩文件的payload数量与当前预测结构的分组数不一致");
        vector<uint64_t> payload_begin_vec(payload_num+1);
        for(uint32_t payload_id=0;payload_id<=payload_num;payload_id++)
            payload_begin_vec[payload_id]=read_binary<uint64_t>(cursor,end);
        if(payload_begin_vec.front()!=0||payload_begin_vec.back()!=(uint64_t)(end-cursor))
            throw runtime_error("payload偏移表与文件长度不一致");
        for(uint32_t payload_id=0;payload_id<payload_num;payload_id++)
            if(payload_begin_vec[payload_id]>payload_begin_vec[payload_id+1])
                throw runtime_error("payload偏移表不是递增的");
        vector<uint64_t>&structure_target_begins=state.structure_target_begins;
        structure_target_begins.assign(structure_num+1,0);
        for(uint32_t structure_index=0;structure_index<structure_num;structure_index++)
            structure_target_begins[structure_index+1]=structure_target_begins[structure_index]+
                prediction_structure_vec[structure_index].target_num;
        uint64_t total_target_num=structure_target_begins.back();
        vector<vector<uint32_t>> group_label_error_positions(payload_num);
        // 量化码数组不填零，解码时各线程直接写进去
        state.label_codes.resize(label_num);
        state.label_code_counts.assign(label_num,vector<uint32_t>(structure_num,0));
        for(uint32_t label_id=0;label_id<label_num;label_id++)
            state.label_codes[label_id].reset(new int32_t[total_target_num]);
        structure_unpredictable_value_begin_vec.resize(structure_num);
        structure_unpredictable_value_end_vec.resize(structure_num);
        const unsigned char *payload_base=cursor;
        parallel_for_tasks(payload_num,thread_num,[&](uint32_t group_id)
        {
            const unsigned char *payload_cursor=payload_base+payload_begin_vec[group_id];
            const unsigned char *payload_end=payload_base+payload_begin_vec[group_id+1];
            auto [structure_begin,structure_end]=compression_group_range(group_id,structure_num,group_structure_num);
            uint64_t group_target_num=0;
            for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                group_target_num+=prediction_structure_vec[structure_index].target_num;
            if(has_label)
            {
                uint64_t target_num=read_binary<uint64_t>(payload_cursor,payload_end);
                uint64_t zstd_byte_num=read_binary<uint64_t>(payload_cursor,payload_end);
                if(target_num!=group_target_num)
                    throw runtime_error("payload标签符号数量与预测目标数量不一致");
                if((uint64_t)(payload_end-payload_cursor)<zstd_byte_num)
                    throw runtime_error("payload标签流不完整");
                if(target_num==0&&zstd_byte_num!=0)
                    throw runtime_error("空payload标签流具有非空Zstd字节流");
                // 同一组各结构的标签符号依次拼接，正好是预测顺序里这一组的区间
                if(target_num>0)
                    decode_label_error_positions(zstd_decompress(payload_cursor,zstd_byte_num),target_num,structure_target_begins[structure_begin],group_label_error_positions[group_id]);
                payload_cursor+=zstd_byte_num;
            }
            // structure_code_nums[标签][组内序号]是组内各结构的量化码数。单标签时每个目标一个量化码，常量标签没有量化码；
            // 两种标签时第一个要预测的标签要解压完才知道，所以码流里存了组内最后一个结构以外各结构的量化码数，最后一个结构用总数减去其余结构。
            // 另一个标签是常量时没有量化码，也要预测时等于结构的目标数减去第一个标签的
            uint32_t group_size=structure_end-structure_begin;
            vector<vector<uint64_t>> structure_code_nums(label_num,vector<uint64_t>(group_size,0));
            for(uint32_t label_id=0;label_id<label_num;label_id++)
            {
                uint64_t zstd_byte_num=read_binary<uint64_t>(payload_cursor,payload_end);
                uint64_t code_num=read_varuint(payload_cursor,payload_end),huffman_byte_num=read_varuint(payload_cursor,payload_end);
                vector<uint64_t>&code_nums=structure_code_nums[label_id];
                if(has_label&&records_structure_code_nums(label_codec_vec,label_id))
                {
                    uint64_t remaining_code_num=code_num;
                    for(uint32_t local_index=0;local_index+1<group_size;local_index++)
                    {
                        code_nums[local_index]=read_varuint(payload_cursor,payload_end);
                        if(code_nums[local_index]>remaining_code_num)
                            throw runtime_error("两种标签数值流中各结构的量化码数之和超过总数");
                        remaining_code_num-=code_nums[local_index];
                    }
                    code_nums[group_size-1]=remaining_code_num;
                }
                else if(label_codec_vec[label_id]!=label_codec_e::constant)
                    for(uint32_t local_index=0;local_index<group_size;local_index++)
                    {
                        uint64_t target_num=prediction_structure_vec[structure_begin+local_index].target_num;
                        if(has_label&&structure_code_nums[0][local_index]>target_num)
                            throw runtime_error("两种标签数值流中第一个标签的量化码数超过结构的目标数");
                        code_nums[local_index]=has_label?target_num-structure_code_nums[0][local_index]:target_num;
                    }
                if(accumulate(code_nums.begin(),code_nums.end(),(uint64_t)0)!=code_num)
                    throw runtime_error("数值流的量化码数与各结构的量化码数之和不一致");
                if(code_num>group_target_num||(uint64_t)(payload_end-payload_cursor)<zstd_byte_num)
                    throw runtime_error("payload数值流不完整");
                if((code_num==0)!=(zstd_byte_num==0))
                    throw runtime_error("payload数值流的量化码数量与Zstd字节流不一致");
                if(code_num>0)
                {
                    vector<unsigned char> huffman_bytes=zstd_decompress(payload_cursor,zstd_byte_num);
                    if(huffman_bytes.size()!=huffman_byte_num)
                        throw runtime_error("payload的Huffman字节数与解压结果不一致");
                    // 组内各结构的量化码依次拼接，按各结构的量化码数拆回各结构
                    vector<int32_t> codes=huffman_decode<int32_t>(huffman_bytes.data(),huffman_byte_num,code_num);
                    uint64_t code_offset=0;
                    for(uint32_t local_index=0;local_index<group_size;local_index++)
                    {
                        uint32_t structure_index=structure_begin+local_index;
                        if(code_nums[local_index]>prediction_structure_vec[structure_index].target_num)
                            throw runtime_error("结构的量化码数量超过目标数");
                        state.label_code_counts[label_id][structure_index]=code_nums[local_index];
                        copy(codes.begin()+code_offset,codes.begin()+code_offset+code_nums[local_index],state.label_codes[label_id].get()+structure_target_begins[structure_index]);
                        code_offset+=code_nums[local_index];
                    }
                }
                payload_cursor+=zstd_byte_num;
            }
            if((payload_end-payload_cursor)%sizeof(T_data)!=0)
                throw runtime_error("payload不可预测值流的字节数不完整");
            // 每个结构的不可预测值个数等于它各标签量化码里INT_MIN的个数
            const unsigned char *unpredictable_value_cursor=payload_cursor;
            for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
            {
                structure_unpredictable_value_begin_vec[structure_index]=unpredictable_value_cursor;
                uint64_t unpredictable_value_num=0;
                for(uint32_t label_id=0;label_id<label_num;label_id++)
                {
                    const int32_t*codes=state.label_codes[label_id].get()+structure_target_begins[structure_index];
                    unpredictable_value_num+=count(codes,codes+state.label_code_counts[label_id][structure_index],numeric_limits<int32_t>::min());
                }
                if((uint64_t)(payload_end-unpredictable_value_cursor)/sizeof(T_data)<unpredictable_value_num)
                    throw runtime_error("payload不可预测值数量不足");
                unpredictable_value_cursor+=unpredictable_value_num*sizeof(T_data);
                structure_unpredictable_value_end_vec[structure_index]=unpredictable_value_cursor;
            }
            if(unpredictable_value_cursor!=payload_end)
                throw runtime_error("数值流存在未使用的不可预测值");
        });
        state.label_error_positions.clear();
        for(const vector<uint32_t>&positions:group_label_error_positions)
            state.label_error_positions.insert(state.label_error_positions.end(),positions.begin(),positions.end());
        label_target_num=has_label?total_target_num:0;
        cursor=end;
    }

    // 分partition Rice码流：结构数，两张表的字节数，两张表（各结构码流的字节数、第0个码，见rice_encode_tables），
    // 再是各结构的码流。
    // 码流留在压缩文件缓冲区里，不复制。在GPU上重建时CPU不解码；
    // 否则各结构并行解出量化码，不可预测点的原值留在码流里，用指针指过去
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::decode_rice_streams(decompression_file_state_c<T_data>&state,const unsigned char*&cursor,const unsigned char*end)
    {
        uint32_t structure_num=prediction_structure_vec.size();
        if(read_binary<uint32_t>(cursor,end)!=structure_num)
            throw runtime_error("Rice码流的partition数和预测结构数不一致");
        uint32_t table_byte_num=read_binary<uint32_t>(cursor,end);
        if((uint64_t)(end-cursor)<table_byte_num)
            throw runtime_error("压缩文件里各partition的表不完整");
        state.uses_rice=true;
        state.rice_table_bytes=cursor;
        state.rice_table_byte_num=table_byte_num;
        cursor+=table_byte_num;
        state.rice_bytes=cursor;
        state.rice_byte_num=(uint64_t)(end-cursor);
        cursor=end;
        uint32_t label_num=state.label_num;
        state.rice_gpu_decode=state.gpu_rice_modes&&uses_gpu_rice_codec(label_num)&&ordering_device!="check";
        state.label_target_num=label_num==2?point_num:0;
        // 在GPU上重建时，两张表在rice_decompress_batch里解
        if(state.rice_gpu_decode)
            return;
        vector<uint64_t>&byte_begins=state.rice_partition_byte_begins;
        byte_begins.resize(structure_num+1);
        state.rice_first_codes.resize(structure_num);
        rice_decode_tables(state.rice_table_bytes,table_byte_num,structure_num,0,byte_begins.data(),
            state.rice_first_codes.data());
        if(state.rice_byte_num!=byte_begins.back())
            throw runtime_error("Rice码流的长度和各partition的字节数之和不一致");
        vector<uint64_t>&structure_target_begins=state.structure_target_begins;
        structure_target_begins.assign(structure_num+1,0);
        for(uint32_t structure_index=0;structure_index<structure_num;structure_index++)
            structure_target_begins[structure_index+1]=structure_target_begins[structure_index]+
                prediction_structure_vec[structure_index].target_num;
        state.label_code_counts.assign(label_num,vector<uint32_t>(structure_num,0));
        state.structure_unpredictable_value_begin_vec.assign(structure_num,nullptr);
        state.structure_unpredictable_value_end_vec.assign(structure_num,nullptr);
        // 两种标签时码只属于要预测的那个标签，另一个标签是常量，没有码；标签预测错了的位置按预测顺序从小到大
        uint32_t predicted_label=label_num==2&&label_codec_vec[0]==label_codec_e::constant?1:0;
        state.label_codes.resize(label_num);
        for(uint32_t label_id=0;label_id<label_num;label_id++)
            state.label_codes[label_id].reset(new int32_t[structure_target_begins.back()]);
        vector<vector<uint32_t>> structure_error_positions(structure_num);
        parallel_for_tasks(structure_num,thread_num,[&](uint32_t structure_index)
        {
            uint32_t count=structure_target_begins[structure_index+1]-structure_target_begins[structure_index],code_num=count,unpredictable_num=0;
            vector<uint8_t> symbols(label_num==2?count:0);
            const uint8_t*values=rice_decode_partition<T_data>(state.rice_bytes+byte_begins[structure_index],
                byte_begins[structure_index+1]-byte_begins[structure_index],state.rice_first_codes[structure_index],code_num,
                state.label_codes[predicted_label].get()+structure_target_begins[structure_index],unpredictable_num,
                label_num==2?symbols.data():nullptr,count);
            state.label_code_counts[predicted_label][structure_index]=code_num;
            for(uint32_t position=0;position<symbols.size();position++)
                if(symbols[position])
                    structure_error_positions[structure_index].push_back(structure_target_begins[structure_index]+position);
            state.structure_unpredictable_value_begin_vec[structure_index]=values;
            state.structure_unpredictable_value_end_vec[structure_index]=values+(uint64_t)unpredictable_num*sizeof(T_data);
        });
        state.label_error_positions.clear();
        for(const vector<uint32_t>&positions:structure_error_positions)
            state.label_error_positions.insert(state.label_error_positions.end(),positions.begin(),positions.end());
    }

    // 每组的预测结构数，最后一组可以少于这个数。partition按kd树逐层二分编号，编号连续的2^g个partition有公共的父节点，在空间上连成一块
    template<typename T_coord,typename T_data>
    uint32_t param_c<T_coord,T_data>::compression_group_structure_num() const
    {
        return max<uint32_t>(1,min<uint32_t>(partitions_per_group,prediction_structure_vec.size()));
    }

    // 一个结构每个标签有几个量化码。单标签时每个目标一个，常量标签没有；两种标签时按目标的实际标签数，要用到label_id_vec，只在压缩端用
    template<typename T_coord,typename T_data>
    vector<uint32_t> param_c<T_coord,T_data>::structure_label_code_nums(const prediction_structure_c<T_calc>&prediction_structure,uint32_t label_num) const
    {
        vector<uint32_t> code_nums(label_num,0);
        if(label_num==1)
            code_nums[0]=label_codec_vec[0]==label_codec_e::constant?0:prediction_structure.target_num;
        else
            for(int target_id:prediction_structure.target_ids)
                if(label_codec_vec[label_id_vec[target_id]]!=label_codec_e::constant)
                    code_nums[label_id_vec[target_id]]++;
        return code_nums;
    }

    // 一组结构写成一个payload：标签符号流（两种标签时），然后每个标签一段数值流，最后是不可预测值。
    // 数值流：Zstd字节数（uint64），量化码数和Huffman字节数（变长整数），两种标签时第一个要预测的标签再加组内最后一个结构以外各结构的量化码数（变长整数），
    // 然后是组内各结构的量化码依次拼接、用一张Huffman表编码后的Zstd流。Huffman编码在GPU上做过时直接用GPU给出的字节，check模式下CPU再编一遍比较。
    // 编码后释放这些结构的量化码、标签符号和不可预测值
    template<typename T_coord,typename T_data>
    encoded_compression_payload_c param_c<T_coord,T_data>::encode_compression_group(compression_file_state_c&state,vector<value_compression_result_c<T_data>>&result_vec,uint32_t group_id)
    {
        uint32_t label_num=state.label_num;
        pair<uint32_t,uint32_t> structure_range=compression_group_range(group_id,result_vec.size(),compression_group_structure_num());
        uint32_t structure_begin=structure_range.first,structure_end=structure_range.second;
        bool has_label=label_num==2,has_gpu_streams=!state.gpu_huffman_streams.empty(),encodes_on_cpu=!has_gpu_streams||state.checks_gpu_huffman;
        encoded_compression_payload_c result;
        // 两种标签时先写这一组标签预测错了的位置。在GPU上做时直接用GPU给出的位置，check模式下再和CPU的标签符号比较
        if(has_label)
        {
            uint64_t target_num=0;
            for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                target_num+=prediction_structure_vec[structure_index].target_num;
            vector<unsigned char> delta_bytes,gpu_delta_bytes;
            if(has_gpu_streams&&target_num>0)
            {
                uint64_t target_begin=prediction_structure_vec[structure_begin].prediction_order_offset;
                const vector<uint32_t>&positions=state.gpu_label_error_positions;
                auto first=lower_bound(positions.begin(),positions.end(),target_begin),last=lower_bound(positions.begin(),positions.end(),target_begin+target_num);
                gpu_delta_bytes=label_error_position_bytes(positions.data()+(first-positions.begin()),last-first,target_begin);
            }
            if(encodes_on_cpu)
            {
                vector<uint8_t> label_symbols;
                for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                {
                    label_symbols.insert(label_symbols.end(),result_vec[structure_index].label_symbols.begin(),result_vec[structure_index].label_symbols.end());
                    vector<uint8_t>().swap(result_vec[structure_index].label_symbols);
                }
                if(label_symbols.size()!=target_num)
                    throw runtime_error("标签符号数量与预测目标数量不一致");
                if(!label_symbols.empty())
                    delta_bytes=label_symbol_bytes(label_symbols);
                if(has_gpu_streams)
                    state.gpu_label_stream_differs[group_id]=delta_bytes!=gpu_delta_bytes;
            }
            else
                delta_bytes.swap(gpu_delta_bytes);
            vector<unsigned char> zstd_bytes;
            if(!delta_bytes.empty())
                zstd_bytes=zstd_compress(delta_bytes,zstd_compression_level);
            append_binary<uint64_t>(result.bytes,target_num);
            append_binary<uint64_t>(result.bytes,zstd_bytes.size());
            result.bytes.insert(result.bytes.end(),zstd_bytes.begin(),zstd_bytes.end());
            result.label_position_delta_byte_num=delta_bytes.size();
            result.label_zstd_byte_num=zstd_bytes.size();
        }
        // 各结构各标签的量化码数：在GPU上做时用GPU数出来的，否则按目标的标签数，再和量化码的个数核对
        vector<vector<uint32_t>> structure_code_nums(structure_end-structure_begin);
        for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
        {
            vector<uint32_t>&code_nums=structure_code_nums[structure_index-structure_begin];
            code_nums=has_gpu_streams&&!state.checks_gpu_huffman?state.gpu_structure_code_nums[structure_index]:structure_label_code_nums(prediction_structure_vec[structure_index],label_num);
            for(uint32_t label_id=0;label_id<label_num&&encodes_on_cpu;label_id++)
                if(code_nums[label_id]!=result_vec[structure_index].label_quantized_error_vec[label_id].size()||(has_gpu_streams&&code_nums[label_id]!=state.gpu_structure_code_nums[structure_index][label_id]))
                    throw runtime_error("标签"+to_string(label_id)+"的量化码数量与目标的标签不一致");
        }
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            uint64_t stream=(uint64_t)group_id*label_num+label_id,code_num=0;
            for(const vector<uint32_t>&code_nums:structure_code_nums)
                code_num+=code_nums[label_id];
            vector<unsigned char> huffman_bytes;
            if(encodes_on_cpu)
            {
                vector<int32_t> codes;
                codes.reserve(code_num);
                for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                {
                    const vector<int32_t>&structure_codes=result_vec[structure_index].label_quantized_error_vec[label_id];
                    codes.insert(codes.end(),structure_codes.begin(),structure_codes.end());
                }
                huffman_bytes=huffman_encode<int32_t>(codes);
                if(has_gpu_streams)
                    state.gpu_huffman_stream_differs[stream]=huffman_bytes!=state.gpu_huffman_streams[stream];
            }
            else
                huffman_bytes.swap(state.gpu_huffman_streams[stream]);
            for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                vector<int32_t>().swap(result_vec[structure_index].label_quantized_error_vec[label_id]);
            vector<unsigned char> stream_header;
            append_varuint(stream_header,code_num);
            append_varuint(stream_header,huffman_bytes.size());
            // 两种标签时，各结构有几个量化码要解压完才知道。第一个要预测的标签写出组内最后一个结构以外各结构的量化码数，解压时各结构可以并行，
            // 另一个标签的由目标数推出来，见records_structure_code_nums
            if(has_label&&records_structure_code_nums(label_codec_vec,label_id))
                for(uint32_t local_index=0;local_index+1<structure_code_nums.size();local_index++)
                    append_varuint(stream_header,structure_code_nums[local_index][label_id]);
            vector<unsigned char> zstd_bytes;
            if(!huffman_bytes.empty())
                zstd_bytes=zstd_compress(huffman_bytes,zstd_compression_level);
            append_binary<uint64_t>(result.bytes,zstd_bytes.size());
            result.bytes.insert(result.bytes.end(),stream_header.begin(),stream_header.end());
            result.bytes.insert(result.bytes.end(),zstd_bytes.begin(),zstd_bytes.end());
            result.value_huffman_byte_num+=huffman_bytes.size();
            result.value_zstd_byte_num+=zstd_bytes.size();
        }
        for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
        {
            vector<T_data>&unpredictable_values=result_vec[structure_index].unpredictable_value_vec;
            const unsigned char *unpredictable_bytes=(const unsigned char*)unpredictable_values.data();
            result.bytes.insert(result.bytes.end(),unpredictable_bytes,unpredictable_bytes+unpredictable_values.size()*sizeof(T_data));
            result.unpredictable_value_byte_num+=unpredictable_values.size()*sizeof(T_data);
            vector<T_data>().swap(unpredictable_values);
        }
        return result;
    }

    // 汇总各结构的统计，再把各组并行编码成payload，计入无损编码时间
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::encode_compression_groups(compression_file_state_c&state,vector<value_compression_result_c<T_data>>&result_vec)
    {
        // 数各标签的量化码要用到预测序列
        if(state.label_num==2)
            download_prediction_structures_if_needed();
        for(const value_compression_result_c<T_data>&result:result_vec)
        {
            state.label_error_num+=result.label_error_num;
            state.tensor_prediction_num+=result.tensor_prediction_num;
        }
        auto encoding_start_time=timing_now();
        uint32_t structure_num=result_vec.size(),group_structure_num=compression_group_structure_num();
        state.encoded_payload_vec.assign(compression_group_num(structure_num,group_structure_num),{});
        state.gpu_huffman_stream_differs.assign(state.gpu_huffman_streams.size(),0);
        state.gpu_label_stream_differs.assign(state.encoded_payload_vec.size(),0);
        parallel_for_tasks((uint32_t)state.encoded_payload_vec.size(),thread_num,[&](uint32_t group_id)
        {
            state.encoded_payload_vec[group_id]=encode_compression_group(state,result_vec,group_id);
        });
        state.lossless_encoding_time=seconds_since(encoding_start_time);
        if(state.checks_gpu_huffman)
        {
            uint64_t differ_num=count(state.gpu_huffman_stream_differs.begin(),state.gpu_huffman_stream_differs.end(),1);
            printf("GPU Huffman encoding check: %llu of %llu streams differ from the CPU version\n",(unsigned long long)differ_num,(unsigned long long)state.gpu_huffman_stream_differs.size());
            if(differ_num>0)
                throw runtime_error("GPU的Huffman编码结果和CPU版本不同");
            if(state.has_label)
            {
                uint64_t label_differ_num=count(state.gpu_label_stream_differs.begin(),state.gpu_label_stream_differs.end(),1);
                printf("GPU label error position check: %llu of %llu groups differ from the CPU version\n",(unsigned long long)label_differ_num,(unsigned long long)state.gpu_label_stream_differs.size());
                if(label_differ_num>0)
                    throw runtime_error("GPU找出的标签预测错了的位置和CPU版本不同");
            }
        }
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::assemble_current_compression_file(compression_file_state_c&state)
    {
        auto stage_start_time=timing_now();
        uint32_t label_num=state.label_num;
        uint32_t structure_num=prediction_structure_vec.size(),group_structure_num=compression_group_structure_num();
        uint32_t payload_num=state.encoded_payload_vec.size();
        if(structure_num==0||(!state.uses_rice&&payload_num!=compression_group_num(structure_num,group_structure_num)))
            throw runtime_error("压缩payload数量与预测结构的分组数不一致");
        vector<encoded_compression_payload_c> &payload_vec=state.encoded_payload_vec;
        uint64_t label_position_delta_byte_num=0,label_zstd_byte_num=0,value_huffman_byte_num=0,value_zstd_byte_num=0,unpredictable_value_byte_num=0,payload_byte_num=0;
        for(const encoded_compression_payload_c &payload:payload_vec)
        {
            label_position_delta_byte_num+=payload.label_position_delta_byte_num;
            label_zstd_byte_num+=payload.label_zstd_byte_num;
            value_huffman_byte_num+=payload.value_huffman_byte_num;
            value_zstd_byte_num+=payload.value_zstd_byte_num;
            unpredictable_value_byte_num+=payload.unpredictable_value_byte_num;
            payload_byte_num+=payload.bytes.size();
        }
        // 两种标签时每个payload开头是标签符号流：符号数和Zstd字节数（各uint64）加Zstd流，其余都是数值流
        uint64_t label_stream_byte_num=state.has_label?(uint64_t)payload_num*2*sizeof(uint64_t)+label_zstd_byte_num:0;
        compression_file_header_c<T_data> header;
        header.point_num=point_num;
        header.partition_num=partition_num;
        header.partition_grid_bit_num=(uint8_t)partition_grid_bit_num;
        header.label_num=label_num;
        header.slice_dag_choice=slice_dag_choice;
        header.tensor_shape=current_tensor_shape;
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            header.label_source_ids.push_back(label_source_id_vec[label_id]);
            header.label_effective_codecs.push_back((uint8_t)label_config_vec[label_id].codec);
            header.label_codecs.push_back((uint8_t)label_codec_vec[label_id]);
        }
        header.label_point_nums=label_point_num_vec;
        header.label_min_data=label_min_data_vec;
        header.label_max_data=label_max_data_vec;
        header.value_codec=state.uses_rice?1:0;
        vector<unsigned char> container;
        header.append(container);
        current_gpu_output=state.rice_gpu_output;
        if(state.uses_rice)
        {
            // Rice码流：结构数，两张表的字节数，两张表，各结构的码流按字节依次拼接。在GPU上编的，表和码流写文件时才下载
            append_binary<uint32_t>(container,structure_num);
            if(state.rice_gpu_output)
            {
                append_binary<uint32_t>(container,state.rice_gpu_output->table_byte_num);
                payload_byte_num=state.rice_gpu_output->table_byte_num+state.rice_gpu_output->stream_byte_num;
            }
            else
            {
                if(state.rice_partition_byte_nums.size()!=structure_num||state.rice_first_codes.size()!=structure_num)
                    throw runtime_error("Rice码流的partition数和预测结构数不一致");
                vector<uint8_t> table_bytes;
                rice_encode_tables(state.rice_partition_byte_nums,state.rice_first_codes,table_bytes);
                append_binary<uint32_t>(container,table_bytes.size());
                container.insert(container.end(),table_bytes.begin(),table_bytes.end());
                container.insert(container.end(),state.rice_bytes.begin(),state.rice_bytes.end());
                payload_byte_num=table_bytes.size()+state.rice_bytes.size();
            }
            value_zstd_byte_num=payload_byte_num;
        }
        else
        {
        append_binary<uint32_t>(container,group_structure_num);
        append_binary<uint32_t>(container,payload_num);
        container.reserve(container.size()+(uint64_t)(payload_num+1)*sizeof(uint64_t)+payload_byte_num);
        uint64_t payload_begin=0;
        append_binary<uint64_t>(container,payload_begin);
        for(const encoded_compression_payload_c &payload:payload_vec)
        {
            payload_begin+=payload.bytes.size();
            append_binary<uint64_t>(container,payload_begin);
        }
        for(encoded_compression_payload_c &payload:payload_vec)
        {
            container.insert(container.end(),payload.bytes.begin(),payload.bytes.end());
            vector<unsigned char>().swap(payload.bytes);
        }
        }
        current_compressed_bytes=move(container);
        current_label_stream_bytes=label_stream_byte_num;
        current_value_stream_bytes=payload_byte_num-label_stream_byte_num;
        current_shared_metadata_bytes=current_compressed_byte_num()-current_label_stream_bytes-
            current_value_stream_bytes;
        state.lossless_encoding_time+=seconds_since(stage_start_time);
        current_compression_diagnostics.label_classification_time=state.label_classification_time;
        current_compression_diagnostics.label_setup_time=state.label_setup_time;
        current_compression_diagnostics.label_prediction_time=state.label_prediction_time;
        current_compression_diagnostics.value_prediction_time=state.value_prediction_time;
        current_compression_diagnostics.lossless_encoding_time=state.lossless_encoding_time;
        current_compression_diagnostics.label_target_num=state.label_target_num;
        current_compression_diagnostics.label_error_num=state.label_error_num;
        current_compression_diagnostics.tensor_prediction_num=state.tensor_prediction_num;
        current_compression_diagnostics.label_position_delta_byte_num=label_position_delta_byte_num;
        current_compression_diagnostics.label_zstd_byte_num=label_zstd_byte_num;
        current_compression_diagnostics.value_huffman_byte_num=value_huffman_byte_num;
        current_compression_diagnostics.value_zstd_byte_num=value_zstd_byte_num;
        current_compression_diagnostics.unpredictable_value_byte_num=unpredictable_value_byte_num;
    }

    // 当前slice压缩文件的字节数，含还留在显存里的码流
    template<typename T_coord,typename T_data>
    uint64_t param_c<T_coord,T_data>::current_compressed_byte_num() const
    {
        return current_compressed_bytes.size()+
            (current_gpu_output?current_gpu_output->table_byte_num+current_gpu_output->stream_byte_num:0);
    }

    // 写文件以前，把还留在显存里的码流接到压缩文件的后面
    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::download_current_gpu_stream()
    {
#ifdef UNSZ_CUDA
        if(current_gpu_output)
            gpu_preprocessor->rice_download_stream(*current_gpu_output,current_compressed_bytes);
#endif
        current_gpu_output=nullptr;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::print_current_compression_diagnostics() const
    {
        const compression_diagnostics_c&diagnostics=current_compression_diagnostics;
        double label_prediction_error_ratio=diagnostics.label_target_num?(double)diagnostics.label_error_num/diagnostics.label_target_num:0;
        if(current_prediction_framework.value_mode!=slice_prediction_mode_e::independent)
            printf("cross_time_prediction_num=%llu, ratio=%f\n",(unsigned long long)diagnostics.tensor_prediction_num,(double)diagnostics.tensor_prediction_num/point_num);
        printf("label_prediction_error_ratio=%f, label_position_delta_bytes=%llu, label_zstd_bytes=%llu, zstd_level=%d\n",label_prediction_error_ratio,(unsigned long long)diagnostics.label_position_delta_byte_num,(unsigned long long)diagnostics.label_zstd_byte_num,zstd_compression_level);
        printf("value_huffman_bytes=%llu, value_zstd_bytes=%llu, unpredictable_value_bytes=%llu, file_bytes=%llu\n",(unsigned long long)diagnostics.value_huffman_byte_num,(unsigned long long)diagnostics.value_zstd_byte_num,(unsigned long long)diagnostics.unpredictable_value_byte_num,(unsigned long long)current_compressed_byte_num());
        printf("label_stream_bytes=%llu, value_stream_bytes=%llu, shared_metadata_bytes=%llu\n",(unsigned long long)current_label_stream_bytes,(unsigned long long)current_value_stream_bytes,(unsigned long long)current_shared_metadata_bytes);
        uint32_t group_structure_num=compression_group_structure_num();
        printf("partitions_per_group=%u, groups=%u\n",group_structure_num,compression_group_num((uint32_t)prediction_structure_vec.size(),group_structure_num));
        printf("label_num=%u",(uint32_t)label_codec_vec.size());
        for(uint32_t label_id=0;label_id<label_codec_vec.size();label_id++)
        {
            const char *codec_name;
            if(label_codec_vec[label_id]==label_codec_e::constant)
                codec_name="constant";
            else if(label_codec_vec[label_id]==label_codec_e::rbf)
                codec_name="rbf";
            else
                throw runtime_error("未知的标签编码方式");
            printf(", set%u_num=%u, set%u_codec=%s",label_id,label_point_num_vec[label_id],label_id,codec_name);
        }
        printf("\n");
        if(print_compression_stage_time)
        {
            double label_time=diagnostics.label_classification_time+diagnostics.label_setup_time;
            printf("compression stage time: label=%f s, label_prediction=%f s, value_prediction=%f s, lossless_encoding=%f s\n",label_time,diagnostics.label_prediction_time,diagnostics.value_prediction_time,diagnostics.lossless_encoding_time);
            printf("label stage time: classification=%f s, setup=%f s\n",diagnostics.label_classification_time,diagnostics.label_setup_time);
        }
    }

    // 一个field的全部压缩结果放在一个文件里：是否缩放坐标（1字节），缩放时各维的系数，slice个数，
    // 按处理顺序各slice的字节数，然后依次是各slice的压缩结果。这里返回字节数以前的部分
    template<typename T_coord,typename T_data>
    vector<unsigned char> param_c<T_coord,T_data>::field_file_header() const
    {
        vector<unsigned char> bytes;
        append_binary(bytes,(uint8_t)use_coordinate_rescaling);
        if(use_coordinate_rescaling)
            for(double value:coordinate_rescaling_diagonal)
                append_binary(bytes,value);
        append_binary(bytes,(uint32_t)original_data_path_vec.size());
        return bytes;
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::read_field_file()
    {
        field_file_bytes=read_byte_file(field_file_path());
        const unsigned char*cursor=field_file_bytes.data(),*end=cursor+field_file_bytes.size();
        use_coordinate_rescaling=read_binary<uint8_t>(cursor,end)!=0;
        coordinate_rescaling_diagonal.assign(dim,1);
        if(use_coordinate_rescaling)
            for(double&value:coordinate_rescaling_diagonal)
                value=read_binary<double>(cursor,end);
        uint32_t slice_num=read_binary<uint32_t>(cursor,end);
        if(slice_num!=original_data_path_vec.size())
            throw runtime_error("压缩时有"+to_string(slice_num)+"个slice，解压时必须给出同样的全部slice");
        field_slice_begins.assign(1,cursor-field_file_bytes.data()+slice_num*sizeof(uint32_t));
        for(uint32_t file_id=0;file_id<slice_num;file_id++)
            field_slice_begins.push_back(field_slice_begins.back()+read_binary<uint32_t>(cursor,end));
        if(field_slice_begins.back()!=field_file_bytes.size())
            throw runtime_error("压缩文件的长度和各slice的字节数之和不一致："+field_file_path());
    }

    // 处理顺序里第file_id个slice的压缩结果
    template<typename T_coord,typename T_data>
    vector<unsigned char> param_c<T_coord,T_data>::field_slice_bytes(uint32_t file_id) const
    {
        return vector<unsigned char>(field_file_bytes.begin()+field_slice_begins[file_id],
            field_file_bytes.begin()+field_slice_begins[file_id+1]);
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::read_compressed_field_metadata()
    {
        auto read_header=[&](uint32_t file_id)
        {
            const unsigned char*cursor=field_file_bytes.data()+field_slice_begins[file_id];
            compression_file_header_c<T_data> header;
            header.read(cursor,field_file_bytes.data()+field_slice_begins[file_id+1]);
            return header;
        };
        compression_file_header_c<T_data> header=read_header(0);
        if(header.point_num!=point_num)
            throw runtime_error("压缩文件的点数与坐标文件不一致");
        // 解压时的partition数以压缩文件为准，-partition-num和-max-partition-point-num只在压缩时起作用
        if(header.partition_num==0||header.partition_num>point_num||(header.partition_num&(header.partition_num-1))!=0)
            throw runtime_error("压缩文件的partition数无效："+to_string(header.partition_num));
        partition_num=header.partition_num;
        if(header.partition_grid_bit_num==0||header.partition_grid_bit_num*dim>63)
            throw runtime_error("压缩文件的网格位数无效："+to_string(header.partition_grid_bit_num));
        partition_grid_bit_num=header.partition_grid_bit_num;
        if(header.data_type_byte_num!=sizeof(T_data))
            throw runtime_error("压缩文件的数据类型大小与解压程序不一致");
        uint32_t label_num=header.label_num;
        if(header.tensor_shape!=current_tensor_shape)
            throw runtime_error("压缩时有"+to_string(header.tensor_shape[0])+"×"+to_string(header.tensor_shape[1])+
                "个slice，解压时必须给出同样的全部slice");
        set_slice_dag(header.slice_dag_choice);
        vector<uint8_t> source_ids=header.label_source_ids,effective_codecs=header.label_effective_codecs;
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            if(source_ids[label_id]>=configured_label_config_vec.size())
                throw runtime_error("压缩文件的原始标签编号越界");
            if(effective_codecs[label_id]!=(uint8_t)label_codec_e::constant&&effective_codecs[label_id]!=(uint8_t)label_codec_e::rbf)
                throw runtime_error("压缩文件包含未知的effective codec");
        }
        label_config_vec.clear();
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            label_config_vec.push_back(configured_label_config_vec[source_ids[label_id]]);
            label_config_vec.back().codec=(label_codec_e)effective_codecs[label_id];
        }
        label_source_id_vec=move(source_ids);
        if(label_num==1)
        {
            label_rule_vec.clear();
        }
        else
            label_rule_vec=configured_label_rule_vec;
        field_label_min_data={{numeric_limits<double>::infinity(),numeric_limits<double>::infinity()}};
        field_label_max_data={{-numeric_limits<double>::infinity(),-numeric_limits<double>::infinity()}};
        if(any_of(label_config_vec.begin(),label_config_vec.end(),[](const label_config_c&config){return config.error_mode==label_error_mode_e::field_relative;}))
        {
            // FIELD_REL的ABS EB依赖整个field的range，因此读取全部slice的头里各标签的min/max
            for(uint32_t file_id=0;file_id<original_data_path_vec.size();file_id++)
            {
                compression_file_header_c<T_data> slice_header=read_header(file_id);
                if(slice_header.label_num!=label_num)
                    throw runtime_error("同一field的slice标签数量不一致："+original_data_path_vec[file_id]);
                for(uint32_t label_id=0;label_id<label_num;label_id++)
                {
                    if(slice_header.label_point_nums[label_id]==0)
                        continue;
                    field_label_min_data[label_id]=min(field_label_min_data[label_id],(double)slice_header.label_min_data[label_id]);
                    field_label_max_data[label_id]=max(field_label_max_data[label_id],(double)slice_header.label_max_data[label_id]);
                }
            }
        }
    }

}
