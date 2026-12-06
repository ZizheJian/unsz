#pragma once

namespace unsz
{
    inline constexpr unsigned char compression_file_magic[8]={'U','N','S','Z','P','S','1','1'};
    inline constexpr uint32_t compression_file_version=19;
    inline constexpr uint32_t max_quantization_band_num=16;

    // 按预测目标在自己预测序列里的相对位置分段，返回band_num+1个起点。第b段（b>=1）从相对位置(位置+0.5)/target_num首次不小于4^-(band_num-b)的位置开始，
    // 即(2*位置+1)*4^(band_num-b)>=2*target_num，用整数计算，压缩端和解压端结果一致。band_num=5时各段的分界是1/256、1/64、1/16、1/4
    inline vector<uint32_t> quantization_band_begins(uint32_t target_num,uint32_t band_num)
    {
        vector<uint32_t> begins(band_num+1,0);
        for(uint32_t band=1;band<band_num;band++)
        {
            uint64_t divisor=(uint64_t)1<<(2*(band_num-band));
            uint64_t ceiling=(2*(uint64_t)target_num+divisor-1)/divisor;
            begins[band]=(uint32_t)min<uint64_t>(ceiling/2,target_num);
        }
        begins[band_num]=target_num;
        return begins;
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

    inline uint8_t encode_prediction_pipeline(const string&pipeline)
    {
        if(pipeline=="independent")return 0;
        if(pipeline=="extrapolation")return 1;
        if(pipeline=="interpolation")return 2;
        if(pipeline=="extrapolation_spatial_residual")return 3;
        if(pipeline=="interpolation_spatial_residual")return 4;
        if(pipeline=="anchor_interpolation")return 5;
        if(pipeline=="anchor_interpolation_spatial_residual")return 6;
        throw runtime_error("不能写入未知预测pipeline："+pipeline);
    }

    inline string decode_prediction_pipeline(uint8_t pipeline)
    {
        if(pipeline==0)return "independent";
        if(pipeline==1)return "extrapolation";
        if(pipeline==2)return "interpolation";
        if(pipeline==3)return "extrapolation_spatial_residual";
        if(pipeline==4)return "interpolation_spatial_residual";
        if(pipeline==5)return "anchor_interpolation";
        if(pipeline==6)return "anchor_interpolation_spatial_residual";
        throw runtime_error("压缩文件包含未知预测pipeline编号："+to_string(pipeline));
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

    // 每段一张Huffman表，各段的Huffman字节依次拼接。band_header依次写入每段的量化码数和Huffman字节数，table_byte_num累加各段Huffman表的字节数
    inline vector<unsigned char> huffman_encode_bands(vector<vector<int32_t>>&band_codes,vector<unsigned char>*band_header=nullptr,uint64_t*table_byte_num=nullptr)
    {
        vector<unsigned char> huffman_bytes;
        for(vector<int32_t>&codes:band_codes)
        {
            uint64_t header_byte_num=0;
            vector<unsigned char> band_bytes=huffman_encode<int32_t>(codes,nullptr,nullptr,&header_byte_num);
            if(band_header)
            {
                append_varuint(*band_header,codes.size());
                append_varuint(*band_header,band_bytes.size());
            }
            if(table_byte_num)
                *table_byte_num+=header_byte_num;
            huffman_bytes.insert(huffman_bytes.end(),band_bytes.begin(),band_bytes.end());
        }
        return huffman_bytes;
    }

    template<typename T>
    inline vector<unsigned char> binary_one_position_delta_vec(const vector<T> &value_vec)
    {
        vector<unsigned char> result;
        uint64_t one_num=0;
        for (uint32_t value:value_vec)
            one_num+=value;
        append_varuint(result,one_num);
        uint64_t previous_position_plus_one=0;
        for (uint64_t i=0;i<value_vec.size();i++)
            if (value_vec[i])
            {
                uint64_t position_plus_one=i+1;
                append_varuint(result,position_plus_one-previous_position_plus_one);
                previous_position_plus_one=position_plus_one;
            }
        return result;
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

    inline vector<uint8_t> decode_binary_one_position_delta_vec(vector<unsigned char> &bytes,uint64_t value_num)
    {
        const unsigned char *cursor=bytes.data(),*end=bytes.data()+bytes.size();
        uint64_t one_num=read_varuint(cursor,end);
        if (one_num>value_num)
            throw runtime_error("二进制标签中1的数量超过标签总数");
        vector<uint8_t> result(value_num,0);
        uint64_t position_plus_one=0;
        for (uint64_t i=0;i<one_num;i++)
        {
            uint64_t delta=read_varuint(cursor,end);
            if (delta==0 || delta>value_num-position_plus_one)
                throw runtime_error("二进制标签位置差分越界");
            position_plus_one+=delta;
            result[position_plus_one-1]=1;
        }
        if (cursor!=end)
            throw runtime_error("二进制标签位置差分流末尾存在未解析数据");
        return result;
    }

    // 压缩文件头：magic、版本、点数、partition数、数据类型字节数、标签数、tensor标志，然后是tensor pipeline和形状或者标签和数值pipeline，最后是每个标签的元数据。
    // 写文件和三处读文件都用它，文件头加字段时只改这里
    template<typename T_data>
    struct compression_file_header_c
    {
        uint32_t point_num=0,partition_num=0,data_type_byte_num=sizeof(T_data),label_num=0;
        bool uses_tensor=false;
        uint8_t tensor_pipeline=0,label_pipeline=0,value_pipeline=0;
        array<uint32_t,2> tensor_shape{{0,0}};
        vector<uint8_t> label_source_ids,label_effective_codecs,label_codecs;
        vector<uint32_t> label_point_nums;
        vector<T_data> label_min_data,label_max_data;
        // 文件头字节数的上限，读文件头时先读这么多字节
        static constexpr uint64_t maximum_byte_num=8+7*sizeof(uint32_t)+3*sizeof(uint8_t)+2*(3*sizeof(uint8_t)+sizeof(uint32_t)+2*sizeof(T_data));

        void append(vector<unsigned char>&bytes) const
        {
            bytes.insert(bytes.end(),compression_file_magic,compression_file_magic+8);
            append_binary<uint32_t>(bytes,compression_file_version);
            append_binary(bytes,point_num);
            append_binary(bytes,partition_num);
            append_binary(bytes,data_type_byte_num);
            append_binary(bytes,label_num);
            append_binary<uint8_t>(bytes,uses_tensor?1:0);
            if(uses_tensor)
            {
                append_binary(bytes,tensor_pipeline);
                append_binary(bytes,tensor_shape[0]);
                append_binary(bytes,tensor_shape[1]);
            }
            else
            {
                append_binary(bytes,label_pipeline);
                append_binary(bytes,value_pipeline);
            }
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
            data_type_byte_num=read_binary<uint32_t>(cursor,end);
            label_num=read_binary<uint32_t>(cursor,end);
            if(label_num==0||label_num>2)
                throw runtime_error("压缩文件包含无效标签数量");
            uses_tensor=read_binary<uint8_t>(cursor,end)!=0;
            if(uses_tensor)
            {
                tensor_pipeline=read_binary<uint8_t>(cursor,end);
                tensor_shape[0]=read_binary<uint32_t>(cursor,end);
                tensor_shape[1]=read_binary<uint32_t>(cursor,end);
            }
            else
            {
                label_pipeline=read_binary<uint8_t>(cursor,end);
                value_pipeline=read_binary<uint8_t>(cursor,end);
            }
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

    // 读文件开头的文件头，文件比文件头上限短时只读整个文件
    template<typename T_data>
    compression_file_header_c<T_data> read_compression_file_header(const string&path,double&input_time)
    {
        vector<unsigned char> bytes(compression_file_header_c<T_data>::maximum_byte_num);
        auto input_start_time=chrono::steady_clock::now();
        FILE*file=fopen(path.c_str(),"rb");
        if(!file)
            throw runtime_error("找不到文件："+path);
        bytes.resize(fread(bytes.data(),1,bytes.size(),file));
        fclose(file);
        input_time+=seconds_since(input_start_time);
        const unsigned char*cursor=bytes.data();
        compression_file_header_c<T_data> header;
        header.read(cursor,bytes.data()+bytes.size());
        return header;
    }

    template<typename T_coord,typename T_data>
    template<bool two_labels>
    void param_c<T_coord,T_data>::decode_current_compression_streams(decompression_file_state_c<T_data>&state)
    {
        uint32_t &label_num=state.label_num;
        bool &has_label=state.has_label;
        uint64_t &label_target_num=state.label_target_num;
        vector<vector<uint8_t>> &structure_label_symbols=state.structure_label_symbols;
        vector<vector<vector<int32_t>>> &structure_label_quantized_error_vec=state.structure_label_quantized_error_vec;
        vector<const unsigned char*>&structure_unpredictable_value_begin_vec=state.structure_unpredictable_value_begin_vec,&structure_unpredictable_value_end_vec=state.structure_unpredictable_value_end_vec;
        vector<unsigned char> &container=current_compressed_bytes;
        const unsigned char *cursor=container.data(),*end=container.data()+container.size();
        compression_file_header_c<T_data> header;
        header.read(cursor,end);
        if(header.partition_num!=partition_num)
            throw runtime_error("压缩文件的partition数与同一field第一个文件不一致");
        if(header.uses_tensor!=current_field_uses_tensor)
            throw runtime_error("压缩文件的tensor模式与解压参数不一致");
        if(header.uses_tensor)
        {
            if(!tensor_pipeline_selected||header.tensor_pipeline!=encode_tensor_pipeline(selected_tensor_pipeline)||header.tensor_shape!=current_tensor_shape)
                throw runtime_error("压缩文件记录的tensor pipeline或形状与解压参数不一致");
        }
        else if(decode_prediction_pipeline(header.label_pipeline)!=label_pipeline||decode_prediction_pipeline(header.value_pipeline)!=value_pipeline)
            throw runtime_error("压缩文件记录的预测pipeline与解压参数不一致");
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
        uint32_t group_structure_num=read_binary<uint32_t>(cursor,end);
        uint32_t band_num=read_binary<uint8_t>(cursor,end);
        if(group_structure_num==0||band_num==0||band_num>max_quantization_band_num)
            throw runtime_error("压缩文件的分组或分段参数无效");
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
        structure_label_symbols.assign(structure_num,{});
        structure_label_quantized_error_vec.assign(structure_num,vector<vector<int32_t>>(label_num));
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
                group_target_num+=prediction_structure_vec[structure_index].target_ids.size();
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
                vector<uint8_t> group_label_symbols;
                if(target_num>0)
                {
                    vector<unsigned char> delta_bytes=zstd_decompress(payload_cursor,zstd_byte_num);
                    group_label_symbols=decode_binary_one_position_delta_vec(delta_bytes,target_num);
                }
                payload_cursor+=zstd_byte_num;
                // 同一组各结构的标签符号依次拼接，按各结构的目标数拆开
                uint64_t symbol_offset=0;
                for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                {
                    uint64_t structure_target_num=prediction_structure_vec[structure_index].target_ids.size();
                    structure_label_symbols[structure_index].assign(group_label_symbols.begin()+symbol_offset,group_label_symbols.begin()+symbol_offset+structure_target_num);
                    symbol_offset+=structure_target_num;
                }
            }
            // structure_band_code_num[标签][组内序号*band_num+段]是组内各结构每段的量化码数。单标签时每个目标一个量化码，由目标数算出，常量标签没有量化码；
            // 两种标签时要解压完才知道，所以码流里存了组内最后一个结构以外各结构每段的量化码数，最后一个结构用这一段的总数减去其余结构
            uint32_t group_size=structure_end-structure_begin;
            vector<vector<vector<int32_t>>> band_codes(label_num,vector<vector<int32_t>>(band_num));
            vector<vector<uint64_t>> structure_band_code_num(label_num,vector<uint64_t>((uint64_t)group_size*band_num,0));
            for(uint32_t label_id=0;label_id<label_num;label_id++)
            {
                uint64_t zstd_byte_num=read_binary<uint64_t>(payload_cursor,payload_end);
                vector<uint64_t> band_code_num(band_num),band_huffman_byte_num(band_num);
                uint64_t code_num=0,huffman_byte_num=0;
                for(uint32_t band=0;band<band_num;band++)
                {
                    band_code_num[band]=read_varuint(payload_cursor,payload_end);
                    band_huffman_byte_num[band]=read_varuint(payload_cursor,payload_end);
                    code_num+=band_code_num[band];
                    huffman_byte_num+=band_huffman_byte_num[band];
                }
                vector<uint64_t>&structure_code_num=structure_band_code_num[label_id];
                if(has_label)
                {
                    vector<uint64_t> remaining_code_num=band_code_num;
                    for(uint32_t local_index=0;local_index+1<group_size;local_index++)
                        for(uint32_t band=0;band<band_num;band++)
                        {
                            uint64_t structure_band_num=read_varuint(payload_cursor,payload_end);
                            if(structure_band_num>remaining_code_num[band])
                                throw runtime_error("两种标签数值流中各结构的量化码数之和超过该段的总数");
                            structure_code_num[(uint64_t)local_index*band_num+band]=structure_band_num;
                            remaining_code_num[band]-=structure_band_num;
                        }
                    for(uint32_t band=0;band<band_num;band++)
                        structure_code_num[(uint64_t)(group_size-1)*band_num+band]=remaining_code_num[band];
                }
                else
                    for(uint32_t local_index=0;local_index<group_size;local_index++)
                    {
                        vector<uint32_t> band_begins=structure_band_begins(prediction_structure_vec[structure_begin+local_index],1,band_num)[0];
                        for(uint32_t band=0;band<band_num;band++)
                            structure_code_num[(uint64_t)local_index*band_num+band]=band_begins[band+1]-band_begins[band];
                    }
                if(code_num>group_target_num||(uint64_t)(payload_end-payload_cursor)<zstd_byte_num)
                    throw runtime_error("payload数值流不完整");
                if((code_num==0)!=(zstd_byte_num==0))
                    throw runtime_error("payload数值流的量化码数量与Zstd字节流不一致");
                if(code_num>0)
                {
                    vector<unsigned char> huffman_bytes=zstd_decompress(payload_cursor,zstd_byte_num);
                    if(huffman_bytes.size()!=huffman_byte_num)
                        throw runtime_error("payload各段Huffman字节数之和与解压结果不一致");
                    uint64_t huffman_offset=0;
                    for(uint32_t band=0;band<band_num;band++)
                    {
                        band_codes[label_id][band]=huffman_decode<int32_t>(huffman_bytes.data()+huffman_offset,band_huffman_byte_num[band],band_code_num[band]);
                        huffman_offset+=band_huffman_byte_num[band];
                    }
                }
                payload_cursor+=zstd_byte_num;
            }
            if((payload_end-payload_cursor)%sizeof(T_data)!=0)
                throw runtime_error("payload不可预测值流的字节数不完整");
            // 按各结构每段的量化码数把各段拆回各结构，每个结构的不可预测值个数等于它各标签量化码里INT_MIN的个数
            const unsigned char *unpredictable_value_cursor=payload_cursor;
            vector<vector<uint64_t>> band_offsets(label_num,vector<uint64_t>(band_num,0));
            for(uint32_t local_index=0;local_index<group_size;local_index++)
            {
                uint32_t structure_index=structure_begin+local_index;
                structure_unpredictable_value_begin_vec[structure_index]=unpredictable_value_cursor;
                uint64_t unpredictable_value_num=0;
                for(uint32_t label_id=0;label_id<label_num;label_id++)
                {
                    const uint64_t*structure_code_num=structure_band_code_num[label_id].data()+(uint64_t)local_index*band_num;
                    vector<int32_t>&codes=structure_label_quantized_error_vec[structure_index][label_id];
                    codes.resize(accumulate(structure_code_num,structure_code_num+band_num,(uint64_t)0));
                    uint64_t code_offset=0;
                    for(uint32_t band=0;band<band_num;band++)
                    {
                        uint64_t length=structure_code_num[band];
                        if(band_offsets[label_id][band]+length>band_codes[label_id][band].size())
                            throw runtime_error("数值流的量化码数量与各结构的量化码数不一致");
                        copy(band_codes[label_id][band].begin()+band_offsets[label_id][band],band_codes[label_id][band].begin()+band_offsets[label_id][band]+length,codes.begin()+code_offset);
                        band_offsets[label_id][band]+=length;
                        code_offset+=length;
                    }
                    unpredictable_value_num+=count(codes.begin(),codes.end(),numeric_limits<int32_t>::min());
                }
                if((uint64_t)(payload_end-unpredictable_value_cursor)/sizeof(T_data)<unpredictable_value_num)
                    throw runtime_error("payload不可预测值数量不足");
                unpredictable_value_cursor+=unpredictable_value_num*sizeof(T_data);
                structure_unpredictable_value_end_vec[structure_index]=unpredictable_value_cursor;
            }
            for(uint32_t label_id=0;label_id<label_num;label_id++)
                for(uint32_t band=0;band<band_num;band++)
                    if(band_offsets[label_id][band]!=band_codes[label_id][band].size())
                        throw runtime_error("数值流存在未使用的量化码");
            if(unpredictable_value_cursor!=payload_end)
                throw runtime_error("数值流存在未使用的不可预测值");
        });
        for(const vector<uint8_t>&label_symbols:structure_label_symbols)
            label_target_num+=label_symbols.size();
        cursor=end;
    }

    // 每组的预测结构数，最后一组可以少于这个数。partition按kd树逐层二分编号，编号连续的2^g个partition有公共的父节点，在空间上连成一块
    template<typename T_coord,typename T_data>
    uint32_t param_c<T_coord,T_data>::compression_group_structure_num() const
    {
        return max<uint32_t>(1,min<uint32_t>(partitions_per_group,prediction_structure_vec.size()));
    }

    // 一个结构每个标签的量化码里各段的起点（band_num+1个）。单标签时每个目标一个量化码，常量标签没有量化码，压缩端和解压端都用它；
    // 两种标签时量化码按目标的实际标签分开存放，要用到label_id_vec，只在压缩端用
    template<typename T_coord,typename T_data>
    vector<vector<uint32_t>> param_c<T_coord,T_data>::structure_band_begins(const prediction_structure_c<T_calc>&prediction_structure,uint32_t label_num,uint32_t band_num) const
    {
        uint32_t target_num=prediction_structure.target_ids.size();
        vector<uint32_t> target_band_begins=quantization_band_begins(target_num,band_num);
        if(label_num==1)
            return {label_codec_vec[0]==label_codec_e::constant?vector<uint32_t>(band_num+1,0):target_band_begins};
        vector<vector<uint32_t>> label_band_begins(label_num,vector<uint32_t>(band_num+1,0));
        vector<uint32_t> code_num(label_num,0);
        uint32_t band=1;
        for(uint32_t prediction_index=0;prediction_index<=target_num;prediction_index++)
        {
            for(;band<=band_num&&target_band_begins[band]==prediction_index;band++)
                for(uint32_t label_id=0;label_id<label_num;label_id++)
                    label_band_begins[label_id][band]=code_num[label_id];
            if(prediction_index<target_num)
            {
                uint32_t label_id=label_id_vec[prediction_structure.target_ids[prediction_index]];
                if(label_codec_vec[label_id]!=label_codec_e::constant)
                    code_num[label_id]++;
            }
        }
        return label_band_begins;
    }

    // 一组结构写成一个payload：标签符号流（两种标签时），然后每个标签一段数值流，最后是不可预测值。
    // 数值流：Zstd字节数（uint64），每段的量化码数和Huffman字节数（变长整数），两种标签时再加组内最后一个结构以外各结构每段的量化码数（变长整数），
    // 然后是各段Huffman字节拼接后的Zstd流。第b段依次是组内各结构第b段的量化码。Huffman编码在GPU上做过时直接用GPU给出的各段字节，check模式下CPU再编一遍比较。
    // 编码后释放这些结构的量化码、标签符号和不可预测值
    template<typename T_coord,typename T_data>
    encoded_compression_payload_c param_c<T_coord,T_data>::encode_compression_group(compression_file_state_c&state,vector<value_compression_result_c<T_data>>&result_vec,uint32_t group_id)
    {
        uint32_t label_num=state.label_num,band_num=quantization_band_num;
        pair<uint32_t,uint32_t> structure_range=compression_group_range(group_id,result_vec.size(),compression_group_structure_num());
        uint32_t structure_begin=structure_range.first,structure_end=structure_range.second;
        bool has_label=label_num==2,has_gpu_streams=!state.gpu_huffman_streams.empty(),encodes_on_cpu=!has_gpu_streams||state.checks_gpu_huffman;
        encoded_compression_payload_c result;
        if(has_label)
        {
            vector<uint8_t> label_symbols;
            for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
            {
                label_symbols.insert(label_symbols.end(),result_vec[structure_index].label_symbols.begin(),result_vec[structure_index].label_symbols.end());
                vector<uint8_t>().swap(result_vec[structure_index].label_symbols);
            }
            vector<unsigned char> delta_bytes;
            if(!label_symbols.empty())
                delta_bytes=binary_one_position_delta_vec(label_symbols);
            vector<unsigned char> zstd_bytes;
            if(!delta_bytes.empty())
                zstd_bytes=zstd_compress(delta_bytes,zstd_compression_level);
            append_binary<uint64_t>(result.bytes,label_symbols.size());
            append_binary<uint64_t>(result.bytes,zstd_bytes.size());
            result.bytes.insert(result.bytes.end(),zstd_bytes.begin(),zstd_bytes.end());
            result.label_position_delta_byte_num=delta_bytes.size();
            result.label_zstd_byte_num=zstd_bytes.size();
        }
        vector<vector<vector<uint32_t>>> label_band_begins_vec(structure_end-structure_begin);
        for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
        {
            vector<vector<uint32_t>>&label_band_begins=label_band_begins_vec[structure_index-structure_begin];
            label_band_begins=structure_band_begins(prediction_structure_vec[structure_index],label_num,band_num);
            for(uint32_t label_id=0;label_id<label_num&&encodes_on_cpu;label_id++)
                if(label_band_begins[label_id].back()!=result_vec[structure_index].label_quantized_error_vec[label_id].size())
                    throw runtime_error("标签"+to_string(label_id)+"的量化码数量与目标的标签不一致");
        }
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            uint64_t first_stream=((uint64_t)group_id*label_num+label_id)*band_num;
            vector<uint64_t> band_code_nums(band_num,0);
            for(uint32_t band=0;band<band_num;band++)
                for(const vector<vector<uint32_t>>&label_band_begins:label_band_begins_vec)
                    band_code_nums[band]+=label_band_begins[label_id][band+1]-label_band_begins[label_id][band];
            vector<vector<unsigned char>> band_bytes(band_num);
            if(encodes_on_cpu)
                for(uint32_t band=0;band<band_num;band++)
                {
                    vector<int32_t> band_codes;
                    band_codes.reserve(band_code_nums[band]);
                    for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                    {
                        const vector<int32_t>&codes=result_vec[structure_index].label_quantized_error_vec[label_id];
                        const vector<uint32_t>&begins=label_band_begins_vec[structure_index-structure_begin][label_id];
                        band_codes.insert(band_codes.end(),codes.begin()+begins[band],codes.begin()+begins[band+1]);
                    }
                    band_bytes[band]=huffman_encode<int32_t>(band_codes);
                    if(has_gpu_streams)
                        state.gpu_huffman_stream_differs[first_stream+band]=band_bytes[band]!=state.gpu_huffman_streams[first_stream+band];
                }
            else
                for(uint32_t band=0;band<band_num;band++)
                    band_bytes[band].swap(state.gpu_huffman_streams[first_stream+band]);
            for(uint32_t structure_index=structure_begin;structure_index<structure_end;structure_index++)
                vector<int32_t>().swap(result_vec[structure_index].label_quantized_error_vec[label_id]);
            vector<unsigned char> band_header,huffman_bytes;
            for(uint32_t band=0;band<band_num;band++)
            {
                append_varuint(band_header,band_code_nums[band]);
                append_varuint(band_header,band_bytes[band].size());
                huffman_bytes.insert(huffman_bytes.end(),band_bytes[band].begin(),band_bytes[band].end());
            }
            // 两种标签时，各结构每段有几个量化码要解压完才知道。写出组内最后一个结构以外各结构每段的量化码数，解压时各结构可以并行
            if(has_label)
                for(uint32_t local_index=0;local_index+1<label_band_begins_vec.size();local_index++)
                {
                    const vector<uint32_t>&begins=label_band_begins_vec[local_index][label_id];
                    for(uint32_t band=0;band<band_num;band++)
                        append_varuint(band_header,begins[band+1]-begins[band]);
                }
            vector<unsigned char> zstd_bytes;
            if(!huffman_bytes.empty())
                zstd_bytes=zstd_compress(huffman_bytes,zstd_compression_level);
            append_binary<uint64_t>(result.bytes,zstd_bytes.size());
            result.bytes.insert(result.bytes.end(),band_header.begin(),band_header.end());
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
        for(const value_compression_result_c<T_data>&result:result_vec)
        {
            state.label_error_num+=result.label_error_num;
            state.tensor_prediction_num+=result.tensor_prediction_num;
        }
        auto encoding_start_time=chrono::steady_clock::now();
        uint32_t structure_num=result_vec.size(),group_structure_num=compression_group_structure_num();
        state.encoded_payload_vec.assign(compression_group_num(structure_num,group_structure_num),{});
        state.gpu_huffman_stream_differs.assign(state.gpu_huffman_streams.size(),0);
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
        }
    }

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::assemble_current_compression_file(compression_file_state_c&state)
    {
        auto stage_start_time=chrono::steady_clock::now();
        uint32_t label_num=state.label_num;
        uint32_t structure_num=prediction_structure_vec.size(),group_structure_num=compression_group_structure_num();
        uint32_t payload_num=state.encoded_payload_vec.size();
        if(structure_num==0||payload_num!=compression_group_num(structure_num,group_structure_num))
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
        header.label_num=label_num;
        header.uses_tensor=current_field_uses_tensor;
        if(current_field_uses_tensor)
        {
            if(!tensor_pipeline_selected)
                throw runtime_error("写入压缩文件前尚未选择tensor pipeline");
            header.tensor_pipeline=encode_tensor_pipeline(selected_tensor_pipeline);
            header.tensor_shape=current_tensor_shape;
        }
        else
        {
            header.label_pipeline=encode_prediction_pipeline(label_pipeline);
            header.value_pipeline=encode_prediction_pipeline(value_pipeline);
        }
        for(uint32_t label_id=0;label_id<label_num;label_id++)
        {
            header.label_source_ids.push_back(label_source_id_vec[label_id]);
            header.label_effective_codecs.push_back((uint8_t)label_config_vec[label_id].codec);
            header.label_codecs.push_back((uint8_t)label_codec_vec[label_id]);
        }
        header.label_point_nums=label_point_num_vec;
        header.label_min_data=label_min_data_vec;
        header.label_max_data=label_max_data_vec;
        vector<unsigned char> container;
        header.append(container);
        append_binary<uint32_t>(container,group_structure_num);
        append_binary<uint8_t>(container,(uint8_t)quantization_band_num);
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
        current_compressed_bytes=move(container);
        current_label_stream_bytes=label_stream_byte_num;
        current_value_stream_bytes=payload_byte_num-label_stream_byte_num;
        current_shared_metadata_bytes=current_compressed_bytes.size()-current_label_stream_bytes-current_value_stream_bytes;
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

    template<typename T_coord,typename T_data>
    void param_c<T_coord,T_data>::print_current_compression_diagnostics() const
    {
        const compression_diagnostics_c&diagnostics=current_compression_diagnostics;
        double label_prediction_error_ratio=diagnostics.label_target_num?(double)diagnostics.label_error_num/diagnostics.label_target_num:0;
        if(current_prediction_framework.value_mode!=slice_prediction_mode_e::independent)
            printf("cross_time_prediction_num=%llu, ratio=%f\n",(unsigned long long)diagnostics.tensor_prediction_num,(double)diagnostics.tensor_prediction_num/point_num);
        printf("label_prediction_error_ratio=%f, label_position_delta_bytes=%llu, label_zstd_bytes=%llu, zstd_level=%d\n",label_prediction_error_ratio,(unsigned long long)diagnostics.label_position_delta_byte_num,(unsigned long long)diagnostics.label_zstd_byte_num,zstd_compression_level);
        printf("value_huffman_bytes=%llu, value_zstd_bytes=%llu, unpredictable_value_bytes=%llu, file_bytes=%llu\n",(unsigned long long)diagnostics.value_huffman_byte_num,(unsigned long long)diagnostics.value_zstd_byte_num,(unsigned long long)diagnostics.unpredictable_value_byte_num,(unsigned long long)current_compressed_bytes.size());
        printf("label_stream_bytes=%llu, value_stream_bytes=%llu, shared_metadata_bytes=%llu\n",(unsigned long long)current_label_stream_bytes,(unsigned long long)current_value_stream_bytes,(unsigned long long)current_shared_metadata_bytes);
        uint32_t group_structure_num=compression_group_structure_num();
        printf("partitions_per_group=%u, groups=%u, quantization_band_num=%u\n",group_structure_num,compression_group_num((uint32_t)prediction_structure_vec.size(),group_structure_num),quantization_band_num);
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

    template<typename T_coord,typename T_data>
    double param_c<T_coord,T_data>::read_compressed_field_metadata()
    {
        if(original_data_path_vec.empty())
            throw runtime_error("自动pipeline解压缺少数据文件路径");
        double input_time=0;
        compression_file_header_c<T_data> header=read_compression_file_header<T_data>(generated_path(original_data_path_vec.front(),".unsz"),input_time);
        if(header.point_num!=point_num)
            throw runtime_error("压缩文件的点数与坐标文件不一致");
        // 解压时的partition数以压缩文件为准，-partition-num和-max-partition-point-num只在压缩时起作用
        if(header.partition_num>point_num||(header.partition_num&(header.partition_num-1))!=0)
            throw runtime_error("压缩文件的partition数无效："+to_string(header.partition_num));
        partition_num=header.partition_num;
        if(header.data_type_byte_num!=sizeof(T_data))
            throw runtime_error("压缩文件的数据类型大小与解压程序不一致");
        uint32_t label_num=header.label_num;
        if(header.uses_tensor!=current_field_uses_tensor)
            throw runtime_error("压缩文件的tensor模式与解压参数不一致");
        if(header.uses_tensor)
        {
            selected_tensor_pipeline=decode_tensor_pipeline(header.tensor_pipeline);
            tensor_pipeline_selected=true;
            if(header.tensor_shape!=current_tensor_shape)
                throw runtime_error("压缩文件记录的tensor形状与metadata不一致");
        }
        else
        {
            string file_label_pipeline=decode_prediction_pipeline(header.label_pipeline);
            string file_value_pipeline=decode_prediction_pipeline(header.value_pipeline);
            if(label_pipeline=="auto")
                label_pipeline=file_label_pipeline;
            else if(label_pipeline!=file_label_pipeline)
                throw runtime_error("压缩文件记录的label pipeline与解压参数不一致");
            if(value_pipeline=="auto")
                value_pipeline=file_value_pipeline;
            else if(value_pipeline!=file_value_pipeline)
                throw runtime_error("压缩文件记录的value pipeline与解压参数不一致");
        }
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
            label_pipeline="independent";
        }
        else
            label_rule_vec=configured_label_rule_vec;
        field_label_min_data={{numeric_limits<double>::infinity(),numeric_limits<double>::infinity()}};
        field_label_max_data={{-numeric_limits<double>::infinity(),-numeric_limits<double>::infinity()}};
        if(any_of(label_config_vec.begin(),label_config_vec.end(),[](const label_config_c&config){return config.error_mode==label_error_mode_e::field_relative;}))
        {
            // FIELD_REL的ABS EB依赖整个field的range，因此读取全部slice文件头中的各标签min/max；文件读取不计时
            for(const string&data_path:original_data_path_vec)
            {
                string slice_path=generated_path(data_path,".unsz");
                compression_file_header_c<T_data> slice_header=read_compression_file_header<T_data>(slice_path,input_time);
                if(slice_header.label_num!=label_num)
                    throw runtime_error("同一field的slice标签数量不一致："+slice_path);
                for(uint32_t label_id=0;label_id<label_num;label_id++)
                {
                    if(slice_header.label_point_nums[label_id]==0)
                        continue;
                    field_label_min_data[label_id]=min(field_label_min_data[label_id],(double)slice_header.label_min_data[label_id]);
                    field_label_max_data[label_id]=max(field_label_max_data[label_id],(double)slice_header.label_max_data[label_id]);
                }
            }
        }
        return input_time;
    }

}
