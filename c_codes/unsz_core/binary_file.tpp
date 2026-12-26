#pragma once

namespace unsz
{
    template<typename T>
    void read_binary_file_exact(const string&path,T*output,uint64_t value_num)
    {
        FILE*file=fopen(path.c_str(),"rb");
        if(!file)
            throw runtime_error("找不到文件："+path);
        if(fseek(file,0,SEEK_END)!=0)
        {
            fclose(file);
            throw runtime_error("无法定位到文件末尾："+path);
        }
        long byte_num_signed=ftell(file);
        uint64_t expected_byte_num=value_num*sizeof(T);
        if(byte_num_signed<0||(uint64_t)byte_num_signed!=expected_byte_num)
        {
            fclose(file);
            throw runtime_error("文件大小与预期不一致："+path);
        }
        if(fseek(file,0,SEEK_SET)!=0||fread(output,sizeof(T),value_num,file)!=value_num)
        {
            fclose(file);
            throw runtime_error("读取文件失败："+path);
        }
        if(fclose(file)!=0)
            throw runtime_error("关闭文件失败："+path);
    }

    template<typename T>
    bool try_read_binary_file_exact(const string&path,T*output,uint64_t value_num)
    {
        if(!filesystem::exists(path))
            return false;
        read_binary_file_exact(path,output,value_num);
        return true;
    }

    template<typename T>
    void write_binary_file(const string&path,const T*data,uint64_t value_num)
    {
        FILE*file=fopen(path.c_str(),"wb");
        if(!file)
            throw runtime_error("无法创建文件："+path);
        if(fwrite(data,sizeof(T),value_num,file)!=value_num)
        {
            fclose(file);
            throw runtime_error("写入文件失败："+path);
        }
        if(fclose(file)!=0)
            throw runtime_error("关闭文件失败："+path);
    }

    // 一个field的压缩文件：开头是文件头和各slice的字节数，后面依次是各slice。字节数全部写完才知道，最后再补
    struct field_file_writer_c
    {
        string path;
        FILE*file=nullptr;
        vector<uint32_t> slice_byte_nums;
        uint64_t byte_num=0,header_byte_num=0;

        field_file_writer_c(const string&path,const vector<unsigned char>&header,uint32_t slice_num)
        {
            this->path=path;
            file=fopen(path.c_str(),"wb");
            if(!file)
                throw runtime_error("无法创建文件："+path);
            write(header.data(),header.size());
            header_byte_num=header.size();
            vector<uint32_t> empty(slice_num);
            write(empty.data(),slice_num*sizeof(uint32_t));
        }
        ~field_file_writer_c()
        {
            if(file)
                fclose(file);
        }
        void append(const vector<unsigned char>&bytes)
        {
            if(bytes.size()>UINT32_MAX)
                throw runtime_error("一个slice的压缩结果超过4GB："+path);
            slice_byte_nums.push_back((uint32_t)bytes.size());
            write(bytes.data(),bytes.size());
        }
        void close()
        {
            if(fseek(file,(long)header_byte_num,SEEK_SET)!=0)
                throw runtime_error("无法定位到文件头："+path);
            write(slice_byte_nums.data(),slice_byte_nums.size()*sizeof(uint32_t));
            FILE*closing=file;
            file=nullptr;
            if(fclose(closing)!=0)
                throw runtime_error("关闭文件失败："+path);
        }

        void write(const void*data,uint64_t num)
        {
            if(fwrite(data,1,num,file)!=num)
                throw runtime_error("写入文件失败："+path);
            byte_num+=num;
        }
    };

    inline vector<unsigned char> read_byte_file(const string&path)
    {
        FILE*file=fopen(path.c_str(),"rb");
        if(!file)
            throw runtime_error("找不到文件："+path);
        if(fseek(file,0,SEEK_END)!=0)
        {
            fclose(file);
            throw runtime_error("无法定位到文件末尾："+path);
        }
        long byte_num_signed=ftell(file);
        if(byte_num_signed<0)
        {
            fclose(file);
            throw runtime_error("无法读取文件大小："+path);
        }
        vector<unsigned char>bytes((uint64_t)byte_num_signed);
        if(fseek(file,0,SEEK_SET)!=0||fread(bytes.data(),1,bytes.size(),file)!=bytes.size())
        {
            fclose(file);
            throw runtime_error("读取文件失败："+path);
        }
        if(fclose(file)!=0)
            throw runtime_error("关闭文件失败："+path);
        return bytes;
    }
}
