// 数值码流的分partition Rice编码：每个partition单独编码，不用全局码表，所以GPU上压缩、解压都能各在一个kernel里做完。
// CPU和GPU写出的码流逐位相同。码流里的比特从每个字节的最低位开始依次往高位排。
// gamma(x)是floor(log2 x)个0，再是x从最高位到最低位。z是量化码zigzag以后的无符号数（0、-1、1、-2……依次是0、1、2、3……）。
// 一个partition的码流：
// 1. gamma(不可预测点数+1)。
// 2. 单标签时是一串码：各预测位置的量化码，不可预测点的码当作0。两种标签时（最多一个标签要预测，其余是常量），
//    先写gamma(常量标签的点数+1)，再是一串各预测位置“标签猜错了”的0/1，最后一串是要预测的那个标签的点的量化码，按预测位置的先后。
// 3. 补齐到字节，接着是不可预测点的原值，再是它们在这串量化码里的下标（单标签时就是预测位置），
//    下标的比特数是表示“码数-1”要的位数，最后再补齐到字节。
// 每个partition的第0个码不写在它自己的码流里（码流里那个位置当作0），而是写进文件里一张各partition第0个码的表，
// 存相邻partition的第0个码之差。这张表和各partition码流字节数的表都按“一串码”的规则编码（见rice_encode_tables）。
// 第0个点没有参考点，拿0去预测，码往往很大，相邻partition的却很接近。
// 第0个码不可预测、或者两种标签时这个partition没有码时，表里记差0。
// 除第0个码外全部码都是0、又没有不可预测点的partition码流为空；两种标签时还要标签全猜对，码的个数解压时由标签数出来。
// 每串码在5种写法里取比特最少的，一样少时取靠前的。开头写法的前缀：0零游程，10、110、1110、1111是小组大小4、8、2、32的稠密写法。
// - 稠密写法：每32个码一组（最后一组可能不满）。每个非全0组前面先写gamma(紧挨在它前面的全0组数+1)，最后剩下的全0组也写一个。
//   非全0组写4比特参数k，小组大小不是32时每个小组1比特“这个小组里有没有非0”，有非0的小组里的码都写成一段（小组大小32时整组都写）。
// - 零游程写法：gamma(非0码数+1)，每32个非0码一批：4比特kr、4比特kv，一段写各非0码前面紧挨着的0的个数（参数kr），
//   一段写各非0码的z-1（参数kv）。“标签猜错了”那一串只有0和1，非0的一定是1，所以只写kr和0的个数，不写kv和值。
// 一段（参数k）：先是各值的低k位，再是各值的商q=z>>k（q个1、一个0），最后是商不小于64的值的32比特原数，
// 这些值的商只写64个1、一个0。这样一个warp能同时解出一段里的各个值。k取让比特数最少的，一样少时取小的。
// 误差界宽、量化码几乎全是0时主要靠零游程和空partition省空间，误差界紧时靠不同的小组大小
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include "canonical_math.hpp"

namespace unsz
{
    constexpr uint32_t rice_group_size=32,rice_escape_quotient=64,rice_max_k=15,rice_mode_num=5;

    UNSZ_HOST_DEVICE inline uint32_t rice_zigzag(int32_t code)
    {
        return code>=0?(uint32_t)code<<1:((uint32_t)(-(int64_t)code)<<1)-1;
    }

    UNSZ_HOST_DEVICE inline int32_t rice_unzigzag(uint32_t z)
    {
        return z&1?(int32_t)(-(int64_t)((z>>1)+1)):(int32_t)(z>>1);
    }

    UNSZ_HOST_DEVICE inline uint32_t rice_code_bits(uint32_t z,uint32_t k)
    {
        uint32_t q=z>>k;
        return q>=rice_escape_quotient?rice_escape_quotient+1+k+32:q+1+k;
    }

    UNSZ_HOST_DEVICE inline uint32_t rice_floor_log2(uint32_t x)
    {
#ifdef __CUDA_ARCH__
        return 31-__clz(x);
#else
        return 31-__builtin_clz(x);
#endif
    }

    UNSZ_HOST_DEVICE inline uint32_t rice_gamma_bits(uint32_t x)
    {
        return 2*rice_floor_log2(x)+1;
    }

    // 32个比特前后倒过来
    UNSZ_HOST_DEVICE inline uint32_t rice_reverse_bits(uint32_t x)
    {
#ifdef __CUDA_ARCH__
        return __brev(x);
#else
        x=((x>>1)&0x55555555u)|((x&0x55555555u)<<1);
        x=((x>>2)&0x33333333u)|((x&0x33333333u)<<2);
        x=((x>>4)&0x0f0f0f0fu)|((x&0x0f0f0f0fu)<<4);
        return __builtin_bswap32(x);
#endif
    }

    // gamma(x)按码流顺序排好的比特（先写的在低位）：低n位是0，往上是x从最高位到最低位
    UNSZ_HOST_DEVICE inline uint64_t rice_gamma_pattern(uint32_t x)
    {
        uint32_t n=rice_floor_log2(x);
        return (uint64_t)(rice_reverse_bits(x)>>(31-n))<<n;
    }

    // 写法：0零游程，1到4是稠密写法，小组大小依次是4、8、2、32
    UNSZ_HOST_DEVICE inline uint32_t rice_mode_subgroup_size(uint32_t mode)
    {
        return mode==1?4:mode==2?8:mode==3?2:32;
    }

    UNSZ_HOST_DEVICE inline uint32_t rice_mode_header_bits(uint32_t mode)
    {
        return mode==0?1:mode==1?2:mode==2?3:4;
    }

    UNSZ_HOST_DEVICE inline uint32_t rice_mode_header_pattern(uint32_t mode)
    {
        return mode==0?0:mode==1?1:mode==2?3:mode==3?7:15;
    }

    UNSZ_HOST_DEVICE inline uint32_t rice_subgroup_num(uint32_t len,uint32_t subgroup_size)
    {
        return subgroup_size>=rice_group_size?0:(len+subgroup_size-1)/subgroup_size;
    }

    // 一组里各小组“有没有非0”的标记
    UNSZ_HOST_DEVICE inline uint32_t rice_subgroup_flags(uint32_t nonzero_mask,uint32_t len,uint32_t subgroup_size)
    {
        if(subgroup_size>=rice_group_size)//没有小组标记，而且移位32位的结果不确定
            return 0;
        uint32_t flags=0,subgroup_mask=(1u<<subgroup_size)-1;
        for(uint32_t sub=0;sub<rice_subgroup_num(len,subgroup_size);sub++)
            if((nonzero_mask>>(sub*subgroup_size))&subgroup_mask)
                flags|=1u<<sub;
        return flags;
    }

    // 一组里要写进段的位置：有非0的小组里的位置，小组大小32时是整组
    UNSZ_HOST_DEVICE inline uint32_t rice_coded_mask(uint32_t nonzero_mask,uint32_t len,uint32_t subgroup_size)
    {
        uint32_t len_mask=len>=32?0xffffffffu:((1u<<len)-1);
        if(subgroup_size>=rice_group_size)
            return nonzero_mask?len_mask:0;
        // 每个小组的最低位先记下这个小组里有没有非0，再铺满整个小组
        uint32_t flags=nonzero_mask,subgroup_mask=(1u<<subgroup_size)-1;
        for(uint32_t step=1;step<subgroup_size;step*=2)
            flags|=flags>>step;
        return (flags&0xffffffffu/subgroup_mask)*subgroup_mask&len_mask;
    }

    // 不可预测点的下标占的比特数：表示code_num-1要的位数
    UNSZ_HOST_DEVICE inline uint32_t rice_index_bits(uint32_t code_num)
    {
        return code_num<=1?0:rice_floor_log2(code_num-1)+1;
    }

    class rice_bit_writer_c
    {
        public:
            std::vector<uint32_t> words;
            uint64_t bit=0;

            void put(uint64_t value,uint32_t n)
            {
                if(n==0)
                    return;
                uint64_t end=bit+n;
                if(words.size()<(end+31)/32+1)
                    words.resize((end+31)/32+1,0);
                for(uint32_t offset=0;offset<n;offset+=32)
                {
                    uint32_t part_bits=std::min<uint32_t>(32,n-offset);
                    uint64_t part=(value>>offset)&(part_bits==32?0xffffffffull:((1ull<<part_bits)-1));
                    uint64_t word=(bit+offset)>>5;
                    uint32_t shift=(bit+offset)&31;
                    uint64_t shifted=part<<shift;
                    words[word]|=(uint32_t)shifted;
                    words[word+1]|=(uint32_t)(shifted>>32);
                }
                bit=end;
            }

            void put_gamma(uint32_t x)
            {
                put(rice_gamma_pattern(x),rice_gamma_bits(x));
            }

            void align_to_byte()
            {
                bit=(bit+7)/8*8;
                if(words.size()<(bit+31)/32+1)
                    words.resize((bit+31)/32+1,0);
            }
    };

    class rice_bit_reader_c
    {
        public:
            const uint32_t*words=nullptr;
            uint64_t bit_num=0,bit=0;

            uint32_t get(uint32_t n)
            {
                if(n==0)
                    return 0;
                if(bit+n>bit_num)
                    throw std::runtime_error("Rice码流不完整");
                uint64_t word=bit>>5,word_num=(bit_num+31)/32;
                uint32_t shift=bit&31;
                uint64_t window=words[word]|(word+1<word_num?(uint64_t)words[word+1]<<32:0);
                bit+=n;
                return (uint32_t)((window>>shift)&(n==32?0xffffffffull:((1ull<<n)-1)));
            }

            // 接下来有几个连续的1，跳过它们和后面的那个0。超过maximum个时报错
            uint32_t get_unary(uint32_t maximum)
            {
                uint32_t ones=0;
                while(true)
                {
                    if(bit>=bit_num)
                        throw std::runtime_error("Rice码流不完整");
                    uint32_t shift=bit&31,zeros=~words[bit>>5]>>shift,run=zeros==0?32-shift:__builtin_ctz(zeros);
                    ones+=run;
                    bit+=run;
                    if(ones>maximum)
                        throw std::runtime_error("Rice码流里的商超过上限");
                    if(zeros!=0)
                        break;
                }
                bit++;
                return ones;
            }

            // 一次看接下来的至少33个比特：开头有几个0，那个1后面就还有几个比特
            uint32_t get_gamma()
            {
                if(bit>=bit_num)
                    throw std::runtime_error("Rice码流不完整");
                uint64_t word=bit>>5,window=words[word];
                if(word+1<(bit_num+31)/32)
                    window|=(uint64_t)words[word+1]<<32;
                window>>=bit&31;
                uint32_t zeros=window==0?64:__builtin_ctzll(window);
                if(zeros>31)
                    throw std::runtime_error("Rice码流里的gamma码无效");
                bit+=zeros;
                return rice_reverse_bits(get(zeros+1))>>(31-zeros);
            }
    };

    // 一段里coded_mask标出的值，参数k时的比特数
    inline uint32_t rice_section_bits(const uint32_t*z,uint32_t len,uint32_t coded_mask,uint32_t k)
    {
        uint32_t bits=0;
        for(uint32_t index=0;index<len;index++)
            if((coded_mask>>index)&1u)
                bits+=rice_code_bits(z[index],k);
        return bits;
    }

    // 让一段比特最少的k，一样少时取小的
    inline uint32_t rice_best_k(const uint32_t*z,uint32_t len,uint32_t coded_mask,uint32_t&best_bits)
    {
        uint32_t best_k=0;
        best_bits=std::numeric_limits<uint32_t>::max();
        for(uint32_t k=0;k<=rice_max_k;k++)
        {
            uint32_t bits=rice_section_bits(z,len,coded_mask,k);
            if(bits<best_bits)
            {
                best_bits=bits;
                best_k=k;
            }
        }
        return best_k;
    }

    // 写一段：各值的低k位，各值的商，商不小于64的值的原数
    inline void rice_put_section(rice_bit_writer_c&writer,const uint32_t*z,uint32_t len,uint32_t coded_mask,uint32_t k)
    {
        for(uint32_t index=0;index<len;index++)
            if((coded_mask>>index)&1u)
                writer.put(z[index]&((1u<<k)-1),k);
        for(uint32_t index=0;index<len;index++)
            if((coded_mask>>index)&1u)
            {
                uint32_t q=std::min(z[index]>>k,rice_escape_quotient);
                writer.put(q==64?~0ull:(1ull<<q)-1,q);//移位64位的结果不确定，单独写
                writer.put(0,1);
            }
        for(uint32_t index=0;index<len;index++)
            if(((coded_mask>>index)&1u)&&(z[index]>>k)>=rice_escape_quotient)
                writer.put(z[index],32);
    }

    inline void rice_get_section(rice_bit_reader_c&reader,uint32_t*z,uint32_t len,uint32_t coded_mask,uint32_t k)
    {
        uint32_t remainders[rice_group_size],quotients[rice_group_size];
        for(uint32_t index=0;index<len;index++)
            if((coded_mask>>index)&1u)
                remainders[index]=reader.get(k);
        for(uint32_t index=0;index<len;index++)
            if((coded_mask>>index)&1u)
                quotients[index]=reader.get_unary(rice_escape_quotient);
        for(uint32_t index=0;index<len;index++)
            if((coded_mask>>index)&1u)
                z[index]=quotients[index]==rice_escape_quotient?reader.get(32):(quotients[index]<<k)|remainders[index];
    }

    inline uint32_t rice_nonzero_mask(const uint32_t*z,uint32_t len)
    {
        uint32_t mask=0;
        for(uint32_t index=0;index<len;index++)
            if(z[index]!=0)
                mask|=1u<<index;
        return mask;
    }

    // 稠密写法（不含开头的前缀）的比特数，writer不为空时写出
    inline uint64_t rice_dense_sequence(const uint32_t*z,uint32_t count,uint32_t subgroup_size,rice_bit_writer_c*writer)
    {
        uint32_t group_num=(count+rice_group_size-1)/rice_group_size,run=0;
        uint64_t bits=0;
        for(uint32_t group=0;group<group_num;group++)
        {
            const uint32_t*group_z=z+(uint64_t)group*rice_group_size;
            uint32_t len=std::min(rice_group_size,count-group*rice_group_size),nonzero_mask=rice_nonzero_mask(group_z,len);
            if(nonzero_mask==0)
            {
                run++;
                continue;
            }
            uint32_t coded_mask=rice_coded_mask(nonzero_mask,len,subgroup_size),section_bits=0;
            uint32_t k=rice_best_k(group_z,len,coded_mask,section_bits),sub_num=rice_subgroup_num(len,subgroup_size);
            bits+=rice_gamma_bits(run+1)+4+sub_num+section_bits;
            if(writer)
            {
                writer->put_gamma(run+1);
                writer->put(k,4);
                writer->put(rice_subgroup_flags(nonzero_mask,len,subgroup_size),sub_num);
                rice_put_section(*writer,group_z,len,coded_mask,k);
            }
            run=0;
        }
        if(run>0)
        {
            bits+=rice_gamma_bits(run+1);
            if(writer)
                writer->put_gamma(run+1);
        }
        return bits;
    }

    // 零游程写法（不含开头的前缀）的比特数，writer不为空时写出；binary时码只有0和1，不写值
    inline uint64_t rice_run_sequence(const uint32_t*z,uint32_t count,rice_bit_writer_c*writer,bool binary)
    {
        std::vector<uint32_t> runs,values;
        uint32_t run=0;
        for(uint32_t index=0;index<count;index++)
            if(z[index]==0)
                run++;
            else
            {
                runs.push_back(run);
                values.push_back(z[index]-1);
                run=0;
            }
        uint32_t nonzero_num=runs.size();
        uint64_t bits=rice_gamma_bits(nonzero_num+1);
        if(writer)
            writer->put_gamma(nonzero_num+1);
        for(uint32_t begin=0;begin<nonzero_num;begin+=rice_group_size)
        {
            uint32_t len=std::min(rice_group_size,nonzero_num-begin),mask=len>=32?0xffffffffu:((1u<<len)-1);
            uint32_t run_bits=0,value_bits=0,run_k=rice_best_k(runs.data()+begin,len,mask,run_bits);
            if(binary)
            {
                bits+=4+run_bits;
                if(writer)
                {
                    writer->put(run_k,4);
                    rice_put_section(*writer,runs.data()+begin,len,mask,run_k);
                }
                continue;
            }
            uint32_t value_k=rice_best_k(values.data()+begin,len,mask,value_bits);
            bits+=8+run_bits+value_bits;
            if(writer)
            {
                writer->put(run_k,4);
                writer->put(value_k,4);
                rice_put_section(*writer,runs.data()+begin,len,mask,run_k);
                rice_put_section(*writer,values.data()+begin,len,mask,value_k);
            }
        }
        return bits;
    }

    // 一串码在5种写法里取比特最少的，返回写法，best_bits是含前缀的比特数；binary时码只有0和1
    inline uint32_t rice_best_mode(const uint32_t*z,uint32_t count,bool binary,uint64_t&best_bits)
    {
        uint32_t best_mode=0;
        for(uint32_t mode=0;mode<rice_mode_num;mode++)
        {
            uint64_t bits=rice_mode_header_bits(mode);
            bits+=mode==0?rice_run_sequence(z,count,nullptr,binary):rice_dense_sequence(z,count,rice_mode_subgroup_size(mode),nullptr);
            if(mode==0||bits<best_bits)
            {
                best_bits=bits;
                best_mode=mode;
            }
        }
        return best_mode;
    }

    // 一串码：用最省的写法写前缀和内容
    inline void rice_encode_sequence(rice_bit_writer_c&writer,const uint32_t*z,uint32_t count,bool binary=false)
    {
        uint64_t best_bits;
        uint32_t best_mode=rice_best_mode(z,count,binary,best_bits);
        writer.put(rice_mode_header_pattern(best_mode),rice_mode_header_bits(best_mode));
        if(best_mode==0)
            rice_run_sequence(z,count,&writer,binary);
        else
            rice_dense_sequence(z,count,rice_mode_subgroup_size(best_mode),&writer);
    }

    // 解出一串count个码的z；binary时码只有0和1
    inline void rice_decode_sequence(rice_bit_reader_c&reader,uint32_t count,uint32_t*z,bool binary=false)
    {
        uint32_t mode=0;
        while(mode<rice_mode_num-1&&reader.get(1))
            mode++;
        std::fill(z,z+count,0u);
        if(mode==0)
        {
            uint32_t nonzero_num=reader.get_gamma()-1;
            if(nonzero_num>count)
                throw std::runtime_error("Rice码流里的非0码数超出范围");
            uint64_t position=0;
            uint32_t runs[rice_group_size],values[rice_group_size];
            for(uint32_t begin=0;begin<nonzero_num;begin+=rice_group_size)
            {
                uint32_t len=std::min(rice_group_size,nonzero_num-begin),mask=len>=32?0xffffffffu:((1u<<len)-1);
                uint32_t run_k=reader.get(4),value_k=binary?0:reader.get(4);
                rice_get_section(reader,runs,len,mask,run_k);
                if(binary)
                    std::fill(values,values+len,0u);
                else
                    rice_get_section(reader,values,len,mask,value_k);
                for(uint32_t index=0;index<len;index++)
                {
                    position+=runs[index];
                    if(position>=count||values[index]==0xffffffffu)
                        throw std::runtime_error("Rice码流里的零游程超出范围");
                    z[position++]=values[index]+1;
                }
            }
            return;
        }
        uint32_t subgroup_size=rice_mode_subgroup_size(mode),group_num=(count+rice_group_size-1)/rice_group_size;
        for(uint32_t group=0;group<group_num;)
        {
            uint32_t run=reader.get_gamma()-1;
            if(run>group_num-group)
                throw std::runtime_error("Rice码流里全0组的游程超出范围");
            group+=run;
            if(group==group_num)
                break;
            uint32_t len=std::min(rice_group_size,count-group*rice_group_size),k=reader.get(4);
            uint32_t flags=reader.get(rice_subgroup_num(len,subgroup_size)),coded_mask=0;
            if(subgroup_size>=rice_group_size)
                coded_mask=len>=32?0xffffffffu:((1u<<len)-1);
            else
                for(uint32_t index=0;index<len;index++)
                    if((flags>>(index/subgroup_size))&1u)
                        coded_mask|=1u<<index;
            rice_get_section(reader,z+(uint64_t)group*rice_group_size,len,coded_mask,k);
            group++;
        }
    }

    // 编码一个partition，写进bytes（先清空）。codes是要写的量化码，按预测位置的先后，不可预测的点是int32的最小值；
    // 两种标签时symbols是各预测位置“标签猜错了”的0/1（symbol_num个），codes只含要预测的那个标签的点。
    // 不可预测点记它在codes里的下标，单标签时就是预测位置
    template<typename T_data>
    void rice_encode_partition(const int32_t*codes,uint32_t code_num,const T_data*unpredictable_values,
        std::vector<uint8_t>&bytes,const uint8_t*symbols=nullptr,uint32_t symbol_num=0)
    {
        static_assert(sizeof(T_data)%4==0,"Rice码流里的原值按32比特存放");
        bytes.clear();
        std::vector<uint32_t> unpredictable_indexes,z(std::max(code_num,symbol_num));
        bool all_zero=true;
        for(uint32_t index=0;index<code_num;index++)
            if(codes[index]==std::numeric_limits<int32_t>::min())
                unpredictable_indexes.push_back(index);
            else if(codes[index]!=0&&index>0)
                all_zero=false;
        if(symbols)
        {
            if(code_num>symbol_num)
                throw std::runtime_error("Rice编码的量化码数超过预测位置数");
            all_zero=all_zero&&std::all_of(symbols,symbols+symbol_num,[](uint8_t symbol){return symbol==0;});
        }
        if(all_zero&&unpredictable_indexes.empty())
            return;
        rice_bit_writer_c writer;
        writer.put_gamma(unpredictable_indexes.size()+1);
        if(symbols)
        {
            writer.put_gamma(symbol_num-code_num+1);
            for(uint32_t index=0;index<symbol_num;index++)
                z[index]=symbols[index];
            rice_encode_sequence(writer,z.data(),symbol_num,true);
        }
        for(uint32_t index=0;index<code_num;index++)
            z[index]=codes[index]==std::numeric_limits<int32_t>::min()||index==0?0:rice_zigzag(codes[index]);
        rice_encode_sequence(writer,z.data(),code_num);
        writer.align_to_byte();
        for(uint32_t index=0;index<unpredictable_indexes.size();index++)
        {
            uint32_t value_words[sizeof(T_data)/4];
            memcpy(value_words,unpredictable_values+index,sizeof(T_data));
            for(uint32_t word:value_words)
                writer.put(word,32);
        }
        uint32_t index_bits=rice_index_bits(code_num);
        for(uint32_t index:unpredictable_indexes)
            writer.put(index,index_bits);
        writer.align_to_byte();
        bytes.resize(writer.bit/8);
        memcpy(bytes.data(),writer.words.data(),bytes.size());
    }

    // 解码一个partition（byte_num个字节，可以是0）：量化码写进codes（不可预测的点写int32的最小值），
    // 返回不可预测点原值的起点，原值在码流里，不复制，要按字节读。
    // 两种标签时symbols要有symbol_num个位置，code_num是读出来的码数，码流为空时是symbol_num，实际用几个由标签决定；
    // 单标签时code_num传入预测位置数
    // first_code是表里解出的这个partition的第0个码
    template<typename T_data>
    const uint8_t*rice_decode_partition(const uint8_t*bytes,uint64_t byte_num,int32_t first_code,uint32_t&code_num,int32_t*codes,
        uint32_t&unpredictable_num,uint8_t*symbols=nullptr,uint32_t symbol_num=0)
    {
        unpredictable_num=0;
        if(byte_num==0)
        {
            if(symbols)
            {
                code_num=symbol_num;
                std::fill(symbols,symbols+symbol_num,0);
            }
            std::fill(codes,codes+code_num,0);
            if(code_num>0)
                codes[0]=first_code;
            return bytes;
        }
        std::vector<uint32_t> words((byte_num+3)/4,0);
        memcpy(words.data(),bytes,byte_num);
        rice_bit_reader_c reader;
        reader.words=words.data();
        reader.bit_num=byte_num*8;
        unpredictable_num=reader.get_gamma()-1;
        std::vector<uint32_t> z(std::max(code_num,symbol_num));
        if(symbols)
        {
            uint32_t constant_num=reader.get_gamma()-1;
            if(constant_num>symbol_num)
                throw std::runtime_error("Rice码流里常量标签的点数超过预测位置数");
            code_num=symbol_num-constant_num;
            rice_decode_sequence(reader,symbol_num,z.data(),true);
            for(uint32_t index=0;index<symbol_num;index++)
            {
                if(z[index]>1)
                    throw std::runtime_error("Rice码流里的标签符号无效");
                symbols[index]=(uint8_t)z[index];
            }
        }
        rice_decode_sequence(reader,code_num,z.data());
        for(uint32_t index=0;index<code_num;index++)
            codes[index]=rice_unzigzag(z[index]);
        if(code_num>0)
            codes[0]=first_code;
        if(unpredictable_num>code_num)
            throw std::runtime_error("Rice码流里的不可预测点数超过码数");
        uint64_t value_byte=(reader.bit+7)/8;
        uint32_t index_bits=rice_index_bits(code_num);
        reader.bit=(value_byte+(uint64_t)unpredictable_num*sizeof(T_data))*8;
        int64_t previous=-1;
        for(uint32_t index=0;index<unpredictable_num;index++)
        {
            uint32_t position=reader.get(index_bits);
            if(position>=code_num||(int64_t)position<=previous)
                throw std::runtime_error("Rice码流里不可预测点的下标无效");
            codes[position]=std::numeric_limits<int32_t>::min();
            previous=position;
        }
        if((reader.bit+7)/8!=byte_num)
            throw std::runtime_error("Rice码流的长度和内容不一致");
        return bytes+value_byte;
    }

    // 文件里每个partition一项的两张表：码流的字节数，和第0个码与前一个partition之差。
    // 各当作一串码，接着写，最后补齐到字节。first_codes里int32的最小值表示这个partition不记第0个码（不可预测或没有码），记差0
    inline void rice_encode_tables(const std::vector<uint32_t>&byte_nums,const std::vector<int32_t>&first_codes,
        std::vector<uint8_t>&bytes)
    {
        std::vector<uint32_t> differences(first_codes.size(),0);
        int32_t previous=0;
        for(size_t index=0;index<first_codes.size();index++)
            if(first_codes[index]!=std::numeric_limits<int32_t>::min())
            {
                differences[index]=rice_zigzag((int32_t)((int64_t)first_codes[index]-previous));
                previous=first_codes[index];
            }
        rice_bit_writer_c writer;
        rice_encode_sequence(writer,byte_nums.data(),byte_nums.size());
        rice_encode_sequence(writer,differences.data(),differences.size());
        writer.align_to_byte();
        bytes.resize(writer.bit/8);
        memcpy(bytes.data(),writer.words.data(),bytes.size());
    }

    // 解出两张表：字节数换成各partition码流的起点，从first_begin开始（partition_num+1个），
    // 差换成第0个码（partition_num个）。
    // 表里记差0的partition得到前一个的第0个码，用不到
    template<typename T_begin>
    void rice_decode_tables(const uint8_t*bytes,uint64_t byte_num,uint32_t partition_num,uint64_t first_begin,
        T_begin*begins,int32_t*first_codes)
    {
        std::vector<uint32_t> words((byte_num+3)/4+1,0),byte_nums(partition_num),differences(partition_num);
        memcpy(words.data(),bytes,byte_num);
        rice_bit_reader_c reader;
        reader.words=words.data();
        reader.bit_num=byte_num*8;
        rice_decode_sequence(reader,partition_num,byte_nums.data());
        rice_decode_sequence(reader,partition_num,differences.data());
        if((reader.bit+7)/8!=byte_num)
            throw std::runtime_error("压缩文件里各partition的表和partition数不一致");
        begins[0]=first_begin;
        int32_t previous=0;
        for(uint32_t index=0;index<partition_num;index++)
        {
            begins[index+1]=begins[index]+byte_nums[index];
            previous=(int32_t)((int64_t)previous+rice_unzigzag(differences[index]));
            first_codes[index]=previous;
        }
    }
}
