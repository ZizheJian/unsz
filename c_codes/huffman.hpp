#pragma once

#include <cassert>
#include <map>
#include <queue>
#include <stack>
#include <vector>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

using namespace std;

template <class T>
class huffman_encoder_class
{
    private:
        class Node 
        {
            public:
                uint64_t c;
                Node *p[2];

                Node(uint64_t c_=0,Node *lp=nullptr,Node *rp=nullptr)
                {
                    c=c_;
                    p[0]=lp;
                    p[1]=rp;
                }

                inline unsigned char isLeaf()
                { 
                    return p[0]==nullptr;
                }
        };

        class HuffmanTree 
        {
            private:
                unsigned char _constructed=0;

                unsigned char len=0;
                int vec=0;

                class cmp
                {
                    public:
                        bool operator()(const pair<uint64_t,uint64_t> &u,const pair<uint64_t,uint64_t> &v) 
                        {
                            return u.second==v.second?u.first>v.first:u.second>v.second;
                        }
                };

            public:
                void dfs_mp(Node *u)
                {
                    if (u->isLeaf())
                    {
                        mplen[u->c]=len;
                        mpcode[u->c]=vec;
                        limit=std::max(limit,len);
                        return;
                    }
                    ++len;
                    dfs_mp(u->p[0]);
                    --len;
                    vec^=1<<len++;
                    dfs_mp(u->p[1]);
                    vec^=1<<--len;
                }

                void dfs_vec(Node *u)
                {
                    if (u->isLeaf())
                    {
                        veclen[u->c]=len;
                        veccode[u->c]=vec;
                        limit=std::max(limit,len);
                        return;
                    }
                    ++len;
                    dfs_vec(u->p[0]);
                    --len;
                    vec^=1<<len++;
                    dfs_vec(u->p[1]);
                    vec^=1<<--len;
                }

                unsigned char usemp;
                // 0 : vec
                // 1 : mp

                std::vector<unsigned char> veclen;
                std::vector<int> veccode;
                unordered_map<uint64_t,unsigned char> mplen;
                unordered_map<uint64_t,int> mpcode;

                T offset;
                // minimum bits for T
                unsigned char mbft;
                unsigned char limit;

                void init()
                {
                    _constructed=0;
                    ht.clear();
                    veclen.clear();
                    veccode.clear();
                    mplen.clear();
                    mpcode.clear();
                    vecfreq.clear();
                    mpfreq.clear();
                    decode_table.clear();

                    offset=0;
                    mbft=0;
                    root=0;
                    n=0;
                    maxval=0;
                    limit=0;
                    decode_table_bits=0;
                }

                HuffmanTree()
                {
                    init();
                }

                uint64_t root;
                uint64_t n;//node数量
                uint64_t maxval;
                std::vector<Node> ht;
                std::vector<uint64_t> vecfreq;//以vector形式存储的freq
                unordered_map<uint64_t,uint64_t> mpfreq;//以map形式存储的freq

                struct decode_entry_c
                {
                    Node *node=nullptr;
                    T symbol=0;
                    unsigned char length=0;
                };
                std::vector<decode_entry_c> decode_table;
                unsigned char decode_table_bits=0;
                static constexpr unsigned char decode_table_bit_limit=12;

                void build_decode_table()
                {
                    decode_table_bits=min<unsigned char>(limit,decode_table_bit_limit);
                    decode_table.resize(1ull<<decode_table_bits);
                    for(uint64_t prefix=0;prefix<decode_table.size();prefix++)
                    {
                        Node *node=&ht[root];
                        unsigned char length=0;
                        while(length<decode_table_bits&&!node->isLeaf())
                            node=node->p[(prefix>>length++)&1];
                        decode_entry_c &entry=decode_table[prefix];
                        if(node->isLeaf())
                        {
                            entry.symbol=(T)((int64_t)node->c+(int64_t)offset);
                            entry.length=length;
                        }
                        else
                            entry.node=node;
                    }
                }

                void addElementInMap(uint64_t c,uint64_t freqc)
                {
                    assert(!_constructed);
                    ht.push_back(Node(c));
                    mpfreq[c]=freqc;
                    ++n;
                }

                void addElementInVector(uint64_t c,uint64_t freqc)
                {
                    assert(!_constructed);
                    ht.push_back(Node(c));
                    vecfreq[c]=freqc;
                    ++n;
                }

                void constructHuffmanTree()
                {
                    assert(!_constructed);

                    if (n==1 || maxval==1)
                    {
                        mbft=1;
                        maxval=1;
                        offset+=ht[0].c;
                        ht[0].c=0;
                        ht.push_back(Node(0,&ht[0],nullptr));
                        if (usemp)
                        {
                            mplen[0]=1;
                            mpcode[0]=0;
                        }
                        else
                        {
                            veclen[0]=1;
                            veccode[0]=0;
                        }
                        limit=1;
                        setConstructed();
                        return;
                    }

                    mbft=1;
                    while ((1llu<<mbft)<static_cast<uint64_t>(maxval))
                        ++mbft;

                    priority_queue<pair<uint64_t,uint64_t>,vector<pair<uint64_t,uint64_t>>,cmp> q;

                    if (usemp)
                        for (uint64_t i=0;i<ht.size();i++)
                            q.push({i,mpfreq[ht[i].c]});
                    else
                        for (uint64_t i=0;i<ht.size();i++)
                            q.push({i,vecfreq[ht[i].c]});

                    while (q.size()>1)
                    {
                        uint64_t u=q.top().first;
                        uint64_t freq_u=q.top().second;
                        q.pop();
                        uint64_t v=q.top().first;
                        uint64_t freq_v=q.top().second;
                        q.pop();
                        ht.push_back(Node(0,&ht[u],&ht[v]));
                        q.push({ht.size()-1,freq_u+freq_v});
                    }

                    root=ht.size()-1;

                    if (usemp)
                        dfs_mp(&ht[root]);
                    else
                        dfs_vec(&ht[root]);

                    setConstructed();

                }

                unsigned char isConstructed() 
                {
                    return _constructed;
                }

                void setConstructed()
                {
                    _constructed=1;
                }
        };

        HuffmanTree tree;

        // 按最小值、最大值和元素个数清空树，决定频次用vector还是map存
        void prepare_tree(T min_value,T max_value,uint64_t num_bin)
        {
            tree.init();
            tree.offset=min_value;
            tree.maxval=(uint64_t)((int64_t)max_value-(int64_t)min_value)+1;
            // bin的值密集时使用vector存储频次，稀疏时使用map存储频次
            if ((tree.maxval>=(1llu<<12) and num_bin<2*tree.maxval) || tree.maxval>=(1llu<<28))
                tree.usemp=1;
            else
                tree.usemp=0;
        }

    public:
        void preprocess_encode(const T* const bins,uint64_t num_bin)
        {
            T __minval,__maxval;
            __minval=*bins;
            __maxval=*bins;
            for (uint64_t i=1;i<num_bin;i++)
            {
                __minval=min(__minval,*(bins+i));
                __maxval=max(__maxval,*(bins+i));
            }
            prepare_tree(__minval,__maxval,num_bin);
            if (tree.usemp)
            {
                map<uint64_t,uint64_t> freq;
                for (uint64_t i=0;i<num_bin;i++)
                    ++freq[(uint64_t)((int64_t)bins[i]-(int64_t)tree.offset)];
                tree.ht.reserve(freq.size()<<1);
                for (auto it:freq)
                    tree.addElementInMap(it.first,it.second);
            }
            else
            {
                tree.vecfreq.resize(tree.maxval);
                tree.veclen.resize(tree.maxval);
                tree.veccode.resize(tree.maxval);
                for(uint64_t i=0;i<num_bin;i++)
                    ++tree.vecfreq[(uint64_t)((int64_t)bins[i]-(int64_t)tree.offset)];
                tree.ht.reserve(tree.vecfreq.size()<<1);
                for (uint64_t i=0;i<static_cast<uint64_t>(tree.maxval);i++)
                    if(tree.vecfreq[i])
                        tree.addElementInVector(i,tree.vecfreq[i]);
            }
            tree.constructHuffmanTree();
        }

        // 频次已经统计好时建树：symbols从小到大、互不相同，counts是各自出现的次数。建出的树和对原数组调用preprocess_encode相同
        void preprocess_encode_from_counts(const T*symbols,const uint64_t*counts,uint64_t symbol_num)
        {
            uint64_t num_bin=0;
            for(uint64_t i=0;i<symbol_num;i++)
                num_bin+=counts[i];
            prepare_tree(symbols[0],symbols[symbol_num-1],num_bin);
            if(!tree.usemp)
            {
                tree.vecfreq.resize(tree.maxval);
                tree.veclen.resize(tree.maxval);
                tree.veccode.resize(tree.maxval);
            }
            tree.ht.reserve(symbol_num<<1);
            for(uint64_t i=0;i<symbol_num;i++)
            {
                uint64_t symbol=(uint64_t)((int64_t)symbols[i]-(int64_t)tree.offset);
                if(tree.usemp)
                    tree.addElementInMap(symbol,counts[i]);
                else
                    tree.addElementInVector(symbol,counts[i]);
            }
            tree.constructHuffmanTree();
        }

        // 建树之后一个值的码字和码长，码字的第j位是流里的第j个比特。只有一种值时encode不写比特，码长记为0
        void get_code(T value,uint32_t&code,unsigned char&length)
        {
            uint64_t symbol=(uint64_t)((int64_t)value-(int64_t)tree.offset);
            if(tree.maxval==1)
            {
                code=0;
                length=0;
            }
            else if(tree.usemp)
            {
                code=(uint32_t)tree.mpcode[symbol];
                length=tree.mplen[symbol];
            }
            else
            {
                code=(uint32_t)tree.veccode[symbol];
                length=tree.veclen[symbol];
            }
        }

        T get_min_value() const
        {
            return tree.offset;
        }

        T get_max_value() const
        {
            return (T)((int64_t)tree.offset+(int64_t)tree.maxval-1);
        }

        uint64_t encode(const T *bins,uint64_t num_bin,unsigned char*& bytes)
        {
            if (tree.maxval==1)
            {
                int64ToBytes_bigEndian(bytes,num_bin^0x1234abcd);
                bytes+=8;
                return 8;
            }

            assert(tree.isConstructed());
            unsigned char* head=bytes;
            bytes+=8;

            uint64_t len=0;

            unsigned char mask=0;
            unsigned char index=0;

            if (tree.usemp)
                for (uint64_t i=0;i<num_bin;i++)
                {
                    const T& it=bins[i];
                    uint64_t symbol=(uint64_t)((int64_t)it-(int64_t)tree.offset);
                    const unsigned char&len_i=tree.mplen[symbol];
                    const int&code_i=tree.mpcode[symbol];
                    len+=len_i;
                    writeBytes(bytes,code_i,len_i,mask,index);
                }
            else
                for (uint64_t i=0;i<num_bin;i++) 
                {
                    const T& it=bins[i];
                    uint64_t symbol=(uint64_t)((int64_t)it-(int64_t)tree.offset);
                    const unsigned char& len_i=tree.veclen[symbol];
                    const int& code_i=tree.veccode[symbol];
                    len+=len_i;
                    writeBytes(bytes,code_i,len_i,mask,index);
                }
            
            writeBytesClearMask(bytes,mask,index);

            int64ToBytes_bigEndian(head,len^0x1234abcd);

            return bytes-head;
        }

        void decode(const unsigned char*& bytes,T *out,uint64_t targetLength)
        {
            if (tree.maxval==1)
            {
                uint64_t len=bytesToInt64_bigEndian(bytes)^0x1234abcd;
                bytes+=8;
                if (len!=targetLength)
                    throw runtime_error("Huffman常量流的元素数量不一致");
                for (uint64_t i=0;i<len;i++)
                    out[i]=tree.offset;
                return;
            }

            assert(tree.isConstructed());

            uint64_t len=bytesToInt64_bigEndian(bytes)^0x1234abcd;
            bytes+=8;
            uint64_t outLen=0,bit_pos=0;
            auto offset=tree.offset;
            uint64_t payload_byte_num=(len+7)>>3;
            uint64_t table_mask=(1ull<<tree.decode_table_bits)-1;
            Node *zero_leaf=tree.ht[tree.root].p[0]->isLeaf()?tree.ht[tree.root].p[0]:nullptr;
            Node *one_leaf=tree.ht[tree.root].p[1]->isLeaf()?tree.ht[tree.root].p[1]:nullptr;
            while((bit_pos>>3)+8<=payload_byte_num&&bit_pos+tree.limit<=len)
            {
                unsigned char shift=bit_pos&7;
                uint64_t accumulator=bytesToInt64_littleEndian(bytes+(bit_pos>>3))>>shift;
                unsigned char available_bit_num=64-shift;
                do
                {
                    if(outLen>=targetLength)
                        throw runtime_error("Huffman解码结果超过预期长度");
                    Node *run_leaf=nullptr;
                    uint64_t run_length=0;
                    if(zero_leaf&&(accumulator&0xFF)==0)
                    {
                        run_leaf=zero_leaf;
                        run_length=accumulator?__builtin_ctzll(accumulator):64;
                    }
                    else if(one_leaf&&(accumulator&0xFF)==0xFF)
                    {
                        run_leaf=one_leaf;
                        uint64_t inverted=~accumulator;
                        run_length=inverted?__builtin_ctzll(inverted):64;
                    }
                    if(run_leaf)
                    {
                        run_length=min<uint64_t>(run_length,available_bit_num);
                        run_length=min<uint64_t>(run_length,len-bit_pos);
                        run_length=min<uint64_t>(run_length,targetLength-outLen);
                    }
                    if(run_length>=8)
                    {
                        fill(out+outLen,out+outLen+run_length,(T)((int64_t)run_leaf->c+(int64_t)offset));
                        outLen+=run_length;
                        accumulator=run_length==64?0:accumulator>>run_length;
                        available_bit_num-=run_length;
                        bit_pos+=run_length;
                        continue;
                    }
                    const typename HuffmanTree::decode_entry_c &entry=tree.decode_table[accumulator&table_mask];
                    if(entry.length)
                    {
                        out[outLen++]=entry.symbol;
                        accumulator>>=entry.length;
                        available_bit_num-=entry.length;
                        bit_pos+=entry.length;
                    }
                    else
                    {
                        Node *node=entry.node;
                        accumulator>>=tree.decode_table_bits;
                        available_bit_num-=tree.decode_table_bits;
                        bit_pos+=tree.decode_table_bits;
                        while(!node->isLeaf())
                        {
                            node=node->p[accumulator&1];
                            accumulator>>=1;
                            available_bit_num--;
                            bit_pos++;
                        }
                        out[outLen++]=(T)((int64_t)node->c+(int64_t)offset);
                    }
                }while(available_bit_num>=tree.limit&&bit_pos+tree.limit<=len);
            }
            Node *node=&tree.ht[tree.root];
            while(bit_pos<len)
            {
                node=node->p[readBit(bytes,bit_pos++)];
                if(node->isLeaf())
                {
                    if(outLen>=targetLength)
                        throw runtime_error("Huffman解码结果超过预期长度");
                    out[outLen++]=(T)((int64_t)node->c+(int64_t)offset);
                    node=&tree.ht[tree.root];
                }
            }
            if(node!=&tree.ht[tree.root])
                throw runtime_error("Huffman字节流在符号中间结束");
            if(outLen!=targetLength)
                throw runtime_error("Huffman解码结果少于预期长度");
            bytes+=payload_byte_num;
        }

        void save(unsigned char*& c) 
        {
            saveAsDFSOrder(c);
        }

        void load(const unsigned char*& c)
        {
            loadAsDFSOrder(c);
        }

    private:
        inline void int64ToBytes_bigEndian(unsigned char *b,uint64_t num)
        {
            b[0]=static_cast<unsigned char>(num>>56);
            b[1]=static_cast<unsigned char>(num>>48);
            b[2]=static_cast<unsigned char>(num>>40);
            b[3]=static_cast<unsigned char>(num>>32);
            b[4]=static_cast<unsigned char>(num>>24);
            b[5]=static_cast<unsigned char>(num>>16);
            b[6]=static_cast<unsigned char>(num>>8);
            b[7]=static_cast<unsigned char>(num);
        }

        inline int64_t bytesToInt64_bigEndian(const unsigned char *b)
        {
            int64_t temp=0;
            int64_t res=0;

            res<<=8;
            temp=b[0]&0xff;
            res|=temp;

            res<<=8;
            temp=b[1]&0xff;
            res|=temp;

            res<<=8;
            temp=b[2]&0xff;
            res|=temp;

            res<<=8;
            temp=b[3]&0xff;
            res|=temp;

            res<<=8;
            temp=b[4]&0xff;
            res|=temp;

            res<<=8;
            temp=b[5]&0xff;
            res|=temp;

            res<<=8;
            temp=b[6]&0xff;
            res|=temp;

            res<<=8;
            temp=b[7]&0xff;
            res|=temp;

            return res;
        }

        inline uint64_t bytesToInt64_littleEndian(const unsigned char *bytes)
        {
            uint64_t result=0;
            for(uint64_t byte_index=0;byte_index<8;byte_index++)
                result|=(uint64_t)bytes[byte_index]<<(byte_index<<3);
            return result;
        }

        static void writeBytesBit(unsigned char*& c,unsigned char val,unsigned char& mask,unsigned char& index) 
        {
            assert(val==0 || val==1);

            mask|=val<<index++;
            if (index==8) {
                *c++=mask;
                mask=index=0;
            }
        }

        static void writeBytes(unsigned char*& c,T val,unsigned char len,unsigned char& mask,unsigned char& index)
        {
            assert(len>=1 and len<=sizeof(T)*8);

            if (len+index>=8)
            {
                mask|=(val&((1<<(8-index))-1))<<index;
                val>>=8-index;
                len-=8-index;
                *c++=mask;
                mask=index=0;

                while (len >= 8)
                {
                    *c++=val&((1<<8)-1);
                    val>>=8;
                    len-=8;
                }
            }

            mask|=(val&((1<<len)-1))<<index;
            index+=len;
        }

        static void writeBytesByte(unsigned char*& c,unsigned char val)
        { 
            *c++=val;
        }

        static void writeValueBytes(unsigned char*& c,T value)
        {
            using unsigned_t=typename make_unsigned<T>::type;
            unsigned_t bits;
            memcpy(&bits,&value,sizeof(T));
            for (uint32_t i=0;i<sizeof(T);i++)
                *c++=(unsigned char)(bits>>(i*8));
        }

        static T readValueBytes(const unsigned char*& c)
        {
            using unsigned_t=typename make_unsigned<T>::type;
            unsigned_t bits=0;
            for (uint32_t i=0;i<sizeof(T);i++)
                bits|=(unsigned_t)(*c++)<<(i*8);
            T value;
            memcpy(&value,&bits,sizeof(T));
            return value;
        }

        static void writeBytesClearMask(unsigned char*& c,unsigned char& mask,unsigned char& index)
        {
            if (index>0)
                *c++=mask;
        }

        static unsigned char readBit(const unsigned char* const &c,uint64_t i)
        { 
            return ((*(c+(i>>3)))>>(i&7))&1;
        }

        void saveAsDFSOrder(unsigned char*& c)
        {
            unsigned char mask=0,index=0;

            writeBytesByte(c,(tree.usemp<<7)|((tree.n==1)<<6)|tree.mbft);
            writeValueBytes(c,tree.offset);
            int64ToBytes_bigEndian(c,tree.n);
            c+=sizeof(uint64_t);
            int64ToBytes_bigEndian(c,tree.maxval);
            c+=sizeof(uint64_t);

            if (tree.n==0 || tree.n==1)
            {
                writeBytesClearMask(c,mask,index);
                return;
            }

            std::stack<Node*> stk;

            stk.push(&tree.ht[tree.root]);

            while (!stk.empty())
            {
                Node* u=stk.top();
                stk.pop();
                if (u->isLeaf())
                {
                    writeBytesBit(c,0x01,mask,index);
                    writeBytes(c,u->c,tree.mbft,mask,index);
                }
                else
                {
                    writeBytesBit(c,0x00,mask,index);
                    stk.push(u->p[1]);
                    stk.push(u->p[0]);
                }
            }

            writeBytesClearMask(c,mask,index);
        }

        void loadAsDFSOrder(const unsigned char*& bytes)
        {
            tree.init();

            tree.usemp=(*bytes)>>7;
            tree.mbft=(*bytes)&0x3f;
            ++bytes;

            tree.offset=readValueBytes(bytes);

            tree.n=bytesToInt64_bigEndian(bytes);
            bytes+=sizeof(uint64_t);
            tree.ht.reserve(tree.n<<1);
            
            tree.maxval=bytesToInt64_bigEndian(bytes);
            bytes+=sizeof(uint64_t);
            if (tree.usemp==0x00)
                if (tree.n>0)
                {
                    tree.veccode.resize(tree.maxval);
                    tree.veclen.resize(tree.maxval);
                }

            if (tree.n==0)
            {
                tree.setConstructed();
                return;
            }

            if (tree.n==1)
            {
                tree.ht.resize(2);
                tree.root=0;
                tree.ht[0]=Node(0,&tree.ht[1]);
                tree.ht[1]=Node(0);
                if (tree.usemp)
                {
                    tree.mplen[0]=1;
                    tree.mpcode[0]=0;
                }
                else
                {
                    tree.veclen[0]=1;
                    tree.veccode[0]=0;
                }
                tree.setConstructed();
                return;
            }

            tree.root=0;
            tree.ht.push_back(Node());
            std::stack<Node*> stk;
            stk.push(&tree.ht[0]);
            uint64_t i=1;

            while (!stk.empty())
            {
                Node* u=stk.top();

                if (readBit(bytes,i++)==0x00)
                {
                    tree.ht.push_back(Node());
                    if (u->p[0]==nullptr)
                        u->p[0]=&tree.ht[tree.ht.size()-1];
                    else
                        u->p[1]=&tree.ht[tree.ht.size()-1];
                    stk.push(&tree.ht[tree.ht.size()-1]);
                }
                else
                {
                    T c=0;
                    for (int j=0;j<tree.mbft;j++)
                        c|=static_cast<T>(readBit(bytes,i++))<<j;
                    tree.ht.push_back(Node(c));
                    if (u->p[0]==nullptr)
                        u->p[0]=&tree.ht[tree.ht.size()-1];
                    else
                        u->p[1]=&tree.ht[tree.ht.size()-1];
                    while (!stk.empty() and stk.top()->p[1] != nullptr)
                        stk.pop();
                }
            }
            bytes+=(i+7)>>3;

            if (tree.usemp)
                tree.dfs_mp(&tree.ht[tree.root]);
            else
                tree.dfs_vec(&tree.ht[tree.root]);
            tree.build_decode_table();

            tree.setConstructed();
        }
};
