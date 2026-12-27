// 按独立集分层：生成一个partition的预测序列和参考点。从最后一层往前，每层在剩下的点里取走一批互不相邻的点，
// 它们互不参考，可以同时预测。所有选择都只取决于整数网格上的坐标和点编号，CPU和GPU的结果逐位相同。
#pragma once
#include <immintrin.h>

namespace unsz
{
    // 沿空间曲线排好的点，每32个点一个盒子，每32个盒子一个大盒子，依次往上，直到不超过32个。坐标各维分开存放。
    // T是坐标和距离平方的类型：网格粗时用int32_t，细时用double，都没有舍入
    template<typename T>
    class point_boxes_c
    {
        public:
            static constexpr uint32_t fanout=32;
            uint32_t dim,point_num=0,level_num=0;
            vector<vector<T>> coords;//末尾多留32个，这样从哪里起都能一次算满32个
            vector<vector<T>> lower,upper;//第l级的盒子，每个盒子连续dim个数

            // 前point_num个点的坐标已经放好，算各级盒子
            void build(uint32_t point_num)
            {
                this->point_num=point_num;
                level_num=0;
                for(uint32_t child_num=point_num;level_num==0||child_num>fanout;level_num++)
                {
                    uint32_t box_num=(child_num+fanout-1)/fanout;
                    if(lower.size()==level_num)
                    {
                        lower.emplace_back();
                        upper.emplace_back();
                    }
                    lower[level_num].resize((uint64_t)box_num*dim);
                    upper[level_num].resize((uint64_t)box_num*dim);
                    for(uint32_t box=0;box<box_num;box++)
                        for(uint32_t d=0;d<dim;d++)
                        {
                            uint32_t begin=box*fanout,end=min(begin+fanout,child_num);
                            T smallest=numeric_limits<T>::max(),largest=numeric_limits<T>::lowest();
                            for(uint32_t child=begin;child<end;child++)
                            {
                                uint64_t index=(uint64_t)child*dim+d;
                                smallest=min(smallest,level_num==0?coords[d][child]:lower[level_num-1][index]);
                                largest=max(largest,level_num==0?coords[d][child]:upper[level_num-1][index]);
                            }
                            lower[level_num][(uint64_t)box*dim+d]=smallest;
                            upper[level_num][(uint64_t)box*dim+d]=largest;
                        }
                    child_num=box_num;
                }
            }
    };

    // 给位置相近的一组查询点（不超过32个）各找最近的nearest_num个点，按(距离平方,位置)从近到远。
    // 先看起始的盒子和它前后各一个，得到每个查询点的距离上限，再从最上一级往下，跳过比上限远的盒子
    template<typename T>
    class group_search_c
    {
        public:
            const point_boxes_c<T>&boxes;
            uint32_t nearest_num,query_num=0;
            uint32_t query_begin=0;//查询点的坐标是boxes.coords里从这里起的query_num个
            bool excludes_itself=false;//查询点也在盒子里时，自己不算
            vector<pair<T,uint32_t>> result;//每个查询点nearest_num个，不够时位置是UINT32_MAX

            group_search_c(const point_boxes_c<T>&boxes,uint32_t nearest_num):boxes(boxes)
            {
                this->nearest_num=nearest_num;
                result.resize(32*nearest_num);
                group_lower.resize(boxes.dim);
                group_upper.resize(boxes.dim);
            }

            void run(uint32_t query_begin,uint32_t query_num,uint32_t first_box,bool excludes_itself)
            {
                this->query_begin=query_begin;
                this->query_num=query_num;
                this->excludes_itself=excludes_itself;
                fill(result.begin(),result.end(),pair<T,uint32_t>(numeric_limits<T>::max(),UINT32_MAX));
                limits.fill(numeric_limits<T>::max());
                for(uint32_t d=0;d<boxes.dim;d++)
                {
                    const T*coords=boxes.coords[d].data()+query_begin;
                    group_lower[d]=*min_element(coords,coords+query_num);
                    group_upper[d]=*max_element(coords,coords+query_num);
                }
                uint32_t box_num=(boxes.point_num+boxes.fanout-1)/boxes.fanout;
                near_begin=first_box>0?first_box-1:0;
                near_end=min(first_box+2,box_num);
                visit(first_box);
                for(uint32_t box=near_begin;box<near_end;box++)
                    if(box!=first_box)
                        visit(box);
                update_limit();
                uint32_t top_level=boxes.level_num-1;
                descend(top_level,0,(uint32_t)(boxes.lower[top_level].size()/boxes.dim));
            }

        private:
            vector<T> group_lower,group_upper;
            uint32_t near_begin=0,near_end=0;
            array<T,32> limits;//每个查询点第nearest_num近的距离，更远的点不用看
            T limit=0;//这一组里最大的

            void update_limit()
            {
                limit=0;
                for(uint32_t query=0;query<query_num;query++)
                    limit=max(limit,limits[query]);
            }

            void descend(uint32_t level,uint32_t begin,uint32_t end)
            {
                uint32_t dim=boxes.dim;
                for(uint32_t box=begin;box<end;box++)
                {
                    const T*lower=boxes.lower[level].data()+(uint64_t)box*dim,
                        *upper=boxes.upper[level].data()+(uint64_t)box*dim;
                    T gap=0;
                    for(uint32_t d=0;d<dim;d++)
                    {
                        T outside=max(max(group_lower[d]-upper[d],lower[d]-group_upper[d]),(T)0);
                        gap+=outside*outside;
                    }
                    if(gap>limit)
                        continue;
                    if(level>0)
                        descend(level-1,box*boxes.fanout,min((box+1)*boxes.fanout,
                            (uint32_t)(boxes.lower[level-1].size()/dim)));
                    else if(box<near_begin||box>=near_end)
                    {
                        visit(box);
                        update_limit();
                    }
                }
            }

            // 32个数各和自己的上限比，不超过的一个一位
            static uint32_t find_near(const T*values,const T*limits)
            {
                uint32_t mask=0;
                if constexpr(is_same_v<T,int32_t>)
                    for(uint32_t begin=0;begin<32;begin+=8)
                    {
                        __m256i farther=_mm256_cmpgt_epi32(_mm256_loadu_si256((const __m256i*)(values+begin)),
                            _mm256_loadu_si256((const __m256i*)(limits+begin)));
                        mask|=(~(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(farther))&0xffu)<<begin;
                    }
                else
                    for(uint32_t begin=0;begin<32;begin+=4)
                        mask|=(uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(values+begin),
                            _mm256_loadu_pd(limits+begin),_CMP_LE_OQ))<<begin;
                return mask;
            }

            // 用一个盒子里的点更新每个查询点的结果。先把32个查询点一起和包围盒比，够近的再看盒子里的点
            void visit(uint32_t box)
            {
                uint32_t dim=boxes.dim,begin=box*32,num=min(32u,boxes.point_num-begin);
                T gaps[32]={},distances[32],box_limits[32];
                for(uint32_t d=0;d<dim;d++)
                {
                    const T*coords=boxes.coords[d].data()+query_begin;
                    T lower=boxes.lower[0][(uint64_t)box*dim+d],upper=boxes.upper[0][(uint64_t)box*dim+d];
                    for(uint32_t query=0;query<32;query++)
                    {
                        T outside=max(max(lower-coords[query],coords[query]-upper),(T)0);
                        gaps[query]+=outside*outside;
                    }
                }
                uint32_t query_mask=find_near(gaps,limits.data())&(query_num<32?(1u<<query_num)-1:UINT32_MAX);
                for(;query_mask;query_mask&=query_mask-1)
                {
                    uint32_t query=(uint32_t)__builtin_ctz(query_mask),position=query_begin+query;
                    fill(distances,distances+32,(T)0);
                    for(uint32_t d=0;d<dim;d++)
                    {
                        const T*coords=boxes.coords[d].data()+begin;
                        T coord=boxes.coords[d][position];
                        for(uint32_t index=0;index<32;index++)
                            distances[index]+=(coords[index]-coord)*(coords[index]-coord);
                    }
                    fill(box_limits,box_limits+32,limits[query]);
                    uint32_t point_mask=find_near(distances,box_limits)&(num<32?(1u<<num)-1:UINT32_MAX);
                    if(excludes_itself&&position/32==box)
                        point_mask&=~(1u<<position%32);
                    pair<T,uint32_t>*nearest=result.data()+(uint64_t)query*nearest_num;
                    for(;point_mask;point_mask&=point_mask-1)
                    {
                        uint32_t index=(uint32_t)__builtin_ctz(point_mask),rank=nearest_num-1;
                        pair<T,uint32_t> item(distances[index],begin+index);
                        if(!(item<nearest[rank]))
                            continue;
                        for(;rank>0&&item<nearest[rank-1];rank--)
                            nearest[rank]=nearest[rank-1];
                        nearest[rank]=item;
                    }
                    limits[query]=nearest[nearest_num-1].first;
                }
            }
    };

    // point_ids是一个partition的全部点。预测序列写进structure.target_ids，参考点按structure.reference_offsets的标准布局
    // 写进structure.reference_ids，都是点编号。grid_bits是网格每维的位数。
    // 剩下的点一直沿空间曲线排列，每层：
    // 1. 剩下超过independent_set_small_num个点时，每个点找最近的independent_set_neighbor_num个剩下的点，
    //    一方在另一方的名单里就算相邻。按independent_set_priority从先到后，和已经取走的点都不相邻的就取走。
    //    剩得不多时沿曲线每隔一个取一个，直到剩一个点。
    // 2. 取走的点放在留下的点后面，各自的参考点是留下的点里最近的rbf_reference_num个，不够时用最近的一个补齐。
    template<typename T,typename T_coord>
    void sort_targets_by_independent_sets(Array2D<T_coord>&coord_array,const vector<int>&point_ids,uint32_t grid_bits,
        uint32_t reference_num,vector<int>&target_ids,const vector<uint64_t>&reference_offsets,vector<int>&reference_ids)
    {
        uint32_t dim=coord_array.n1,point_num=(uint32_t)point_ids.size();
        vector<float> lower(dim,numeric_limits<float>::infinity()),upper(dim,-numeric_limits<float>::infinity());
        for(int point_id:point_ids)
            for(uint32_t d=0;d<dim;d++)
            {
                lower[d]=min(lower[d],(float)coord_array[point_id][d]);
                upper[d]=max(upper[d],(float)coord_array[point_id][d]);
            }
        double spacing=partition_grid_spacing(lower.data(),upper.data(),dim,grid_bits);
        auto grid_cell=[&](int point_id,uint32_t d)
            {return partition_grid_cell((float)coord_array[point_id][d],lower[d],spacing,grid_bits);};
        vector<pair<uint64_t,int>> curve(point_num);
        for(uint32_t index=0;index<point_num;index++)
        {
            uint64_t key=0;
            for(uint32_t d=0;d<dim;d++)
            {
                uint64_t cell=grid_cell(point_ids[index],d);
                for(uint32_t bit=0;bit<grid_bits;bit++)
                    key|=(cell>>bit&1)<<(bit*max(dim,3u)+d);
            }
            curve[index]={key>>independent_set_curve_dropped_bits(dim,grid_bits),point_ids[index]};
        }
        sort(curve.begin(),curve.end());
        target_ids.resize(point_num);
        point_boxes_c<T> boxes;
        boxes.dim=dim;
        boxes.coords.assign(dim,vector<T>((uint64_t)point_num+32));
        for(uint32_t position=0;position<point_num;position++)
        {
            target_ids[position]=curve[position].second;
            for(uint32_t d=0;d<dim;d++)
                boxes.coords[d][position]=(T)grid_cell(target_ids[position],d);
        }
        boxes.build(point_num);
        group_search_c<T> neighbor_search(boxes,independent_set_neighbor_num),reference_search(boxes,reference_num);
        vector<array<uint32_t,independent_set_neighbor_num>> neighbors(point_num);
        vector<pair<T,uint64_t>> priorities;//{到最近邻居的距离平方,编号<<32|位置}
        vector<uint8_t> states;//0没定，1取走，2留下
        vector<uint32_t> places;
        vector<int> moved_ids;
        vector<T> moved_coords;
        for(uint32_t rest=point_num,kept=0;rest>1;rest=kept)
        {
            states.assign(rest,0);
            if(rest<=independent_set_small_num)
                for(uint32_t position=1;position<rest;position+=2)
                    states[position]=1;
            else
            {
                priorities.resize(rest);
                for(uint32_t begin=0;begin<rest;begin+=32)
                {
                    uint32_t query_num=min(32u,rest-begin);
                    neighbor_search.run(begin,query_num,begin/32,true);
                    for(uint32_t query=0;query<query_num;query++)
                    {
                        const pair<T,uint32_t>*nearest=neighbor_search.result.data()+query*independent_set_neighbor_num;
                        for(uint32_t rank=0;rank<independent_set_neighbor_num;rank++)
                            neighbors[begin+query][rank]=nearest[rank].second;
                        priorities[begin+query]={nearest[0].first,
                            (uint64_t)independent_set_scramble(begin+query)<<32|(begin+query)};
                    }
                }
                sort(priorities.begin(),priorities.end());
                for(const auto&priority:priorities)
                {
                    uint32_t position=(uint32_t)priority.second;
                    const auto&own_neighbors=neighbors[position];
                    // 自己的名单里有已经取走的点，或者已经取走的点的名单里有自己，都要留下
                    if(states[position]==0&&none_of(own_neighbors.begin(),own_neighbors.end(),
                        [&](uint32_t neighbor){return states[neighbor]==1;}))
                    {
                        states[position]=1;
                        for(uint32_t neighbor:own_neighbors)
                            states[neighbor]=2;
                    }
                }
            }
            kept=(uint32_t)count_if(states.begin(),states.end(),[](uint8_t state){return state!=1;});
            places.resize(rest);
            uint32_t kept_index=0,taken_index=kept;
            for(uint32_t position=0;position<rest;position++)
                places[position]=states[position]==1?taken_index++:kept_index++;
            moved_ids.assign(target_ids.begin(),target_ids.begin()+rest);
            for(uint32_t position=0;position<rest;position++)
                target_ids[places[position]]=moved_ids[position];
            for(vector<T>&coords:boxes.coords)
            {
                moved_coords.assign(coords.begin(),coords.begin()+rest);
                for(uint32_t position=0;position<rest;position++)
                    coords[places[position]]=moved_coords[position];
            }
            boxes.build(kept);
            for(uint32_t begin=kept,position=0;begin<rest;begin+=32)
            {
                // 沿曲线排在这组第一个点前面的留下的点，离它也不远，从那个盒子开始找
                for(;places[position]!=begin;position++);
                uint32_t first_box=min(position-(begin-kept),kept-1)/32,query_num=min(32u,rest-begin);
                reference_search.run(begin,query_num,first_box,false);
                for(uint32_t query=0;query<query_num;query++)
                {
                    const pair<T,uint32_t>*nearest=reference_search.result.data()+(uint64_t)query*reference_num;
                    uint32_t place=begin+query;
                    for(uint32_t rank=0;rank<min(reference_num,place);rank++)
                        reference_ids[reference_offsets[place]+rank]=target_ids[nearest[rank<kept?rank:0].second];
                }
            }
        }
    }
}
