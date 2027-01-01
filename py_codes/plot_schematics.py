# 画论文里的示意图，用法：plot_schematics.py <输出目录>
# 独立集的一步用真的算法在随机的二维点上算；跨slice DAG画5个月、5个深度
import sys
from pathlib import Path

project_root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch,Rectangle
from paperfig import (PaperFigureSpec,apply_paper_style,layout_panel_row,legend_above,legend_spacing_kwargs,
    save_paper_png)

kept_color,removed_color,line_color='#0072B2','#D55E00','0.6'

def make_panels(count,ratio):
    apply_paper_style()
    spec=PaperFigureSpec.column()
    figure,axes=plt.subplots(1,count,figsize=spec.size_in,dpi=spec.dpi)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_linewidth(.5)
            spine.set_color('0.7')
    return spec,figure,axes,[ratio]*count

def draw_arrow(axis,source,target,width,head,gap,color='0.35'):
    # gap是箭头两端离点中心的距离（pt）
    axis.add_patch(FancyArrowPatch(source,target,arrowstyle=f'-|>,head_width={head*.5},head_length={head}',
        mutation_scale=1,color=color,linewidth=width,shrinkA=gap[0],shrinkB=gap[1],zorder=1))

def finish(figure,axes,ratios,captions,path,spec):
    for axis,caption in zip(axes,captions):
        axis.set_xlabel(caption,labelpad=2)
    layout_panel_row(figure,axes,ratios,panel_gap_pt=5)
    # 没有文字的y轴标签会被放到画布外面，藏起来
    for axis in axes:
        axis.yaxis.label.set_visible(bool(axis.get_ylabel()))
    save_paper_png(figure,path,spec)
    plt.close(figure)

def nearest(points,targets,candidates,count):
    distances=np.linalg.norm(points[targets,None]-points[None,candidates],axis=2)
    distances[targets[:,None]==candidates[None]]=np.inf
    order=np.argsort(distances,axis=1)[:,:count]
    return candidates[order],np.take_along_axis(distances,order,axis=1)

def spread_points(count,seed,gap,center=None):
    # 随机的二维点，互相至少隔开gap，图上才看得清。给出center时，离它越近点越密
    generator=np.random.default_rng(seed)
    points=[]
    while len(points)<count:
        point=generator.random(2)*.92+.04
        scale=1 if center is None else .45+1.5*np.linalg.norm(point-center)
        if all(np.linalg.norm(point-other)>gap*scale for other in points):
            points.append(point)
    return np.array(points)

def remove_independent_set(points,remaining):
    # 论文里构造顺序的一步，返回（每个点最近的3个点，取走的点，留下的点）
    neighbors,distances=nearest(points,remaining,remaining,3)
    adjacent={int(point):set() for point in remaining}
    for point,row in zip(remaining,neighbors):
        for other in row:
            adjacent[int(point)].add(int(other))
            adjacent[int(other)].add(int(point))
    # 离最近点越近的越先取，取了一个点，它的邻居就都留下
    removed,blocked=[],set()
    for point in remaining[np.argsort(distances[:,0])]:
        if int(point) not in blocked:
            removed.append(int(point))
            blocked|=adjacent[int(point)]
    return neighbors,np.array(sorted(removed)),np.array(sorted(set(map(int,remaining))-set(removed)))

def plot_independent_sets(path):
    points=spread_points(46,5,.085)
    everything=np.arange(len(points))
    neighbors,removed,kept=remove_independent_set(points,everything)
    references,_=nearest(points,removed,kept,10)
    # 在(c)里画出两个互相隔得开的点的参考点
    shown=[int(np.argmin(np.linalg.norm(points[removed]-place,axis=1))) for place in([.33,.4],[.72,.66])]
    # 在(a)里标出一个点自己选的3个最近点。它还有别的线，因为别的点选了它
    line_nums=[len({*neighbors[point],*np.nonzero((neighbors==point).any(axis=1))[0]}) for point in everything]
    example=min((point for point in everything if line_nums[point]==5),
        key=lambda point:np.linalg.norm(points[point]-[.45,.6]))
    spec,figure,axes,ratios=make_panels(3,1)
    for axis in axes:
        axis.set_xlim(0,1)
        axis.set_ylim(0,1)
    size=9
    for axis in axes[:2]:
        for point in everything:
            for other in neighbors[point]:
                axis.plot(*points[[point,other]].T,color='0.7' if axis is axes[0] else line_color,linewidth=.5,zorder=1)
    for other in neighbors[example]:
        axes[0].plot(*points[[example,other]].T,color='black',linewidth=1.4,zorder=2)
    axes[0].scatter(*points.T,s=size,color='0.45',linewidths=0,zorder=3)
    axes[0].scatter(*points[example],s=size*2.4,color='black',linewidths=0,zorder=4)
    for axis in axes[1:]:
        axis.scatter(*points[kept].T,s=size,color=kept_color,linewidths=0,zorder=2)
    axes[1].scatter(*points[removed].T,s=size*1.6,color=removed_color,marker='D',linewidths=0,zorder=3)
    others=[index for index in range(len(removed)) if index not in shown]
    axes[2].scatter(*points[removed[others]].T,s=size*1.6,color=removed_color,alpha=.3,marker='D',linewidths=0,zorder=2)
    for index in shown:
        target=points[removed[index]]
        for reference in references[index]:
            draw_arrow(axes[2],points[reference],target,.45,2.4,(1.5,2.8))
        axes[2].scatter(*target,s=size*2.2,color=removed_color,marker='D',linewidths=0,zorder=3)
    finish(figure,axes,ratios,['(a) neighbors','(b) removed set','(c) references'],path,spec)

def plot_slice_dag(path):
    spec,figure,axes,ratios=make_panels(3,1)
    count=5
    for panel,axis in enumerate(axes):
        axis.set_xlim(-.7,count-.3)
        axis.set_ylim(count-.3,-.7)
        for month in range(count):
            for depth in range(count):
                removed_first=month%2==1
                removed_second=not removed_first and depth%2==1
                gone=(panel>=1 and removed_first) or (panel==2 and removed_second)
                current=(panel==0 and removed_first) or (panel==1 and removed_second)
                if gone:
                    axis.scatter(month,depth,s=16,facecolors='none',edgecolors='0.8',linewidths=.5,zorder=2)
                    continue
                axis.scatter(month,depth,s=22,color=removed_color if current else kept_color,marker='D' if current else 'o',
                    linewidths=0,zorder=3)
                if current:
                    for step in(-1,1):
                        source=(month+step,depth) if panel==0 else (month,depth+step)
                        if 0<=source[panel]<count:
                            draw_arrow(axis,source,(month,depth),.6,3,(3,3.2))
    axes[0].set_ylabel('depth',labelpad=2)
    finish(figure,axes,ratios,[f'month\n({panel}) {step}' for panel,step in
        zip('abc',('along time','along depth','stop'))],path,spec)

def make_drawing(spec,height):
    # 一个没有坐标轴的画面，和图一样宽，坐标就是pt，原点在左上角
    apply_paper_style()
    figure=plt.figure(figsize=spec.size_in,dpi=spec.dpi)
    side=figure.get_figwidth()*72
    width=side-6
    axis=figure.add_axes([3/side,(1-height/side)/2,width/side,height/side])
    axis.set_xlim(0,width)
    axis.set_ylim(height,0)
    axis.axis('off')
    return figure,axis,width

class picture_c:
    # 画面里一个正方形小图，里面的坐标是0到1，y向上
    def __init__(self,axis,left,top,size):
        self.axis,self.left,self.top,self.size=axis,left,top,size
        axis.add_patch(Rectangle((left,top),size,size,facecolor='white',edgecolor='0.7',linewidth=.5,zorder=0))
    def place(self,points):
        points=np.atleast_2d(points)
        return np.column_stack([self.left+points[:,0]*self.size,self.top+(1-points[:,1])*self.size])
    def dots(self,points,**style):
        self.axis.scatter(*self.place(points).T,linewidths=0,**style)
    def arrow(self,source,target,width,head,gap):
        draw_arrow(self.axis,self.place(source)[0],self.place(target)[0],width,head,gap)

def split_points(points,ids,cell,depth):
    # 和程序相同：每次沿点的分布最长的一边，在中位数处把点分成一样多的两半。cell是(左,下,右,上)，返回各份的(点,cell)
    if depth==0:
        return [(ids,cell)]
    extent=points[ids].max(axis=0)-points[ids].min(axis=0)
    dim=int(np.argmax(extent))
    order=ids[np.argsort(points[ids,dim])]
    half=len(order)//2
    border=points[order[half-1:half+1],dim].mean()
    lower,upper=list(cell),list(cell)
    lower[dim+2]=upper[dim]=border
    return split_points(points,order[:half],lower,depth-1)+split_points(points,order[half:],upper,depth-1)

def is_clear(points,source,target,distance):
    # 两点之间的线段附近没有别的点
    direction=points[target]-points[source]
    others=np.delete(points,[source,target],axis=0)-points[source]
    share=np.clip(others@direction/(direction@direction),0,1)
    return np.linalg.norm(others-share[:,None]*direction,axis=1).min()>distance

def number_dot(picture,place,number,color,marker='o'):
    # 一个带编号的点或slice，编号是层
    x,y=picture.place(place)[0]
    picture.axis.scatter(x,y,s=78,color=color,marker=marker,linewidths=0,zorder=3)
    picture.axis.text(x,y+.3,str(number),ha='center',va='center',fontsize=8,color='white',zorder=4)

# 层1到4的颜色
level_colors=('#B3541E','#7A6A3A','#3C8DBC','#0B4F7D')

def make_partitions():
    # 第1步的点和partition，以及放大画在第2步的那个partition：在右边界上、接近正方形、箭头不穿过别的点
    for seed in range(1000):
        points=spread_points(208,seed,.042,center=[.35,.4])
        parts=split_points(points,np.arange(len(points)),(0,0,1,1),4)
        for ids,cell in parts:
            width,height=cell[2]-cell[0],cell[3]-cell[1]
            if cell[2]<1 or not .93<height/width<1.07:
                continue
            # 框线附近没有别的partition的点
            others=np.delete(points,ids,axis=0)
            if np.linalg.norm(np.maximum(np.maximum(cell[:2]-others,others-cell[2:]),0),axis=1).min()<.018:
                continue
            # 按同一个比例放大到第2步的整个画面
            enlarged=(points[ids]-cell[:2])/max(width,height)
            enlarged[:,1]+=(1-height/max(width,height))/2
            enlarged[:,0]+=(1-width/max(width,height))/2
            distances=np.linalg.norm(enlarged[:,None]-enlarged[None],axis=2)+np.eye(len(ids))
            levels,examples=point_levels(enlarged)
            if distances.min()>.135 and enlarged.min()>.05 and enlarged.max()<.95 and len(examples)==2:
                return points,parts,ids,cell,enlarged,levels,examples

def point_levels(points):
    # 每个点的层，和两个例子：（被预测的点，它最近的3个参考点）。实际有10个参考点，图里只画3个
    remaining,sets=np.arange(len(points)),[]
    while len(sets)<len(level_colors)-1 and len(remaining)>4:
        _,removed,kept=remove_independent_set(points,remaining)
        sets.append((removed,kept))
        remaining=kept
    if len(sets)<len(level_colors)-1 or len(sets[0][1])<4:
        return None,[]
    levels=np.ones(len(points),int)
    for level,(removed,_) in enumerate(reversed(sets)):
        levels[removed]=level+2
    removed,kept=sets[0]
    examples=[]
    for target in removed:
        references=nearest(points,np.array([target]),kept,3)[0][0]
        if all(is_clear(points,reference,target,.07) for reference in references) and \
                all(np.linalg.norm(points[target]-points[other])>.45 for other,_ in examples):
            examples.append((target,references))
    return levels,examples[:2]

def draw_partitions(picture):
    points,parts,_,cell,*_=partitions
    for ids,(left,bottom,right,top) in parts:
        corner=picture.place([left,top])[0]
        picture.axis.add_patch(Rectangle(corner,(right-left)*picture.size,(top-bottom)*picture.size,facecolor='none',
            edgecolor='0.6',linewidth=.5,zorder=1))
    picture.dots(points,s=3.2,color='0.3',zorder=2)
    left,bottom,right,top=cell
    picture.axis.add_patch(Rectangle(picture.place([left,top])[0],(right-left)*picture.size,(top-bottom)*picture.size,
        facecolor='none',edgecolor=removed_color,linewidth=1.3,zorder=3))

def draw_order(picture):
    # 数字是层，箭头从参考点指向被预测的点
    *_,points,levels,examples=partitions
    for point,level in zip(points,levels):
        number_dot(picture,point,level,level_colors[level-1])
    for target,references in examples:
        for reference in references:
            picture.arrow(points[reference],points[target],.6,3.4,(5,5.2))
    picture.axis.add_patch(Rectangle((picture.left,picture.top),picture.size,picture.size,facecolor='none',
        edgecolor=removed_color,linewidth=1.3,zorder=5))

def draw_slices(picture):
    # 每个方块是一个slice，横着是月份，竖着是深度，数字是层
    place=lambda month,depth:np.array([.17+month*.185,.86-depth*.29])
    for month in range(5):
        for depth in range(3):
            level=3 if month%2 else 2 if depth%2 else 1
            number_dot(picture,place(month,depth),level,level_colors[level-1],'s')
            for step in(-1,1):
                source=(month+step,depth) if level==3 else (month,depth+step)
                if level>1:
                    picture.arrow(place(*source),place(month,depth),.6,3.4,(4.7,4.9))
    for text,position,angle in(('month',[.54,.07],0),('depth',[.045,.57],90)):
        picture.axis.text(*picture.place(position)[0],text,ha='center',va='center',rotation=angle,fontsize=8)

def draw_stages(picture):
    # 误差界是0.05：(14.70-14.62)/0.1四舍五入是1，它的Rice编码（k=2）是010，和正文第2节、第6节的例子相同
    write=lambda x,y,text,align='center',**style:picture.axis.text(*picture.place([x,y])[0],text,ha=align,va='center',
        fontsize=8,**style)
    heights=(.785,.525,.265)
    for y,name in zip(heights,('Prediction','Quantization','Lossless encoding')):
        corner=picture.place([.12,y+.06])[0]
        picture.axis.add_patch(FancyBboxPatch(corner,.76*picture.size,.12*picture.size,
            boxstyle='round,pad=0,rounding_size=4',facecolor='#DCEAF4',edgecolor=kept_color,linewidth=.6))
        write(.5,y,name)
    write(.5,.94,'value 14.70')
    write(.5,.06,'bits 010')
    for x,start,end in((.5,.9,.85),(.3,.725,.59),(.3,.465,.33),(.5,.205,.105)):
        picture.arrow([x,start],[x,end],.8,4,(0,0))
    write(.38,.655,'error 0.08','left')
    write(.38,.395,'integer 1','left')

steps=(('1. Split the points',draw_partitions,'Cuts at the median give\npartitions of equal size,\ncompressed on their own.'),
    ('2. Order each partition',draw_order,'Points are predicted from\nlower numbers nearby, equal\nnumbers in parallel.'),
    ('3. Connect the slices',draw_slices,'A slice is also predicted\nfrom similar slices with\nlower numbers.'),
    ('4. Compress',draw_stages,'One block of threads runs\nall stages for a partition\nof a slice.'))
partitions=make_partitions()

def plot_workflow(path):
    spec=PaperFigureSpec.text()
    gap=26
    size=(spec.size_in[0]*72-7-gap*(len(steps)-1))/len(steps)
    figure,axis,width=make_drawing(spec,size+46)
    for index,(title,draw,explanation) in enumerate(steps):
        left,top=.5+index*(size+gap),13
        axis.text(left,top-7,title,ha='left',va='center',fontsize=8,fontweight='bold')
        draw(picture_c(axis,left,top,size))
        axis.text(left,top+size+3,explanation,ha='left',va='top',fontsize=8,linespacing=1.12)
        if index==0:
            # 从框出的partition连到第2步
            cell=partitions[3]
            draw_arrow(axis,(left+size+1,top+(1-(cell[1]+cell[3])/2)*size),(left+size+gap-1,top+size/2),1.3,5,(0,0),
                removed_color)
        elif index+1<len(steps):
            draw_arrow(axis,(left+size+4,top+size/2),(left+size+gap-4,top+size/2),1.1,5,(0,0))
    save_paper_png(figure,path,spec)
    plt.close(figure)

if __name__=='__main__':
    output=Path(sys.argv[1])
    plot_workflow(output/'workflow.png')
    plot_independent_sets(output/'independent_sets.png')
    plot_slice_dag(output/'slice_dag.png')
