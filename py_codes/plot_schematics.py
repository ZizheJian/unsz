# 画论文里的示意图，用法：plot_schematics.py <输出目录>
# 独立集的一步用真的算法在随机的二维点上算；跨slice DAG画5个月、5个深度
import sys
from pathlib import Path

project_root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch,Rectangle
from paperfig import PaperFigureSpec,apply_paper_style,layout_panel_row,save_paper_png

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

def draw_arrow(axis,source,target,width,head,gap):
    # gap是箭头两端离点中心的距离（pt）
    axis.add_patch(FancyArrowPatch(source,target,arrowstyle=f'-|>,head_width={head*.5},head_length={head}',
        mutation_scale=1,color='0.35',linewidth=width,shrinkA=gap[0],shrinkB=gap[1],zorder=1))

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

def plot_independent_sets(path,style):
    # 点互相隔开一点，图上才看得清
    generator=np.random.default_rng(5)
    points=[]
    while len(points)<46:
        point=generator.random(2)*.92+.04
        if all(np.linalg.norm(point-other)>.085 for other in points):
            points.append(point)
    points=np.array(points)
    everything=np.arange(len(points))
    neighbors,distances=nearest(points,everything,everything,3)
    edges={tuple(sorted((int(a),int(b)))) for a in everything for b in neighbors[a]}
    adjacent=[set() for _ in points]
    for a,b in edges:
        adjacent[a].add(b)
        adjacent[b].add(a)
    # 离最近点越近的越先取，取了一个点，它的邻居就都留下
    removed,blocked=set(),set()
    for point in np.argsort(distances[:,0]):
        if point not in blocked:
            removed.add(int(point))
            blocked|=adjacent[point]
    removed=np.array(sorted(removed))
    kept=np.array([point for point in everything if point not in set(removed)])
    references,_=nearest(points,removed,kept,10)
    # 挑两个离中心近、互相隔得开的点画出它们的参考点
    order=np.argsort(np.linalg.norm(points[removed]-[.33,.4],axis=1))
    first=order[0]
    second=np.argmin(np.linalg.norm(points[removed]-[.72,.66],axis=1))
    spec,figure,axes,ratios=make_panels(3,1)
    for axis in axes:
        axis.set_xlim(0,1)
        axis.set_ylim(0,1)
    size=9
    for panel,axis in enumerate(axes[:2]):
        for a,b in edges:
            axis.plot(*points[[a,b]].T,color=line_color,linewidth=.5,zorder=1)
    axes[0].scatter(*points.T,s=size,color='0.25',linewidths=0,zorder=2)
    axes[1].scatter(*points[kept].T,s=size,color=kept_color,linewidths=0,zorder=2)
    axes[1].scatter(*points[removed].T,s=size*1.6,color=removed_color,marker='D',linewidths=0,zorder=3)
    axes[2].scatter(*points[kept].T,s=size,color=kept_color,linewidths=0,zorder=2)
    shown=[first,second]
    if style==1:
        others=[index for index in range(len(removed)) if index not in shown]
        axes[2].scatter(*points[removed[others]].T,s=size*1.6,color=removed_color,alpha=.3,marker='D',linewidths=0,zorder=2)
    for index in shown:
        target=points[removed[index]]
        for reference in references[index]:
            draw_arrow(axes[2],points[reference],target,.45,2.4,(1.5,2.8))
        axes[2].scatter(*target,s=size*2.2,color=removed_color,marker='D',linewidths=0,zorder=3)
    finish(figure,axes,ratios,['(a) neighbors','(b) removed set','(c) references'],path,spec)

def plot_slice_dag(path,style):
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
    captions=['(a) along time','(b) along depth','(c) stop']
    if style==1:
        captions=[f'month\n{caption}' for caption in captions]
        axes[0].set_ylabel('depth',labelpad=2)
    finish(figure,axes,ratios,captions,path,spec)

def make_drawing(width,height):
    # 一个没有坐标轴的画面，坐标就是pt，原点在左上角
    apply_paper_style()
    spec=PaperFigureSpec.column()
    figure=plt.figure(figsize=spec.size_in,dpi=spec.dpi)
    side=figure.get_figwidth()*72
    axis=figure.add_axes([(side-width)/2/side,.3,width/side,height/side])
    axis.set_xlim(0,width)
    axis.set_ylim(height,0)
    axis.axis('off')
    return spec,figure,axis

def draw_box(axis,left,top,width,height,text,face,edge):
    axis.add_patch(FancyBboxPatch((left+2,top+2),width-4,height-4,boxstyle='round,pad=0,rounding_size=3',
        facecolor=face,edgecolor=edge,linewidth=.6,zorder=2))
    axis.text(left+width/2,top+height/2,text,ha='center',va='center',fontsize=8,linespacing=1.05,zorder=3)

def plot_workflow(path,style):
    # 左边是输入，右边从上到下是三个阶段，箭头旁边写传下去的东西
    spec,figure,axis=make_drawing(246,166)
    data=dict(face='white',edge='0.55')
    stage=dict(face='#DCEBF5',edge=kept_color)
    draw_box(axis,0,0,68,34,'coordinates\nof all points',**data)
    draw_box(axis,0,52,68,86,'values of\nall slices\nof a field',**data)
    texts=('1. Preprocessing\npartitions, order of points, weights','2. Trial compression\nof small groups of points',
        '3. Compression kernel\npredict, quantize, encode')
    for top,text in zip((0,52,104),texts):
        draw_box(axis,88,top,158,34,text,**stage)
        draw_arrow(axis,(66.5,top+17),(89.5,top+17),.7,3.5,(0,0))
    for top,text in zip((34,86,138),('in-slice DAG and weights','both DAGs and weights','compressed file')):
        last=text=='compressed file'
        draw_arrow(axis,(112,top-1.5),(112,top+(17 if last else 19.5)),.7,3.5,(0,0))
        axis.text(118,top+9,text,ha='left',va='center',fontsize=8)
    save_paper_png(figure,path,spec)
    plt.close(figure)

def plot_timeline(path,style):
    # 上面每一格是一个block，前一个做完，GPU在原处换上下一个；下面放大其中一个。
    # 放大图里各步的宽度按六个field压缩时平均的占比：整理输入17%、标签6%、预测和量化33%、编码27%
    spec,figure,axis=make_drawing(246,84)
    def draw_bar(left,top,width,height,color):
        axis.add_patch(Rectangle((left,top),width,height,facecolor=color,edgecolor='0.35',linewidth=.5))
    lefts=(0,44,88)
    for left in lefts:
        draw_bar(left,12,44,13,'#DCEBF5')
        axis.text(left+22,18.5,'partition',ha='center',va='center',fontsize=8)
    axis.text(147,18.5,'. . .',ha='center',va='center',fontsize=8)
    for left in(162,204):
        draw_bar(left,12,42,13,'#E8E8E8')
        axis.text(left+21,18.5,'move',ha='center',va='center',fontsize=8)
    axis.text(0,5,'blocks that run one after another in the same place',ha='left',va='center',fontsize=8)
    for source,target in((44,0),(88,246)):
        axis.plot([source,target],[25,44],color='0.5',linewidth=.5,linestyle=(0,(2,2)))
    parts=(('load',17,'#E8E8E8'),('labels',7.5,'#F6D8C6'),('predict and quantize',33,'#BFD9EA'),('encode',27,'#FBE3B5'))
    whole=sum(share for _,share,_ in parts)
    left=0
    for name,share,color in parts:
        width=246*share/whole
        draw_bar(left,44,width,16,color)
        if name=='predict and quantize':
            # 先做的层点少，后做的层点多
            ratio,count=.64,9
            for level in range(1,count):
                position=left+width*(1-(1-ratio**level)/(1-ratio**count))
                axis.plot([position]*2,[44,60],color='0.35',linewidth=.4)
            axis.text(left+width/2,76,'level by level',ha='center',va='center',fontsize=8)
        axis.text(left+width/2,67,name,ha='center',va='center',fontsize=8)
        left+=width
    save_paper_png(figure,path,spec)
    plt.close(figure)

if __name__=='__main__':
    output=Path(sys.argv[1])
    plot_workflow(output/'workflow_1.png',1)
    plot_timeline(output/'timeline_1.png',1)
    for style in(1,2):
        plot_independent_sets(output/f'independent_sets_{style}.png',style)
        plot_slice_dag(output/f'slice_dag_{style}.png',style)
