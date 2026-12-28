# 各GPU压缩器的压缩比和速度放在一起，每条线是三个误差界，用法：plot_ratio_speed.py <输出目录>
# 左边是7个小数据集：各field的几何平均，压缩比按UNSZ的PSNR算，取自analyze.py写出的summary.csv
# 右边是Ocean-large：总数据量除以总大小、总时间，同一个误差界。每个压缩器只算不超界、不全是0的field
import csv,json,math,sys
from collections import defaultdict
from pathlib import Path

project_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from paperfig import (PaperFigureSpec,add_shared_xlabel,apply_paper_style,layout_panel_row,legend_above,
    legend_spacing_kwargs,save_paper_png,style_plot_axis)

result_dir=project_root/'results/gpu_baselines'
bounds=('0.01','0.001','0.0001')
sides=('compression','decompression')
names={'cusz':'cuSZ','cuszp':'cuSZp','fz_gpu':'FZ-GPU','pfpl':'PFPL','szgpu':'FSZ'}
styles={'UNSZ':('#0072B2','o'),'cuSZ':('#009E73','^'),'cuSZp':('#CC79A7','v'),'FZ-GPU':('#56B4E9','P'),
    'PFPL':('#D55E00','s'),'FSZ':('#E69F00','D')}
mean=lambda values:math.exp(sum(map(math.log,values))/len(values))
# points[子图][压缩器][误差界]=压缩比、压缩速度、解压速度
points=(defaultdict(dict),defaultdict(dict))

samples=defaultdict(list)
for row in csv.DictReader(open(result_dir/'summary.csv')):
    if row['bound'] in bounds:
        samples['UNSZ',row['bound']].append([float(row[key]) for key in
            ('unsz_ratio',*(f'unsz_{side}_GBps' for side in sides))])
        for codec,name in names.items():
            if row[codec]:
                samples[name,row['bound']].append([float(row['unsz_ratio'])/float(row[codec]),
                    *(float(row[f'{codec}_{side}_GBps']) for side in sides)])
for (name,bound),rows in samples.items():
    points[0][name][bound]=[mean(values) for values in zip(*rows)]

ranges=json.loads((project_root/'benchmarks/umc_field_parallel/field_ranges.json').read_text())
totals=defaultdict(lambda:[0,0,0,0])
# 和白色按比例混合
def lighten(color,share=.55):
    return [channel*(1-share)+share for channel in to_rgb(color)]
def add(key,*values):
    totals[key]=[total+value for total,value in zip(totals[key],values)]
for line in open(result_dir/'ocean_large_unsz.jsonl'):
    result=json.loads(line)
    field,_,bound=result['key'].split('|')
    if ranges[field]>0:
        row=result['compress']
        add(('UNSZ',bound),float(row['values'])*4,float(row['compressed_bytes']),float(row['codec_time']),
            float(result['decompress']['codec_time']))
for line in open(result_dir/'ocean_large_baselines.jsonl'):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    if usage!='sorted' or codec not in names or ranges[field]==0:
        continue
    for bound in bounds:
        row=result['rows'].get(bound)
        if row and float(row.get('valid_max_error_over_eb',row['max_error_over_eb']))<=1.01:
            size=float(row['values'])*4
            # 重排数据来回的时间，和plot_end_to_end.py相同，两个方向各算一半
            rearrange_time=(.0088 if size>4e9 else .0104)*size/2e9
            add((names[codec],bound),size,float(row['compressed_bytes']),
                *(float(row[side+'_time'])+rearrange_time for side in sides))
for (name,bound),(size,compressed_size,*times) in totals.items():
    points[1][name][bound]=[size/compressed_size,*(size/time/1e9 for time in times)]

apply_paper_style()
# 每个子图是一组数据，压缩用深色实线，解压用同一颜色的浅色虚线
spec=PaperFigureSpec.column()
figure,axes=plt.subplots(1,2,figsize=spec.size_in,dpi=spec.dpi)
for index,axis in enumerate(axes):
    for name,(color,marker) in styles.items():
        for side in(1,0):
            line=[points[index][name][bound] for bound in bounds if bound in points[index][name]]
            print('ab'[index],name,sides[side],[(round(point[0],1),round(point[1+side],1)) for point in line])
            axis.plot([point[0] for point in line],[point[1+side] for point in line],marker=marker,markersize=3,
                color=lighten(color) if side else color,linewidth=.8,linestyle='--' if side else '-',
                label=None if side else name)
    axis.set_xscale('log')
    axis.set_xlim(2,1500)
    axis.set_xticks([10,100,1000])
    axis.minorticks_off()
    axis.set_ylim(0,170)
    axis.set_yticks([0,50,100,150])
    if index:
        axis.set_yticklabels([])
    axis.set_xlabel(('(a) smaller datasets','(b) Ocean-large')[index])
    axis.set_axisbelow(True)
    axis.grid(True,linestyle='--',linewidth=.45,alpha=.35)
    style_plot_axis(axis)
axes[0].set_ylabel('Throughput (GB/s)')
layout_panel_row(figure,axes,[2**.5]*2)
handles,labels=axes[0].get_legend_handles_labels()
legend=legend_above(list(axes),handles,labels,ncol=6,center='figure',**legend_spacing_kwargs(9,column_gap_pt=4))
directions=[plt.Line2D([],[],color=color,linewidth=.8,linestyle=style,marker='o',markersize=3)
    for color,style in(('black','-'),(lighten('black'),'--'))]
legend_above(list(axes),directions,sides,ncol=2,center='figure',above=legend,**legend_spacing_kwargs(14))
add_shared_xlabel(figure,list(axes),'Compression ratio')
save_paper_png(figure,Path(sys.argv[1])/'ratio_speed.png',spec)
plt.close(figure)
