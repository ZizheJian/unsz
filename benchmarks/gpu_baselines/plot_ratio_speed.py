# 各GPU压缩器的压缩比和速度放在一起，每条线连着三个误差界，用法：plot_ratio_speed.py <输出目录>
# 对手有两种版本：深色是点先按空间位置排好（算上重排数据的时间），浅色是点保持原始顺序
# 左边是7个小数据集：各field的几何平均，压缩比按UNSZ的PSNR算，
# 取自analyze.py写出的summary.csv（排好）和summary_original.csv（原始顺序，--order file）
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
colors={'UNSZ':'#0072B2','cuSZ':'#009E73','cuSZp':'#CC79A7','FZ-GPU':'#56B4E9','PFPL':'#D55E00','FSZ':'#E69F00'}
# 两种版本在ocean_large_baselines.jsonl里的名字，和小数据集的汇总文件
summaries={'sorted':'summary.csv','original':'summary_original.csv'}
# 和白色按比例混合
def lighten(color,share=.6):
    return [channel*(1-share)+share for channel in to_rgb(color)]
mean=lambda values:math.exp(sum(map(math.log,values))/len(values))
# points[子图][压缩器,版本][误差界]=压缩比、压缩速度、解压速度。UNSZ只有sorted
points=(defaultdict(dict),defaultdict(dict))

for usage,summary in summaries.items():
    samples=defaultdict(list)
    for row in csv.DictReader(open(result_dir/summary)):
        if row['bound'] not in bounds:
            continue
        if usage=='sorted':
            samples['UNSZ',row['bound']].append([float(row[key]) for key in
                ('unsz_ratio',*(f'unsz_{side}_GBps' for side in sides))])
        for codec,name in names.items():
            if row[codec]:
                samples[name,row['bound']].append([float(row['unsz_ratio'])/float(row[codec]),
                    *(float(row[f'{codec}_{side}_GBps']) for side in sides)])
    for (name,bound),rows in samples.items():
        points[0][name,usage][bound]=[mean(values) for values in zip(*rows)]

ranges=json.loads((project_root/'benchmarks/umc_field_parallel/field_ranges.json').read_text())
totals=defaultdict(lambda:[0,0,0,0])
def add(key,*values):
    totals[key]=[total+value for total,value in zip(totals[key],values)]
for line in open(result_dir/'ocean_large_unsz.jsonl'):
    result=json.loads(line)
    field,_,bound=result['key'].split('|')
    if ranges[field]>0:
        row=result['compress']
        add(('UNSZ','sorted',bound),float(row['values'])*4,float(row['compressed_bytes']),float(row['codec_time']),
            float(result['decompress']['codec_time']))
for line in open(result_dir/'ocean_large_baselines.jsonl'):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    if usage not in summaries or codec not in names or ranges[field]==0:
        continue
    for bound in bounds:
        row=result['rows'].get(bound)
        if row and float(row.get('valid_max_error_over_eb',row['max_error_over_eb']))<=1.01:
            size=float(row['values'])*4
            # 重排数据来回的时间，和plot_end_to_end.py相同，两个方向各算一半
            rearrange_time=(.0088 if size>4e9 else .0104)*size/2e9 if usage=='sorted' else 0
            add((names[codec],usage,bound),size,float(row['compressed_bytes']),
                *(float(row[side+'_time'])+rearrange_time for side in sides))
for (name,usage,bound),(size,compressed_size,*times) in totals.items():
    points[1][name,usage][bound]=[size/compressed_size,*(size/time/1e9 for time in times)]

# 每个子图是一组数据，压缩用实线，解压用点线
line_styles=('-',(0,(1.2,1)))
apply_paper_style()
spec=PaperFigureSpec.column()
figure,axes=plt.subplots(1,2,figsize=spec.size_in,dpi=spec.dpi)
for index,axis in enumerate(axes):
    for name,color in colors.items():
        for usage,share in(('original',.6),('sorted',0)):
            rows=[points[index][name,usage][bound] for bound in bounds if bound in points[index][name,usage]]
            print('ab'[index],name,usage,[[round(value,1) for value in row] for row in rows])
            for side in(1,0):
                axis.plot([row[0] for row in rows],[row[1+side] for row in rows],color=lighten(color,share),linewidth=1.1,
                    linestyle=line_styles[side],label=name if usage=='sorted' and not side else None)
    axis.set_xscale('log')
    axis.set_xlim(.8,1500)
    axis.set_xticks([1,10,100,1000])
    axis.set_yscale('log')
    axis.set_ylim(15,650)
    axis.set_yticks([30,100,300])
    axis.set_yticklabels([] if index else ['30','100','300'])
    axis.minorticks_off()
    axis.set_xlabel(('(a) smaller datasets','(b) Ocean-large')[index])
    axis.set_axisbelow(True)
    axis.grid(True,linestyle='--',linewidth=.45,alpha=.35)
    style_plot_axis(axis)
axes[0].set_ylabel('Throughput (GB/s)')
layout_panel_row(figure,axes,[2**.5]*2)
handles,labels=axes[0].get_legend_handles_labels()
legend=legend_above(list(axes),handles,labels,ncol=6,center='figure',**legend_spacing_kwargs(9,column_gap_pt=4))
examples=[plt.Line2D([],[],color=color,linewidth=.9,linestyle=style) for color,style in
    (('black',line_styles[0]),('black',line_styles[1]),(lighten('black'),'-'))]
legend_above(list(axes),examples,(*sides,'original order'),ncol=3,center='figure',above=legend,**legend_spacing_kwargs(14))
add_shared_xlabel(figure,list(axes),'Compression ratio')
save_paper_png(figure,Path(sys.argv[1])/'ratio_speed.png',spec)
plt.close(figure)
