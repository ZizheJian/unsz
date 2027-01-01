# 把Ocean-large从一处传到另一处的总时间，按步骤堆成柱子，用法：plot_end_to_end.py <输出目录>
# 1块GPU和4块GPU的时间都是实测的，4块时取最慢的一块。不压缩要20分钟，写在图的说明里，不画。PFPL有两种版本：点保持原始顺序，和点先按空间位置排好
import json,sys
from collections import defaultdict
from pathlib import Path
from launch import read_stage_times

project_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
from paperfig import (PaperFigureSpec,apply_paper_style,layout_panel_row,legend_above,legend_spacing_kwargs,
    save_paper_png,style_plot_axis)

output_dir=Path(sys.argv[1])
result_dir=project_root/'results/gpu_baselines'
# 和analyze_ocean_large.py相同：线路、写出、读入的速度（GB/s），算排序顺序的时间（秒）
bandwidth,write_speed,read_speed=.536,5.7,5.1
order_time=.0044
bounds=('0.01','0.001','0.0001')
stages=('preprocessing','compression','writing','transfer','reading','decompression')
colors=('#999999','#D55E00','#F0E442','#56B4E9','#009E73','#0072B2')

pfpl_names={'original':'PFPL,\noriginal','sorted':'PFPL,\nsorted'}
# times[GPU块数][压缩器,误差界]={步骤:时间}，sizes[压缩器,误差界]是文件大小（GB）
times={1:read_stage_times([result_dir/'ocean_large_unsz.jsonl',result_dir/'ocean_large_baselines.jsonl'],bounds),
    4:read_stage_times([result_dir/'ocean_large_four_gpus.jsonl'],bounds)}
sizes=defaultdict(float)
for name in('ocean_large_unsz','ocean_large_baselines'):
    for line in open(result_dir/f'{name}.jsonl'):
        result=json.loads(line)
        _,codec,usage=result['key'].split('|')
        if codec=='unsz':
            sizes['UNSZ',usage]+=float(result['compress']['compressed_bytes'])/1e9
        elif codec=='pfpl':
            for bound in bounds:
                sizes[usage,bound]+=float(result['rows'][bound]['compressed_bytes'])/1e9

def stage_times(name,bound,gpu_num):
    size=sizes[name,bound]
    time=dict(times[gpu_num][name,bound])
    if name=='sorted':
        time['preprocessing']+=2*order_time
    return {**time,'writing':size/write_speed,'transfer':size/bandwidth,'reading':size/read_speed}

apply_paper_style()
# 一个子图是一种GPU块数，里面每个压缩器有三根柱子，依次是三个误差界
spec=PaperFigureSpec.column()
names={**pfpl_names,'UNSZ':'UNSZ'}
bars=[(name,bound) for name in names for bound in bounds]
positions=[group*3.5+bar for group in range(3) for bar in range(3)]
top=290
figure,axes=plt.subplots(1,2,figsize=spec.size_in,dpi=spec.dpi)
for index,(axis,gpu_num) in enumerate(zip(axes,(1,4))):
    for x,(name,bound) in zip(positions,bars):
        bottom=0
        for stage,color in zip(stages,colors):
            value=stage_times(name,bound,gpu_num)[stage]
            axis.bar(x,value,bottom=bottom,color=color,width=.78,linewidth=0,label=stage.capitalize() if x==0 else None)
            bottom+=value
        axis.text(x,bottom+top*.015,f'{bottom:.0f}',ha='center',va='bottom')
        print(gpu_num,name,bound,round(bottom,1),{k:round(v,2) for k,v in stage_times(name,bound,gpu_num).items()})
    axis.set_ylim(0,top)
    axis.set_xlim(positions[0]-.65,positions[-1]+.65)
    axis.set_xticks(positions[1::3])
    axis.set_xticklabels(names.values())
    axis.set_yticks(range(0,top,50))
    axis.set_xlabel(f'({chr(97+index)}) {gpu_num} GPU'+'s'*(gpu_num>1)+' per site')
    axis.set_axisbelow(True)
    axis.grid(True,axis='y',linestyle='--',linewidth=.45,alpha=.35)
axes[0].set_ylabel('Time (s)')
axes[1].set_yticklabels([])
for axis in axes:
    style_plot_axis(axis)
layout_panel_row(figure,axes,[2**.5]*2)
handles,labels=axes[0].get_legend_handles_labels()
legend_above(list(axes),handles,labels,ncol=3,**legend_spacing_kwargs(9))
save_paper_png(figure,output_dir/'end_to_end.png',spec)
plt.close(figure)
