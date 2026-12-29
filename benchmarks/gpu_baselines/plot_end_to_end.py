# 把Ocean-large从一处传到另一处的总时间，按步骤堆成柱子，用法：plot_end_to_end.py <输出目录>
# 不压缩要20分钟，写在图的说明里，不画。PFPL有两种版本：点保持原始顺序，和点先按空间位置排好
import json,sys
from pathlib import Path

project_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
from paperfig import (PaperFigureSpec,apply_paper_style,layout_panel_row,legend_above,legend_spacing_kwargs,
    save_paper_png,style_plot_axis)

output_dir=Path(sys.argv[1])
result_dir=project_root/'results/gpu_baselines'
# 和analyze_ocean_large.py相同：线路、写出、读入的速度（GB/s），对手重排数据来回的时间（秒每GB），算排序顺序的时间（秒）
bandwidth,write_speed,read_speed=.536,5.7,5.1
sort_time,sort_transpose_time,order_time=.0104,.0088,.0044
bounds=('0.01','0.001','0.0001')
stages=('preprocessing','compression','writing','transfer','reading','decompression')
colors=('#999999','#D55E00','#F0E442','#56B4E9','#009E73','#0072B2')

# times[压缩器][误差界]=六个步骤在一块GPU上的时间，sizes是文件大小（GB）
pfpl_names={'original':'PFPL,\noriginal','sorted':'PFPL,\nsorted'}
times={name:{bound:dict.fromkeys(stages,0) for bound in bounds} for name in(*pfpl_names.values(),'UNSZ')}
sizes={name:dict.fromkeys(bounds,0) for name in times}
for line in open(result_dir/'ocean_large_unsz.jsonl'):
    result=json.loads(line)
    bound=result['key'].split('|')[-1]
    time=times['UNSZ'][bound]
    for side,name in(('compress','compression'),('decompress','decompression')):
        time[name]+=float(result[side]['codec_time'])
        time['preprocessing']+=float(result[side]['preprocessing_time'])
    sizes['UNSZ'][bound]+=float(result['compress']['compressed_bytes'])/1e9
for line in open(result_dir/'ocean_large_baselines.jsonl'):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    if codec!='pfpl' or usage not in pfpl_names:
        continue
    name=pfpl_names[usage]
    for bound in bounds:
        row=result['rows'][bound]
        rearrange_time=(sort_transpose_time if float(row['values'])>1e9 else sort_time)*float(row['values'])*4/1e9
        for stage in('compression','decompression'):
            times[name][bound][stage]+=float(row[stage+'_time'])+(rearrange_time/2 if usage=='sorted' else 0)
        sizes[name][bound]+=float(row['compressed_bytes'])/1e9
for bound in bounds:
    times[pfpl_names['sorted']][bound]['preprocessing']=2*order_time

def stage_times(name,bound,gpu_num):
    size=sizes[name][bound]
    time={stage:value/gpu_num for stage,value in times[name][bound].items()}
    return {**time,'writing':size/write_speed,'transfer':size/bandwidth,'reading':size/read_speed}

apply_paper_style()
# 一个子图是一种GPU块数，里面每个压缩器有三根柱子，依次是三个误差界
spec=PaperFigureSpec.column()
bars=[(name,bound) for name in times for bound in bounds]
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
    axis.set_xticklabels(times)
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
