# GPU实验的两张率失真图，用法：plot_rd.py <输出目录>
#   rd_datasets.png：每个数据集一个子图。只画全部field都不超界的点
#   rd_beyond_bound.png：Ocean-large的几个field，超界的点画叉
import json,math,sys
from collections import defaultdict
from pathlib import Path

project_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
from paperfig import (PaperFigureSpec,add_shared_xlabel,apply_paper_style,layout_panel_grid,layout_panel_row,
    legend_above,legend_spacing_kwargs,save_paper_png,style_plot_axis)

output_dir=Path(sys.argv[1])
# 数据集那张图里，每个子图把UNSZ最左边的几个点放到左边框外面，读者仍看得到连过去的线。没写的是0个
left_outside_nums={'LES':1,'TAPS':1,'Haiyan':1,'Ocean':1,'Tpost20':1,'E3SM':1,'Katrina':1}
output_dir.mkdir(parents=True,exist_ok=True)
result_dir=project_root/'results/gpu_baselines'
names={'pfpl':'PFPL','cusz':'cuSZ','cuszp':'cuSZp','szgpu':'SZ-GPU','fz_gpu':'FZ-GPU'}
styles={'UNSZ':('#0072B2','o'),'PFPL':('#D55E00','s'),'cuSZ':('#009E73','^'),'cuSZp':('#CC79A7','v'),
    'SZ-GPU':('#E69F00','D'),'FZ-GPU':('#56B4E9','P'),'UMC':('#7F3FBF','h'),'PT':('#8B4513','*'),'QoZ':('#000000','>'),
    'SZ3':('#777777','<')}
panels={'LES':'LES','TAPS':'TAPS','Haiyan-depth':'Haiyan','Haiyan-zeta':'Haiyan','Ocean':'Ocean','Tpost20':'Tpost20',
    'E3SM-Mass':'E3SM','E3SM-AODDUST':'E3SM','Katrina':'Katrina'}

# results[子图][压缩器][误差界][field]=(字节数,总点数,有效点数,归一化平方误差,最大误差是误差界的几倍)
results=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))

def add(panel,codec,bound,field,row,value_range):
    # 压缩器不知道哪些是缺失值，检查误差界时只看有效值
    error=float(row.get('valid_max_error_over_eb',row['max_error_over_eb']))
    entry=(int(float(row['compressed_bytes'])),int(float(row['values'])),int(float(row['valid_values'])),
        float(row['valid_squared_error'])/value_range**2 if value_range>0 else 0,error)
    fields=results[panel][codec][bound]
    # 同一个压缩器有几种设置时，取不超界的里面最小的
    old=fields.get(field)
    if old is None or (error>1.01,entry[0])<(old[4]>1.01,old[0]):
        fields[field]=entry

for line in open(result_dir/'unsz.jsonl'):
    result=json.loads(line)
    dataset,field,_,bound=result['key'].split('|')
    row=result['compress']
    add(panels[dataset],'UNSZ',float(bound),dataset+field,row,row['field_max']-row['field_min'])
for line in open(result_dir/'baselines.jsonl'):
    result=json.loads(line)
    dataset,field,codec=result['key'].split('|')[:3]
    if codec in names:
        for bound,row in (result.get('rows') or {}).items():
            add(panels[dataset],names[codec],float(bound),dataset+field,row,float(row['range']))
for line in open(result_dir/'ocean_large_unsz.jsonl'):
    result=json.loads(line)
    field,_,bound=result['key'].split('|')
    row=result['compress']
    add('Ocean-large','UNSZ',float(bound),field,row,float(row['field_max'])-float(row['field_min']))
ranges=json.loads((project_root/'benchmarks/umc_field_parallel/field_ranges.json').read_text())
for line in open(result_dir/'ocean_large_baselines.jsonl'):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    if usage=='sorted':
        for bound in('0.01','0.001','0.0001'):
            row=result['rows'].get(bound)
            if ranges[field]==0:
                # 全是0的field，有的压缩器不能运行，都当作0字节、没有误差
                sample=next(iter(results['Ocean-large']['UNSZ'].values()))[field]
                results['Ocean-large'][names[codec]][float(bound)][field]=(0,sample[1],sample[2],0,0)
            elif row:
                add('Ocean-large',names[codec],float(bound),field,row,float(row['range']))
pt_path=project_root/'results/pt_ocean_large.txt'
if pt_path.exists():
    for line in open(pt_path):
        if line.startswith('PT RESULT'):
            row=dict(item.split('=',1) for item in line.split()[2:])
            add('Ocean-large','PT',float(row['requested']),row['field'],row,ranges[row['field']])
# CPU上的结果只有整个数据集的汇总
summaries={}
for name,directory in(('SZ3','sz3/4_fields_32_partitions_morton'),('QoZ','qoz/4_fields_32_partitions_morton'),
        ('UMC','umc/128_field_workers')):
    for bound in('0.01','0.001','0.0001'):
        path=project_root/f'results/ocean_large_per_field_rd_128/{directory}/rel_{bound}/summary.json'
        if path.exists():
            summary=json.loads(path.read_text())
            summaries.setdefault(name,[]).append((summary['br'],summary['normalized_psnr']))

def dataset_point(fields):
    values=list(fields.values())
    error=sum(value[3] for value in values)
    if error<=0:
        return None
    return 8*sum(value[0] for value in values)/sum(value[1] for value in values), \
        -10*math.log10(error/sum(value[2] for value in values))

def draw_axis(axis,title,y_limits):
    axis.set_xscale('log')
    axis.set_ylim(*y_limits)
    axis.set_xlabel(title)
    axis.set_axisbelow(True)
    axis.grid(True,linestyle='--',linewidth=.45,alpha=.35)

def set_log_ticks(axis,low,high):
    exponents=range(math.ceil(math.log10(low)-1e-9),math.floor(math.log10(high)+1e-9)+1)
    axis.set_xlim(low,high)
    axis.set_xticks([10.0**exponent for exponent in exponents])
    axis.minorticks_off()
    # 离边框很近的刻度标签往里对齐，不伸到旁边的子图里
    for exponent,label in zip(exponents,axis.get_xticklabels()):
        position=(exponent-math.log10(low))/math.log10(high/low)
        label.set_horizontalalignment('left' if position<.07 else 'right' if position>.93 else 'center')

order=('LES','TAPS','Haiyan','Ocean','Tpost20','E3SM','Katrina','Ocean-large')
apply_paper_style()
spec=PaperFigureSpec.text()
figure,axes=plt.subplots(2,4,figsize=spec.size_in,dpi=spec.dpi)
handles={}
all_psnrs=[]
for index,(axis,panel) in enumerate(zip(axes.flat,order)):
    field_num=len(next(iter(results[panel]['UNSZ'].values())))
    rates=[]
    for name,(color,marker) in styles.items():
        points=[]
        for bound,fields in results[panel].get(name,{}).items():
            if len(fields)==field_num and all(value[4]<=1.01 or value[4]!=value[4] for value in fields.values()):
                point=dataset_point(fields)
                if point:
                    points.append(point)
        if panel=='Ocean-large':
            points+=summaries.get(name,[])
        points.sort()
        if points:
            rates+=[point[0] for point in points[left_outside_nums.get(panel,0) if name=='UNSZ' else 0:]]
            all_psnrs+=[point[1] for point in points]
            handles[name],=axis.plot(*zip(*points),color=color,marker=marker,markersize=2.6,linewidth=.8,label=name)
    draw_axis(axis,f'({chr(97+index)}) {panel}',(0,1))
    set_log_ticks(axis,min(rates)/1.4,max(rates)*1.4)
    print(panel,field_num,'fields:',', '.join(line.get_label() for line in axis.get_lines()))
# 所有子图用同一个纵轴范围，每个点都在图里
y_low,y_high=min(all_psnrs)-4,max(all_psnrs)+4
print(f'PSNR {min(all_psnrs):.1f} to {max(all_psnrs):.1f}')
for axis in axes.flat:
    axis.set_ylim(y_low,y_high)
    axis.set_yticks([psnr for psnr in range(0,200,20) if y_low<=psnr<=y_high])
for axis in axes[:,1:].flat:
    axis.set_yticklabels([])
for axis in axes.flat:
    style_plot_axis(axis)
layout_panel_grid(figure,axes,[2**.5]*4,row_content_gap_pt=5,shared_ylabel='PSNR (dB)')
legend_above(list(axes[0]),[handles[name] for name in styles if name in handles],
    [name for name in styles if name in handles],ncol=10,**legend_spacing_kwargs(12))
add_shared_xlabel(figure,list(axes[1]),'Bit rate (bits per value)')
save_paper_png(figure,output_dir/'rd_datasets.png',spec)
plt.close(figure)

examples=(('timeMonthly_avg_activeTracers_temperature','temperature'),('timeMonthly_avg_velocityZonal','velocityZonal'),
    ('timeMonthly_avg_vertVelocityTop','vertVelocityTop'),('timeMonthly_avg_layerThickness','layerThickness'))
figure,axes=plt.subplots(1,4,figsize=spec.size_in,dpi=spec.dpi)
handles={}
for index,(axis,(field,title)) in enumerate(zip(axes,examples)):
    rates=[]
    for name,(color,marker) in styles.items():
        points=[]
        for bound,fields in results['Ocean-large'].get(name,{}).items():
            if field in fields:
                point=dataset_point({field:fields[field]})
                if point:
                    points.append((*point,fields[field][4]<=1.01))
        points.sort()
        if not points:
            continue
        rates+=[point[0] for point in points]
        handles[name],=axis.plot([point[0] for point in points],[point[1] for point in points],color=color,linewidth=.8,
            marker=marker,markersize=2.6,markevery=[i for i,point in enumerate(points) if point[2]],label=name)
        beyond=[point for point in points if not point[2]]
        axis.plot([point[0] for point in beyond],[point[1] for point in beyond],color=color,linestyle='none',marker='x',
            markersize=3.6,markeredgewidth=.9)
        print(title,name,' '.join(f"{point[1]:.0f}{'' if point[2] else 'x'}" for point in points))
    draw_axis(axis,f'({chr(97+index)}) {title}',(min(-20,axis.get_ylim()[0]),110))
    set_log_ticks(axis,min(rates)/1.4,max(rates)*1.4)
for axis in axes:
    style_plot_axis(axis)
axes[0].set_ylabel('PSNR (dB)')
layout_panel_row(figure,axes,[2**.5]*4)
legend_above(list(axes),[handles[name] for name in styles if name in handles],
    [name for name in styles if name in handles],ncol=8,**legend_spacing_kwargs(12))
add_shared_xlabel(figure,list(axes),'Bit rate (bits per value)')
save_paper_png(figure,output_dir/'rd_beyond_bound.png',spec)
plt.close(figure)
