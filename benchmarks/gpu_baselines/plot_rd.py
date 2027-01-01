# GPU实验的率失真图，用法：plot_rd.py <输出目录> [每行几个子图，默认6]
# 前8个子图各是一个数据集，只画全部field都不超界的点。后4个是Ocean-large的field，超界的点画叉。
# 每个对手对全部数据固定用一种设置，和analyze.py相同。压数组的对手有两种版本：
# 实线是点先按空间位置排好，浅色虚线是点保持原始顺序。压缩器多，所以只画线不画点
import json,math,sys
from collections import defaultdict
from pathlib import Path

project_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from paperfig import (PaperFigureSpec,add_shared_xlabel,apply_paper_style,layout_panel_grid,legend_above,
    legend_spacing_kwargs,save_paper_png,style_plot_axis)

output_dir=Path(sys.argv[1])
# 数据集那张图里，每个子图把UNSZ最左边的几个点放到左边框外面，读者仍看得到连过去的线。没写的是0个
left_outside_nums={'LES':1,'TAPS':1,'Haiyan':1,'Ocean':1,'Tpost20':1,'E3SM':1,'Katrina':1}
output_dir.mkdir(parents=True,exist_ok=True)
y_low=20
result_dir=project_root/'results/gpu_baselines'
column_num=int(sys.argv[2]) if len(sys.argv)>2 else 6
names={'pfpl':'PFPL','cusz':'cuSZ','cusz-hi':'cuSZ-Hi','cuszp':'cuSZp','szgpu':'FSZ','fz_gpu':'FZ-GPU'}
fixed_settings={'pfpl':('none','1d'),'szgpu':('none','1d'),'cuszp':('outlier','1d'),'fz_gpu':('none','2d'),
    'cusz':('lorenzo','2d'),'cusz-hi':('hicr','2d')}
# 图例的顺序：UNSZ，专门压非结构化数据的，压规则数组的，后者先CPU再GPU
colors={'UNSZ':'#0072B2','UMC':'#7F3FBF','PT':'#8B4513','Gong et al.':'#808000','SZ3':'#777777','QoZ':'#000000',
    'cuSZ':'#009E73','cuSZ-Hi':'#B2182B','cuSZp':'#CC79A7','FZ-GPU':'#56B4E9','PFPL':'#D55E00','FSZ':'#E69F00'}
# 有原始顺序版本的压缩器，在results里的名字后面加上original_suffix
original_suffix=', original'
original_order_names=('SZ3','QoZ','cuSZ','cuSZp','FZ-GPU','PFPL','FSZ')
# 和白色按比例混合
def lighten(color,share=.5):
    return [channel*(1-share)+share for channel in to_rgb(color)]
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
    dataset,field,codec,option,layout,order=result['key'].split('|')
    if codec=='cusz' and option=='hicr':
        codec='cusz-hi'
    if codec not in names or (order=='file' and names[codec] not in original_order_names):
        continue
    setting=fixed_settings[codec]
    # 只有一个slice，或者点保持原始顺序时，数组是一维的
    if order=='file' or dataset in('LES','TAPS','Haiyan-depth'):
        setting=(setting[0],'1d')
    if (option,layout)==setting:
        for bound,row in (result.get('rows') or {}).items():
            add(panels[dataset],names[codec]+original_suffix*(order=='file'),float(bound),dataset+field,row,
                float(row['range']))
cpu_names={'umc':'UMC','pt':'PT','gong':'Gong et al.','sz3':'SZ3','qoz':'QoZ'}
for file_name,suffix in(('small_cpu.jsonl',''),('small_cpu_original.jsonl',original_suffix)):
    for line in open(result_dir/file_name):
        row=json.loads(line)
        dataset,field,codec,bound=row['key'].split('|')
        add(panels[dataset],cpu_names[codec]+suffix,float(bound),dataset+field,row,row['range'])
for line in open(result_dir/'ocean_large_unsz.jsonl'):
    result=json.loads(line)
    field,_,bound=result['key'].split('|')
    row=result['compress']
    add('Ocean-large','UNSZ',float(bound),field,row,float(row['field_max'])-float(row['field_min']))
ranges=json.loads((project_root/'benchmarks/umc_field_parallel/field_ranges.json').read_text())
for line in open(result_dir/'ocean_large_baselines.jsonl'):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    name=names[codec]+original_suffix*(usage=='original')
    if usage=='sorted' or (usage=='original' and names[codec] in original_order_names):
        for bound in('0.1','0.01','0.001','0.0001','0.00001'):
            row=result['rows'].get(bound)
            if ranges[field]==0:
                # 全是0的field，有的压缩器不能运行，都当作0字节、没有误差
                sample=next(iter(results['Ocean-large']['UNSZ'].values()))[field]
                results['Ocean-large'][name][float(bound)][field]=(0,sample[1],sample[2],0,0)
            elif row:
                add('Ocean-large',name,float(bound),field,row,float(row['range']))
for name,tag in(('PT','pt'),('Gong et al.','gong')):
    for line in open(project_root/f'results/{tag}_ocean_large.txt'):
        if line.startswith(tag.upper()+' RESULT'):
            row=dict(item.split('=',1) for item in line.split()[2:])
            add('Ocean-large',name,float(row['requested']),row['field'],row,ranges[row['field']])
cpu_directories={'UMC':'umc/128_field_workers/rel_{}/fields'}
for codec,name in(('sz3','SZ3'),('qoz','QoZ')):
    cpu_directories[name]=codec+'/4_fields_by_month_morton/rel_{}'
    cpu_directories[name+original_suffix]=codec+'/4_fields_by_month_original/rel_{}'
for name,directory in cpu_directories.items():
    for bound in('0.1','0.01','0.001','0.0001','0.00001'):
        path=project_root/'results/ocean_large_per_field_rd_128'/directory.format(bound)
        # QoZ在全是0的field上会崩溃，和GPU压缩器一样当作0字节、没有误差。UMC只有三个误差界
        for field,sample in next(iter(results['Ocean-large']['UNSZ'].values())).items() if path.exists() else ():
            if ranges[field]==0:
                results['Ocean-large'][name][float(bound)][field]=(0,sample[1],sample[2],0,0)
        for field_path in path.glob('timeMonthly_avg_*.json'):
            row=json.loads(field_path.read_text())
            value_range=ranges[field_path.stem]
            row={**row,'values':row['value_num'],'valid_values':row['valid_value_num']}
            if name=='UMC':
                # UMC的结果只记了归一化的平方误差和是否超界
                row['valid_squared_error']=row['normalized_squared_error']*value_range**2
                row['max_error_over_eb']=1 if row['valid'] else math.inf
            add('Ocean-large',name,float(bound),field_path.stem,row,value_range)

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

panel_list=[(name,name,None) for name in('LES','TAPS','Haiyan','Katrina','Tpost20','E3SM','Ocean','Ocean-large')]
panel_list+=[('Ocean-large',title,'timeMonthly_avg_'+field) for title,field in(
    ('temperature','activeTracers_temperature'),('zonal velocity','velocityZonal'),
    ('density','density'),('sea surface height','ssh'))]
row_num=math.ceil(len(panel_list)/column_num)
apply_paper_style()
spec=PaperFigureSpec.text()
figure,axes=plt.subplots(row_num,column_num,figsize=spec.size_in,dpi=spec.dpi)
handles={}
all_psnrs=[]
for index,(axis,(panel,title,field)) in enumerate(zip(axes.flat,panel_list)):
    field_num=len(next(iter(results[panel]['UNSZ'].values())))
    rates=[]
    for name in(*(name+original_suffix for name in original_order_names),*colors):
        is_original=name.endswith(original_suffix)
        color=lighten(colors[name[:-len(original_suffix)]]) if is_original else colors[name]
        points=[]
        for bound,fields in results[panel].get(name,{}).items():
            if field:
                fields={key:value for key,value in fields.items() if key==field}
            if len(fields)!=(1 if field else field_num):
                continue
            valid=all(value[4]<=1.01 or value[4]!=value[4] for value in fields.values())
            point=dataset_point(fields)
            if point and (valid or field):
                points.append((*point,valid))
        points.sort()
        if not points:
            continue
        # PSNR太低、已经没有用的点不画
        points=[point for point in points if point[1]>=y_low]
        rates+=[point[0] for point in points[left_outside_nums.get(title,0) if name=='UNSZ' else 0:]]
        all_psnrs+=[point[1] for point in points]
        # 只剩一个点时连不成线，画一个小圆点
        handles[name],=axis.plot([point[0] for point in points],[point[1] for point in points],color=color,linewidth=.9,
            linestyle='--' if is_original else '-',marker='.' if len(points)==1 and points[0][2] else None,markersize=3,
            label=name)
        beyond=[point for point in points if not point[2]]
        axis.plot([point[0] for point in beyond],[point[1] for point in beyond],color=color,linestyle='none',marker='x',
            markersize=3.2,markeredgewidth=.8)
    draw_axis(axis,f'({chr(97+index)}) {title}',(0,1))
    set_log_ticks(axis,min(rates)/1.4,max(rates)*1.4)
    print(title,', '.join(line.get_label() for line in axis.get_lines() if line.get_label()[0]!='_'))
y_high=max(all_psnrs)+4
for axis in axes.flat:
    axis.set_ylim(y_low,y_high)
    axis.set_yticks([psnr for psnr in range(0,200,20) if y_low<=psnr<=y_high])
for axis in axes[:,1:].flat:
    axis.set_yticklabels([])
for axis in axes.flat:
    style_plot_axis(axis)
layout_panel_grid(figure,axes,[1.618]*column_num,row_content_gap_pt=5,shared_ylabel='PSNR (dB)')
shown=[name for name in colors if name in handles]
legend=legend_above(list(axes[0]),[handles[name] for name in shown],shown,ncol=len(shown),
    **legend_spacing_kwargs(11,column_gap_pt=4))
examples=[plt.Line2D([],[],color=color,linewidth=.9,linestyle=style) for color,style in(('black','-'),(lighten('black'),'--'))]
legend_above(list(axes[0]),examples,('sorted points','points in the original order'),ncol=2,above=legend,
    **legend_spacing_kwargs(14))
add_shared_xlabel(figure,list(axes[-1]),'Bit rate (bits per value)')
save_paper_png(figure,output_dir/'rate_distortion.png',spec)
plt.close(figure)
