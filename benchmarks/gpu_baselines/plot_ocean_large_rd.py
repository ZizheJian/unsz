# Ocean-large全部95个field的率失真图：GPU压缩器和CPU上的SZ3、QoZ、UMC。有field超出误差界的点画叉
# 用法：plot_ocean_large_rd.py <输出目录> --unsz-logs 各误差界的UNSZ压缩日志 [--checks 只看有效值的验算结果]
import argparse,json,math,os,sys
from collections import defaultdict
from pathlib import Path

project_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
from paperfig import PaperFigureSpec,apply_paper_style,layout_panel_row,legend_above,save_paper_png,style_plot_axis

parser=argparse.ArgumentParser()
parser.add_argument('output_dir',type=Path)
parser.add_argument('--unsz-logs',nargs='+',required=True)
parser.add_argument('--checks')
parser.add_argument('--baselines',default=project_root/'results/gpu_baselines/ocean_large_baselines.jsonl')
arguments=parser.parse_args()

class total_c:
    # 归一化均方误差：每个field的误差除以自己的值域，再对全部有效值平均，和ICDE论文的算法相同
    def __init__(self):
        self.compressed_bytes=0
        self.value_num=0
        self.valid_num=0
        self.normalized_error=0
        self.beyond=[]
        self.missing=[]

    def add(self,field,compressed_bytes,value_num,valid_num,squared_error,value_range,within):
        self.compressed_bytes+=compressed_bytes
        self.value_num+=value_num
        self.valid_num+=valid_num
        self.normalized_error+=squared_error/value_range**2 if value_range>0 else 0
        if not within:
            self.beyond.append(field)

    def point(self):
        return 8*self.compressed_bytes/self.value_num,-10*math.log10(self.normalized_error/self.valid_num)

ranges=json.loads((project_root/'benchmarks/umc_field_parallel/field_ranges.json').read_text())
curves=defaultdict(dict)
sizes={}
for path in arguments.unsz_logs:
    total=total_c()
    for line in open(path,errors='replace'):
        if line.startswith('UNSZ FIELD RESULT'):
            row=dict(item.split('=',1) for item in line.split()[3:] if '=' in item)
            value_range=float(row['field_max'])-float(row['field_min'])
            total.add(row['field'],int(row['compressed_bytes']),int(row['values']),int(row['valid_values']),
                float(row['valid_squared_error']),value_range,float(row['max_error_over_eb'])<=1.01)
            sizes[row['field']]=int(row['values']),int(row['valid_values'])
    curves['UNSZ'][path]=total

checks={}
if arguments.checks:
    checks={result['key']:result['rows'] for result in map(json.loads,open(arguments.checks))}
names={'pfpl':'PFPL','cusz':'cuSZ','cuszp':'cuSZp','szgpu':'SZ-GPU','fz_gpu':'FZ-GPU'}
for line in open(arguments.baselines):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    # 点按空间位置排序的用法
    if usage!='sorted':
        continue
    for bound in('0.01','0.001','0.0001'):
        total=curves[names[codec]].setdefault(bound,total_c())
        row=result['rows'].get(bound)
        value_num,valid_num=sizes[field]
        if ranges[field]==0:
            # 全是0的field，有的压缩器不能运行。它们几乎不占空间，都当作0字节、没有误差
            total.add(field,0,value_num,valid_num,0,0,True)
            continue
        if row is None:
            total.missing.append(field)
            continue
        check=checks.get(result['key'],{}).get(bound,row)
        error=float(check.get('valid_max_error_over_eb',row['max_error_over_eb']))
        total.add(field,int(row['compressed_bytes']),value_num,valid_num,float(row['valid_squared_error']),
            float(row['range']),error<=1.01)

for name,codec,directory in(('SZ3','sz3','4_fields_32_partitions'),('QoZ','qoz','4_fields_32_partitions'),
        ('UMC','umc','128_field_workers')):
    for bound in('0.01','0.001','0.0001'):
        path=project_root/f'results/ocean_large_per_field_rd_128/{codec}/{directory}/rel_{bound}/summary.json'
        if path.exists():
            summary=json.loads(path.read_text())
            curves[name][bound]=(summary['br'],summary['normalized_psnr'])

styles={'UNSZ':('#0072B2','o'),'PFPL':('#D55E00','s'),'cuSZ':('#009E73','^'),'cuSZp':('#CC79A7','v'),
    'SZ-GPU':('#E69F00','D'),'FZ-GPU':('#56B4E9','P'),'SZ3':('#777777','<'),'QoZ':('#000000','>'),'UMC':('#7F3FBF','h')}
points={}
for name in styles:
    if name not in curves:
        continue
    values=[]
    for total in curves[name].values():
        if isinstance(total,tuple):
            values.append((*total,True))
            continue
        values.append((*total.point(),not total.beyond))
        print(f"{name:7} bit rate {values[-1][0]:.4f} PSNR {values[-1][1]:.2f}, {len(total.beyond)} fields beyond "
            f"the bound, {len(total.missing)} fields without a result")
    points[name]=sorted(values)

def draw(file_name,y_limits,break_limits=None):
    apply_paper_style()
    spec=PaperFigureSpec.column()
    figure,axes=plt.subplots(1,1,figsize=spec.size_in,dpi=spec.dpi)
    for name,values in points.items():
        color,marker=styles[name]
        axes.plot([value[0] for value in values],[value[1] for value in values],color=color,linewidth=1,label=name,
            marker=marker,markersize=3.5,markevery=[index for index,value in enumerate(values) if value[2]])
        broken=[value for value in values if not value[2]]
        axes.plot([value[0] for value in broken],[value[1] for value in broken],color=color,linestyle='none',marker='x',
            markersize=4.5,markeredgewidth=1.1)
    axes.set_xscale('log')
    axes.set_xticks([.05,.1,.2,.5,1,2,5],['0.05','0.1','0.2','0.5','1','2','5'])
    axes.minorticks_off()
    axes.set_ylim(*y_limits)
    axes.set_xlabel('Bit rate (bits per value)')
    axes.set_ylabel('PSNR (dB)')
    axes.grid(True,linestyle=':',linewidth=.4,alpha=.6)
    style_plot_axis(axes)
    layout_panel_row(figure,[axes],[2**.5])
    legend_above([axes],ncol=5,columnspacing=1,handlelength=1.6,handletextpad=.4)
    save_paper_png(figure,arguments.output_dir/file_name,spec)
    plt.close(figure)

arguments.output_dir.mkdir(parents=True,exist_ok=True)
draw('rd_1_full_range.png',(-125,100))
draw('rd_2_usable_range.png',(40,95))
