# 汇总run.py的结果：每个field上，各压缩器和UNSZ在同一PSNR下比大小，并列出速度
# 用法：analyze.py <unsz.jsonl> <baselines.jsonl> <reorder.jsonl> [--cpu small_cpu.jsonl] [--order file|morton]
#     [--any-setting] [--csv 文件]
# --cpu：CPU压缩器的结果，只有大小和误差，没有速度
# 每个压缩器在全部field上固定一种选项，和run_ocean_large.py相同，同一个slice的点总是挨在一起，不按数据挑摆法。
# --order morton（默认）：点先按空间位置排序，file：保持文件里的顺序。
# --any-setting：每个field在测过的全部选项、摆法、顺序里各挑文件最小的，只用来了解对手对摆法有多敏感
# baselines.jsonl可以是用逗号隔开的几个文件，里面同一种设置的不同误差界合在一起比大小，速度只取第一个文件里的
import argparse,json,math
from collections import defaultdict

parser=argparse.ArgumentParser()
parser.add_argument('unsz')
parser.add_argument('baselines')
parser.add_argument('reorder')
parser.add_argument('--order',choices=('file','morton'),default='morton')
parser.add_argument('--any-setting',action='store_true')
parser.add_argument('--csv')
parser.add_argument('--cpu')
arguments=parser.parse_args()
bounds=('0.1','0.01','0.001','0.0001','1e-05')
# 值是（选项，数组形状）。2d是把slice当成一维、点当成另一维，在显存里和1d一样。不排序时，和只有一个slice时，都用1d
fixed_settings={'pfpl':('none','1d'),'szgpu':('none','1d'),'cuszp':('outlier','1d'),'fz_gpu':('none','2d'),
    'cusz':('lorenzo-hf','2d'),'zfp':('none','2d')}
# 只有一个slice时cuSZ用默认的编码：另一种编码的文件更小，但数组是一维时有一半的field报错
single_slice_options={'cusz':'lorenzo'}
# 误差超过误差界1%以上的值算超界，有超界的结果不能算保证了误差，不参加比较
def exceeded_num(row):
    # 压缩器不知道哪些是缺失值，检查误差界时只看有效值。没有单独统计的field没有缺失值
    return row.get('valid_exceeded_values',row['exceeded_values'])

def usable(row):
    return exceeded_num(row)==0 and math.isfinite(row['psnr'])

unsz=defaultdict(dict)
for line in open(arguments.unsz):
    row=json.loads(line)
    dataset,field,_,bound=row['key'].split('|')
    if 'error' in row:
        print('UNSZ失败',row['key'],row['error'][-150:])
        continue
    unsz[dataset,field][bound]=row
# 压缩前按空间顺序或按点优先重排数据、解压后放回去，每次压缩和解压都要做，所以加进各压缩器的时间
reorder={(row:=json.loads(line))['key']:row for line in open(arguments.reorder)}
def rearrangement_times(dataset,layout,order):
    name=('point_first' if layout=='1d-point-first' else 'slice_first')+'_'+order
    if name=='slice_first_file':
        return 0,0
    return reorder[dataset][f'{name}_gather_time'],reorder[dataset][f'{name}_restore_time']

curves=defaultdict(dict)
problems=[]
for file_id,line in ((file_id,line) for file_id,path in enumerate(arguments.baselines.split(',')) for line in open(path)):
    record=json.loads(line)
    dataset,field,codec,option,layout,order=record['key'].split('|')
    if not arguments.any_setting:
        fixed_option,fixed_layout=fixed_settings[codec]
        if arguments.order=='file' or reorder[dataset]['slices']==1:
            fixed_layout='1d'
            fixed_option=single_slice_options.get(codec,fixed_option)
        if (option,layout,order)!=(fixed_option,fixed_layout,arguments.order):
            continue
    curves[dataset,field].setdefault((codec,option,layout,order),{}).update(record['rows'])
    extra_times=rearrangement_times(dataset,layout,order)
    for bound,row in record['rows'].items():
        for side,extra_time in zip(('compression','decompression'),extra_times):
            row[f'{side}_alone_GBps']=row[f'{side}_GBps']
            row[f'{side}_GBps']=row['values']*4/(row[f'{side}_time']+extra_time)/1e9
        row['timed']=file_id==0
        if exceeded_num(row):
            problems.append((record['key'],bound,row.get('valid_max_error_over_eb',row['max_error_over_eb'])))
    problems+=[(record['key'],bound,text.strip()[-60:]) for bound,text in record['errors'].items()]

for line in open(arguments.cpu) if arguments.cpu else ():
    row=json.loads(line)
    dataset,field,codec,bound=row['key'].split('|')
    error=row['valid_squared_error']/row['valid_values']
    curves[dataset,field].setdefault((codec,'','',''),{})[bound]={**row,'timed':False,
        'psnr':-10*math.log10(error/row['range']**2) if error else math.inf,
        'exceeded_values':row['max_error_over_eb']>1.01}

def unsz_point(row,value_range):
    side=row['compress']
    mse=side['valid_squared_error']/side['valid_values']
    psnr=-10*math.log10(mse/value_range**2) if mse else math.inf
    return psnr,side['compressed_bytes']

# 在log(字节数)对PSNR的折线上插值，两端各允许外推1dB
def bytes_at(points,psnr):
    points=sorted(points)
    for (left_psnr,left_bytes),(right_psnr,right_bytes) in zip(points,points[1:]):
        if left_psnr-1<=psnr<=right_psnr+1 and right_psnr>left_psnr:
            weight=(psnr-left_psnr)/(right_psnr-left_psnr)
            if psnr<left_psnr and left_psnr>points[0][0] or psnr>right_psnr and right_psnr<points[-1][0]:
                continue
            return math.exp(math.log(left_bytes)*(1-weight)+math.log(right_bytes)*weight)
    return None

# 顺序：压非结构化数据的，压数组的（先CPU再GPU），固定比特率的
cpu_codec_names=('umc','pt','gong','sz3','qoz') if arguments.cpu else ()
codec_names=('cusz','cuszp','fz_gpu','pfpl','szgpu','zfp')
ratios=defaultdict(lambda:defaultdict(list))
speeds=defaultdict(lambda:defaultdict(list))
table=[]
for key,rows in unsz.items():
    if key not in curves:
        continue
    value_range=next(iter(next(row for row in curves[key].values() if row).values()))['range']
    unsz_points={bound:unsz_point(row,value_range) for bound,row in rows.items()}
    for bound in bounds:
        if bound not in rows:
            continue
        psnr,unsz_bytes=unsz_points[bound]
        side=rows[bound]['compress']
        input_bytes=side['values']*4
        entry={'dataset':key[0],'field':key[1],'bound':bound,'psnr':psnr,'unsz_ratio':input_bytes/unsz_bytes,
            'unsz_compression_GBps':input_bytes/side['codec_time']/1e9,
            'unsz_decompression_GBps':input_bytes/rows[bound]['decompress']['codec_time']/1e9,
            'unsz_preprocessing_time':side['preprocessing_time']}
        speeds['unsz'][bound].append((entry['unsz_compression_GBps'],entry['unsz_decompression_GBps']))
        for codec in cpu_codec_names+codec_names:
            # --any-setting时，在压缩器自己的各种选项、数组形状、点顺序里取这个PSNR下最小的
            best=None
            for variant,variant_rows in curves[key].items():
                if variant[0]!=codec:
                    continue
                usable_rows=[row for row in variant_rows.values() if usable(row)]
                size=bytes_at([(row['psnr'],row['compressed_bytes']) for row in usable_rows],psnr)
                if size and (best is None or size<best[0]):
                    timed_rows=[row for row in usable_rows if row['timed']]
                    best=size,variant,min(timed_rows or usable_rows,key=lambda row:abs(row['psnr']-psnr))
            if best:
                entry[codec]=best[0]/unsz_bytes
                entry[f'{codec}_variant']='/'.join(best[1][1:])
                ratios[codec][bound].append(best[0]/unsz_bytes)
                if codec in codec_names:
                    for side in('compression','decompression'):
                        entry[f'{codec}_{side}_GBps']=best[2][f'{side}_GBps']
                    speeds[codec][bound].append((best[2]['compression_GBps'],best[2]['decompression_GBps']))
        table.append(entry)

def mean(values):
    return math.exp(sum(map(math.log,values))/len(values)) if values else math.nan
print('同PSNR下，压缩后大小是UNSZ的几倍（几何平均，括号里是field数）')
print('         '+' '.join(f'{bound:>14s}' for bound in bounds))
for codec in cpu_codec_names+codec_names:
    print(f'{codec:8s} '+' '.join(f'{mean(values):8.2f} ({len(values):3d})' for values in
        (ratios[codec][bound] for bound in bounds)))
print('压缩/解压速度，GB/s（几何平均），包括重排数据的时间')
for codec in('unsz',)+codec_names:
    print(f'{codec:8s} '+' '.join(f'{mean([pair[0] for pair in pairs]):6.1f}/{mean([pair[1] for pair in pairs]):6.1f} '
        for pairs in (speeds[codec][bound] for bound in bounds)))
print('重排数据和排序的时间，毫秒：')
for name,row in reorder.items():
    print(f"{name:13s} {row['points']:.0f}点×{row['slices']:.0f} 排序{row['order_time']*1e3:.2f} "
        +' '.join(f"{key.replace('_time','')} {value*1e3:.2f}" for key,value in row.items() if key.endswith('gather_time')
            or key.endswith('restore_time')))
print('REL 1e-3下每个field：')
for entry in table:
    if entry['bound']=='0.001':
        others=[f"{codec} {entry[codec]:.2f} [{entry[codec+'_variant']}]" if codec in entry else f'{codec} -'
            for codec in codec_names]
        print(f"{entry['dataset']:13s} {entry['field']:19s} PSNR {entry['psnr']:6.1f} "
            f"UNSZ {entry['unsz_ratio']:8.1f}倍 {entry['unsz_compression_GBps']:5.1f}/"
            f"{entry['unsz_decompression_GBps']:5.1f}GB/s 预处理{entry['unsz_preprocessing_time']:6.2f}s | "
            +' '.join(others))
print(f'超界或失败 {len(problems)}项，前20项：')
for problem in problems[:20]:
    print('  ',*problem)
if arguments.csv:
    import csv
    names=list(dict.fromkeys(name for entry in table for name in entry))
    with open(arguments.csv,'w',newline='') as output:
        writer=csv.DictWriter(output,names)
        writer.writeheader()
        writer.writerows(table)
