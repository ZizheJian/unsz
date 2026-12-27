# 整个Ocean-large的压缩、写出、传输、读入、解压总时间：UNSZ和每个压缩器的两种固定用法分别比
# 用法：analyze_ocean_large.py <run_ocean_large.py的对手结果> <UNSZ压缩日志> <UNSZ解压日志> --bound 误差界
import argparse,json,math
from collections import defaultdict

parser=argparse.ArgumentParser()
parser.add_argument('baselines')
parser.add_argument('compression_log')
parser.add_argument('decompression_log')
parser.add_argument('--bound',required=True)
# 比总时间时，文件大小按同一个误差界算（bound，用的人直接给误差界），还是换算到UNSZ的PSNR（psnr）
parser.add_argument('--compare-at',choices=('bound','psnr'),default='bound')
# 只算有深度的field（depth）或者只有海面的field（surface）
parser.add_argument('--group',choices=('all','surface','depth'),default='all')
# 另一次只验算误差的结果，里面有只看有效值的最大误差。文件大小要和测速的那次相同
parser.add_argument('--checks')
# 重排数据来回的时间（秒每GB），由gpu_reorder在同一块GPU上测得。对手排序的那种用法都要算；
# 有深度的field，原始文件里同一个点的各层挨在一起，UNSZ不能直接读这个顺序时要先转置
parser.add_argument('--sort-time',type=float,default=0.0104)
parser.add_argument('--sort-transpose-time',type=float,default=0.0088)
parser.add_argument('--unsz-transpose-time',type=float,default=0.0077)
# 算排序顺序的时间（秒），一套网格两端各做一次，和UNSZ的预处理一样算进总时间
parser.add_argument('--order-time',type=float,default=0.0044)
# 发送端写出、接收端读入压缩文件的速度（GB/s），依次是1个进程和4个进程一起的总速度。几块GPU共用文件系统，
# 所以按文件总大小除以总速度算，不除以GPU块数。不给时不算
parser.add_argument('--write-speeds',default='inf,inf')
parser.add_argument('--read-speeds',default='inf,inf')
parser.add_argument('--bandwidths',default='100,355,536,900')
arguments=parser.parse_args()

unsz=defaultdict(dict)
for side,path in(('compress',arguments.compression_log),('decompress',arguments.decompression_log)):
    for line in open(path,errors='replace'):
        if line.startswith('UNSZ FIELD RESULT'):
            row=dict(item.split('=',1) for item in line.split()[3:] if '=' in item)
            unsz[row['field']][side]=row

def size_at_psnr(points,psnr):
    # 相邻两个误差界之间，文件大小的对数按PSNR线性插值；PSNR只差一点时往外延长
    points=sorted(points)
    for (psnr0,size0),(psnr1,size1) in zip(points,points[1:]):
        # 只在整条曲线的两端才往外延长，中间的点用包含它的那一段
        if psnr1>psnr0 and psnr0-(psnr0==points[0][0])<=psnr<=psnr1+(psnr1==points[-1][0]):
            weight=(psnr-psnr0)/(psnr1-psnr0)
            return math.exp(math.log(size0)*(1-weight)+math.log(size1)*weight)

own={}
for field,sides in unsz.items():
    compress=sides['compress']
    valid_num=int(compress['valid_values'])
    value_range=float(compress['field_max'])-float(compress['field_min'])
    error=float(compress['valid_squared_error'])/valid_num if valid_num else 0
    raw=int(compress['values'])*4/1e9
    time=sum(float(sides[side][name]) for side in('compress','decompress')
        for name in('codec_time','preprocessing_time'))
    if int(compress['slices'])>12:
        time+=arguments.unsz_transpose_time*raw
    own[field]={'size':int(compress['compressed_bytes'])/1e9,'time':time,'raw':raw,'deep':int(compress['slices'])>12,
        'psnr':-10*math.log10(error/value_range**2) if error>0 and value_range>0 else None}
if arguments.group!='all':
    own={field:x for field,x in own.items() if x['deep']==(arguments.group=='depth')}
print(f"UNSZ: {len(own)} fields, {sum(x['raw'] for x in own.values()):.1f} GB -> "
    f"{sum(x['size'] for x in own.values()):.3f} GB, {sum(x['time'] for x in own.values()):.1f} s on one GPU")

checks={}
if arguments.checks:
    checks={result['key']:result['rows'] for result in map(json.loads,open(arguments.checks))}

def within_bound(key,bound,row):
    # 压缩器不知道哪些是缺失值，照样按误差界压；检查时只看有效值，缺失值误差多大都不管
    check=checks.get(key,{}).get(bound)
    if check and check['compressed_bytes']!=row['compressed_bytes']:
        raise RuntimeError(f'{key} {bound}：验算和测速的文件大小不同')
    error=float((check or row).get('valid_max_error_over_eb',row['max_error_over_eb']))
    return not error>1.01

others=defaultdict(dict)
problems=defaultdict(lambda:defaultdict(int))
for line in open(arguments.baselines):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    name=(codec,usage)
    row=result['rows'].get(arguments.bound)
    if field not in own:
        continue
    if row is None:
        problems[name]['failed']+=1
        continue
    if not within_bound(result['key'],arguments.bound,row):
        problems[name]['beyond the bound']+=1
        continue
    x=own[field]
    size=int(row['compressed_bytes'])
    if x['psnr'] is not None and arguments.compare_at=='psnr':
        points=[(float(y['psnr']),int(y['compressed_bytes'])) for bound,y in result['rows'].items()
            if math.isfinite(float(y['psnr'])) and within_bound(result['key'],bound,y)]
        size=size_at_psnr(points,x['psnr']) if points else None
        if size is None:
            problems[name]['no result at the PSNR of UNSZ']+=1
            continue
    time=float(row['compression_time'])+float(row['decompression_time'])
    if usage=='sorted':
        time+=(arguments.sort_transpose_time if x['deep'] else arguments.sort_time)*x['raw']
    others[name][field]=(size/1e9,time)

bandwidths=[float(value)/1000 for value in arguments.bandwidths.split(',')]
file_speeds=[dict(zip((1,4),map(float,value.split(',')))) for value in(arguments.write_speeds,arguments.read_speeds)]

def total_time(size,time,gpu_num,bandwidth):
    return size/bandwidth+time/gpu_num+sum(size/speeds[gpu_num] for speeds in file_speeds)

print('other time / UNSZ time on the same fields; columns: '+', '.join(f'{gpu_num} GPU {bandwidth*1000:.0f} MB/s'
    for gpu_num in(1,4) for bandwidth in bandwidths))
for name,fields in sorted(others.items()):
    size=sum(value[0] for value in fields.values())
    time=sum(value[1] for value in fields.values())+(2*arguments.order_time if name[1]=='sorted' else 0)
    own_size=sum(own[field]['size'] for field in fields)
    own_time=sum(own[field]['time'] for field in fields)
    gains=[total_time(size,time,gpu_num,bandwidth)/total_time(own_size,own_time,gpu_num,bandwidth)
        for gpu_num in(1,4) for bandwidth in bandwidths]
    print(f"{name[0]:7} {name[1]:9} fields {len(fields):2} size x{size/own_size:5.2f} time {time:5.1f} s "
        f"(UNSZ {own_time:.1f}) | {' '.join(f'{gain:5.2f}' for gain in gains)} | "
        +', '.join(f'{count} {reason}' for reason,count in problems[name].items()))
