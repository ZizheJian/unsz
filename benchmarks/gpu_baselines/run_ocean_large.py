# 在Ocean-large上测UNSZ和各GPU压缩器
# 用法：run_ocean_large.py <tensor_data目录> <结果文件> --baseline-bin <目录> [--field 名字] [--variant 设置] [--workers 3]
#       run_ocean_large.py <tensor_data目录> <结果文件> --unsz-bin <目录> [--field 名字] [--bounds 误差界]
# 给--timed时，其他压缩器一次只跑一个，预热2次再取5次的中位数。UNSZ总是一次只跑一个
import argparse,json,re,subprocess,tempfile,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('data',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--baseline-bin',type=Path)
parser.add_argument('--unsz-bin',type=Path)
parser.add_argument('--timed',action='store_true')
parser.add_argument('--point-order',default='morton')
parser.add_argument('--missing',default='keep')
parser.add_argument('--field',action='append')
parser.add_argument('--variant',action='append')
parser.add_argument('--workers',type=int,default=3)
parser.add_argument('--bounds',default='0.01,0.006,0.001,0.0006,0.0001,0.00006')
arguments=parser.parse_args()

metadata=json.loads((arguments.data/'tensor_metadata.json').read_text())
shapes={name:field['shape'] for name,field in metadata['fields'].items()}
# 压缩器|选项|数组形状|slice顺序。FZ-GPU、PFPL和SZ-GPU的数组不能超过2GB，所以大field拆成几个数组，每个约1.2GB
variants=[f'{codec}|{layout}|{order}' for codec,layouts in {
    'pfpl|none':('1d','1d-point-first'),'szgpu|none':('1d','1d-point-first'),
    'cuszp|outlier':('1d-point-first','2d','3d'),'fz_gpu|none':('1d-point-first','2d','3d'),
    'cusz|lorenzo':('2d',),'cusz|lorenzo-hf':('1d-point-first','2d','3d'),'cusz|hicr':('2d','3d'),
    'cusz|hitp':('2d','3d')}.items() for layout in layouts for order in('file','time-first')]
finished=set()
if arguments.output.exists():
    finished={json.loads(line)['key'] for line in arguments.output.open()}
lock=threading.Lock()

def run_unsz(field):
    for bound in arguments.bounds.split(','):
        key=f'{field}|unsz|{bound}'
        if key in finished:
            continue
        predict={'method':'predict','eb_mode':'FIELD_REL','eb_value':float(bound),
            'condition':{'operator':'!=','value':-99999}}
        with tempfile.TemporaryDirectory(dir=arguments.output.parent) as work:
            label_path=Path(work)/'label.json'
            label_path.write_text(json.dumps({'version':3,'labels':[predict,{'method':'constant'}]}))
            common=['-i',str(arguments.data),'-field',field,'-tensor-metadata',
                str(arguments.data/'tensor_metadata.json'),'-label-config',str(label_path),'-coordinate-dim','3',
                '-thread-num','32','-ordering-device','gpu','-z',work]
            row={}
            for side,extra in(('compress',[]),('decompress',['-skip-decompressed-output'])):
                result=subprocess.run([str(arguments.unsz_bin/f's1_{side}'),*common,*extra],
                    capture_output=True,text=True)
                match=re.search(r'^UNSZ FIELD RESULT.*$',result.stdout,re.MULTILINE)
                if result.returncode or not match:
                    row['failure']=(result.stdout+result.stderr)[-300:]
                    break
                row[side]=dict(re.findall(r'(\w+)=(\S+)',match.group()))
        with arguments.output.open('a') as output:
            output.write(json.dumps({'key':key,**row})+'\n')
        side=row.get('compress',{})
        print(key,row.get('failure') or f"bytes={side['compressed_bytes']} preprocessing={side['preprocessing_time']} "
            f"time={side['codec_time']}/{row['decompress']['codec_time']}",flush=True)

def run(task):
    field,variant=task
    key=f'{field}|{variant}|{arguments.point_order}|{arguments.missing}'
    codec,option,layout,order=variant.split('|')
    time_num,height_num=shapes[field]
    # 1d时换slice顺序几乎没有区别
    if key in finished or order!='file' and(height_num==1 or layout=='1d') or height_num==1 and layout=='3d':
        return
    # 按文件顺序时一个数组放一个月的全部深度，time-first时放8或9个深度的全部月份
    if order=='time-first':
        array_slice_num=time_num*(8 if height_num==80 else 9)
    else:
        array_slice_num=height_num if height_num>1 else time_num
    # cuSZ-Hi有时会卡死，正常几十秒就跑完
    try:
        result=subprocess.run([str(arguments.baseline_bin/f'gpu_{codec}'),'-i',str(arguments.data),'-field',field,
            '-slice-num',str(time_num*height_num),'-height-num',str(height_num),'-array-slice-num',str(array_slice_num),
            '-slice-order',order,'-layout',layout,'-option',option,'-point-order',arguments.point_order,
            '-missing',arguments.missing,'-warmup-num',
            '2' if arguments.timed else '0','-repeat-num','5' if arguments.timed else '1','-bounds',arguments.bounds],
            capture_output=True,text=True,timeout=300)
    except subprocess.TimeoutExpired as error:
        result=subprocess.CompletedProcess(error.cmd,1,(error.stdout or b'').decode(),'timeout')
    rows={}
    for bound,line in zip(arguments.bounds.split(','),re.findall(r'^GPU BASELINE.*$',result.stdout,re.MULTILINE)):
        rows[bound]=dict(re.findall(r'(\w+)=(\S+)',line))
    with lock:
        with arguments.output.open('a') as output:
            error=result.stderr[-200:].strip() if result.returncode else ''
            output.write(json.dumps({'key':key,'rows':rows,'error':error})+'\n')
        print(key,' '.join(f"{bound}:{row['compression_ratio']}/{row['psnr']}" for bound,row in rows.items()),error,
            flush=True)

if arguments.unsz_bin:
    for field in arguments.field or shapes:
        run_unsz(field)
    raise SystemExit
tasks=[(field,variant) for field in(arguments.field or shapes) for variant in(arguments.variant or variants)]
with ThreadPoolExecutor(1 if arguments.timed else arguments.workers) as pool:
    list(pool.map(run,tasks))
