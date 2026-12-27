# 在Ocean-large上测UNSZ和各GPU压缩器，一次只跑一个
# 用法：run_ocean_large.py <tensor_data目录> <结果文件> --baseline-bin <目录> [--field 名字] [--codec 名字]
#       run_ocean_large.py <tensor_data目录> <结果文件> --unsz-bin <目录> [--field 名字] [--bounds 误差界]
import argparse,json,re,subprocess,tempfile
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('data',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--baseline-bin',type=Path)
parser.add_argument('--unsz-bin',type=Path)
parser.add_argument('--field',action='append')
parser.add_argument('--codec',action='append')
parser.add_argument('--bounds',default='0.01,0.006,0.001,0.0006,0.0001,0.00006')
# 只验算误差、不测速时用0和1
parser.add_argument('--warmup-num',default='2')
parser.add_argument('--repeat-num',default='5')
arguments=parser.parse_args()

metadata=json.loads((arguments.data/'tensor_metadata.json').read_text())
shapes={name:field['shape'] for name,field in metadata['fields'].items()}
# 每个压缩器在全部field上固定两种用法：
#   original：原始文件的顺序。每个月一个文件，同一个点的各层挨在一起，点不排序
#   sorted：点按空间位置排序，每层的点挨在一起
# 数组沿存储顺序接起来：有深度的field一个月一个数组（约1.2GB，PFPL、SZ-GPU和FZ-GPU不能超过2GB），
# 只有海面的field全部月份一个数组
# 值是（选项，sorted时的数组形状）。original时都用一维，因为第一维只有80时cuSZ和FZ-GPU不能运行
codecs={'pfpl':('none','1d'),'szgpu':('none','1d'),'cuszp':('outlier','1d'),'fz_gpu':('none','2d'),
    'cusz':('lorenzo-hf','2d'),'cusz-hi':('hicr','2d')}
finished=set()
if arguments.output.exists():
    finished={json.loads(line)['key'] for line in arguments.output.open()}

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

def run(field,codec,usage):
    key=f'{field}|{codec}|{usage}'
    if key in finished:
        return
    time_num,height_num=shapes[field]
    # cuSZ-Hi只支持二维和三维，第一维只有12时会卡住
    if codec=='cusz-hi' and (usage=='original' or height_num==1):
        return
    option,layout=codecs[codec]
    if usage=='original':
        layout='1d-point-first' if height_num>1 else '1d'
    command=[str(arguments.baseline_bin/f"gpu_{codec.split('-')[0]}"),'-i',str(arguments.data),'-field',field,
        '-slice-num',str(time_num*height_num),'-height-num',str(height_num),
        '-array-slice-num',str(height_num if height_num>1 else time_num),'-layout',layout,'-option',option,
        '-point-order','file' if usage=='original' else 'morton','-warmup-num',arguments.warmup_num,
        '-repeat-num',arguments.repeat_num,'-bounds',arguments.bounds]
    try:
        result=subprocess.run(command,capture_output=True,text=True,timeout=300)
    except subprocess.TimeoutExpired as error:
        result=subprocess.CompletedProcess(error.cmd,1,(error.stdout or b'').decode(),'timeout')
    rows={}
    for bound,line in zip(arguments.bounds.split(','),re.findall(r'^GPU BASELINE.*$',result.stdout,re.MULTILINE)):
        rows[bound]=dict(re.findall(r'(\w+)=(\S+)',line))
    error=result.stderr[-200:].strip() if result.returncode else ''
    with arguments.output.open('a') as output:
        output.write(json.dumps({'key':key,'rows':rows,'error':error})+'\n')
    print(key,' '.join(f"{bound}:{row['compression_ratio']}/{row['psnr']}" for bound,row in rows.items()),error,
        flush=True)

for field in arguments.field or shapes:
    if arguments.unsz_bin:
        run_unsz(field)
        continue
    for codec in arguments.codec or codecs:
        for usage in('original','sorted'):
            run(field,codec,usage)
