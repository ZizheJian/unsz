# 在一块GPU上测UNSZ和各GPU压缩器，每行结果追加到一个JSONL文件，已有的结果跳过
# 用法：run.py unsz|baselines|reorder <数据根目录> <结果文件> --unsz-bin <目录> 或 --baseline-bin <目录>
# reorder测空间排序和重排数据的时间
import argparse,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('target',choices=('unsz','baselines','reorder'))
parser.add_argument('data_root',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--unsz-bin',type=Path)
parser.add_argument('--baseline-bin',type=Path)
parser.add_argument('--threads',type=int,default=32)
parser.add_argument('--dataset',action='append')
# 同一误差界下UNSZ的PSNR高约4dB，把误差界乘0.6再测一组，各压缩器的PSNR就和UNSZ对上了
parser.add_argument('--bound-scale',type=float,default=1)
arguments=parser.parse_args()

bounds=[bound*arguments.bound_scale for bound in(1e-1,1e-2,1e-3,1e-4,1e-5)]
zfp_rates=(1,2,4,8,12,16)
# 数据集：目录、每个field的slice数、field，和怎样判断一个值是有效值（None表示全部有效）
datasets={
    'LES':('LES',1,('velocity_x','velocity_y','velocity_z'),None),
    'TAPS':('TAPS',1,('TEMPERATURE','PRESSURE','TKE','VELOCITY_X','RMS_T','CO2','C11H22'),None),
    'Haiyan-depth':('ADCIRC-Haiyan-1.5km',1,('depth',),None),
    'Haiyan-zeta':('ADCIRC-Haiyan-1.5km',24,('zeta',),('!=',-99999)),
    'Ocean':('Ocean',31,('layerThickness','salinity','temperature','velocityMeridional','velocityX','velocityY',
        'velocityZ','velocityZonal','zTop'),None),
    'Tpost20':('Tpost20',20,('scalar',),None),
    'E3SM-Mass':('E3SM-h4',720,('Mass_dst_srf',),None),
    'E3SM-AODDUST':('E3SM-h4',720,('AODDUST',),('>=',-1000)),
    'Katrina':('Katrina',162,('attr0',),('>=',-1000))}
finished,hanging=set(),set()
if arguments.output.exists():
    finished={json.loads(line)['key'] for line in arguments.output.open()}

def save(key,row):
    with arguments.output.open('a') as output:
        output.write(json.dumps({'key':key,**row})+'\n')

def numbers(text):
    row=dict(re.findall(r'(\w+)=(\S+)',text))
    return {name:float(value) if re.fullmatch(r'[-+]?(\d[\d.]*(e[-+]?\d+)?|inf|nan)',value) else value for name,value in row.items()}

def run_unsz(name,directory,slice_num,field,condition):
    for bound in bounds:
        key=f'{name}|{field}|unsz|{bound:g}'
        if key in finished:
            continue
        predict={'method':'predict','eb_mode':'FIELD_REL','eb_value':bound}
        labels=[predict]
        if condition:
            predict['condition']={'operator':condition[0],'value':condition[1]}
            labels.append({'method':'constant'})
        with tempfile.TemporaryDirectory(dir=arguments.output.parent) as work:
            label_path=Path(work)/'label.json'
            label_path.write_text(json.dumps({'version':3,'labels':labels}))
            common=['-i',str(arguments.data_root/directory),'-field',field,'-slice',f'[0,{slice_num-1}]',
                '-label-config',str(label_path),'-coordinate-dim','3','-thread-num',str(arguments.threads),
                '-ordering-device','gpu','-z',work,'-gpu-warmup-num','2','-gpu-repeat-num','5']
            row={}
            for side,extra in(('compress',[]),('decompress',['-skip-decompressed-output'])):
                binary=str(arguments.unsz_bin/f's1_{side}')
                result=subprocess.run([binary,*common,*extra],capture_output=True,text=True)
                match=re.search(r'^UNSZ FIELD RESULT.*$',result.stdout,re.MULTILINE)
                if result.returncode or not match:
                    row['error']=(result.stdout+result.stderr)[-300:]
                    break
                row[side]=numbers(match.group())
                row[f'{side}_kernel_time']=sum(float(time) for time in
                    re.findall(rf'^GPU Rice {side}ion time:.*?kernel ([\d.e-]+) s',result.stdout,re.MULTILINE))
        save(key,row)
        print(key,row.get('error',f"bytes={row.get('compress',{}).get('compressed_bytes')}"),flush=True)

def run_baselines(name,directory,slice_num,field,condition):
    # 压缩器、它的选项、能用的数组形状。只有一维接口的压缩器，多slice时也试把同一个点的各slice排在一起
    one_dim=('1d','1d-point-first') if slice_num>1 else ('1d',)
    multi_dim=(*one_dim,'2d') if slice_num>1 else ('1d',)
    codecs=[('szgpu','none',one_dim),('cuszp','plain',multi_dim),('cuszp','outlier',multi_dim),
        ('fz_gpu','none',multi_dim),('pfpl','none',one_dim),('cusz','lorenzo',multi_dim),
        ('cusz','lorenzo-hf',multi_dim),('zfp','none',multi_dim)]
    if slice_num>1:
        codecs+=[('cusz','hicr',('2d',)),('cusz','hitp',('2d',))]
    for order in('file','morton'):
        for codec,option,layouts in codecs:
            if codec=='zfp' and arguments.bound_scale!=1:
                continue
            for layout in layouts:
                key=f'{name}|{field}|{codec}|{option}|{layout}|{order}'
                if key in finished:
                    continue
                # 这个数据集上卡住过的组合不再试
                if (name,codec,option,layout) in hanging:
                    save(key,{'rows':{},'errors':{'all':'timeout on another field'}})
                    continue
                values=zfp_rates if codec=='zfp' else bounds
                command=[str(arguments.baseline_bin/f'gpu_{codec}'),'-i',str(arguments.data_root/directory),
                    '-field',field,'-slice-num',str(slice_num),'-layout',layout,'-point-order',order,'-option',option]
                if condition and condition[0]=='>=':
                    command+=['-valid-minimum',str(condition[1])]
                # 一次启动测完全部误差界。中途失败时记下出错的那个，从下一个接着测
                rows,errors,remaining={},{},[f'{value:g}' for value in values]
                while remaining:
                    # cuSZ-Hi在slice很少时kernel会死循环，正常情况几秒就跑完，所以30秒还没结束就放弃这一组
                    try:
                        result=subprocess.run([*command,'-bounds',','.join(remaining)],capture_output=True,text=True,
                            timeout=30)
                    except subprocess.TimeoutExpired:
                        errors.update((bound,'timeout') for bound in remaining)
                        hanging.add((name,codec,option,layout))
                        break
                    matches=re.findall(r'^GPU BASELINE.*$',result.stdout,re.MULTILINE)
                    rows.update(zip(remaining,map(numbers,matches)))
                    if len(matches)<len(remaining):
                        errors[remaining[len(matches)]]=(result.stderr or f'returncode={result.returncode}')[-200:]
                    remaining=remaining[len(matches)+1:]
                save(key,{'rows':rows,'errors':errors})
                ratios=' '.join(f"{value}:{row['compression_ratio']:.2f}" for value,row in rows.items())
                print(key,ratios,errors or '',flush=True)

def run_reorder(name,directory,slice_num,field,condition):
    # 只和点数、slice数有关，同一数据集的field不用重复测
    if name in finished:
        return
    folder=arguments.data_root/directory
    point_num=(folder/f'{field}.dat.0').stat().st_size//4
    command=[str(arguments.baseline_bin/'gpu_reorder'),str(folder/'coords.dat'),str(point_num),str(slice_num)]
    result=subprocess.run(command,capture_output=True,text=True,check=True)
    save(name,numbers(result.stdout))
    finished.add(name)
    print(result.stdout.strip(),flush=True)

runners={'unsz':run_unsz,'baselines':run_baselines,'reorder':run_reorder}
for name,(directory,slice_num,fields,condition) in datasets.items():
    if arguments.dataset and name not in arguments.dataset:
        continue
    for field in fields:
        runners[arguments.target](name,directory,slice_num,field,condition)
