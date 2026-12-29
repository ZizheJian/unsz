# 在7个小数据集上跑CPU压缩器，误差界按整个field的取值范围算。只量大小和误差，不计时，已有的结果跳过
# 用法：run_small_cpu.py tensor|tensor-original|mesh <数据根目录> <临时目录> <结果文件> [编译好的pt]
# tensor跑SZ3和QoZ，点先按空间位置排序，tensor-original保持文件里的顺序。mesh跑UMC和PT，它们需要网格
import json,math,shutil,subprocess,sys
from pathlib import Path
import numpy as np

project_root=Path(__file__).resolve().parents[2]
umc_dir=project_root/'third_party/umc/build/test'
bounds=(1e-1,1e-2,1e-3,1e-4,1e-5)
missing_value=-99999
# 数据集、目录、slice数、field、conn.dat存的是不是边（None表示UMC不用跑）、有没有缺失值、
# 是不是三角形网格（PT只支持这种）
ocean_fields=('layerThickness','salinity','temperature','velocityMeridional','velocityX','velocityY','velocityZ',
    'velocityZonal','zTop')
datasets=(('Tpost20','Tpost20',20,('scalar',),0,False,False),
    ('Ocean','Ocean',31,ocean_fields,1,False,True),
    ('E3SM-Mass','E3SM-h4',720,('Mass_dst_srf',),1,False,False),
    ('E3SM-AODDUST','E3SM-h4',720,('AODDUST',),1,True,False),
    ('Haiyan-depth','ADCIRC-Haiyan-1.5km',1,('depth',),None,False,True),
    ('Haiyan-zeta','ADCIRC-Haiyan-1.5km',24,('zeta',),None,True,True),
    ('Katrina','Katrina',162,('attr0',),0,True,True),
    ('LES','LES',1,('velocity_x','velocity_y','velocity_z'),None,False,False),
    ('TAPS','TAPS',1,('TEMPERATURE','PRESSURE','TKE','VELOCITY_X','RMS_T','CO2','C11H22'),None,False,False))
target,data_root,work_root,output_path=sys.argv[1],*map(Path,sys.argv[2:5])
finished={json.loads(line)['key'] for line in output_path.open()} if output_path.exists() else set()

def save(key,row):
    with output_path.open('a') as output:
        output.write(json.dumps({'key':key,**row})+'\n')
    print(key,row.get('error',row.get('compressed_bytes')),flush=True)

def run(*command):
    return subprocess.run([str(item) for item in command],capture_output=True,text=True)

def error_row(result):
    return {'error':f'{result.returncode} {(result.stdout+result.stderr)[-200:]}'}

def run_tensor_codec(codec,key,work,field,slice_num,bound):
    result_path=work/'result.json'
    result=run(project_root/f'build/field_relative/compress_one_field_with_{codec}_partitions',work,field,slice_num,1,
        bound,1,result_path,*(('--point-order','morton') if target=='tensor' else ()))
    if not result_path.exists():
        return save(key,error_row(result))
    row=json.loads(result_path.read_text())
    result_path.unlink()
    names={'compressed_bytes':'compressed_bytes','values':'value_num','valid_values':'valid_value_num',
        'range':'field_range','valid_squared_error':'valid_squared_error','max_error_over_eb':'max_error_over_eb'}
    save(key,{name:row[source] for name,source in names.items()})

def run_umc(key,work,field,slice_num,bound,from_edge,has_missing):
    slices=[np.fromfile(work/f'{field}.dat.{slice_id}',np.float32) for slice_id in range(slice_num)]
    valid=[values[values!=missing_value] for values in slices]
    value_range=max(float(x.max()) for x in valid if x.size)-min(float(x.min()) for x in valid if x.size)
    error_bound=bound*value_range
    # 2是用邻居预测，4是有缺失值时的同一种预测，最后的10是它标记缺失值用的参数
    common=[f'{work}/',field,'coords.dat','conn.dat',from_edge,3,4 if has_missing else 2,1,slice_num]
    extra=[10] if has_missing else []
    result=run(umc_dir/'test_compress',*common,1,repr(error_bound),4,*extra)
    compressed_bytes=sum(path.stat().st_size for path in work.glob('*.umc'))
    if result.returncode==0:
        result=run(umc_dir/'test_decompress',*common,*extra)
    if result.returncode or not compressed_bytes:
        return save(key,error_row(result))
    # 缺失值会有浮点舍入，和别的压缩器一样只看有效值的误差
    squared_error=max_error=0
    for slice_id,values in enumerate(slices):
        decompressed=np.fromfile(work/f'{field}.dat.{slice_id}.umc.out',np.float32)
        is_valid=values!=missing_value
        error=decompressed[is_valid].astype(np.float64)-values[is_valid]
        squared_error+=float((error*error).sum())
        max_error=max(max_error,float(np.abs(error).max()) if error.size else 0)
    save(key,{'compressed_bytes':compressed_bytes,'values':sum(x.size for x in slices),
        'valid_values':sum(x.size for x in valid),'range':value_range,'valid_squared_error':squared_error,
        'max_error_over_eb':max_error/error_bound})
    for path in [*work.glob('*.umc'),*work.glob('*.umc.out')]:
        path.unlink()

def run_pt(prefix,work,field,slice_num,from_edge):
    if from_edge==0:
        # Katrina的三角形存成四个编号，第一个顶点写了两遍。PT要的是边
        cells=np.fromfile(work/'conn.dat',np.uint32).reshape(-1,4)[:,1:]
        edges=np.sort(np.concatenate([cells[:,pair] for pair in([0,1],[1,2],[0,2])]),axis=1)
        (work/'conn.dat').unlink()
        np.unique(edges,axis=0).astype(np.uint32).tofile(work/'conn.dat')
    result=run(sys.argv[5],'-i',work,'-slice-num',slice_num,'-bounds',','.join(map(str,bounds)),'-fields',field)
    lines=[line for line in result.stdout.splitlines() if line.startswith('PT RESULT')]
    if not lines:
        save(f'{prefix}|pt|{bounds[0]:g}',error_row(result))
    for line in lines:
        row=dict(item.split('=',1) for item in line.split()[2:])
        save(f"{prefix}|pt|{float(row['requested']):g}",{name:float(row[name]) for name in('compressed_bytes','values',
            'valid_values','range','valid_squared_error','max_error_over_eb')})

for name,directory,slice_num,fields,from_edge,has_missing,has_triangles in datasets:
    source=data_root/directory
    for field in fields:
        # UMC把压缩文件写在数据旁边，所以在临时目录里建链接再跑
        work=work_root/f'{target}_{name}_{field}'
        work.mkdir()
        for file_name in(*(f'{field}.dat.{slice_id}' for slice_id in range(slice_num)),'coords.dat','conn.dat'):
            if (source/file_name).exists():
                (work/file_name).symlink_to(source/file_name)
        prefix=f'{name}|{field}'
        for bound in bounds:
            for codec in('sz3','qoz') if target!='mesh' else():
                if f'{prefix}|{codec}|{bound:g}' not in finished:
                    run_tensor_codec(codec,f'{prefix}|{codec}|{bound:g}',work,field,slice_num,bound)
            if target=='mesh' and from_edge is not None and f'{prefix}|umc|{bound:g}' not in finished:
                run_umc(f'{prefix}|umc|{bound:g}',work,field,slice_num,bound,from_edge,has_missing)
        if target=='mesh' and has_triangles and f'{prefix}|pt|{bounds[0]:g}' not in finished:
            run_pt(prefix,work,field,slice_num,from_edge)
        shutil.rmtree(work)
