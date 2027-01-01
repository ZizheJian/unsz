# 启动一个GPU压缩器的测试程序，一次测几个误差界。两个测试脚本共用。后半部分读整个Ocean-large的时间，给画图脚本用
import json,re,subprocess
from collections import defaultdict

# 返回({误差界:{名字:文字}},{误差界:错误})，误差界都是文字。
# 程序在测完全部误差界以后才打印结果，所以中途崩溃时逐个误差界重跑，才知道是哪一个不行。
# 超时说明kernel卡住了，不再重跑，全部记成timeout
def run_bounds(command,bounds,timeout):
    try:
        result=subprocess.run([*command,'-bounds',','.join(bounds)],capture_output=True,text=True,timeout=timeout)
    except subprocess.TimeoutExpired:
        return {},{bound:'timeout' for bound in bounds}
    lines=re.findall(r'^GPU BASELINE.*$',result.stdout,re.MULTILINE)
    if len(lines)==len(bounds):
        return {bound:dict(re.findall(r'(\w+)=(\S+)',line)) for bound,line in zip(bounds,lines)},{}
    if len(bounds)==1:
        return {},{bounds[0]:(result.stderr or f'returncode={result.returncode}')[-200:].strip()}
    rows,errors={},{}
    for bound in bounds:
        row,error=run_bounds(command,[bound],timeout)
        rows.update(row)
        errors.update(error)
    return rows,errors

# 重排数据来回的时间（秒每GB），gpu_reorder在一块A100上测得。有深度的field还要把同一个点的各层分开
def rearrange_time(value_num):
    return (.0088 if value_num>1e9 else .0104)*value_num*4/1e9

# 读整个Ocean-large的结果，返回{(压缩器,误差界):{步骤:时间}}。有几块GPU时，压缩和解压各取最慢的那一块。
# 压缩器是UNSZ、original（PFPL，点保持原始顺序）或sorted（PFPL，点排好，算上重排数据的时间）。没有gpu这一项时都算同一块
def read_stage_times(paths,bounds):
    # times[压缩器,误差界][压缩还是解压][第几块GPU]=[预处理，kernel]
    times=defaultdict(lambda:{side:defaultdict(lambda:[0,0]) for side in('compression','decompression')})
    for path in paths:
        for line in open(path):
            result=json.loads(line)
            _,codec,usage=result['key'].split('|')
            gpu=result.get('gpu',0)
            if codec=='unsz' and usage in bounds:
                for short_name,side in(('compress','compression'),('decompress','decompression')):
                    time=times['UNSZ',usage][side][gpu]
                    time[0]+=float(result[short_name]['preprocessing_time'])
                    time[1]+=float(result[short_name]['codec_time'])
            elif codec=='pfpl':
                for bound in bounds:
                    row=result['rows'][bound]
                    for side in('compression','decompression'):
                        times[usage,bound][side][gpu][1]+=float(row[side+'_time'])+ \
                            (rearrange_time(float(row['values']))/2 if usage=='sorted' else 0)
    stages={}
    for key,sides in times.items():
        slowest={side:max(gpus.values(),key=sum) for side,gpus in sides.items()}
        stages[key]={'preprocessing':sum(time[0] for time in slowest.values()),
            **{side:time[1] for side,time in slowest.items()}}
    return stages
