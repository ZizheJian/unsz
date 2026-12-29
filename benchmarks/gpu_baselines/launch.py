# 启动一个GPU压缩器的测试程序，一次测几个误差界。两个测试脚本共用
import re,subprocess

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
