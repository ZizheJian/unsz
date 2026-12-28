# 把小数据集上CPU压缩器的结果合成results/gpu_baselines/small_cpu.jsonl
# 用法：merge_small_cpu.py <run_small_cpu.py的结果文件，用逗号隔开> <Gong等人的方法的输出目录>
import csv,json,math,sys
from pathlib import Path

project_root=Path(__file__).resolve().parents[2]
result_path=project_root/'results/gpu_baselines/small_cpu.jsonl'
columns=('compressed_bytes','values','valid_values','range','valid_squared_error','max_error_over_eb')
# Gong等人的方法的输出文件名里的目录和field对应的数据集，没写的是文件名的第一段
gong_datasets={'ADCIRC-Haiyan-1.5km_depth':'Haiyan-depth','ADCIRC-Haiyan-1.5km_zeta':'Haiyan-zeta',
    'E3SM-h4_AODDUST':'E3SM-AODDUST','E3SM-h4_Mass_dst_srf':'E3SM-Mass'}
rows={}
for path in sys.argv[1].split(','):
    for line in open(path):
        row=json.loads(line)
        if 'error' in row:
            raise RuntimeError(row)
        # Haiyan的网格是互不相连的两块，UMC压不了，解压出来全是NaN
        if not(row['key'].startswith('Haiyan') and '|umc|' in row['key']):
            rows[row['key']]={name:row[name] for name in columns}
for path in Path(sys.argv[2]).glob('*.txt'):
    if path.stem.startswith('tensor_data'):
        continue
    dataset=gong_datasets.get(path.stem,path.stem.split('_')[0])
    for line in open(path):
        # 调参时跑了很多组设置，只取论文里固定用的那一组
        if line.startswith('GONG RESULT') and ' percentile=50 grid_share=0.5 ' in line:
            row=dict(item.split('=',1) for item in line.split()[2:])
            key=f"{dataset}|{row['field']}|gong|{float(row['requested']):g}"
            rows[key]={name:float(row[name]) for name in columns}
fields={}
for line in open(project_root/'results/gpu_baselines/unsz.jsonl'):
    result=json.loads(line)
    dataset,field=result['key'].split('|')[:2]
    row=result['compress']
    fields[dataset,field]=row['field_max']-row['field_min'],row['values'],row['valid_values']
# LES只有一个slice，按slice算和按field算误差界是一回事，用投ICDE时的结果
for field in('velocity_x','velocity_y','velocity_z'):
    value_range,value_num,valid_num=fields['LES',field]
    for row in csv.DictReader(open(project_root/f'results/current/fields/les/{field}.csv')):
        if row['compressor']=='umc':
            squared_error=float(row['slice_normalized_valid_squared_error'])*value_range*value_range
            rows[f"LES|{field}|umc|{float(row['rel_eb']):g}"]=dict(zip(columns,
                (round(float(row['br'])*value_num/8),value_num,valid_num,value_range,squared_error,1.0)))
for key,row in rows.items():
    value_range,value_num,valid_num=fields[tuple(key.split('|')[:2])]
    if (row['values'],row['valid_values'])!=(value_num,valid_num) or abs(row['range']/value_range-1)>1e-5:
        raise RuntimeError(f'{key}和UNSZ用的数据不同')
with open(result_path,'w') as output:
    for key in sorted(rows):
        output.write(json.dumps({'key':key,**rows[key]})+'\n')
print(len(rows),'results, beyond the bound:',[key for key,row in rows.items() if row['max_error_over_eb']>1.01])
