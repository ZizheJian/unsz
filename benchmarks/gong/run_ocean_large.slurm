#!/bin/bash
#SBATCH --account=cis240669
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=02:00:00
#SBATCH --job-name=gong_ocean_large
#SBATCH --output=/home/x-zjian1/unsz/results/%x_%j.log

# Gong等人的方法在Ocean-large全部95个field、三个误差界上跑。有深度的field一个月一个数组，
# 12个线程同时压12个月；只有海面的field 12个slice一个数组，用一个线程
# 用法：sbatch run_ocean_large.slurm <编译好的gong> <结果文件> <percentile> <grid-share>
set -euo pipefail
data=/anvil/projects/x-cis240192/x-zjian1-in-cis240192/unstructured-data/Ocean-large/tensor_data
export OMP_NUM_THREADS=12 OMP_PROC_BIND=close OMP_PLACES=cores
for slice_num in 12 960 972;do
    fields=$(python3 -c "
import json,math,os
fields=json.load(open('$data/tensor_metadata.json'))['fields']
# 三个误差界都跑完的field跳过，所以中断以后可以接着跑
lines=open('$2').read().split() if os.path.exists('$2') else []
print(','.join(name for name in fields if math.prod(fields[name]['shape'])==$slice_num
    and lines.count('field='+name)<3))")
    [[ -z "$fields" ]] && continue
    "$1" -i "$data" -slice-num "$slice_num" -array-slice-num "$((slice_num==12?12:slice_num/12))" -cell-size 2 \
        -bounds 0.01,0.001,0.0001 -fields "$fields" -percentile "$3" -grid-share "$4" | tee -a "$2"
done
