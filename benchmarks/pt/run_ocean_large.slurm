#!/bin/bash
#SBATCH --account=cis240669
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=00:50:00
#SBATCH --job-name=pt_ocean_large
#SBATCH --output=/home/x-zjian1/unsz/results/%x_%j.log

# PT在Ocean-large全部95个field、三个误差界上跑，128个线程同时处理不同的slice
# 用法：sbatch run_ocean_large.slurm <编译好的pt> <结果文件>
set -euo pipefail
data=/anvil/projects/x-cis240192/x-zjian1-in-cis240192/unstructured-data/Ocean-large/tensor_data
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=close OMP_PLACES=cores
for slice_num in 12 960 972;do
    fields=$(python3 -c "
import json,math,os
fields=json.load(open('$data/tensor_metadata.json'))['fields']
# 三个误差界都跑完的field跳过，所以中断以后可以接着跑
lines=open('$2').read().split() if os.path.exists('$2') else []
print(','.join(name for name in fields if math.prod(fields[name]['shape'])==$slice_num
    and lines.count('field='+name)<3))")
    [[ -z "$fields" ]] && continue
    "$1" -i "$data" -slice-num "$slice_num" -bounds 0.01,0.001,0.0001 -fields "$fields" | tee -a "$2"
done
