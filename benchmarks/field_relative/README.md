# Ocean-large per-field error-bound experiments

This experiment measures how close tensor compressors come to UNSZ when they receive the more favorable per-field error bound and can process the complete tensor. It compares UNSZ, SZ3-ND, and QoZ 2.0 level 4. Each field uses one absolute bound, `REL*(field_max-field_min)`, where `-99999` is excluded from the range. The complete stored tensor, including exceptional values, is passed to each compressor and checked after decompression.

A field with one height slice is one array `[time,point]`. A field with 80 or 81 height slices is split along time into one array `[height,point]` per month, because time is the slowest dimension of the original files. The point index is always the fastest dimension. A month must not be passed as `[1,height,point]`: QoZ level 4 divides its tuning sample block by the shortest dimension, reaches a zero block size, and divides by zero in upstream `SZInterp.hpp`. The OpenMP mode of QoZ splits along the first dimension without removing it and crashes for the same reason, so the arrays are split here.

SZ3 and QoZ 2.0 are pinned by `third_party/SZ3` and `third_party/QoZ`. The QoZ wrapper explicitly sets `QoZ=4`, `TUNING_TARGET_RD`, and ABS mode. Every array is compressed by one single-threaded codec instance, the twelve months of a field at the same time. Compression time includes copying the values into the arrays, and decompression time includes copying them back. Reading slices, the field-range scan, error validation, and buffer allocation and release are excluded and recorded separately in each field result.

Build the tensor baselines:

```bash
cmake -S benchmarks/field_relative -B build/field_relative -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build/field_relative --parallel 2
```

The points keep the order of the original files by default. With `POINT_ORDER=morton` they are sorted by position before compression and restored after decompression, as for the GPU baselines, and both steps are part of the reported time. The result directory then ends in `_morton`.

Run all five EBs on 128 CPUs. Fields with depths come first, four at a time with twelve threads each. The memory of the node (237 GB) does not allow more, since one of these fields needs about 60 GB. The surface fields follow, one CPU each. The reported time adds the slowest worker of both parts.

```bash
sbatch --job-name=sz3_field_rd benchmarks/field_relative/run_all_95_fields.slurm sz3 4
sbatch --job-name=qoz_field_rd benchmarks/field_relative/run_all_95_fields.slurm qoz 4
sbatch --job-name=unsz_field_rd benchmarks/two_level/run_five_ebs.slurm field 16
```

The five EBs of one field run in one process, which reads the field once. Completed fields are skipped on restart. If the codec aborts on a field, the failure is recorded in `summary.json` and the worker continues with its other fields. Fields are assigned by `optimal_assignment` in `benchmarks/common.py`. UNSZ uses the same two-level runner as the per-slice protocol with a `FIELD_REL` point-set configuration, so fields still share the spatial DAG. Results go to `results/ocean_large_per_field_rd_<cpus>/<codec>/<workers>_fields_by_month/rel_<eb>/`, each with `fields.csv` and `summary.json` in the common format. PSNR normalizes the squared error of every valid value, which excludes `-99999`, by the valid range of the complete field. The results in `results/ocean_large_field_relative_five_ebs/` predate this statistic.
