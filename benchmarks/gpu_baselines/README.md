# GPU baselines

This directory compares UNSZ on one GPU with GPU compressors for structured grids: cuSZ (including the cuSZ-Hi pipelines), cuSZp, SZ-GPU (called FSZ in its paper), FZ-GPU, PFPL, and the CUDA version of zfp. All of them are submodules in `third_party`.

## Build

cuSZ assumes that it is the top-level CMake project, so build it first and pass its build directory. CUDA 12 or later is required.

```bash
cmake -S third_party/cuSZ -B build/cusz -DPSZ_BACKEND=cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build/cusz --parallel
cmake -S benchmarks/gpu_baselines -B build/gpu_baselines -DCMAKE_BUILD_TYPE=Release -DCUSZ_BUILD_DIR=$PWD/build/cusz
cmake --build build/gpu_baselines --parallel
```

## Run

```bash
python3 benchmarks/gpu_baselines/run.py unsz <data root> unsz.jsonl --unsz-bin <directory of s1_compress>
python3 benchmarks/gpu_baselines/run.py baselines <data root> baselines.jsonl --baseline-bin build/gpu_baselines
python3 benchmarks/gpu_baselines/run.py reorder <data root> reorder.jsonl --baseline-bin build/gpu_baselines
python3 benchmarks/gpu_baselines/analyze.py unsz.jsonl baselines.jsonl reorder.jsonl
```

Finished results are skipped, so an interrupted run can be restarted. Do not run anything else on the GPU at the same time.

## Protocol

- Every compressor uses one absolute error bound per field: REL times the range of all valid values of the field.
- A field with many slices is given to the baselines as one array. Each baseline is run with every array shape it supports: slices one after another, all slices of a point next to each other, and a two-dimensional array of slices and points.
- Each baseline is run in the point order of the file and in Morton order, which places points that are close in space next to each other. Unordered files make neighboring values unrelated and would understate the baselines.
- Rearranging the values before compression and restoring them after decompression happens in every call, so `analyze.py` adds the measured time to the baselines. UNSZ also gathers and restores the values, inside its kernels. Computing the Morton order needs only the coordinates and is done once per mesh, so it is reported separately, like the preprocessing of UNSZ.
- `analyze.py` compares sizes at equal PSNR. Every baseline uses one option for all fields, on points in Morton order (`--order file` leaves them unsorted), and the points of a slice always stay next to each other. cuSZ uses its default encoder (`lorenzo`). `run.py` also measures its older encoder (`lorenzo-hf`), whose files are smaller, but which takes about twice as long and reports an error on some fields at small bounds. The layout is not chosen per dataset or field, because none of these compressors can make that choice, and making it takes time. `--any-setting` shows how much a choice per field would change.
- Input, compressed stream, and output stay in GPU memory. The time covers the calls into the compressor, with three warm-up runs and the median of nine runs. Memory for work buffers is allocated before timing. cuSZp allocates buffers inside every call, so `pooled_allocation.hpp` keeps them for the next call.
- A relative bound can only be turned into an absolute one after the value range is known. Finding the range on the GPU is therefore part of the compression time of every compressor. UNSZ finds the range and counts the missing values in the same scan.
- Every reconstructed valid value is checked. A result counts as exceeding the bound when an error is more than 1% above it. The compressors are not told which values are missing and compress them under the same bound, but the error of missing values is not checked. PSNR and the value range also leave missing values out.
- zfp on CUDA only supports a fixed rate and has no error bound.

### Ocean-large

`run_ocean_large.py` runs every baseline on all 95 fields with the same two uses for every field:

- `original`: the order of the original files, one file per month with the depths of a point next to each other, points not sorted.
- `sorted`: points in Morton order, the points of one depth next to each other.

Arrays follow the storage order. A field with depths is one array per month (about 1.2 GB, because PFPL, SZ-GPU, and FZ-GPU cannot take more than 2 GB), a surface field is one array for all months. cuSZ-Hi (`--codec cusz-hi`) only runs on fields with depths, because it does not terminate when the first dimension is 12. Missing values stay in the data. `gpu_reorder` also measures the conversion between the original order and one slice after another, with and without sorting. Time UNSZ with `-gpu-warmup-num 2 -gpu-repeat-num 5`, because the baselines are also warmed up twice and timed five times. The published times come from one `s1_compress` and one `s1_decompress` run over all 95 fields (`-field-list`, `-data-layout columns`), so fields without coordinate rescaling share the in-slice DAG. `run_ocean_large.py --unsz-bin` runs the fields one by one without warm-up and is only meant for sizes.

`analyze_ocean_large.py` adds up compression, file writing, transfer, file reading, and decompression. By default every compressor uses the same error bound. `--compare-at psnr` instead takes each file size at the PSNR of UNSZ. With `-data-layout columns` UNSZ reads the original order directly, so pass `--unsz-transpose-time 0`. File writing and reading are only counted when `--write-speeds` and `--read-speeds` are given; the published table uses `--write-speeds 5.7,5.7 --read-speeds 5.1,5.1`.

### Figures

Four scripts draw the figures from the results in `results/`, each with `<script> <output directory>`:

Compressors for arrays are shown in two versions, on sorted points and on points in the original order. The second version of the smaller datasets comes from `summary_original.csv` (`analyze.py --order file --csv`) and `small_cpu_original.jsonl` (`run_small_cpu.py tensor-original`).

- `plot_rd.py`: rate-distortion curves of the seven smaller datasets, all of Ocean-large, and four of its fields. A dataset shows only settings that keep all fields within the bound. In the single fields, crosses mark results beyond the bound.
- `plot_ratio_speed.py`: throughput over compression ratio.
- `plot_end_to_end.py`: time to compress, send, and decompress Ocean-large, divided into stages. The times for four GPUs are measured: `results/gpu_baselines/ocean_large_four_gpus.jsonl` holds the results of UNSZ and PFPL on a node where every GPU processed a part of the fields, with the number of the GPU, and the slowest GPU counts.
- `plot_bandwidth.py`: speedup over PFPL for different bandwidths of the link.

`run_small_cpu.py` runs the CPU compressors SZ3, QoZ, UMC, and PT on the smaller datasets, and `merge_small_cpu.py` combines their results with those of Gong et al. in `results/gpu_baselines/small_cpu.jsonl`. `analyze.py --cpu` adds them to the comparison of sizes.
