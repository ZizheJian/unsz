# UNSZ

English | [中文](README_CN.md)

UNSZ is a parallel, prediction-based, error-bounded lossy compressor for unstructured scientific data, that is, floating-point values sampled at irregularly distributed spatial coordinates. It needs only the coordinates of the points and does not require mesh connectivity. The compressor and the decompressor build the same prediction structures from the coordinates, so these structures are not stored in the compressed stream. The prediction residuals are quantized and losslessly encoded, with Rice codes by default or with Huffman coding and Zstd as an alternative.

A dataset may contain several fields that share the same coordinates, and each field may contain several slices, such as one per time step or vertical level.

## Features

- **Pointwise error bounds.** Every reconstructed valid value satisfies an absolute bound, a bound relative to the value range of its slice, or a bound relative to the value range of its whole field.
- **In-slice prediction.** Each value is predicted from nearby points in the same slice. UNSZ rescales the coordinate axes when this helps, builds the prediction sequence with a reverse construction, weights the references with radial basis function (RBF) interpolation, and tightens the error bounds of the points predicted first. The reverse construction picks points on integer grid coordinates, caps the number of DAG layers, and picks randomly among candidates whose scores differ by less than 10%, so regular meshes do not form long dependency chains and the CPU and GPU build bitwise identical DAGs.
- **Cross-slice prediction.** For fields with multiple slices, UNSZ also predicts each value from neighboring slices. It decides automatically, layer by layer and starting from the layer compressed last, whether that layer is predicted along the first axis (for example time), along the second axis (for example depth), or, together with all remaining slices, only from points in the same slice. A slice predicted only from other slices keeps the full error bound at every point, because each of its values is referenced only by the same point in later slices.
- **Exceptional values.** Fill values and other exceptional values are excluded from prediction and encoded compactly as labels.
- **Parallelism.** Fields are distributed over workers, and each slice can be split into spatial partitions that are compressed in parallel with OpenMP.

## Paper

*UNSZ: A Parallel Error-Bounded Lossy Compressor for Unstructured Scientific Data* (under review).

The paper describes the algorithms and the experimental results. This README explains how to build and run UNSZ, how to reproduce the experiments, and how the code is organized.

## 1. Build

Building requires CMake, a C++17 compiler with AVX2 support, and Python 3. The C++ dependencies (Zstd and an argument parsing library) and all baseline compressors are included as git submodules.

```bash
git clone --recurse-submodules https://github.com/ZizheJian/unsz.git
cd unsz
cmake -S c_codes -B build -DCMAKE_INSTALL_PREFIX="$PWD/install" -DCODE_NAME=s1_compress
cmake --build build --parallel 8
cmake --install build
```

For an existing clone, run `git submodule update --init --recursive` first. The build produces `install/bin/s1_compress` and `install/bin/s1_decompress`.

The Python environment is used to run batch experiments, process results, and plot figures:

```bash
python3 -m venv unsz_env
source unsz_env/bin/activate
python -m pip install numpy scipy matplotlib pyvista
python -m pip install -e third_party/paperfig
```

## 2. Usage

### 2.1. Input format

UNSZ reads float32 coordinates and float32 values. A data directory contains at least the following files:

| File | Content |
|---|---|
| `coords.dat` | Coordinates stored point by point, `dim` float32 values per point |
| `<field>.dat.<slice>` | One slice of float32 values, one value per point, in the same point order as `coords.dat` |

For example, a three-dimensional temperature field with 31 slices:

```text
Ocean/
├── coords.dat
├── temperature.dat.0
├── ...
└── temperature.dat.30
```

### 2.2. Compression and decompression

```bash
install/bin/s1_compress -i /path/to/Ocean -field temperature -slice '[0,30]' -M REL 1e-3
install/bin/s1_decompress -i /path/to/Ocean -field temperature -slice '[0,30]' -M REL 1e-3
```

`-i` gives the directory of the original data. All slices of a field are compressed into one file, `<field>.unsz`, in the `-z` directory, or in the original data directory when `-z` is omitted. The decompressed data go to the `-o` directory as `<field>.dat.<slice>.unsz.bin`, or next to the compressed file when `-o` is omitted. Directories that do not exist are created. The programs print the total bit rate, the PSNR, the ratio of the maximum error to the error bound, and the preprocessing and codec times of both sides. The compressed stream does not store the error bound, so the decompressor must receive the same `-M` option or label configuration as the compressor.

| Option | Meaning |
|---|---|
| `-i`, `-z`, `-o` | Directory of the original data, directory of the compressed files (default: the original data directory), and directory of the decompressed files (default: the compressed file directory). The compressor accepts `-o` but does not use it |
| `-field`, `-field-list` | One field, or several fields that share the coordinates, written as `{a,b,c}` |
| `-slice` | Closed range `[a,b]`, half-open range `[a,b)`, or list `{a1,a2,...}`; quoting is recommended |
| `-slice-coordinate-file` | Actual coordinates of unevenly spaced slices, as a raw float64 array; must be identical on both sides |
| `-tensor-metadata` | Field definitions for slices on two tensor axes (Section 2.4); cannot be combined with `-slice` |
| `-coordinate-dim` | Number of coordinate dimensions (default: 3) |
| `-M <REL or ABS> <eb>` | Error bound for data without exceptional values; use either this or `-label-config` |
| `-label-config` | Label configuration in JSON (Section 2.3) |
| `-partition-num`, `-max-partition-point-num`, `-thread-num` | Split the points into a power-of-two number of independent spatial partitions and process them with OpenMP threads. Partitions come from repeated median splits by point count, so partition sizes differ by at most one point. `-max-partition-point-num M` picks the smallest power of two that keeps every partition at or below M points, and only one of it and `-partition-num` may be given. Without either, every partition holds at most 8192 points, or 4096 when the GPU does the spatial preprocessing (`-ordering-device gpu`); `-partition-num 1` turns partitioning off, which means one partition as large as the slice. On the GPU a partition holds at most 8192 points; larger ones are processed on the CPU automatically, with the same compressed files. Both only affect compression: the partition count is recorded in the compressed file and the decompressor reads it from there |
| `-gpu-data-layout` | How a field with two axes lies in GPU memory: `slices` stores every slice contiguously, `columns` stores the values of all layers of a point next to each other, `[time][point][layer]`, as ocean and atmosphere models write them. The Rice kernels then read and write this order directly, with no separate conversion. The compressed file is the same. Default `slices` |
| `-gpu-warmup-num` | For timing only: run the GPU compression and decompression kernels this many times on every batch of slices before the timed run, as is usual when compressors are benchmarked. The warm-up is not counted in the reported time. Default 0 |
| `-gpu-repeat-num` | For timing only: after the warm-up, time the GPU compression and decompression kernels this many times on every batch and report the median. Default 1 |
| `-partitions-per-group` | Compressor only, recorded in the compressed file; only used with Huffman coding and Zstd. Consecutive partitions form a group; for each label, the group's quantization codes are concatenated and share one Huffman table and one Zstd stream (default: 128 partitions per group). With two labels, each group also records how many codes every partition has for the first predicted label, so the decompressor can decode the partitions in parallel. A constant label has no codes, and when both labels are predicted, the second label's counts are each partition's target count minus the first label's |
| `-gpu-batch-points` | Rice codec on the GPU with many slices: at most this many points per batch of slices handled by one kernel (default 2^27 = 134217728); 0 gives one kernel per slice, for comparison |
| `-value-codec` | Compressor only, recorded in the compressed file. `huffman` uses the grouped Huffman and Zstd streams above. `rice` (default) encodes every partition on its own with Rice codes, so the GPU compresses and decompresses each slice in one kernel each, including slices predicted from other slices (extrapolation or interpolation, with or without the spatial residual, and cross-slice labels for two-label fields); reference slices stay in GPU memory while later slices need them. Slices are batched in processing order (by default up to 2^27 points per batch) and one kernel compresses or decompresses a whole batch: block t handles partition t mod P of slice t/P and waits only for the same partition of its reference slices. Two-label fields may classify labels by a value rule or by active level counts (Ocean-large depth fields). In a batch, reference slices and error statistics stay on the GPU, and a slice that falls back to the CPU downloads its reference slices first: each code sequence picks the cheapest of five layouts (zero runs, or groups of 32 codes with subgroups of 2, 4, 8 or 32), partition streams are byte-aligned and empty when all codes are zero, and the first code of every partition goes into a per-file table that stores differences between neighbouring partitions. This table and the table of stream sizes are Rice-coded in the same way (`c_codes/unsz_core/rice_codec.hpp`). The "label prediction wrong" sequence of two-label fields holds only zeros and ones, so its zero-run layout stores the run lengths without the values. The decompressor reads the codec from the file |
| `-field-worker-num`, `-field-worker-map` | Distribute several fields over several workers (Section 2.5) |
| `-slice-dag` | Compressor only, recorded in the compressed file. `auto` (default) decides from which slices each slice is predicted. Other values are for diagnosis and ablation only: `none` uses only in-slice prediction, and a list such as `0,0,1+residual` gives the axis of every layer, starting from the layer compressed last. Step k takes every other remaining slice along its axis and interpolates it from its two neighbors along that axis (or copies the left one when there is no right neighbor). `+residual` also predicts the remaining residual from points in the same slice. Without `-tensor-metadata`, all slices form axis 0 |
| `-coordinate-rescaling` | Overrides the automatic coordinate rescaling, for diagnosis and ablation only: `off`, `on`, or `auto` |
| `-compression-stage-time`, `-decompression-stage-time` | Print the time of every stage |
| `-skip-decompressed-output` | Verify the pointwise errors during decompression without writing the decompressed files |

### 2.3. Label configuration

Without `-label-config`, all values are valid and `-M` gives the error bound. When the data contain exceptional values, such as fill values, a label configuration divides the points into valid values (label 0) and exceptional values (label 1). For example, for Katrina:

```json
{
  "version":3,
  "labels":[
    {"method":"predict","eb_mode":"REL","eb_value":0.01,"condition":{"operator":">=","value":-1000}},
    {"method":"constant"}
  ]
}
```

The index in `labels` is the label number. UNSZ tests the `condition` of every label except the last one in order. The first condition that holds determines the label, and a point that satisfies none of them receives the last label, so the last label has no `condition`. The operators are `<`, `<=`, `>`, `>=`, `==`, and `!=`. The `method` is either `predict` (RBF prediction) or `constant` (constant encoding). A label with `method` `predict` must give `eb_mode` and `eb_value`. With `ABS`, `eb_value` is the absolute error bound. With `REL`, it is multiplied by the value range of this label in the slice, and with `FIELD_REL`, by the value range of this label in the whole field. If two labels are configured but a field contains only one of them, UNSZ automatically compresses it with a single label.

### 2.4. Fields with two tensor axes

Data shaped as `[time,height,point]`, such as Ocean-large, are described with `-tensor-metadata`. The slice with index `i` on the first axis and index `j` on the second axis is stored in `<field>.dat.<i*shape[1]+j>`. One field list may mix different shapes:

```json
{
  "version":1,
  "fields":{
    "timeMonthly_avg_velocityMeridional":{
      "shape":[12,80],
      "axis0_coordinates":"time_12.f64",
      "axis1_coordinates":"height_center_80.f64",
      "active_level_count_file":"active_level_count.u32",
      "active_level_count_offset":0
    }
  }
}
```

The coordinate files are strictly increasing float64 arrays. The active level count file holds one uint32 per horizontal point, with offset 0 for level centers and offset 1 for level interfaces. When active levels are configured, points with `height_index>=maxLevelCell+offset`, non-finite values, and `-99999` all receive label 1 (exceptional values).

### 2.5. Multiple fields and two-level parallelism

Several fields that share the coordinates can be compressed in one process with `-field-list`, and all fields without coordinate rescaling share the same in-slice DAG. Adding `-field-worker-num N` and `-field-worker-map {w0,w1,...}`, which has one entry per field, distributes the fields over N workers. Each worker still processes the partitions in parallel with `-thread-num` threads. The worker assignment for Ocean-large is computed by `benchmarks/common.py`.

## 3. Reproducing the experiments

The datasets are not included in this repository. The scripts in `py_codes/prepare_datasets/` convert each dataset from its original format into the input format of Section 2.1.

### 3.1. Moderate-size datasets

Each JSON file in `configs/` describes the experiments on one dataset. `t1_start_c_code.py` reads it and by default takes three steps: it builds UNSZ in `build/`, installs the UNSZ programs in `build/` into the install directory whether or not they are up to date, and runs the experiments with the installed UNSZ and with UMC, which is built separately in `third_party/umc`, writing the results to CSV files. The default install directory is `install/`. A config may choose another directory outside `install/` with `install_dir`, and configs that give the same directory share one copy of the programs. `--no-build` and `--no-install` each turn off one step. A config is always given, and a config without tasks only builds and installs; `configs/install.json` is `{}` and installs UNSZ into `install/`.

```bash
./unsz_env/bin/python t1_start_c_code.py katrina
```

With `--submit`, nothing happens on the current machine: the same command without `--submit` is submitted as a Slurm job with the resources in the `slurm` section of the config, and the log goes to `results/current/logs`. The job skips exactly the steps that the command turns off. For example, `t1_start_c_code.py install` builds and installs into `install/` on the login node, and a following `t1_start_c_code.py taps --no-build --no-install --submit`, whose config uses the same install directory, only runs. As long as nothing else is installed into that directory, later rebuilds do not affect the job.

```bash
./unsz_env/bin/python t1_start_c_code.py taps --submit
```

The top level of the JSON file is `{"install_dir":"...","slurm":{...},"tasks":[...]}`. `tasks` is the task list and stays a list even with a single task. `install_dir` and `slurm` are both optional, and `slurm` gives the partition, the number of CPUs, and the time limit of a config that is submitted as a job. See `third_party/experiment_launcher/README.md` for the format. Every task needs a unique `name` and an absolute `data_dir`. Results are written to `<csv_dir>/<field>.csv`, or to `data_dir` when `csv_dir` is omitted. Datasets should not share a `csv_dir`, because fields with the same name would then write to the same file, so the formal results are kept per dataset in `results/current/fields/<dataset>/`. The error bound, the compressor, the cross-slice DAG, the partition count, and the thread count are identity columns of the rows, so rerunning the same parameters overwrites the matching row, and other experiment variants are separated by subdirectories of `csv_dir`. `compressed_dir` and `decompressed_dir` are passed to UNSZ as `-z` and `-o`. Without `decompressed_dir`, decompression only verifies the pointwise errors and writes no decompressed files. Relative paths of these three directories start at the project root. `field_list` and `compressor_list` are enumerated exhaustively. Tasks without exceptional values list their error bounds in `rel_eb_list`, and tasks with exceptional values list complete label configurations in `unsz.label_config_path_list`. UMC runs once for every REL error bound that appears in these label configurations and serves as the baseline for comparisons at equal PSNR.

```json
[
  {
    "name":"les_velocity",
    "data_dir":"/path/to/LES",
    "csv_dir":"results/current/fields/les",
    "field_list":["velocity_x","velocity_y"],
    "rel_eb_list":[0.1,0.01,0.001,0.0001,0.00001],
    "compressor_list":["unsz","umc"],
    "slice_num":1,
    "coordinate_dim":3,
    "unsz":{},
    "umc":{"from_edge":0,"reorder":1,"method":"NBP-IDW","neighbor_num":4}
  }
]
```

| Script | Purpose |
|---|---|
| `t1_start_c_code.py` | Entry point of the experiments; builds, installs and runs the tasks of the config by default, `--no-build` and `--no-install` each turn off one step, and `--submit` submits the same command as a Slurm job |
| `py_codes/parse_unsz_output.py`, `py_codes/parse_umc_output.py` | Parse the output of the compressors |
| `py_codes/summarize_current_results.py` | Compute the compression ratio and time ratio of UNSZ over UMC for every field and write `results/current/summary.csv` |
| `py_codes/plot_current_benchmarks.py` | Plot the rate–distortion and time figures of the moderate-size datasets |
| `py_codes/prepare_datasets/` | Convert the datasets into the input format of Section 2.1 |
| `t3_visualize.py` | Visualize Katrina and Ocean fields before and after coordinate rescaling |

UMC uses the official code in `third_party/umc`. `third_party/build_umc.sh` replaces its timing files before building it, and the experiments always use `reorder=1`. The mesh of ADCIRC-Haiyan has two connected components, and the reordering of UMC traverses only one of them, so UMC is reported as unable to run on it.

### 3.2. Ocean-large

The experiments on Ocean-large are in `benchmarks/`, and the README in each directory explains how to run them:

| Directory | Content |
|---|---|
| `benchmarks/two_level/` | UNSZ with field workers and spatial partitions |
| `benchmarks/umc_field_parallel/` | UMC parallelized over fields, with serial UMC in every worker |
| `benchmarks/slice_parallel/` | SZ3-1D and PFPL parallelized over slices |
| `benchmarks/field_relative/` | UNSZ, SZ3-ND, and QoZ-ND under per-field error bounds |
| `benchmarks/scaling/` | Scalability with different numbers of cores |
| `benchmarks/tensor_1d/` | Building and single-thread runs of the one-dimensional baselines |

`py_codes/plot_ocean_large.py` reads these results and plots the Ocean-large figures of the paper.

## 4. Code structure

The C++ code is in `c_codes/`. `s1_compress.cpp` and `compress_cli.cpp` are the entry points of the compressor, and `s1_decompress.cpp` is the entry point of the decompressor. Both share the command-line parsing and field-worker scheduling in `cli_common.hpp`. The core implementation is in `c_codes/unsz_core/`. `unsz.hpp` defines all data structures and begins with notes that relate the terms in the code to those in the paper.

| File | Content |
|---|---|
| `compress_entry.tpp` | Overall compression flow: preprocessing per field, then compression per slice |
| `coordinate_rescaling.tpp` | Learning the coordinate rescaling and deciding whether to apply it |
| `tree.tpp`, `partition.tpp` | kd-tree and spatial partitions |
| `generate_prediction_structure_and_weights.tpp` | Prediction structures and RBF weights; local and forward orderings (ablation only) |
| `reverse_construction.tpp` | Reverse construction of the prediction sequence and the references on integer grid coordinates; also the CPU reference for the GPU version |
| `prediction_weights.tpp` | Batched solution of the RBF weights |
| `eb_schedule.tpp` | Error bound of each point along the prediction sequence |
| `slice_dag.tpp` | Cross-slice DAG: which slices predict each slice, and the processing order |
| `slice_dag_selection.tpp` | Automatic, layer-by-layer decision of the cross-slice DAG by trial compression of sampled points |
| `slice_dag_trial.hpp` | Prediction and quantization of one sampled point in the trial compression, shared by the CPU and the GPU |
| `prediction_framework.tpp` | Prediction method of each slice and its dispatch to template parameters |
| `init.tpp`, `tensor_prediction.tpp` | Order of the slices, cross-slice references, and cross-slice prediction |
| `label_config.tpp` | Label configuration and conversion of error bounds |
| `compress.tpp`, `decompress.tpp` | Pointwise prediction, quantization, and reconstruction |
| `spatial_prediction.tpp` | In-slice prediction with RBF weights |
| `compression_format.tpp` | Encoding, assembling, and parsing the compressed stream |

### Regression test

After changing the C++ code, a byte-exact regression test checks that the output of the default path is unchanged. It compresses and decompresses 15 fixed cases with a reference binary and a new binary and compares the SHA256 of all compressed streams and decompressed files. The output files go to `$SCRATCH/unsz_regression` by default, and `--work-dir` changes this location:

```bash
./unsz_env/bin/python tests/regression/run_regression.py --binary-dir build/regression_new/install/bin --manifest results/regression/candidate.json --compare results/regression/reference.json
```

`results/regression/reference.json` records the reference output from before the code cleanup.
