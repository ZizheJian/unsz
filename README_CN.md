# UNSZ

[English](README.md) | 中文

UNSZ是面向非结构化科学数据的并行误差有界有损压缩器。它只需要每个点的坐标，不需要mesh connectivity：压缩端和解压端用同样的坐标各自生成预测DAG，再对预测残差做量化和无损编码（默认是Rice编码，也可以选Huffman加Zstd）。数据可以包含多个slice（时间步，或二维tensor的切片），所有slice共享同一组点坐标。

## 主要特点

- **逐点误差上限。** 每个重建后的有效值都满足绝对误差上限，或相对于所在slice值域、所在field值域的相对误差上限。
- **slice内预测。** 用同一slice中的邻近点预测每个值。UNSZ在有利时缩放坐标轴，用反向构造生成预测顺序，用RBF插值计算参考点权重，并收紧最先预测的点的误差上限。反向构造在整数网格坐标上挑点，限制DAG的层数，并在分数相差不到10%的候选点里随机挑一个，所以规则网格上不会形成很长的依赖链，CPU和GPU得到逐位相同的DAG。
- **跨slice预测。** 对含多个slice的field，还用相邻slice预测每个值。从最后压的一层slice往前，逐层自动决定：这一层沿第一条轴（比如时间）预测、沿第二条轴（比如深度）预测，还是和剩下的slice一起只用slice内预测。只用其他slice预测的slice不收紧误差上限，因为其中每个值只被后面slice里的同一个点参考。
- **异常值。** fill value等异常值不参与预测，作为标签单独紧凑编码。
- **并行。** 多个field分给多个worker，每个slice还可以划分为空间partition，用OpenMP并行压缩。

## 论文

*UNSZ: A Parallel Error-Bounded Lossy Compressor for Unstructured Scientific Data*（审稿中）。

算法设计和实验结论以论文为准。本文件只说明如何构建和运行程序、如何复现实验，以及代码的组织方式。

## 1. 构建

需要CMake、支持C++17和AVX2的C++编译器以及Python 3。C++依赖（Zstd和参数解析库）和各基线压缩器都以submodule提供。

```bash
git clone --recurse-submodules https://github.com/ZizheJian/unsz.git
cd unsz
cmake -S c_codes -B build -DCMAKE_INSTALL_PREFIX="$PWD/install" -DCODE_NAME=s1_compress
cmake --build build --parallel 8
cmake --install build
```

已有克隆时先执行`git submodule update --init --recursive`。生成的程序为`install/bin/s1_compress`和`install/bin/s1_decompress`。

Python环境用于批量实验、结果处理和画图：

```bash
python3 -m venv unsz_env
source unsz_env/bin/activate
python -m pip install numpy scipy matplotlib pyvista
python -m pip install -e third_party/paperfig
```

## 2. 使用方法

### 2.1. 输入格式

程序读取float32坐标和float32数据。一个数据目录至少包含：

| 文件 | 内容 |
|---|---|
| `coords.dat` | 按点连续保存的坐标，每个点`dim`个float32 |
| `<field>.dat.<slice>` | 一个slice的float32数据，每个点一个数值，点的顺序与`coords.dat`相同 |

例如三维、31个slice的temperature数据：

```text
Ocean/
├── coords.dat
├── temperature.dat.0
├── ...
└── temperature.dat.30
```

### 2.2. 压缩与解压

```bash
install/bin/s1_compress -i /path/to/Ocean -field temperature -slice '[0,30]' -M REL 1e-3
install/bin/s1_decompress -i /path/to/Ocean -field temperature -slice '[0,30]' -M REL 1e-3
```

`-i`给出原始数据目录。一个field的全部slice压缩成一个文件`<field>.unsz`，写到`-z`目录，没给`-z`时写在原始数据目录。解压结果写到`-o`目录，文件名为`<field>.dat.<slice>.unsz.bin`，没给`-o`时和压缩文件放在一起。给出的目录不存在时自动创建。程序打印总BR、PSNR、最大误差与误差上限之比，以及两端的预处理时间和codec时间。码流不保存误差上限，解压时必须给出与压缩时相同的`-M`或标签配置。

| 选项 | 含义 |
|---|---|
| `-i`、`-z`、`-o` | 原始数据目录；压缩文件目录，默认与原始数据目录相同；解压文件目录，默认与压缩文件目录相同。压缩程序也接受`-o`，但不使用 |
| `-field`、`-field-list` | 一个field，或`{a,b,c}`形式的多个共享坐标的field |
| `-slice` | 闭区间`[a,b]`、右开区间`[a,b)`或列表`{a1,a2,...}`，建议加引号 |
| `-slice-coordinate-file` | 非等间距slice的实际坐标，float64原始数组，两端必须相同 |
| `-tensor-metadata` | 二维tensor的field定义（2.4节），与`-slice`互斥 |
| `-coordinate-dim` | 坐标维数，默认3 |
| `-M <REL或ABS> <eb>` | 没有异常值时的误差上限，与`-label-config`二选一 |
| `-label-config` | 标签配置JSON（2.3节） |
| `-partition-num`、`-max-partition-point-num`、`-thread-num` | 把点划分为2的幂个独立partition，并用OpenMP线程并行处理。partition按点数中位数逐层二分，各partition的点数最多相差1。`-max-partition-point-num M`取使每个partition不超过M个点的最小2的幂，和`-partition-num`只能给一个。两个都不给时用默认大小，每个partition最多8192个点，在GPU上做空间预处理时（`-ordering-device gpu`）最多4096个点；`-partition-num 1`表示不分partition，也就是只有一个和整个slice一样大的partition。GPU上一个partition最多8192个点，更大时自动改在CPU上做，压出的文件相同。这两个参数只在压缩时起作用，partition数写在压缩文件里，解压时从文件读取 |
| `-gpu-data-layout` | 有两条轴的field在显存里怎么放：`slices`是每个slice各自连续，`columns`是同一个点的各层挨在一起，即`[时间][点][层]`，和海洋、大气模型输出的顺序一样。选`columns`时Rice的kernel直接按这个顺序读写，不用单独转换。压缩文件相同。默认`slices` |
| `-gpu-warmup-num` | 只在测速时用：每一批slice计时前，先把GPU上的压缩、解压kernel跑这么多遍，和压缩器测速时常用的预热一样。预热不算进报告的时间。默认0 |
| `-gpu-repeat-num` | 只在测速时用：预热以后，每一批的GPU压缩、解压kernel计时跑这么多遍，报告中位数。默认1 |
| `-partitions-per-group` | 只用于压缩端，取值写在压缩文件里，只在用Huffman加Zstd时起作用。编号连续的若干partition组成一组，每组每个标签的量化码依次拼接，共用一张Huffman表和一段Zstd流，默认每组128个partition。两种标签时，组内还为第一个要预测的标签记录各partition的量化码数，解压时各partition可以并行；常量标签没有量化码，两个标签都要预测时，第二个标签的量化码数由各partition的目标数减出来 |
| `-gpu-batch-points` | 多slice、在GPU上用Rice编码时，一个kernel处理的一批slice最多这么多点（默认2^27=134217728）；0表示每个slice一个kernel，用来对比 |
| `-value-codec` | 只用于压缩，写在压缩文件里。`huffman`用上面按组的Huffman加Zstd。`rice`（默认）让每个partition单独用Rice码编码，GPU上每个slice压缩、解压各只用一个kernel，用别的slice预测的slice也一样（跨slice外推或插值，可加残差补偿，两种标签时标签也可以跨slice预测），后面的slice还要参考的slice留在显存里。slice按处理顺序攒成一批（每批默认最多2^27个点），一个kernel压缩或解压一整批：第t个block做第t/P个slice的第t%P个partition，只等参考slice的同一个partition。两种标签可以按数值规则分，也可以按有效层数分（Ocean-large有深度的field）。一批里的参考slice和误差统计都留在GPU上，要走CPU路径的slice先把它的参考slice下载下来：每串码在5种写法里取最省的（零游程，或每32个码一组、小组大小2、4、8、32），各partition的码流按字节拼接，码全是0时为空，每个partition的第0个码写进文件里的一张表，表里记相邻partition之差。这张表和各partition码流字节数的表也用同样的Rice编码（`c_codes/unsz_core/rice_codec.hpp`）。两种标签时“标签猜错了”那一串只有0和1，零游程写法只记游程长度、不写值。解压程序从文件里读编码方式 |
| `-field-worker-num`、`-field-worker-map` | 把多个field分给多个worker并行处理（2.5节） |
| `-slice-dag` | 只用于压缩，会写进压缩文件。`auto`（默认）自动决定每个slice用哪些slice预测。其他取值只用于诊断和消融实验：`none`只用slice内预测；`0,0,1+residual`这样的列表给出每一层沿哪条轴，从最后压的一层写起。第k步沿这条轴从剩下的slice里每隔一个取出一个，用左右相邻的两个slice插值（右边没有时只用左边那个）。`+residual`表示再用同一slice里的点预测剩下的残差。没有`-tensor-metadata`时，全部slice排在第0轴上 |
| `-coordinate-rescaling` | 覆盖自动决定的坐标缩放，只用于诊断和消融实验：`off`、`on`或`auto` |
| `-compression-stage-time`、`-decompression-stage-time` | 打印逐阶段耗时 |
| `-skip-decompressed-output` | 解压时只做逐点误差验证，不写结果文件 |

### 2.3. 标签配置

不传`-label-config`时，全部数据都是有效值，误差上限由`-M`指定。数据含有fill value等异常值时，用标签配置把点分成有效值（标签0）和异常值（标签1），例如Katrina：

```json
{
  "version":3,
  "labels":[
    {"method":"predict","eb_mode":"REL","eb_value":0.01,"condition":{"operator":">=","value":-1000}},
    {"method":"constant"}
  ]
}
```

`labels`的下标就是标签编号。程序依次测试除最后一个以外的`condition`，第一条成立的条件决定标签，全都不成立时属于最后一个标签，因此最后一个省略`condition`。比较符为`<`、`<=`、`>`、`>=`、`==`或`!=`。`method`为`predict`（RBF预测）或`constant`（常量编码）。`method`为`predict`的标签必须给出`eb_mode`和`eb_value`：`ABS`直接作为绝对误差上限，`REL`乘以该slice中这个标签的值域，`FIELD_REL`乘以整个field中这个标签的值域。配置了两个标签、但某个field只出现一个标签时，程序自动按单标签压缩。

### 2.4. 二维tensor数据

Ocean-large这类`[time,height,point]`数据用`-tensor-metadata`描述。第一个轴的下标为`i`、第二个轴的下标为`j`的切片保存在`<field>.dat.<i*shape[1]+j>`。同一个field list可以混合不同形状：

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

坐标文件是严格递增的float64数组。有效层计数文件为每个水平点一个uint32，中心层用offset 0，界面层用offset 1。配置有效层后，`height_index<maxLevelCell+offset`以外的点、非有限值和`-99999`都归入标签1（异常值）。

### 2.5. 多field与两级并行

共享坐标的多个field可以用`-field-list`在一个进程中压缩，不做坐标缩放的field共用同一个空间DAG。再加上`-field-worker-num N`和与field list等长的`-field-worker-map {w0,w1,...}`，就把field分给N个worker并行处理，每个worker内部仍按partition用`-thread-num`个线程并行。Ocean-large的worker分配由`benchmarks/common.py`求解。

## 3. 实验

数据集不包含在本仓库中。`py_codes/prepare_datasets/`中的脚本把各数据集从原始格式转换为2.1节的输入格式。

### 3.1. 中等规模数据集

`configs/`中每个JSON描述一个数据集的实验。`t1_start_c_code.py`读取它，默认依次做三步：把UNSZ编译到`build/`；把`build/`里的UNSZ装到安装目录，不管它是不是最新的；用安装目录里的UNSZ和`third_party/umc`里单独编译的UMC运行实验，把结果写入CSV。安装目录默认是`install/`，config可以用`install_dir`换成`install/`外面的其他目录，几个config写同一个目录就共用同一份程序。`--no-build`、`--no-install`分别关掉其中一步。config总是要给的，没有task的config只编译和安装，`configs/install.json`是`{}`，把UNSZ装到`install/`。

```bash
./unsz_env/bin/python t1_start_c_code.py katrina
```

加`--submit`时，当前机器上什么都不做，只把去掉`--submit`的同一条命令按config中`slurm`的资源提交成Slurm作业，日志写到`results/current/logs`。命令里关掉了哪几步，作业里就不做哪几步。例如先运行`t1_start_c_code.py install`在登录节点上编译、安装到`install/`，再运行`t1_start_c_code.py taps --no-build --no-install --submit`提交，taps的config用同一个安装目录，作业只运行；之后只要不再往这个安装目录里装，重新编译也不影响这个作业。

```bash
./unsz_env/bin/python t1_start_c_code.py taps --submit
```

JSON最外层是`{"install_dir":"...","slurm":{...},"tasks":[...]}`。`tasks`是task列表，只有一个task时也写成列表。`install_dir`和`slurm`都可以不写，需要提交成作业的config在`slurm`中写分区、CPU数和时长，格式见`third_party/experiment_launcher/README_CN.md`。每个task必须有唯一的`name`和绝对路径`data_dir`。结果写到`<csv_dir>/<field>.csv`，没写`csv_dir`时写在`data_dir`里。几个数据集不要共用一个`csv_dir`，否则同名field会写进同一个文件，正式结果按数据集放在`results/current/fields/<数据集>/`。误差上限、压缩器、跨slice DAG、partition数和线程数都是csv的行身份列，同一组参数重跑时覆盖对应的行，其他实验变体用`csv_dir`的子目录区分。`compressed_dir`和`decompressed_dir`分别作为`-z`和`-o`传给UNSZ，没写`decompressed_dir`时解压只做逐点误差验证，不写结果文件。这三个目录的相对路径从项目根目录算起。`field_list`和`compressor_list`是穷举维度。没有异常值的task用`rel_eb_list`列出误差上限，有异常值的task在`unsz.label_config_path_list`中列出完整的标签配置。UMC对每个标签配置中出现的REL EB分别运行，作为同PSNR比较的基线。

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

| 脚本 | 作用 |
|---|---|
| `t1_start_c_code.py` | 实验入口，默认依次编译、安装、运行config中的task，`--no-build`、`--no-install`分别关掉其中一步，加`--submit`时把同一条命令提交成Slurm作业 |
| `py_codes/parse_unsz_output.py`、`py_codes/parse_umc_output.py` | 解析压缩器输出 |
| `py_codes/summarize_current_results.py` | 逐field计算UNSZ相对UMC的压缩比和耗时倍率，写入`results/current/summary.csv` |
| `py_codes/plot_current_benchmarks.py` | 画中等规模数据集的率失真图和耗时图 |
| `py_codes/prepare_datasets/` | 把各数据集的发布格式转换为2.1节的输入格式 |
| `t3_visualize.py` | 可视化Katrina和Ocean坐标缩放前后的field |

UMC使用`third_party/umc`中的官方代码，`third_party/build_umc.sh`替换其中的计时文件后构建，固定使用`reorder=1`。ADCIRC-Haiyan的mesh有两个连通分量，UMC的重排只遍历一个分量，因此报告为UMC无法运行。

### 3.2. Ocean-large

Ocean-large的实验入口在`benchmarks/`下，各目录的README说明运行方式：

| 目录 | 内容 |
|---|---|
| `benchmarks/two_level/` | UNSZ的field worker加partition两级并行 |
| `benchmarks/umc_field_parallel/` | UMC按field并行，每个worker运行串行UMC |
| `benchmarks/slice_parallel/` | SZ3-1D和PFPL按slice并行 |
| `benchmarks/field_relative/` | 按field误差上限比较UNSZ、SZ3-ND和QoZ-ND |
| `benchmarks/scaling/` | 不同核数下的扩展性 |
| `benchmarks/tensor_1d/` | 一维基线压缩器的构建与单线程运行 |

`py_codes/plot_ocean_large.py`读取这些结果并画论文中的Ocean-large图。

## 4. 代码结构

C++代码在`c_codes/`。`s1_compress.cpp`和`compress_cli.cpp`是压缩器入口，`s1_decompress.cpp`是解压器入口，两者共用`cli_common.hpp`中的命令行解析和field worker调度。核心实现在`c_codes/unsz_core/`，`unsz.hpp`定义全部数据结构，开头有代码术语与论文术语的对照表：

| 文件 | 内容 |
|---|---|
| `compress_entry.tpp` | 压缩的整体流程：逐field预处理，再逐slice压缩 |
| `coordinate_rescaling.tpp` | 坐标缩放的训练与启用判断 |
| `tree.tpp`、`partition.tpp` | kd-tree和空间partition |
| `generate_prediction_structure_and_weights.tpp` | 生成预测结构和RBF权重；local和forward排序（只用于消融实验） |
| `reverse_construction.tpp` | 反向构造：在整数网格上生成预测顺序和参考点；也是GPU版本的CPU对照 |
| `prediction_weights.tpp` | 批量求解RBF权重 |
| `eb_schedule.tpp` | 按预测位置调整误差上限 |
| `slice_dag.tpp` | 跨slice DAG：每个slice用哪些slice预测、按什么顺序压 |
| `slice_dag_selection.tpp` | 取少量点试压，逐层自动决定跨slice DAG |
| `slice_dag_trial.hpp` | 试压时一个样本点的预测和量化，CPU和GPU共用 |
| `prediction_framework.tpp` | 每个slice的预测方式，以及把它转换成模板参数的分发函数 |
| `init.tpp`、`tensor_prediction.tpp` | slice的处理顺序、跨slice参考关系和跨slice预测 |
| `label_config.tpp` | 标签配置与误差上限换算 |
| `compress.tpp`、`decompress.tpp` | 逐点预测、量化和重建 |
| `spatial_prediction.tpp` | 用RBF权重做空间预测 |
| `compression_format.tpp` | 码流的编码、拼装和解析 |

### 回归测试

修改C++代码后，用逐字节回归测试确认正式路径的输出不变。它用参考二进制和新二进制分别压缩并解压15个固定用例，比较全部码流和解压结果的SHA256。输出文件默认写到`$SCRATCH/unsz_regression`，可用`--work-dir`改到别处：

```bash
./unsz_env/bin/python tests/regression/run_regression.py --binary-dir build/regression_new/install/bin --manifest results/regression/candidate.json --compare results/regression/reference.json
```

`results/regression/reference.json`记录的是清理代码前的参考输出。
