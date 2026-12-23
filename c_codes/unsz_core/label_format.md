# UNSZ标签配置与码流格式

不使用`-label-config`时全部数据属于唯一标签，EB来自必须显式提供的命令行`-M`。`-M`和`-label-config <JSON路径>`必须且只能选择一个。使用`-label-config`时，配置文件定义一个或两种标签；所有`method="predict"`的标签统一使用内置RBF。

`labels`数组按优先级保存标签。除最后一个label外，每项都包含`method`、`eb_mode`、`eb_value`和`condition`；第一条成立的条件决定标签，全部不成立时属于最后一个label。`method`只能是`predict`或`constant`。最后一个label省略`condition`，`constant`还省略`eb_mode`和`eb_value`。比较符支持`<`、`<=`、`>`、`>=`、`==`和`!=`。只有一个label时也不写`condition`。普通数据的标签分类只读取当前field的数值，不接受额外标签文件。二维Ocean tensor可在metadata中配置每个水平点的有效层数量；此时高度位置决定结构有效性，非有限值和`-99999`是显式异常，二者统一归入标签1。

同一文件中的每个标签独立统计点数和值域，只在同标签的已重建点之间执行数值预测。所有非常量标签统一使用固定10点Exponential RBF，并分别配置自己的REL或ABS EB。常量标签不配置EB，也不保存量化索引。RBF固定使用0阶常数趋势；完整参考集合的权重在预处理时计算并跨slice复用。参考点不全属于目标标签时退化到最近的同类参考点，没有同类参考点时预测为0。

## 标签通道

两种标签使用一条标签通道。程序预测每个点属于标签0（有效值）还是标签1（异常值），并只保存0=预测正确、1=预测错误的修正bit。每个预测结构在自己的目标顺序内只保存值1位置的差分，再使用Zstd level 3压缩。每个slice独立生成标签，因此同一空间点的类型可以随slice变化。单标签数据没有标签通道。

## 容器版本

当前压缩器只写第26版格式，解压器也只读第26版。每个slice一个文件，文件头依次是：magic和版本；点数、partition数、反向构造的网格每维位数、数据类型字节数、标签数；跨slice DAG和slice网格的形状；数值码流的编码方式；每个标签的原始配置编号、整个field的codec、当前slice的codec、点数和值域。具体字段见`compression_format.tpp`里的`compression_file_header_c`。

跨slice DAG先写一个字节：步数乘2，加残差补偿时再加1。接着是网格形状的两个变长整数。两条轴的长度都超过1时，再给每一步写1比特，表示沿哪条轴。没有张量信息时，网格形状是{slice数,1}。解压时必须给出压缩时的全部slice，因为DAG由网格形状和这些步骤重建。

若配置了两种标签、但整个field实际只出现其中一种，压缩端会降级为单标签，不保存标签流；原始配置编号使解压端能够恢复对应的误差参数。若该标签在全部slice中都为常量，整个field的codec也会降级为constant。

数值码流有两种编码。默认是Rice编码，每个partition单独编码，格式见`rice_codec.hpp`开头的说明。另一种是Huffman加Zstd：编号连续的128个partition为一组，每组一个payload，依次是标签预测错误位置的差分（Zstd压缩）、每个标签的量化码数和Huffman加Zstd码流、按出现顺序保存的不可预测点的原值。组与组之间不共用Huffman表和Zstd frame，所以可以并行压缩和解压。

相对或绝对误差上限不写进文件。使用JSON时压缩器和解压器必须使用相同配置；不使用JSON的单标签模式则必须在两端通过`-M REL <eb>`或`-M ABS <eb>`提供相同参数。REL模式始终根据对应标签自己的最大值和最小值换算ABS EB。

预测DAG仍由外部坐标重建。RBF、DAG和EB schedule使用程序内固定参数；坐标缩放的系数单独存在`<field>.unsz.coordinate_rescaling.txt`里，误差参数不保存，压缩和解压时必须一致。
