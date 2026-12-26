# Coordinate network

A simple neural baseline for values at irregular points, after UGINR (Liu, Jiao, Gao, and Bi, Journal of Visualization 2024). The points are divided into 20 clusters by position. Each cluster has a sine network with seven residual blocks that maps the coordinates (and the time for several slices) to the value, and the compressed file stores the network: the weights of the blocks through a codebook with 512 entries, everything else as 32-bit floats. Learning rate, batch size, number of passes, and network size follow the published code.

Two points differ from UGINR. It clusters by value but does not store the cluster of every point, so its files cannot be decompressed on their own. It also gives no error bound. Here the residual between the network and the data is quantized under the bound, coded with Huffman and Zstd, and counted in the file size.

```bash
g++ -O3 -march=native -fopenmp -std=c++17 -Ic_codes/third_party/zstd/lib benchmarks/neural/code_residual.cpp <build directory>/third_party/zstd/build/cmake/lib/libzstd.a -o code_residual
python3 benchmarks/neural/coordinate_network.py <directory> <field> <number of slices> ./code_residual 0.01,0.001,0.0001 <temporary directory>
```

Training takes minutes to hours per field, so only three small fields were run. The results are in `results/neural_small_fields.txt`.
