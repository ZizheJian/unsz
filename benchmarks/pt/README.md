# PT

A reimplementation of PT (Ren, Liang, and Guo, "A Prediction-Traversal Approach for Compressing Scientific Data on Unstructured Meshes with Bounded Error", Computer Graphics Forum 2024) for triangular meshes. The authors' C++ version hard-codes the size of one dataset in its decompressor, so it cannot run on other data.

PT walks through the triangles depth first, exactly as the authors' program (github.com/rcrcarissa/UnstructuredLossyCompression, commit 79dd92f). A random triangle that has not been visited is the seed, and the values of its three vertices are stored as they are. From every triangle, all neighbors that have not been visited go onto a stack, the one with the smallest index is visited first, and its new vertex is predicted by extending the plane through the three decoded values of the triangle it was reached from. A triangle counts as visited once all its vertices are decoded. When the stack is empty, a new seed is chosen. The quantized residuals are coded with Huffman and Zstd. Algorithm 2 of the paper puts only the neighbor with the smallest index onto the stack, but the C++ and the Python programs of the authors put all of them there.

Four points differ from the authors' program, all in favor of PT:

- Where a value cannot be quantized, the authors end the sequence and choose a new seed, so the path depends on the data and needs end marks. Here such a value is stored as it is and the path depends only on the mesh, so it is computed once and reused by all slices.
- Slices are compressed in parallel with OpenMP.
- Every reconstructed value is checked, so the error bound always holds.
- Values that are stored as they are also go through Zstd. The paper does this too, but the C++ program writes them uncompressed.

`conn.dat` holds the edges of the mesh as pairs of 32-bit point numbers, the same file that UMC reads.

```bash
g++ -O3 -march=native -fopenmp -std=c++17 -Ic_codes/third_party/zstd/lib benchmarks/pt/pt.cpp <build directory>/third_party/zstd/build/cmake/lib/libzstd.a -o pt
OMP_NUM_THREADS=8 ./pt -i <directory with coords.dat, conn.dat, and the slices> -slice-num 12 -bounds 0.01,0.001 -fields <field>,<field>
sbatch benchmarks/pt/run_ocean_large.slurm <pt> <result file>
```
