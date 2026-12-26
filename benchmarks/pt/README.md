# PT

A reimplementation of PT (Ren, Liang, and Guo, "A Prediction-Traversal Approach for Compressing Scientific Data on Unstructured Meshes with Bounded Error", Computer Graphics Forum 2024) for triangular meshes. The authors' C++ version hard-codes the size of one dataset in its decompressor, so it cannot run on other data.

PT walks through the triangles depth first. Every new vertex is predicted by extending the plane through the three decoded values of the previous triangle, and the quantized residual is coded with Huffman and Zstd. Three points differ from the paper, all in favor of PT:

- The traversal depends only on the mesh. It is computed once and reused by all slices, and values that cannot be predicted are stored as they are. In the paper, such a value ends the traversal and starts a new one.
- Slices are compressed in parallel with OpenMP.
- Every reconstructed value is checked, so the error bound always holds.

`conn.dat` holds the edges of the mesh as pairs of 32-bit point numbers, the same file that UMC reads.

```bash
g++ -O3 -march=native -fopenmp -std=c++17 -Ic_codes/third_party/zstd/lib benchmarks/pt/pt.cpp <build directory>/third_party/zstd/build/cmake/lib/libzstd.a -o pt
OMP_NUM_THREADS=8 ./pt -i <directory with coords.dat, conn.dat, and the slices> -slice-num 12 -bounds 0.01,0.001 -fields <field>,<field>
sbatch benchmarks/pt/run_ocean_large.slurm <pt> <result file>
```
