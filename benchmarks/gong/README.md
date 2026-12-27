# Gong et al.

A reimplementation of the method of Gong et al. ("A General Framework for Error-controlled Unstructured Scientific Data Compression", e-Science 2024), written for our data formats. The authors' code (github.com/gqian-coder/CompressMGARDMeshToGridOperator) is an ADIOS2 plugin that compresses with MGARD and needs a mapping file from a separate tool. A field is averaged onto a rectilinear grid, every point subtracts the value of its nearest grid node, and the grid values and the remaining differences are compressed separately by an error-bounded compressor.

The program follows Algorithms 1 to 4 of the paper and matches the authors' code in the average per grid node, the order of the differences, and the variant for sparse grids. The grid spacing in each dimension is a percentile of the edge lengths of the mesh, and grid planes without any point are removed. When fewer than half of the grid nodes contain a point, only the nodes with points are stored, one after another, as in the variant that the paper describes. The mapping from points to nodes is computed again from the coordinates during decompression, so it is not part of the compressed size.

What the paper leaves open is set as follows:

- SZ3 is the underlying compressor, one of the three that the paper uses.
- One setting is used for all data: the 50th percentile, and half of the error bound for the grid values. The paper chooses both values for each dataset. Among 20 settings, this one gives the smallest files on average at equal PSNR over 21 fields (18 fields of Ocean, LES, Katrina, Tpost20, E3SM, and ADCIRC-Haiyan, and `ssh`, `velocityZonal`, and `activeTracers_temperature` of Ocean-large).
- The coordinates are the three coordinates of the dataset, as for every other compressor, and the differences stay in the order of the file.
- Several slices form one array, as in the SZ3 runs in `benchmarks/field_relative`: one month of a field with depth, or all 12 slices of a surface field.
- The rounding error of the final conversion to 32 bits is subtracted from the bound before compression, so the bound always holds.

`conn.dat` holds the cells of the mesh, and `-cell-size` is the number of points per cell (2 for a list of edges).

```bash
cmake -S benchmarks/gong -B build/gong -DCMAKE_BUILD_TYPE=Release
cmake --build build/gong --parallel 2
build/gong/gong -i <directory with coords.dat, conn.dat, and the slices> -slice-num 12 -cell-size 2 -bounds 0.01,0.001 -fields <field>,<field> -percentile 50 -grid-share 0.5
sbatch benchmarks/gong/run_ocean_large.slurm <gong> <result file> 50 0.5
```
