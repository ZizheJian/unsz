# Coordinate network

A simple neural baseline for values at irregular points, after UGINR (Liu, Jiao, Gao, and Bi, Journal of Visualization 2024). The points are divided into 20 clusters by position. Each cluster has a sine network with seven residual blocks that maps the coordinates (and the time for several slices) to the value, and the compressed file stores only the networks: the weights of the blocks through a codebook with 512 entries, everything else as 32-bit floats. Learning rate, batch size, and number of passes follow the published code.

Like UGINR, it gives no error bound, so the script reports how many values miss relative bounds of 1e-2, 1e-3, and 1e-4. UGINR clusters by value but does not store the cluster of every point, so its files cannot be decompressed on their own. Clustering by position avoids this.

```bash
python3 benchmarks/neural/coordinate_network.py <directory> <field> <number of slices> <points per parameter>
```

UGINR uses 60 points per parameter. Training takes minutes per slice, so only three small fields were run. `results/neural_small_fields.txt` was written by an earlier version that also stored coded residuals and kept the error bound; its `NEURAL RESULT` lines do not describe this script and have to be measured again.
