# Profiling the internal convex partitioner

Start with [the construction contract](geometry_convex_partition.md). The
comparison below uses fixed synthetic inputs on one RTX 4060 Laptop.
[CuACD's published results](https://github.com/eliphatfs/cuacd#performance)
compare averages over three datasets, with thresholds swept to match concavity
on different hardware. Those ratios are not direct targets for a 32-face plate.
This experiment measures complete builds, checks geometry independently and
separates the cost of planning from the cost of validating the output.

## Reproduce

Run from a checkout with a matching Forge runtime. Only the explicit comparison
requires CoACD 1.0.14. The ordinary builder has no CoACD or NVIDIA dependency.

```sh
python -m pytest -q tests/python/geometry/test_geometry_convex_partition.py
python -m benchmarks.geometry_acd_compare --arch cuda --cases plate slot 2 --rounds 5 --coacd
python -m benchmarks.geometry_acd_compare --arch cuda --cases small --rounds 2 --coacd
python -m benchmarks.geometry_acd_compare --arch cpu --cases convex --rounds 5 --coacd
python -m benchmarks.geometry_acd_compare --arch vulkan --cases 8 24
```

With the optional Python nvtx module and Nsight Systems, choose an unused
output name in a local scratch directory. The commands below use the current
directory. Keep profiler artifacts out of commits.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=nvtx --nvtx-capture=acd-sample --capture-range-end=stop --output=acd-final python -B -m benchmarks.geometry_acd_compare --arch cuda --cases 8 --trace
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum --format csv --output . acd-final.nsys-rep
```

The trace excludes compilation. Expect three build ranges followed by 15
planner dispatches on resident input. The ranges nest, so adding them would
double-count time. Compare `build`, `_embedded`, `_emit`, `plan` and the first
range-for kernel of `_level`. Nsight Compute failed with ERR_NVGPUCTRPERM on
the test machine. No hardware counter conclusions are drawn.

## Where the time went

The host sweeps the axis with the fewest interval overlaps, discards provably
safe shared features, and keeps exact clipping for unresolved pairs. Candidate
scoring shares integer signs across clipped fragments. Output checks use the
oriented facet rings directly. For strictly convex simplicial inputs a
conservative support test can certify the original faces without reconstructing
the hull. A loose bound, coplanar triangles or lossy casting defer to the full
builder. Support testing still has quadratic worst-case work.

The device kernel previously gave one thread every triangle of a candidate.
It now uses strips and adds four integer counts before a stable selection.
For short CPU workloads it keeps a single stream. Integer reduction order
cannot change the score. The extra counter uses four additional bytes per
node/candidate pair. Reuse a workspace only within the same initialized runtime.

For the transposed eight-hole plate, Systems measured 0.520 to 0.043 ms of
scoring kernel time per plan over 18 dispatches. The maximum scoring grid
grew from 5 to 144 blocks. Mean embeddedness time fell from 35.32 to 9.29 ms
over three instrumented builds. The entire plan range including host work
and transfers actually rose from 1.29 to 1.76 ms in that trace. Use paired
unprofiled builds for the overall result.

The table shows median ms before and after, with 11 alternating warm pairs
against `973b3720e`, fresh topology and a reused depth-six workspace. Fixture
`small` has a 2 mm opening. The other two cases transpose the footprint of
`windows(n)` and reverse winding to preserve orientation. Each pair matched
on output vertices, triangles, source IDs, cut paths and fallback counts.

| Backend | Small | 8 holes, 316 faces | 24 holes, 892 faces |
| --- | ---: | ---: | ---: |
| CPU planner | 15.13 → 9.12 | 118.94 → 47.70 | 331.50 → 124.03 |
| CUDA | 13.44 → 8.00 | 121.04 → 46.05 | 345.28 → 126.96 |
| Vulkan | 26.30 → 15.25 | 119.81 → 45.75 | 323.67 → 117.65 |

The 24-hole case uses CPU selection for 33 of 50 cuts. A host-only build
without device planning fell from 508.39 to 150.98 ms there. For small
objects keep the simpler host option. Speedups here include host changes.

## Independent comparison

Input and packed output are float32 in metres. CoACD receives unit-span input,
real metric enabled, threshold 0.05, 2,000 samples, 20 nodes, 100 iterations,
depth three, merge on, preprocessing and decimation off, seed zero. Forge uses
a 10 nm construction budget. The parameters have different meanings. Each
row uses five warm rounds in alternating order, three fresh Forge builds per
round and one CoACD build. Times are arithmetic means per build and include
the corresponding host work. External validation and one-time setup are
separate. The first CUDA-planned plate build was 247 ms after an initial host
build including SciPy import. No cached decomposition was reused.

| Input | Forge host ms | Forge planned ms | CoACD ms | Parts Forge / CoACD | CoACD / planned |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 mm square hole | 13.09 | 13.57 | 3432.07 | 4 / 4 | 253× |
| 30 mm open slot | 10.84 | 11.83 | 1786.14 | 3 / 3 | 151× |
| Two 10 mm openings | 20.45 | 21.86 | 5446.51 | 5 / 11 | 249× |

The benchmark samples each axis at 201 positions and checks the minimum
clearance against a through gauge and a stop gauge. Maximum observed CoACD
profile errors were 29.48, 4.99 and 10.20 µm respectively. Those observations
do not bound global error. A separate local two-sided occupied-set comparison
accepted both methods at 0.25 mm on all three cases. The first two match in
part count. The third has a different count. On the original 2 mm hole
CoACD returned one filled hull at 0.05, so that timing is excluded. Lowering
the threshold to 0.01 still blocked the through gauge with 11 pieces.

For a different workload, a 1,280-face convex spherical polyhedron, the
host-only support shortcut averaged 42.04 ms versus 485.79 ms for CoACD.
Both returned one hull. Forge kept the stored vertices. CoACD's two-way
nearest-vertex witness bound was 16.11 µm. Neither this control nor the
prisms establish a dataset-wide speedup or fully device-resident construction.
