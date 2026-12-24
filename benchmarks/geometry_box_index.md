# External box candidates

Use `ti.geometry.BoxIndex` when the caller already has stable spatial groups and many sparse queries per update. A few boxes or many overlapping boxes can favor a scan. Reordering pays only if the changed grouping saves enough work in later batches.

```sh
python -m taichi_forge.examples.features.box_candidates cpu
python -m pytest -q tests/python/geometry/test_geometry_box_index.py
python -m benchmarks.geometry_box_index cuda boxes.json
```

The example and benchmark also accept `vulkan` and `cpu`. They disable backend fallback. The example shoots through a hole, resolves two equal-depth rear copies by source ID, checks blockers on either side of the light, and retries a deliberately undersized point/face candidate buffer.

## Contract

- Supply a zero-based rank-one vec3f Field or Ndarray, two consecutive corners per storage row. Source IDs default to row numbers. An explicit source table must have distinct nonnegative i32 IDs. Construction takes at least one row and an optional permutation of the rows in traversal order. Reversed or nonfinite corners disable that row. Zero extents remain active. All rows can be inactive. Validate invalid geometry separately when missing data must stop the caller.
- Construction snapshots the inputs. After moving a box or rebinding the array, call `refit` or capture `append_refit` after the last writer. Query against poses or vertices from that generation. Use distinct snapshots for concurrent generations. Replacing the source table or changing capacity requires a new index and graph. Reordering in place outside a graph preserves captured field bindings.
- Start with cursor 1. Call `next_overlap` for closed AABBs or `next_ray` for finite segments. Consume any nonnegative row and its source ID, **including the result with cursor zero**, and stop at zero. One query thread can stream all candidates without allocating a result list. When materializing a list, count every match, check capacity and retry before consuming an incomplete row. Enumeration order can change. In the example, instance ID times face count plus face ID must fit i32.
- For rays, use finite, normally scaled inputs and preserve the supplied parameterization. The conservative slab entry only gates traversal. Each local mesh receives the original closed interval. Do not select an instance by box entry. Apply material rules and final ties in the consumer. Box tests cannot repair precision lost during inverse transformation.
- For contact, the caller owns inflation, adjacency, material masks, pair symmetry, distance and capacity rules. The example expands the query only. Endpoint extrema cover linearly moving vertices. Rotational sweeps require a different bound.

Allocation, the rotated heap leaf offset and native Morton sorting are shared with the mesh tree. The mesh refit and nearest traversal remain independent. An all-match cursor always descends left first and climbs through completed right children. The heap path encodes pending siblings without an auxiliary stack. The index stores 56 logical bytes per box (two 3-vectors per node, 2n slots, order and IDs), plus 24 bytes in the caller input. Explicit reorder adds 8 bytes per row for keys and values and a backend sort workspace. It fits the old order to determine the domain, sorts, installs rows and refits. There is no automatic threshold or host readback for refit.

## Single-machine measurements

One 128-face washer, per-copy poses, primary and collinear finite shadow rays. The 512-copy cases use 4,096 rays each, the rest 256. Base uses a regular layout, drift changes heights, shuffle permutes the original centers and dense stacks the copies in depth. Each measured full frame resubmits the same selected configuration, updates boxes and runs the complete mesh queries. Only tree paths refit. Candidate sets and hits are checked against the scan, with traversal counts collected separately. The JSON includes isolated query, phase, cold-start and readback timings.

The first three timing columns are synchronized p50/p99 milliseconds, 4 × 32 warm samples per method. Scan and fixed order alternate. Sorted order runs separately **after** an explicit reorder. The last column compares measured median totals for one update plus eight query batches with one final sync (16 samples per alternative). It includes the cost of refitting or reordering from the original layout. Timings exclude image rendering.

| Device | Copies and layout | Scan | Fixed order | Sorted order | Eight batches, refit → reorder |
|---|---|---:|---:|---:|---:|
| x64 | 8 base | 0.395/0.576 | 0.440/0.572 | 0.422/0.606 | 1.939 → 2.415 |
| x64 | 64 drift | 0.308/0.495 | 0.306/0.528 | 0.306/0.407 | 1.694 → 2.214 |
| x64 | 64 shuffle | 0.307/0.439 | 0.361/0.563 | 0.306/0.457 | 2.277 → 2.317 |
| x64 | 512 base | 2.500/2.802 | 0.956/1.213 | 0.934/1.109 | 5.718 → 6.104 |
| x64 | 512 drift | 2.530/4.322 | 0.981/1.200 | 0.981/1.206 | 6.282 → 6.822 |
| x64 | 512 shuffle | 2.550/2.847 | 2.646/2.867 | 0.947/1.113 | 20.101 → 7.366 |
| x64 | 32 dense | 3.070/3.703 | 3.193/3.749 | 3.253/4.229 | 24.163 → 24.511 |
| CUDA | 8 base | 0.283/0.572 | 0.280/0.496 | 0.241/0.473 | 0.908 → 1.485 |
| CUDA | 64 drift | 0.464/0.627 | 0.316/0.590 | 0.237/0.582 | 0.901 → 1.477 |
| CUDA | 64 shuffle | 0.387/0.607 | 0.278/0.577 | 0.308/0.505 | 1.147 → 1.842 |
| CUDA | 512 base | 0.543/0.786 | 0.251/0.578 | 0.252/0.614 | 1.185 → 2.004 |
| CUDA | 512 drift | 0.541/0.736 | 0.348/0.541 | 0.351/0.534 | 1.025 → 1.632 |
| CUDA | 512 shuffle | 0.524/0.790 | 0.607/0.855 | 0.349/0.555 | 2.811 → 2.019 |
| CUDA | 32 dense | 0.970/1.336 | 1.088/1.660 | 1.090/1.560 | 6.814 → 7.739 |
| Vulkan | 8 base | 0.462/0.972 | 0.356/0.877 | 0.356/0.548 | 1.594 → 2.102 |
| Vulkan | 64 drift | 0.758/1.143 | 0.417/0.750 | 0.393/0.640 | 1.501 → 2.010 |
| Vulkan | 64 shuffle | 0.650/0.910 | 0.432/0.866 | 0.409/0.706 | 1.759 → 2.058 |
| Vulkan | 512 base | 0.791/1.182 | 0.400/0.696 | 0.411/0.824 | 1.533 → 2.099 |
| Vulkan | 512 drift | 0.796/1.331 | 0.397/0.676 | 0.418/0.879 | 1.555 → 2.087 |
| Vulkan | 512 shuffle | 0.802/1.842 | 0.758/1.078 | 0.418/1.051 | 3.784 → 2.103 |
| Vulkan | 32 dense | 1.456/1.848 | 1.531/2.113 | 1.591/2.423 | 10.242 → 10.761 |

On the 512-copy shuffle, 511 leaf slots changed. Node tests fell from 1,551,584 to 76,210 with the same 3,754 candidates. For 64 shuffled copies, 16,238 fell to 3,120 with 214 candidates, yet eight batches did not recover the sorting cost. The dense case kept all 7,488 candidates and the same 14,764 tests. Results do not establish a general automatic rebuild criterion.

The GPU was an RTX 4060 Laptop. On the 512-copy shuffle, the CPU/CUDA/Vulkan median costs for writing boxes were .088/.034/.115 ms, refit .071/.154/.204 ms, complete reorder .592/.966/.755 ms and separate 256 KiB result readback .025/.108/.323 ms. The sort workspace reported 4096/10496/10244 bytes. Initial index construction for the first 512-copy case took 138/146/39 ms, first sort 75/62/18 ms and first indexed frame 469/495/256 ms. Cold timings include lazy compilation and allocation and depend on order. Reuse the index across frames. No default backend or public geometry policy changes.
