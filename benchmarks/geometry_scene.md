# Repeated closed meshes for sweeps and picking

Private experiment. Run from the source checkout with the matching runtime on the import path.

```sh
python -m pytest -q tests/python/geometry/test_geometry_scene.py
python benchmarks/geometry_sweep_store.py
python benchmarks/geometry_scene.py cpu
python benchmarks/geometry_scene.py cuda
python benchmarks/geometry_scene.py vulkan
python benchmarks/geometry_scene.py cuda --affine
```

## What is shared

`_scene.Assets([solid, ...])` packs the local vertices, original face rows, Mesh BVH leaf order
and node bounds of each distinct `_solid.Solid` once. The original snapshots stay alive.
`Instances(assets, stable_ids, asset_slots, poses)` owns a separate top-level `ti.geometry.BoxIndex`
and generation per world. A pose is a stored f32 forward 3×4 transform with positive
determinant and linear entries of magnitude at most two. Use native f64 and disable fast math.
A mirror or singular transform is rejected. Rounded rotations, shear and anisotropic scales use
the same forward interval transform and world metric. Translation is subtracted in f64.

The orientation check uses the exact sign of the stored matrix. A single map goes
directly to the integer predicate. A batch first evaluates three cofactor terms in f64.
Each product of two stored f32 entries is exact. Each term then incurs at most four
roundings through subtraction, multiplication and the final additions. Nonzero entries
are bounded between 2^-80 and 2 in magnitude, so even a nonzero difference of triple
products (a multiple of 2^-309) is well inside the f64 normal range.

Let S be the sum of the absolute values of the three exact terms and e = 2^-52.
The absolute determinant error is at most ((1 + e)^4 - 1) S. The computed sum A of
absolute terms is at least (1 - e)^4 S by the same operation count. Thus 8 e A bounds
the error. Only a result strictly above this bound bypasses the integer predicate.
Every other row retains the original sign test, including exact zeros and reflections.

Serialize updates with queries. `update(ids, poses, slots=...)` scatters the changed records
and refits the whole top level. If the entire ID vector matches a contiguous range of
storage rows, host copies use that range. The IDs themselves need not be consecutive.
All other orders use the same per-ID lookup and duplicate check. Invalid input leaves
previous snapshots usable. If device scatter or refit fails, reconstruct the binding.
Asset replacement selects another packed slot. A different
catalogue or instance count needs a fresh binding. The index is a kernel template, so a fresh
world can incur compilation. In-place reorder preserves logical IDs. Returned arrays are host
snapshots. A later query does not overwrite them. Interpolation rejects a foreign or outdated
snapshot after an update, including a slot change. Tables passed to `interpolate` are indexed
by asset slot, original face, then original corner. Transform normals separately at the consumer.

## Two different candidate sets

Both batches take eight stored f32 values per row. Outward query envelopes are computed on
the host from the original operands. The device streams every overlapping placement, forward
transforms visited local boxes and transforms only tested triangles. Each batch uses one query
kernel. Bounds and contacts follow the guarded f64 model of the single-shell sweep. No formal
all-input floating point certification is claimed.

* `sweep` uses two world endpoints, radius and margin. The sphere is closed and time runs
  from zero to one. The body stays fixed during the segment. Initial surface overlap can be
  established by a feasible distance upper bound. A separate parity ray covers enclosed centers.
  Deep interior, doubtful signs and grazing starts can need a retry. A pending lower bound at
  or before the earliest confirmed upper bound blocks the winner. An unresolved start on another
  instance also blocks a known initial witness. Use the minimum lower bound across contenders.
  A confirmed event reports a representative at the upper bound. Overlapping brackets mark
  ambiguity. Equal upper bounds break ties by stable instance ID then original face.
* `pick` takes origin, direction and a finite closed interval, including negative depths.
  Zero direction and coplanarity miss. Filter per original face with 0 for excluded, 1 for
  two-sided and 2 for front-only. These flags have no effect on solids. A ray accepts by signed
  endpoint tests before reporting f32 depth. Order by that depth, instance ID, then source face.
  A rounded winner never shortens the remaining ray. Near edges and endpoints can require
  the integer retry. Consumer-specific transparency and cutouts stay outside this experiment.

Check state before using any label. A missing label is -1. An exhausted placement limit
returns UNKNOWN with no usable sweep prefix. The optional `exact_budget` counts whole unknown
rows in input order. CPU retry rechecks all overlapping placements, including candidates
omitted by capacity, using integer feature roots or signed ray determinants. It can be expensive.
The last six counters are top nodes, visited placements, bottom nodes, transformed triangles,
doubts and overflow. They describe the first pass only.

## Time versus stored position

Seed 502371 gives 2692 hits among 4096 axial probes. All downward-rounded f32 fractions
precede the exact root. Staged f32 position reconstruction on x64 overshot 416 times
(maximum 0.11836 nm). CUDA and Vulkan on the RTX 4060 Laptop both overshot 413 times
(0.11152 nm), matching the single-rounding control in count and maximum.
At row 26 the fraction is 0.026966692879796028 and the reconstructed gap is −0.01175 nm.
Treat the fraction as a time bound only. For hard separation, check the actual quantized
position, back off and check again or retain the previous verified state. A consumer accepting
a positional tolerance needs to account for its units and scale.

## Cost on one laptop

One 320-vertex, 640-face sleeve, 16 placements, 256 queries of each kind. Thirty warm samples
per cell after three warmups, rotating timing order. Milliseconds p50/p99, including
validation, transfers, host output and synchronization. Both GPU backends use the same
RTX 4060 Laptop through different APIs, with backend fallback disabled.
The serial sweep submits the full batch to each expanded placement. Grouped sweep gets
precomputed candidate lists for free. Both exclude final cross-call reduction. The frame
changes one pose, refits once, then sweeps and picks. Reuse4 does four such pairs per update.

| Layout | Backend | Serial sweep | Grouped sweep | Shared sweep | Pick | Update | Frame | Reuse4 |
|---|---|---|---|---|---|---|---|---|
| Sparse | CPU | 25.76/34.76 | 24.44/29.64 | 2.98/4.78 | 1.84/2.48 | 1.03/1.97 | 5.93/8.37 | 19.43/23.14 |
| Sparse | CUDA | 50.28/55.69 | 63.67/66.57 | 8.25/10.59 | 2.11/3.75 | 1.37/2.25 | 11.37/14.09 | 42.43/44.97 |
| Sparse | Vulkan | 44.77/101.90 | 62.05/69.69 | 8.70/9.76 | 2.00/3.81 | 0.83/3.22 | 11.70/12.99 | 43.71/54.56 |
| Overlap | CPU | 57.18/64.45 | 56.61/69.54 | 6.18/8.57 | 19.05/24.24 | 1.17/1.56 | 27.91/33.33 | 108.85/133.01 |
| Overlap | CUDA | 135.02/140.96 | 135.80/141.69 | 37.66/39.88 | 17.57/20.40 | 1.42/2.95 | 58.48/62.45 | 235.98/240.00 |
| Overlap | Vulkan | 144.23/158.80 | 143.36/158.69 | 39.68/41.20 | 19.08/21.17 | 0.90/2.94 | 61.34/68.15 | 253.97/257.04 |

The first sparse run includes compilation. In CPU, CUDA, Vulkan order, packing after
Solid took 3.7/4.3/11.0 ms and binding took 108/100/152 ms. The first sweep cost
1133/1326/1368 ms and first pick 274/319/283 ms. Replacing one expanded placement
took 3.29/3.54/2.34 ms at warm median. Keep the binding across frames.

The retained Solid accounts for 60,160 B. The additional packed data costs 47,360 B once
and each world adds 136 B per placement. Sixteen expanded placements add 1,105,920 B
versus 49,536 B for the shared path including packing. Payload counts exclude driver and
allocator overhead. External query, envelope and result arrays total 184 B per row.
Python-traced warm call peaks were 66–67 kB for sweep and 76–77 kB for pick at 256 rows.
The exact retry can use additional host memory.

For sparse and overlapping scenes respectively, the sweep processed 254 and 4086
placement candidates, 29,404 and 89,038 local nodes, and 2696 and 5196 triangles.
Picking tested 4268 and 68,497 triangles. All 256 rows per layout resolved on device.
For each backend the first 32 rows per layout were checked against all placements.
The 56 contacts had no false positives, misses or time enclosure failures. All 51
unambiguous labels agreed. Independent f64 solves found 52 ray hits with matching
labels and reported depths. The maximum ray weight difference was below 4e-14.

The separate `--affine` check uses five tilted, sheared boxes. Across 512 rows
per backend it found 266 clear, 196 entering and 50 initially occupied. Twelve rows
needed exact retry. All final states and time enclosures agreed. All 141 unambiguous
instance and face labels agreed. Weights at the feasible upper endpoint differed
from entry weights by up to 1.72e-6. Reconstructed entering witnesses had at most
3.2e-16 positive gap. The 173 signed-interval ray hits agreed with exhaustive solves.
Top-level reorder preserved the tested results.

Keep this as an optional batch check. Fewer submissions, different output work and
cross-placement pruning all affect the comparison. These numbers do not isolate the
cost of a triangle test. CPU was fastest for the measured combined frames. High overlap
makes picking particularly expensive. A single placement can use the existing sweep
without the extra packing and index.
