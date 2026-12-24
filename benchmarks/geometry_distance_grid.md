# Sampling a local mesh distance grid

This example combines an existing surface BVH, geometric feature normals
and regular-grid stencils. It makes the source of a sign decision explicit.
It has no effect on default mesh queries.

```sh
python python/taichi_forge/examples/features/mesh_distance_grid.py cpu
python -m pytest -q tests/python/geometry/test_geometry_distance_grid.py tests/python/geometry/test_geometry_grid.py
python -m benchmarks.geometry_distance_grid cuda audit.json
```

Run the audit separately with `cpu`, `cuda` and `vulkan`. Fallback is disabled.

## Ownership and validity

`ShellGrid` in the example owns one topology, storage permutation, BVH, corner
tables, position buffer and lattice. Supply local coordinates in logical
order and call `rebuild(positions, revision, embedded=True)` only for a known
embedded, coherent, single closed shell. Topology checks alone cannot
establish that a deformation avoided self-intersection. Without this
assurance, the example still computes unsigned distances.

Use a fresh revision on every edit, including in-place writes and switches
between buffers. The caller owns that token. A mismatch rejects a query,
but reusing an old token cannot detect a stale grid. Serialize changes
and submissions. Rebuild the entire volume even when displacement looks
local. Use another instance for a different topology, permutation or layout.

* `first` locates index zero. For a cell-centered grid pass the lower
  corner plus half a step. The physical box may extend beyond the samples.
  Preserve any application domain checks separately.
* `abs(values)` is unsigned where finite. Zero indicates a coincident f32
  witness. `local` follows the winding of the selected feature, with zero
  indicating no side. Only a nonzero `mask` authorizes reading `values` as
  signed, negative inside. An infinite distance denotes a missing witness.
* `clearance` is a radius for classification only. Never use it as distance,
  penetration, density or an interpolation error estimate. Query results
  of zero need the caller's exact test. Confirm both signs of a decision
  separately when measuring coverage.

The four arrays occupy 16 bytes per sample. The position buffer uses 12
bytes per vertex in addition to the mesh. Construction decodes flat indices
in chunks of at most 32,768 by default and stores no XYZ query grid. Grid
and query counts are limited to signed 32-bit indices. A batch of N resident
vec3f points with i32 decisions adds 16N bytes. BVH and corner tables,
allocator overhead, compilation and host qualification are separate.

## Why a clearance test can defer

A point and a trusted sample have the same side if the segment between
them is shorter than the sample's distance to the boundary. For each
sample this reference implementation takes the minimum L-infinity distance
to **all** triangle AABBs. Each box contains its triangle and Euclidean
distance dominates L-infinity distance. The winning face alone would give
no such global guarantee. Overlapping boxes can make the minimum zero.

The BVH supplies the closest witness. The local sign must agree with a
separate sum of oriented solid angles before the sample can vote. This
verification costs O(samples × faces). The positive box gap is stepped
down one f32 value and the strict radius test includes a numerical margin.
A conflict, equality or absence of supporting votes defers. Bounds in
exact arithmetic do not certify winding, floating-point arithmetic, or
the embedding assumption. These implementation guards are empirical.

Regular-grid interpolation now reconstructs fractions locally from the
stored cell endpoints. Rounding a global quotient to a node can otherwise
silently discard a masked neighbour. A non-node whose interior fraction
cannot be represented strictly between zero and one is rejected.
Derivatives use the declared steps. This trades extra CPU work for
correct dependency checks. See [the sampling contract](geometry_grid.md).

## Reproduction results

The audit permutes physical rows and face order. It checks 512 of 3,315
grid samples per object by independent f64 plane and segment minima,
barycentric reconstruction, and oriented solid angles. Two different
512-point batches reuse the same field. Counts below combine those batches
per backend and matched on x64 and an RTX 4060 Laptop using CUDA and Vulkan.

| Shape | Raw interpolation sign errors | Band deferred | Interval deferred | Clearance deferred |
|---|---:|---:|---:|---:|
| Sphere | 3 | 492 | 41 | 204 |
| Tilted plate | 8 | 199 | 14 | 210 |
| Annulus | 7 | 266 | 23 | 34 |

No wrong definite decisions were observed for these filters. On the tilted
plate, clearance made **no definite inside decisions**. A thin region
can pass entirely between layers. Maximum checked unsigned error divided
by local face length was below 6.58e-7, and witness distance error was
below 3.38e-7. The analytic sphere itself disagreed with the triangulated
surface at four query points. The triangles define the reference.

Sphere costs in ms. Setup includes allocation and BVH construction. The
first build includes compilation. Warm builds average three synchronized
calls. Screening is the mean across two batches of eight synchronized
resident calls per batch. It excludes readback and deferred work.

| Backend | Setup | First build | Warm rebuild | Screen 512 |
|---|---:|---:|---:|---:|
| x64 | 285.66 | 631.09 | 41.23 | 0.280 |
| CUDA | 323.15 | 667.64 | 5.19 | 0.180 |
| Vulkan | 147.10 | 293.74 | 6.80 | 0.394 |

There is no general speedup claim. Compare construction plus all batches,
including exact fallback, with a direct BVH or other correct classifier
before choosing to cache a grid.
