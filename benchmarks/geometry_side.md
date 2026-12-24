# When a closest point supplies a side

Run from the repository root with the matching Python and native runtime.

```sh
python python/taichi_forge/examples/features/surface_side.py cpu
python -m pytest -q tests/python/geometry/test_geometry_side.py
python -m benchmarks.geometry_side cuda side.json
python -m benchmarks.geometry_side cuda strict.json --strict
```

Use separate processes for `cpu`, `cuda` and `vulkan`. The benchmark disables fallback.
Its JSON records the actual device, timings and the worst distance input in each group.

## Scope

The example consumes one existing scan or BVH hit. It assumes one embedded, closed,
coherently oriented solid in a local coordinate frame. The caller must establish
embedding after deformation. The link and orientation diagnostics leave
self-intersection unchecked. The default caller flag disables signing.

* Qualify logical positions **after** f32 storage. Reject zero area and small
  twice-area / longest-edge² (≤ 0.001). An independent range guard keeps
  the corner-angle computation away from f32 underflow and overflow.
  A small well-shaped face can pass. Rescaling cannot restore a lost gap.
* Test the projection of every incident unit normal on the normalized feature sum.
  Requiring cosine > 0.05 bounds the norm of the unnormalized sum from below
  by 0.05 times the total positive weight. This intentionally excludes some
  legitimate folds. Algebraic volume then supplies the global winding multiplier.
* Refresh geometric normals and refit the tree from the same physical positions.
  Read face and opposite-edge tables by source face, logical vertices by compact
  row, and coordinates by mapped row. UV and shading slots stay independent.
  A vertex takes precedence over its incident edges.
* `valid` concerns the distance. `zero` means the query coincides with its stored
  witness, subject to rounding. `local_side` follows the input winding.
  Only use `signed_distance` if `signed_valid` is true (negative inside).
  Small or conflicting projections on the feature and supporting face, misses,
  unavailable qualification and zero witnesses all leave the sign unresolved.
  Handle the boundary separately and send uncertain points to the caller's
  classifier. The f32 guards are empirical. Do not interpolate across unknown signs.

Host qualification recomputes diagnostics and normals for a new shape from host
coordinates. It is suitable for known assets and validation. Device-only deformation
requires a separate guarantee from the caller or disabling this shortcut.
The example adds no automatic readback or public query mode.

## Synthetic checks

The reference uses f64 plane and finite-edge minima and oriented solid angles on
the actual stored triangles. Rays use independent linear solves. Tests include
permuted vertex storage and face rows, independent charts, reversed winding,
A/B/A binding and in-place deformation in JIT and Graph.

On x64 and an RTX 4060 Laptop (CUDA and Vulkan), each scan and BVH run with
fast math on and off gave the following counts. Repeated frames are included.

| Group | Queries | Correct definite | Unresolved | Zero witness |
|---|---:|---:|---:|---:|
| Unique interiors | 672 | 672 | 0 | 0 |
| Edge / vertex / near edge | 28 | 28 | 0 | 0 |
| Tied minima | 8 | 8 | 0 | 0 |
| Tangent to a supporting face | 8 | 4 | 4 | 0 |
| Exact boundary | 12 | 0 | 0 | 12 |
| Near zero | 8 | 0 | 8 | 0 |
| Bore and inner wall | 15 | 15 | 0 | 0 |
| Coincident opposite triangles | 4 | 0 | 4 | 0 |

No definite sign errors were observed. The maximum distance error divided by
the winning triangle's longest edge was below 2.49e-7. All 672 finite rays
recovered the reference source ID. Maximum reprojection error was below
1.08e-6 in the same units. A tangent witness can lose the supporting-face
test depending on the selected face. These counts do not certify arbitrary soups.

For the 2,208-face sphere with 96 queries, the feature tables add 79,512 logical
bytes over ordinary corners (opposite IDs, edge and vertex normals).
Each call below ends with a synchronization. Refresh and refit average five
warm submissions and query averages ten, excluding reference work and readback.

| ms, fast math | Host qualification | Refresh | Refit | Scan | BVH |
|---|---:|---:|---:|---:|---:|
| x64 | 14.18 | 0.387 | 0.140 | 13.31 | 0.244 |
| CUDA | 14.68 | 0.270 | 0.192 | 1.63 | 0.278 |
| Vulkan | 15.76 | 0.264 | 0.234 | 2.06 | 0.495 |

Host qualification dominates these small batches if repeated every frame.
The numbers characterize this example only. No existing query or runtime default changed.
