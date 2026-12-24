# Tet4 material points and embedded triangles

Use direct indices for a surface that already follows the volume boundary
triangulation. A different triangulation can cross cells even when all its
vertices coincide with volume nodes. A linear triangle then misses kinks of
the continuous piecewise-linear volume field.

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_tet_embedding import example
from taichi_forge.geometry._material.tet_embedding import TetIndex

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
x, t, corners = example()
mesh = ti.geometry.Mesh(x, t)
binding = TetIndex(mesh).split(corners)
u = np.zeros_like(x)
u[:, 2] = abs(x[:, 0])
current = mesh.with_positions(x + 0.125 * u)
binding.validate(current)
frame = ti.Vector.ndarray(3, ti.f32, shape=len(binding.cells))
binding.interpolate(current, current.positions, frame)
print(frame.to_numpy().reshape(-1, 3, 3))
forces = binding.transpose(binding.reference_load([[0., 0., 1.]]))
print((forces * u).sum())  # 1/6
```

## What is bound

* `TetIndex(mesh)` snapshots reference positions in physical storage order.
  `locate(points)` takes f32 XYZ rows. `split(corners)` takes f32 triangles
  of shape (n,3,3). Both use the existing device box index for broad phase
  and host integer predicates on the stored bits for construction.
* The cell table uses logical connectivity. `cells` identifies original
  rows, `weights` follows local order and `indices` identifies physical
  storage after applying the mesh permutation once. Point ties require
  identical sparse logical interpolation rows. The lowest incident cell
  wins. Coincident, disconnected material is ambiguous.
* For triangles, the four barycentric inequalities of each cell clip the
  original triangle in its own parameter plane. A shared patch with
  identical material ownership contributes once. Overlap checks include
  edges and vertices. The sum of positive-area fractions must be exactly
  one **before** conversion to floating point. Missing coverage, conflicting
  ownership, degenerate input, candidate overflow or excess output pieces
  raise an error without a partial binding.
* Every three consecutive rows form one render triangle. `source`,
  `source_weights` and `fraction` give the original triangle, its corner
  interpolation and the piece's reference area fraction (repeated per row).
  `boundary_face` is the original all-face ID on a boundary facet, or −1
  otherwise. Compose a ray hit's weights with the three source weight rows
  to recover original corner attributes. Keep independent rows across
  material seams. Recompute geometric normals in the current pose.

## Lifetime and loads

Keep the binding while the topology and material labels are fixed. Check
`validate(mesh)` on each new pose before using it. This explicit synchronous
readback checks all cell determinants relative to reference winding. It
detects collapse and inversion. It cannot certify global injectivity or
resolve conditioning problems in nearly flat cells. A fresh topology needs
a fresh binding. `refit` updates only the search index. Calling `split` or
`locate` again at fixed spatial coordinates can pick different material.

The host `gather` and `transpose` use f64 weights. Device `interpolate`
reads a physical vec3f Field or Ndarray and writes a separate vec3f Ndarray.
`scatter_add` atomically adds embedded vec3f Ndarray loads into a physical
vec3f Ndarray. Clear it first for a new accumulation. These calls use f32
weights and do not repeat the pose check. Atomic summation order can vary.

`reference_load` takes **integrated totals**, uniform per reference
triangle. Each piece corner gets one third of its fraction of the total.
For current-area density, compute current triangle areas and supply the
resulting corner loads explicitly. The transfer assumes a specified load
distribution. Equal net force and moment alone do not determine one.

## Checks and costs

Run `python -m benchmarks.geometry_tet_embedding cpu --reps 32` or substitute
`cuda` or `vulkan`. Run `python -m pytest -q tests/python/geometry/test_geometry_tet_embedding.py`
for the contract tests.

The two-cell test gives midpoint values 0 and 1/2, and work 1/6 and 1/3,
for the split and corner-only interpolants respectively. Both pass their own
transpose check. Adding one eighth of the field to position makes the same
ray report depths 1 and 0.953125. The independent check solves rational
4×4 systems at 153 points per source triangle. On the 12-cell irregular
fixture the largest observed interpolation difference was below 6e−16 on
306 probes. The two triangles produced 26 pieces (78 rows). Moving the
interior node to (0.875, 0.125, 0.125) kept all cell orientations but changed
the current moment substantially. The moving binding and spatial relocation
therefore answer different questions.

Hot p50/p99 in ms, synchronized at both ends, 32 samples after two warmups.
Full calls include position and velocity uploads, interpolation, scattering
and three array returns. Embedded calls also validate the pose. Relocation
refits and clips in the deformed pose, then uploads new weights and loads.
The direct control uses two matching boundary faces. The two embedded
methods use the same two independent source triangles.

| Backend | Direct full | Corners full | Split full | Relocate full |
| --- | --- | --- | --- | --- |
| x64 | 0.148/0.277 | 0.399/0.596 | 0.452/0.775 | 6.48/7.86 |
| CUDA | 0.148/0.238 | 0.300/0.413 | 0.329/0.552 | 6.86/7.80 |
| Vulkan | 0.898/1.285 | 1.075/2.182 | 1.021/2.115 | 8.98/10.67 |

The two GPU runs used an RTX 4060 Laptop. With the reference index already
built, split construction took median 4.78/4.99/5.79 ms respectively.
Device map payload was 2,496 bytes versus 192 for six corners. Peak traced
host allocation for split construction was about 60 kB, excluding driver
and compiler allocations. These measurements cover small meshes. Box
candidate counts, clipping and fragment growth limit larger workloads.
