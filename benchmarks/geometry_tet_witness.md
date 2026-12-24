# Frozen contact witnesses on embedded Tet4 surfaces

Keep the direct vertex map for matching boundaries. On a different
triangulation, bind the reference surface once as described in
[the embedding example](geometry_tet_embedding.md). Resolve a contact
on a current piece and pull its barycentrics back through that binding.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._material.tet_embedding import TetIndex
from taichi_forge.geometry._material.tet_witness import WitnessFrame
from benchmarks.geometry_tet_embedding import example
from benchmarks.geometry_tet_witness import sphere

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
x, t, q = example()
m = ti.Mesh(x, t)
b = TetIndex(m).split(q)
v = np.zeros_like(x)
v[:, 2] = abs(x[:, 0])
current = m.with_positions(x + v / 8)
frame = WitnessFrame(b, current, owner=1)
raw, rows = sphere(frame, np.array([0., .25, -1/64]), 1/32)
speed, nodal = frame.transfer(current, rows, v, [[0., 0., 1.]])
print(len(raw), len(rows), rows[0].gap, speed, nodal[:, 2])
# 2 1 -0.015625 [[0. 0. 0.]] [0.75 0.25 0. 0. 0.]
```

## Contract

* Private, synchronous replay. Use one frame per owner and binding. Call
  `refresh(mesh)` on every step, reset or change of pose. It validates
  the pose, freezes positions and invalidates all prior rows, including
  on failure. Both transfers check the epoch, topology identity and current
  position values before writing. Concurrent mutations are unsupported.
  The caller owns the other body's pose, contact lifetime and velocities.
  Advance the frame even for a stationary mesh when the other body moves.
* `witness(piece, barycentric, normal, gap, target)` takes a compact piece
  row, three coordinates in piece order, a unit direction, signed gap and
  a stable opposing shape ID. Source face and source corner coordinates
  are separate from the volume cell and sparse physical node row. Keep
  distinct source attributes across seams. For the corner-only control
  pass consecutive triples from locate with `corners=True`, cell = −1.
* `distinct` bounds raw rows before deduplication. It retains a deterministic
  representative of matching incidence within one frame and object pair.
  It requires identical positive node sets, matching weights and direction
  (32 binary64 epsilons absolute), and matching gap (same relative bound).
  It never uses spatial proximity alone. This quadratic diagnostic leaves
  noisy near-duplicates and manifold selection to the caller. The sample
  sphere includes every touching piece and rejects an undefined direction.
* For frozen piece barycentrics c and corner-to-node map W the physical
  row is cᵀW. Accumulate repeated physical IDs **before** forming any
  quadratic response. Include prescribed velocities in the relative
  velocity, retain their share of the transpose for reaction bookkeeping
  and exclude fixed columns from the free response. The unit-mass FEM
  diagnostic below excludes rigid motion, elasticity and contact laws.
* Host transfer uses f64. Device `scatter_add(mesh, rows, impulses, out,
  scratch)` accepts host XYZ impulses and distinct vec3f Ndarrays for
  additive nodal output and overwritten piece-corner scratch. Clear out
  for a fresh sum. It applies the two transposes in sequence with the
  existing f32 atomic scatter. No intermediate node has its own mass.

## Reproduction

Run `python -m benchmarks.geometry_tet_witness cpu --reps 32` or use
`cuda` or `vulkan`. Run `python -m pytest -q tests/python/geometry/test_geometry_tet_witness.py`
for incidence, constrained work, re-triangulation, physical permutations,
coincident components, capacity and stale-write checks.

The folded example gives gaps −0.015625 and +0.03076737 for split and
corner-only geometry. Flattening the surface hides the miss. The contact
speeds remain 0 and 0.375 for the same test field. The squared nodal row
norms are 0.625 and 0.2734375. On an irregular twelve-cell mesh after a
large interior displacement, two source triangles become 26 pieces. Three
finite candidates yield two distinct rows. The benchmark checks f32 device
projections against an independent f64 plane and closed-edge search, then
solves the current cell system and checks the transpose.

Synchronized p50/p99 in ms on x64 and RTX 4060 Laptop, 32 samples after
two warmups. Construction starts with an existing reference index. Replay
includes pose validation, device interpolation and finite-piece queries,
host composition and deduplication, device scatter and nodal readback.

| Backend | Two-piece build | Two-piece replay | 26-piece build | 26-piece replay |
| --- | --- | --- | --- | --- |
| CPU | 2.158/2.426 | 0.797/0.976 | 4.368/6.004 | 0.961/1.355 |
| CUDA | 2.380/3.156 | 0.906/1.095 | 4.763/5.177 | 1.018/1.363 |
| Vulkan | 2.893/3.667 | 1.573/2.239 | 5.524/6.839 | 1.936/2.791 |

Device byte counts include binding IDs and weights, current corner buffer,
scratch and nodal output. They exclude the mesh, search tree, external
array staging and driver. Peak allocations printed alongside timings are
Python-traced bytes in a separate call. Small samples and synchronous
replay do not establish a real-time solver budget.
