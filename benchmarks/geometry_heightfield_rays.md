# Finite rays on the stored bilinear graph

Internal experiment. The existing Heightfield, host query, triangle mesh and
rendering defaults are unchanged. Run from the source tree with the Forge runtime
on the path.

```sh
python -m benchmarks.geometry_heightfield_rays cpu
python -m benchmarks.geometry_heightfield_rays cuda
python -m benchmarks.geometry_heightfield_rays vulkan
python -m pytest -q tests/python/geometry/test_geometry_heightfield_rays.py
```

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_rays import first

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
f = Heightfield(np.array([[2, -4], [-1, 2]], "f"), (0, 1), (0, 1))
q = np.array([[0, 1, z, 1, -1, 0, 0, 1] for z in (-2**-54, 0, 2**-54)], "f")
result = first(f, q).check()
print(result["kind"], result["t"], result["reviewed"])  # cross, touch, miss
```

## Contract

Each f32 row holds origin, nonzero direction and a closed parameter interval.
Direction need not be normalized. The domain is the open surface over the
closed XY rectangle, with no side walls. The initial sign is that of z minus
height at the first point inside XY. It is zero on the graph or if there
is no XY interval. Check `kind` before using the result.

- `raw` records the filter decision (1 simple crossing, 0 miss, -1 uncertain,
  -2 traversal limit, -3 range). `visits` counts tested cell polynomials.
  `reviewed` indexes the rows sent to the rational host query in original
  order. `host_visits` counts its cell visits, starting over at domain entry.
- `kind` follows Heightfield.first, including touch, boundary, endpoint and
  level. A shared cut belongs to the earlier chord in increasing t. Along a
  knot or on a singleton, choose the increasing coordinate side where available.
  `cell` gives (row, column). Weights in 00,10,01,11 order reconstruct `point`.
  Upward geometric normals use the patch derivatives at that witness.
  Shared knots have NaN for the single normal and a sparse `incident` entry
  keyed by each adjacent cell, even when slopes agree.
- `budget` limits device visits per row. `review` caps retries across the
  batch. `host_budget` bounds host visits per retry. Unresolved rows keep
  `unknown`, invalid cell and NaN geometry. Never use infinite t alone to
  decide a miss. Use `verify_all=True` for host decisions throughout or call
  the existing host method directly. The snapshot owns its stored nodes and
  cached range flag. Replace it through `replace` and check the batch before use.

## Filter and limits

Native f64 with fast math disabled. Nonzero input magnitudes outside
[2⁻⁶⁰, 2¹²] bypass the filter, including a whole snapshot if a node is out of
range. Clip in XY, binary search the entry cell and recompute each next cut
from the actual knot and the original ray. Close or unordered cuts go to
review. No triangle hit is required.

On each chord write the signed residual as a quadratic in Bernstein form
with controls a,b,c, flipping sign to make a positive. With the error guard
subtracted from all three, positive end controls and either a positive middle
control or ac > b² imply strict separation by completing the square.
Otherwise propose s = a / (a − b + √(b² − ac)). Require a positive then
negative guarded residual strictly inside the chord around s. A quadratic
starting positive cannot have an earlier crossing or tangency as well.
Only a separated prefix can advance to the next cell.

The 2⁻⁴² relative guard scales with absolute coordinate terms before
cancellation. Local coordinate guards divide by stored knot spacing. The
residual guard includes four times the largest corner magnitude times the
sum of the two local guards. This also covers the midpoint reconstruction
in the tested cases. Probe half-width is limited by 2⁻²⁸ in t and each
world coordinate, 2⁻²⁶ in each local coordinate and 2⁻¹⁴ of the chord.
This is a floating-point filter, without a backend-wide directed-rounding
proof. The widths describe the probes, not certified error bars on normals
or positions. Thin cells and steep slopes can amplify witness error.
Only resolved host classifications use the rational contract. Their
reported coordinates still round to floating point.

The independent check intersects per-axis slabs, enumerates overlapping
cell pairs and solves the global power polynomial with rational endpoint
comparisons, integer discriminants and 120-digit decimal reconstruction.
It shares neither traversal nor root isolation with the query. At the
saddle above, adding z to 1 in binary64 loses the distinction between all
three rows. The guard sends them to host review. A dense batch on grid
lines can similarly spend nearly all its time there. Keep strict or sparse
queries on the host when this dominates.

On x64, RTX 4060 Laptop CUDA and Vulkan respectively, the synthetic
1,024-ray oblique batch took 1.62, 1.78 and 2.36 ms median over 31 warm
host-to-host calls with synchronization. Each visited 9,681 chords,
returned 649 crossings and 375 misses and needed no review. All 83 knot
rays used review (41.58, 43.86 and 43.27 ms median). All three fixtures
matched the independent check on each backend. These are query samples
from a shared development machine, without a rendering or throughput claim.