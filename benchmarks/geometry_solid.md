# Occupied contact on the original mesh

Use the source BVH first for a new query. An existing, certified proxy
distance can answer some **decisions** more cheaply. A proxy hit by itself
is insufficient, and a proxy miss can also be wrong.

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_acd_cross import shifted
from benchmarks.geometry_acd_fit import choose, fit_case
from taichi_forge.geometry._collision.solid import Solid, UNKNOWN
from taichi_forge.geometry._collision.solid_screen import CertifiedSections

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
x, t = shifted()
u = Solid(x, t).place()
a = np.pi / 32
q = (np.array([[4.900, 0, 0, .1, 0],
               [4.910*np.cos(a), 4.910*np.sin(a), 0, .1, 0]]) * .001).astype("f")
h = u.nearest(q)
print(h.state, h.face, h.ambiguous)
print(u.interpolate(h, x[t]))  # source-order corner values
builder = CertifiedSections(ti.geometry.SurfaceTopology(len(x), t), x, max_error=35e-6)
result = choose(builder, fit_case(40), 32, policy="move").result
plan = builder.bind(u, result, len(q))
proxy, token = plan.measure(q)
decision = plan.classify(q, reuse=token, review_budget=2, exact_budget=2)
print(proxy.state, decision.state, np.flatnonzero(decision.state == UNKNOWN))
```

The source gaps are +5.902428 and −4.085601 µm. The corresponding proxy
gaps are −6.771814 and +6.871131 µm. Rechecking positive proxy hits alone
misses the second sphere.

## Geometry and results

* This internal experiment accepts one embedded closed manifold with outward
  winding, including through holes. Preparation checks vertex links, orientation,
  exact volume, degeneracy and intersections. It snapshots the existing mesh
  BVH, resolving physical permutations and traversal rows to source face IDs.
  Placements share that order and connectivity. Each owns translation-relative
  f64 vertices and conservative transformed node boxes. Construct a new
  placement after a transform change or a new asset after a source edit.
* `place` takes the forward 3×4 f32 map, with positive determinant and linear
  entries of magnitude at most 2. The stored bits define the geometry.
  Coordinates, map entries, radii and margins must be zero or have magnitude
  in [2⁻⁸⁰,2⁴⁰]. Native f64 and strict math are required. Each row contains
  world XYZ, nonnegative radius and nonnegative margin.
* `classify` tests the closed threshold r + margin and can exit at the first
  proven surface hit. `nearest` returns that decision, center membership, a
  shell witness and squared bounds for both the shell and the occupied set.
  Inside, occupied distance is zero even when the shell is far away. There
  is no signed penetration depth, internal seam or per-block manifold.
  A result of −1 is unresolved, 0 clear and 1 hit.
* The reported triangle minimizes the computed upper bound, breaking exact
  upper-bound ties by source ID. Overlapping candidate intervals set
  `ambiguous`, including shared edges and near ties. Its weights describe
  a feasible representative. The optional normal is a winding normal for a
  unique, well-conditioned triangle. The interpolation helper checks ownership
  and accepts source-order (faces,3,channels) values. At a discontinuity a
  caller must choose how to handle ambiguous picking. Never transfer a proxy
  normal or assume that an old construction fragment is the final witness.

## Decision and numerical limits

Each triangle uses the same feasible-weight distance enclosure as
[the compound query](geometry_compound.md). The support maximum needs only
its three vertices. A node is discarded for distance only when its guarded
box lower bound exceeds the current upper bound or threshold. Independently
traverse boxes intersected by a positive dyadic ray for center membership.
A strict crossing requires three consistent signs of projected oriented
edges and a forward plane intersection. Opposite strict edge signs exclude
the triangle. A possible graze leaves membership unresolved. This rule
avoids counting a shared edge twice. A proved shell hit still settles contact.

Using the compound scale M and binary64 unit roundoff e, box endpoints
come from positive and negative parts of the forward matrix acting on stored
f32 extrema. The six terms contain at most three nonzero products per row.
The absolute padding 4096eM dominates endpoint, translation and slab arithmetic
errors (smallest ray component 7/32). Projected edge and plane signs use
32768eM² and 32768eM³ respectively, covering the determinant expansions.
These guards affect confidence only. They never enlarge the contact radius.
The optional CPU budget lifts compacted unresolved inputs to an integer grid.
It uses rational closed triangle minima and a symbolic ray (1, ε, ε²) for
positive infinitesimal ε. Exact boundary membership is closed. The device
may leave more rows unresolved for thin features and small gaps.

## Reuse contract

The section builder's existing solid certificate bounds **both** directed
cell distances. Taking the maximum covers their unions. Only an accepted,
unchanged build on exactly this stored source can bind. Builder-private
receipts snapshot the emitted triangles, vertices, bounds and original
face lists. Repacks without matching provenance default to direct review.
The placement scales the bounds upward by the square root of the infinity
norm of the exact Gram matrix. For proxy distance interval [L,U] in length
units, and bounds a from source to proxy and b in reverse, use

    max(0, L − a) ≤ source distance ≤ U + b.

Take square roots before applying displacements. Round the interval outward
and guard the threshold separately. Only a strict lower separation or an
inclusive upper hit settles the decision. No implication about shell
distance or attributes follows. A reuse token refers to the latest private
copy of the evidence on one binding and the same stored query batch.
A stale token, oversized batch or absent certificate goes to source review.
Budget exhaustion leaves the remaining rows unresolved. Caller edits to
returned proxy values do not affect the cached bounds.

With `local=True`, the representative block can tighten the upper bound.
A feasible point on one of its linked original faces can also prove contact.
Failure to find such a point **always** continues to the full source BVH.
A local miss never excludes another block or face. Keep this as an experiment.

## Measurements

```
python -m pytest -q tests/python/geometry/test_geometry_solid.py tests/python/geometry/test_geometry_solid_screen.py
python -m benchmarks.geometry_solid cuda --seed 752309 --repeats 50
```

Repeat with cpu and vulkan. One RTX 4060 Laptop system, fallback disabled,
50 hot batches per column, p50/p99 ms including input handling, submission,
readback and host decisions. Reuse starts with a completed proxy measurement.
Fresh pays that measurement plus global filtering and full source review.
Nearest includes shell output. All other columns compare decisions.
The benchmark separately times explicitly synchronized upload, walk and
readback, reports cold costs and counts individual tests.

| Backend and asset | Direct | Nearest | Reuse | Reuse + local | Fresh |
|---|---:|---:|---:|---:|---:|
| CPU A | 12.12/15.99 | 19.60/23.07 | 12.84/15.44 | 14.33/20.32 | 24.74/30.38 |
| CPU B | 12.40/15.92 | 19.21/21.42 | 0.41/0.59 | 0.39/0.47 | 18.82/22.23 |
| CPU seat | 11.56/13.78 | 23.82/27.47 | 12.76/14.61 | 14.58/16.81 | 28.60/31.98 |
| CUDA A | 7.50/14.03 | 13.53/17.80 | 5.89/9.89 | 7.73/11.21 | 11.57/15.57 |
| CUDA B | 6.90/10.59 | 12.89/18.48 | 0.39/1.03 | 0.38/1.17 | 8.46/12.33 |
| CUDA seat | 5.72/11.33 | 12.89/16.45 | 5.98/10.29 | 6.44/10.51 | 12.78/16.77 |
| Vulkan A | 7.05/11.41 | 12.51/15.77 | 5.96/9.70 | 6.95/11.72 | 13.59/16.42 |
| Vulkan B | 7.02/10.89 | 12.60/16.40 | 0.21/0.56 | 0.20/0.48 | 11.57/16.75 |
| Vulkan seat | 6.56/11.84 | 13.04/21.78 | 5.91/8.75 | 6.46/13.71 | 15.83/30.09 |

A and B each have 4162 rows, seat has 4170. Source hits 757/757/708,
proxy hits 769/757/718. The 22 extra discrete positions do not establish
failure of an entire stroke. Global screening leaves 787/0/701 rows.
The extra local stage saves 102/0/99 of those rows but tests 22486/0/21240
source triangles. On A it removes just 249 full-tree leaf visits. Use
direct classification for new batches. Reuse is most attractive on B
where the existing distance certificate settles every row.

Eight seat queries cost 0.57/1.94, 2.49/6.68 and 2.56/5.30 ms directly
on CPU, CUDA and Vulkan. On 104 critical rows, 8 are undecided before
integer refinement. Full cached decisions with these eight CPU rechecks
cost 118.98/127.92, 139.82/162.15 and 143.40/147.77 ms (10 batches).
An independent finite-face, edge and solid-angle reference covered the
ordinary queries. All 384 scaled noncircular holdout rows were checked
with integer arithmetic. Each backend left 65 undecided, with zero
incorrect definite decisions. Explicit CPU resolution agreed on all rows.
