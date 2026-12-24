# Batched distance to packed convex solids

Internal experiment. Use this for checking a contact decision or finding a
nearby feature. Keep a manifold generator for simultaneous constraints.

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_compound import guide
from taichi_forge.geometry._collision.compound import Compound, UNKNOWN
from taichi_forge.geometry._collision.compound_exact import source_witness

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
parts, rows, x, t = guide("seat")
u = Compound(parts, len(rows), workers=8)
h = u.nearest(rows, exact_budget=4)
print(h.state[0], h.membership[0], h.part[0], h.triangle[0], h.weights[0])
print(np.sqrt([h.lower2[0], h.upper2[0]]), h.normal_valid[0])
print("pending", np.flatnonzero(h.state == UNKNOWN))
print("original surface", source_witness(x, t, rows[0, :3]))
print("any", u.overlaps(rows).state[0])
```

## Contract

* Pass outward closed convex triangle shells. Preparation checks topology,
  intersections, volume and every support on the stored f32 vertices. Asset
  topology is shared. An optional f32 array of shape (instances,3,4) gives
  forward linear maps and translations. The solid is their exact affine
  image, including any quantization of a rotation. Only positive determinants
  and linear entries of magnitude at most 2 are accepted. Supply finite
  values, zero or magnitude in [2⁻⁸⁰,2⁴⁰]. Native f64, strict math and i32
  indexing are required. There is no implicit change of backend.
* `update(poses)` recomputes translation-relative f64 vertices and boxes on
  the host and uploads them. Change the asset, instance count, capacity or
  worker count by constructing a new object. Queries neither rebuild nor
  read back the mesh. Each call synchronizes before returning a host
  snapshot. Concurrent submissions require separate scratch.
* A dense batch uses the reserved query and result buffers. A sparse batch
  can instead stage private arrays of just the active length. The choice
  compares the reserved payload (20 input and 144 output bytes per row)
  with a round trip for both active arrays, the input copy and an estimate
  of fixed staging overhead. It does not restrict legal batch sizes.
  Worker partials stay on the device. The reserved device payload excludes
  temporary staging and the returned snapshot.
* Input rows are f32 world XYZ, radius, margin. Both lengths are nonnegative.
  State is 1 for closed contact, 0 for clear, −1 for unresolved. Membership
  uses the center alone. Interior distance is zero. A cut between two
  half-boxes can contain the center even though the original shell is a
  unit away. There is no union penetration depth.
* Nearest returns a feasible representative. Instance and part are zero-based.
  Triangle and weights refer to the **packed part** in its original corner order.
  Zero weights identify a local edge or vertex, potentially on a triangulation
  diagonal. For containment, triangle is −1 and the point is the center.
  Ambiguity flags competing blocks, including duplicate instances and seams.
  It does not prove distinct closest positions. Prefer the earlier block
  for equal upper bounds. A positive lower bound, no competition and an
  interval width at most 10⁻⁴ times the squared lower bound enable the
  separating direction. The latter is a witness quality test only.
* `overlaps` exits each group on a proved hit and returns no invented winner.
  Exact CPU enumeration of the first `exact_budget` undecided rows is opt-in.
  It lifts inputs and maps to a common integer grid, compares rational face
  and clamped edge candidates, and rounds the distance interval outwards.
  Refined weights and coordinates are rounded displays of that rational
  witness. No budget is spent on resolving tied features of a decided hit.
* Recheck an original mesh with a point in its own coordinates. The helper
  enumerates the original triangles with exact feature comparisons and
  returns the lowest winning row, weights, winding normal and squared distance.
  A moved or filled proxy has no implied original face. Pre-displacement
  fragment ownership cannot answer this query.

## Bounds

A plane ranking proposes a finite triangle. Snap its projected weights to a
nonnegative partition of 2⁴⁴ units, obtaining a feasible point y in exact
arithmetic even for a poor proposal. Set u = q − y, B = u·u and
H = max(0, maxᵥ u·(v − y)) over **all** block vertices. Expanding the squared
distance to any x in the block gives

    max(0, B − 2H) ≤ distance² ≤ B.

Within a winning convex block the squared error to its unique projection
is at most the interval width, by the projection variational inequality.
A large support residual or a straddling interval triggers a full finite
face pass. The same bounds apply again. The scan control visits every
block and projects every triangle. All blocks contribute minima of lower
and upper bounds unless their conservative box lower bound strictly exceeds
the incumbent upper bound (or the threshold upper bound for any-hit).
Independent worker groups perform the same reduction, keeping the competing
lower bound. Increasing parallelism can reduce pruning.

Assume IEEE binary64 arithmetic with unit roundoff e = 2⁻⁵³. In one instance
M is the maximum of 2⁻⁴⁰, 8 times the asset maximum absolute coordinate,
and the largest computed absolute center component after subtracting
translation. Each product of two stored f32 inputs is exact in binary64.
Transformed vertex components have magnitude at most 3M/4 with absolute
error below 4eM. Translation subtraction contributes at most 2eM. Multiplying
by the dyadic weights and summing includes at most another 8eM. Consequently
each difference in a dot product has magnitude at most 2M and error below
32eM. Three products and two additions then cost less than 512eM² including
both operand errors. Maxima preserve the absolute bound. The allowance
4096eM² covers the final B − 2H, outward guard arithmetic, and separately
the box squared distance. A triple product of three such differences has
six signed terms. Each product changes by less than 420eM³ including
input errors, leaving ample room in 32768eM³ for summation. Only strictly
negative sides beyond this allowance certify containment. Threshold
arithmetic encloses (radius + margin)² with relative allowance 32e, exact
at zero. None of the proposal divisions or plane normalizations decide
acceptance. The guarantee concerns stored inputs, not geometry lost during
quantization or an untested fast-math lowering.

## Reproduce

```
python -m pytest -q tests/python/geometry/test_geometry_compound.py
python -m benchmarks.geometry_compound cuda --seed 5840017 --asset seat --workers 8 --repeats 60
```

Repeat with cpu or vulkan, and optionally A or B. The two four-point controls
have gaps −1.071130 and −0.740029 µm. Checking only edges gives +1.076274
and +0.740025 µm. On the second control the two separately rounded plane
heights reverse order. Checking tied planes alone is insufficient.

The frozen holdout uses 13 irregular hulls, three placements and 384
threshold probes. For both one and eight workers each backend left five
undecided. All decided rows agreed with integer enumeration. All five
resolved on the CPU. The independent f64 face and edge scan differed from
the integer reference by at most 4.45e−16 in distance. The tests separately
cover shared cuts, threshold neighbors, duplicate placements, a thin slab,
large translations, input quantization and permuted faces.

Hot full batch p50/p99 in ms on one RTX 4060 Laptop system, 60 samples per
column, eight groups, including input validation, upload, reduction and
readback. The final column includes exact CPU refinement of eight rows for each
backend. Times are observations for these specific triangulations and
batches. In particular, the first eight
queries all miss every box in any-hit mode.

| Backend | Rows | Bounded | Full scan | Any | Bounded with CPU |
|---|---:|---:|---:|---:|---:|
| CPU | 4170 | 14.79/17.34 | 24.44/26.92 | 7.20/8.25 | — |
| CUDA | 4170 | 5.68/7.72 | 10.20/11.30 | 2.71/4.32 | — |
| Vulkan | 4170 | 7.45/10.67 | 11.15/22.58 | 4.47/8.46 | — |
| CPU | 8 | 0.82/1.70 | 0.87/1.82 | 0.47/1.23 | — |
| CUDA | 8 | 0.77/2.40 | 0.75/1.71 | 0.27/0.53 | — |
| Vulkan | 8 | 1.29/2.35 | 1.29/3.74 | 0.58/1.76 | — |
| CPU | 189 | 3.33/6.31 | 4.80/9.70 | 2.12/4.49 | 84.35/98.41 |
| CUDA | 189 | 1.70/3.53 | 1.41/3.09 | 1.30/3.77 | 80.28/94.82 |
| Vulkan | 189 | 2.85/5.45 | 2.37/5.60 | 2.18/5.06 | 85.78/101.32 |

The 4170-row case used 5,513,280 device payload bytes excluding allocator
overhead, host copies and runtime caches. Preparation after asset construction
took 99–106 ms with runtime already initialized. On CUDA, bounded nearest
visited 35.77 of 36 blocks and projected 353.43 of 896 triangles per center
on average. Any-hit visited 14.87 and projected 129.21. No ordinary rows
needed CPU enumeration. Keep the bounded path optional for large reused
batches. For small batches prefer simplicity, and budget CPU resolution
explicitly on threshold-heavy data.
