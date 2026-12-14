# Closed capsule axes over finite height graphs

An internal **static** query. The parameter t runs from end A to end B at one pose. Neither t nor an intersection with the surface denotes a time of impact.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_segment import segments
from taichi_forge.geometry._terrain.heightfield_segment_screen import screen

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
x = np.linspace(-1, 1, 17, dtype="f")
z = np.maximum(0, .125 - abs(x - .25))
field = Heightfield(np.tile(z, (17, 1)), (-1, 1), (-1, 1))
q = np.array([[-.5, 0, .1875, .5, 0, .1875, 5/64]], "f")
r = segments(field, q, witness=True).check()[0]
print(r.side, r.lower, r.upper, r.active(), r.witness)
print(screen(field, q, .01).check())
```

The end and midpoint spheres each have 109.375 mm of clearance. The whole axis gives −15.625 mm at t = 0.75. Both surface representations agree on this ridge. A finite list of samples can miss the minimizer even with exact point distances.

## Interpretation

* Use finite f32 rows (Axyz, Bxyz, radius) and a common height snapshot. Successful replacement invalidates checked batches. Results stay in caller order. Check again at consumption. Extracted records do not track subsequent replacement.
* The interval encloses minimum Euclidean distance to the open graph minus radius. Negative values alone do not specify a minimum translation. The optional linear mode uses the same two triangles per cell as the height sampler.
* Only a segment strictly above the graph with both ends inside the closed XY extent qualifies for a one-sided decision. Crossing, touching, below and outside yield None, including a crossing with two positive endpoint heights. A contact band straddled by the enclosure also yields None. Planar cases can decide equality by exact squared comparison. An exhausted patch budget yields an unbounded upper limit and no witness. With a collapsed axis the sphere reference supplies the interval and t is zero.
* The representative has a parameter, center on the axis, terrain point, (row, column) and weights in 00,10,01,11 order. t_range encloses all minimizing parameters and can include gaps. A unique, multiple or continuous location label is based on exact planar features. A bounded label only encloses positions. An unresolved location must not define a lever arm. point_error bounds the representative's distance to any minimizing terrain point and the corresponding axis-center drift.
* The separation axis points from terrain to axis center. When present, its error is in radians. The capsule support is center minus radius times this axis. Check support_error separately. A constant direction can coexist with a large support displacement. For a parallel segment over a plane the center can move the length of the segment with no change to the normal. Do not use a representative as a manifold or a cached contact policy.

## Reference

Exact XY traversal clips the segment to the finite grid. The vertical residual on a bilinear cell is a quadratic in t. Endpoints and any interior extremum bound its range. Linear cells split at the diagonal. The graph is continuous, so opposite signs anywhere on the clipped traversal prove intersection.

A feasible corner bounds the initial rectangular search. Closed box distances prune cells. Integer projections on each subtriangle consider endpoints, vertices, interior edge pairs and interior piercing. Parallel minimizing intervals terminate at an endpoint or an edge. The tr–bl discrepancy is at most |Δ|/4 per subrectangle. Subtract it from the triangle minimum to obtain a lower bound. Lift the triangle witness at the same XY to get a feasible upper bound. Refine the least lower bound on dyadic children while keeping the competition frontier. Integer ticks, outward conversion and a minimum one-tick stopping width protect threshold decisions.

For a surviving half with vertical error δ and global feasible distance U, the vertically paired triangle point of any minimizer is within U+δ of the closed axis. The exact segment-feature sublevel routine in both directions bounds t. In the convex set of differences between the segment and triangle, the nearest vector of length d is a projection of zero. Every candidate residual of length at most U+δ is within √((U+δ)²−d²) of it. Add δ, the difference from the representative residual and a floating-point delivery guard. The resulting error and segment drift bound the point errors. A positive representative separation greater than twice its error permits an angular bound using twice the error-to-length ratio. The axis is withheld if that bound exceeds the requested angle. No time-dependent search is involved.

## Optional threshold screen

The separate device route gives decisions only, with the native f64 requirements of [sphere screening](geometry_heightfield_screen.md). For every potentially relevant cell a feasible bilinear point and an axis parameter propose a residual n. The minimum dot product against the eight corner-minus-endpoint differences bounds the entire convex hull. A strictly positive lower support on all tested cells, together with a certified initial side, rules out crossing. For separation require support greater than (radius + margin) times the norm of n on every cell. A feasible point inside the threshold alone cannot establish the side. The f64 guard uses 2⁻³⁸ times the largest squared relative corner, axis or threshold magnitude. Clamped parameters only propose witnesses. Classification rechecks them and never uses the approximate minimum as a lower bound.

The wrapper copies two i32 columns per submitted row and sends only unresolved source rows to the CPU reference, up to review_budget. A short cell budget cannot authorize separation. Use raw, reviewed_ids and state to distinguish device work from review. The CPU reference itself does no device distance computation. No public API, default contact behavior or geometry storage changes are required.

Run `python -m benchmarks.geometry_heightfield_segment cpu` or select `cuda` or `vulkan`. The script reports host witnesses separately from same-threshold decision comparisons. Measurements include result materialization and synchronization. Python peaks exclude device allocations and terrain setup. Short-run p99 values are descriptive.