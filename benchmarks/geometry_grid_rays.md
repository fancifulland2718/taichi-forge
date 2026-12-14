# Ordered events on a trilinear field

The private GridRays helper borrows a scalar f32 grid. The first two
events on a camera ray need not be the only ones. Here a single cell
has three crossings even though its tetrahedral interpolant has one.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.grid_rays import GridRays, ENTER, EXIT, MISS

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
values = ti.field(ti.f32, shape=(2, 2, 2))
corners = np.indices(values.shape).sum(0)
values.from_numpy(np.array([7, 29, 3, 25], "f")[corners] / 32)
grid = GridRays(values, first=0., spacing=1., level=.5)


@ti.kernel
def read(k: ti.i32) -> ti.types.vector(2, ti.f64):
    h = grid.event(ti.math.vec3(0.), ti.math.vec3(1.), 0., 1., k, 8)
    return ti.Vector([ti.cast(h.kind, ti.f64), h.t])


np.testing.assert_allclose([np.array(read(i)) for i in range(3)],
                           [[ENTER, .25], [EXIT, .5], [ENTER, .75]])
assert read(3)[0] == MISS
```

## Contract

Use a zero-based scalar Field, optionally with an equal-shaped i32 valid
mask. Node coordinates follow grid_stencil, with XYZ node zero at first
and positive, representable f32 spacing per axis. The default box stops
at the last knot. Supply upper to extend the final sample per axis to
the physical upper bound. The extra cell has base index shape-1 and
zero derivative in the extended dimension. There is no field outside the
box and no generated caps. Clip separately to an application region if
it is known to contain the event. An active region belongs to one pose.

The ray is origin + t direction on the closed finite input interval.
Direction need not have unit length. Physical distance between two
parameters is the absolute difference times the direction norm. Positive
interior means values strictly above level, or strictly below it for
inside_high=False. The raw gradient points toward increasing values.
For an outward normal negate it for a high interior, then normalize.
Check gradient_valid first. A field gradient and a shading normal can
differ.

Call event with zero-based ordinal and a cell budget. A continuation
replays the same input and interval, so no epsilon offset can skip
a nearby root. There is no per-query list allocation. Each call costs
another traversal. To bound output to K records, request ordinal K
as an overflow probe. Only MISS proves the sequence was exhausted.
Retire prior results after position, field, mask or ray changes.

* ENTER and EXIT mark transitions of the strict interior. TOUCH has
  equal signs on both sides. LEVEL covers the maximal continuous level
  interval from t to end. ENDPOINT has a missing side at a clip bound.
  before and after encode interior as +1, exterior as -1 and unavailable
  as 0. The first root can be an exit. An interior start alone is not a
  level event. Only consume t, cell and local when kind is positive.
* INVALID includes invalid inputs and unknown samples carrying weight.
  EXHAUSTED means the traversal budget ended. UNCERTAIN flags unresolved
  arithmetic. No later event is returned past any of these failures.
  The caller may retry or keep the result unresolved.
* A root at a knot uses the arriving cell for the one-sided gradient,
  or the departing cell when the interval begins there. A parallel
  ray on a knot uses the positive side where possible. A missing
  transverse sample may invalidate the gradient alone. A zero gradient
  also leaves the normal undefined. The cell and local coordinates for
  a level interval belong to its beginning.

## Numerics and limits

Use native f64 with fast_math=False. The storage and public defaults
stay f32. Boundary ownership is carried across simultaneous DDA steps.
Each cell is range-tested before constructing the local degree-at-most-
three restriction. The derivative roots split it into monotone pieces.
Sign changes get 42 bisections, giving a bracket of at most 2^-42 of
the cell segment in exact arithmetic. This excludes coefficient error,
sign evaluation error and ray coordinate rounding. Small nonzero
extremum or endpoint values within 2^-40 of the maximum absolute shifted
corner value are treated as uncertain. This filter does not certify
every f64 sign. Computed zeros, near multiple roots and extreme scale
separations deserve independent checks. Use local, finite inputs with
representable intermediate results.

Run `python -m benchmarks.geometry_grid_rays cuda`, replacing cuda with
cpu or vulkan as needed. The independent reference constructs rational
cell intervals and cubic coefficients from the stored samples. It counts
distinct roots by Sturm variations and isolates them to dyadic brackets
of width at most 2^-52 in local coordinates. It is a host validation tool
for complete, unmasked grids. It is never invoked by a device query.
The benchmark uploads the scalar grid once per frame, uses 400 oblique
rays per view and synchronizes the result arrays. It reports startup
separately and rotates 16 warm samples after two warmups.
