# Finite height graphs

Run `python -m benchmarks.geometry_heightfield cpu` from a Forge checkout with its Python and runtime on the path. Substitute `cuda` or `vulkan` for device measurements. This experiment requires native double precision and disables fast math and backend fallback.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
h = Heightfield(np.array([[0, 0], [0, 1]], "f"), (0, 1), (0, 1))
xy = np.array([[.5, .5]], "f")
sphere = np.array([[.5, .5, .35, .1]], "f")
ray = np.array([[0, 0, -.125, 1, 1, 1, 0, 1]], "f")
for linear in (False, True):
    print(h.sample(xy, linear=linear).check()["height"])
    print(h.first(ray, linear=linear).check()[0])
    print(h.gaps(sphere, linear=linear).check()[0])
print(h.triangles_on_device(ray, ray=True).check())
```

The bilinear height is 0.25 and the triangle height is zero. Only the curved surface intersects the ball. The first ray starts below the surface, crosses twice and reaches its first bilinear root at 0.5 − √0.125. Changing the starting height to −0.25 gives a double root and −0.375 misses.

## Coordinates and lifetime

* A snapshot owns increasing f32 x and y knots, f32 heights after one addition of the scalar base, and a triangle mesh with a BVH. Call `replace` to build a new snapshot, including the tree. Successful replacement retires the old owner. Keep the batch and use `check()` on consumption. Extracted arrays and raw records carry no subsequent invalidation check. Treat internal mesh buffers as read-only.
* Cells use (row y, column x). Four weights follow (00, 10, 01, 11) with x first. The first triangle is (00, 10, 01), the second (10, 11, 01). Source IDs are twice the row-major cell plus the half. Bilinear records use −1. Device triangle hits use three weights in source triangle order.
* Sampling selects the increasing side at internal knots, the last cell at closed maxima and the first half on the diagonal. Gradients use actual axis spacings and the selected piece. Across a crease these are one-sided derivatives. Outside, the default emits NaNs. Optional clamp gives the boundary value and interior derivative while keeping covered false. Rays and distance queries use the finite graph with its edges. There are no skirts, interior or infinitely extended edge planes.
* Device queries accept f32 NumPy rows and return host arrays. Triangle distance is unsigned surface distance minus radius. A missed ray has face −1 and infinite depth. Accelerated results inherit mesh precision and tie rules. Use the separate CPU queries for threshold decisions and coincident rays. No automatic host retry takes place.

## Reference calculations

`first` takes (origin, direction, lower, upper) over a finite closed parameter interval. The XY partition clips to the grid and processes pieces in time order. The first side is the sign of ray height minus terrain at domain entry. Within a piece the residual is quadratic or linear. Exact rational values at endpoints and midpoint recover its coefficients. The existing root isolator supplies the earliest root or an open bracket whose midpoint is reported. An unresolved earlier piece stops the query. A knot or interval boundary hit makes no claim about crossing. On a shared boundary the first visited interval owns the hit. A ray following a piece can return a level interval start.

`gaps` takes (center, radius). Its distance interval applies on either side. Only use `active(margin)` for an above-surface approach with covered XY. It also accepts centers exactly on the graph. Below, outside, incomplete or threshold-straddling results return None. This static test cannot detect a crossing between two samples.

On a rectangle with twist Δ = h00 − h10 − h01 + h11, the graph minus its triangulation is Δuv or Δ(1−u)(1−v). The same-XY pairing bounds the difference of global nearest distances by max |Δ|/4. This bound permits screening a threshold given a reliable triangle distance interval. It does not bound changes in source face, normal or ray depth near grazing incidence.

A corner supplies a feasible radius for XY culling. Closed cell boxes reject distant candidates. For each remaining patch, exact integer triangle projection includes edges and vertices. Subtract |Δ|/4 from the triangle distance for a lower bound. Lift the projected point at fixed XY onto the patch for a feasible upper bound. Refine the smallest lower bound with dyadic children. Distances round outwards to integer ticks and then outwards on float conversion. The minimum stopping width is one tick before conversion. Exhausting the patch budget returns unknown.

Sites store tied best feasible witnesses. For curved patches a tight distance enclosure need not localize the minimizer. Possible cells retain competitors. The axis points from a witness to the center. It is withheld for zero separation or unresolved uniqueness. On a curved cell the uniqueness check requires the positive XY metric to dominate the mixed Hessian term from the vertical residual over the entire cell. A valid axis can still have approximation error.

## Timing scope

The synthetic 64 × 64 case times full calls including NumPy transfers, result packaging and synchronization. Each device batch has 32 hot repetitions, each host batch 10. The first call of each kernel specialization includes compilation. Short-run p99 values are descriptive. Host array and BVH field byte counts cover the named buffers only. The traced Python peak isolates a separate 32-sphere call and excludes device allocations. The regression file also checks a sloped plane, a valley with two witnesses, neighboring cells, budget failures, replacement and an independent polynomial stationary-point calculation.