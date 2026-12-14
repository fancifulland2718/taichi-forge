# Bounded sphere witnesses on a finite height graph

Run `python -m benchmarks.geometry_heightfield_witness cpu` in a Forge checkout. Substitute `cuda` or `vulkan` for device runs. The benchmark reports the original decision, the decision followed by CPU witnesses on all hits, and the decision followed by compact device witnesses with selective review. Measurements include synchronization, transfers, packing and original-row IDs. A very small number of CPU reference repetitions keeps the benchmark tractable. Its p99 is descriptive only.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_screen import Screen
from taichi_forge.geometry._terrain.heightfield_witness import FINE, contacts

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
grid = Heightfield(np.array([[.75, 0, .75]] * 2, "f"), (-1, 1), (-1, 1))
screen = Screen(grid)
q = np.array([[x, 0, .75, .625] for x in (0, 2**-20, -2**-20)], "f")
batch = contacts(screen, q, limits=FINE)
hits = batch.check()
print(hits.ids, hits.status, hits.point, hits.axis)
```

At x = 0 the closest points are (±0.36, 0, 0.27). They have the same gap of −0.025 m and incompatible axes. Tiny shifts in x pick opposite branches. No point or axis carries over from a previous call.

## Consumption

Keep using [Screen.classify](geometry_heightfield_screen.md) for decisions alone. The internal contacts wrapper runs it once and selects only requested HIT rows in original order. Pass a boolean request mask or a scalar. The returned batch checks terrain lifetime. The decisions member retains all input rows. Every other column, including the raw device status and review mask, is compact. Use ids for the original row. Keep the batch for invalidation checks since extracted arrays cannot be revoked.

* A usable record is UNIQUE or CLUSTER. Both bound **all** global minimizers relative to one feasible representative. Only UNIQUE proves there is exactly one. CLUSTER permits several solutions or multiple descriptions of a shared point.
* Point is the terrain witness, cell is (row, column) and four weights follow 00, 10, 01, 11 with x first. Axis points from terrain to center. Support equals center minus radius times axis. The gap interval encloses unsigned distance minus radius. Angles are in radians. Position and support errors are Euclidean. STANDARD requires both points within 0.5 mm, gap width ≤ 0.05 mm and axis error ≤ 0.25°. FINE divides all limits by ten.
* A representative alone carries no single-axis guarantee. MULTIPLE identifies proven distinct minimizers. ZERO has no separation direction. These records withhold axis and support. Missing fields are NaN or a negative cell. WORK, COMPETING and PRECISION describe unfinished or inconclusive device work. UNTRIED includes the CPU-only route. Always check usable before applying a force.
* cell_budget includes repeated cell visits. review_budget limits the number of compacted unresolved rows. patch_budget limits each reviewed sphere independently. Exhaustion never licenses a clear decision or an old witness. The decision budgets remain separate. The working device buffers require four f32 inputs and 22 f64 outputs per selected row in addition to the screen. No per-cell scratch tree is allocated.

An edge separation direction can differ from a one-sided graph derivative or an interpolated rendering normal. Applying the same normal force at the two reported points gives the same moment about a common origin. For a tangent load the difference is the cross product of their separation with the load. Consumers choose the force application convention and retain control of history.

## Local and global bounds

On a cell let S be the bilinear graph, s = S(u,v) − p, D the signed height twist, A the cell area and g = (s·Sᵤ, s·Sᵥ). Tangent-plane updates, Newton steps and closed-edge projections merely propose clamped coordinates. All quantities used below are re-evaluated there. For any other parameters with displacement h and surface displacement d,

    ||s+d||² = ||s||² + 2 g·h + 2 s_z D h_u h_v + ||d||².

The linear term is bounded below by −2 times the sum of max(gᵢ tᵢ, gᵢ(tᵢ−1)) for t = (u,v). Also 2 A |h_u h_v| ≤ ||d||². If 2 |s_z D| < A the right side retains at least half the squared 3D displacement after subtracting the linear loss. This gives both a distance lower bound B and a ball of radius √(2(U²−B)) around the proposal for any nearest point in this cell, using a global feasible upper bound U. Where this test fails only the box lower bound can exclude the cell. A separate sufficient condition for strict convexity of squared distance is max |s_z| over the four corners times |D| < A, by the Hessian's positive horizontal metric.

A certified hit confines every nearest point to the original guarded XY slab. The first pass compares the best feasible upper bound with all other cell lower bounds. On overlap a second pass uses that fixed upper bound, combining each surviving ball with its offset from the representative. This can certify a seam without asserting uniqueness. No candidate outside the first-hit cell is dropped just because a contact already exists.

The same f64 assumptions and input limits as the screen apply. For M the maximum corner distance from p, squared bounds and area tests carry a 2⁻³⁹ M² guard. Treat computed u,v as exact chosen parameters, independent of optimizer error. With e = 2⁻⁵², each re-evaluated component has absolute error below 8e M. Tangents use differences of corners and convex interpolation, with error below 16e M per component. Products, three-term sums and both linear losses contribute less than 1024e M² in aggregate. The 8192e guard also covers scale evaluation, twist and area comparisons. The output error includes a separate 2⁻³⁹ times coordinate and radius scale for reconstruction, weight products and final arithmetic. If the displacement enclosure E is below half the representative distance, the axis error is bounded by twice E divided by that distance plus rounding. Support error adds radius times this angle to the delivery guard. No inverse-trig rounding is needed.

Host review keeps the exact integer subdivision frontier from the distance reference. Each surviving half has vertical interpolation error δ = |D|/4. Its true closest point projected vertically onto the triangle is at distance ≤ U+δ from p. If the triangle projection distance is t, convex projection bounds the projected point's displacement from that projection by √((U+δ)²−t²). Add δ and the projection-to-representative distance. Exact rational slack precedes conversion and outward padding. Planar ties use distinct exact positions. For a centrally symmetric single patch with the center on its symmetry axis, a feasible distance strictly below the fixed point's distance proves a pair of distinct minimizers. Other inconclusive cases retain the representative without an axis.