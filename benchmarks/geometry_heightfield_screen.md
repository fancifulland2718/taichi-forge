# One-sided sphere decisions for a finite bilinear height graph

Run `python -m benchmarks.geometry_heightfield_screen cuda` from a Forge checkout, or select `cpu` or `vulkan`. This private experiment requires native f64 and disables fast math and backend fallback.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_screen import Screen

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
terrain = Heightfield(np.array([[1, -1], [-1, 1]], "f"), (0, 1), (0, 1))
q = np.array([[.5, .5, .625, r] for r in (.4, .5, .6)], "f")
screen = Screen(terrain)
batch = screen.classify(q, margin=0., budget=[512, 512, 0])
result = batch.check()
print(result.raw, result.reason, result.reviewed_ids, result.state)
```

The two minimizers have x = y = 1/2 ± √(3/32), z = 3/8. The device separates the first sphere, leaves equality unresolved and has no work budget for the last. Host review recovers the last hit. The middle decision stays unknown even though the analytic distance is exactly 1/2. A threshold decision carries no point, normal or impulse. Use `terrain.gaps(q)` separately for bounded distance and witness information.

## Contract and ownership

Input rows are f32 (x, y, z, radius) with a common nonnegative binary64 margin. The predicate is distance to any point on the closed rectangular graph ≤ radius + margin, for centers above or on the surface. The graph has no sides or bottom. No XY clamping, previous pose, or motion inference enters the decision.

The screen borrows one immutable [height snapshot](geometry_heightfield.md). Use the returned Batch and call check at consumption. Successful terrain replacement invalidates the original screen and all its batches. Rebuild the screen once for the replacement. Results are independent read-only copies in caller order. A later call cannot overwrite an earlier batch. Already extracted arrays have no lifetime checks.

* Raw and final states use HIT (1), CLEAR (0), UNKNOWN (−1). A device hit needs a feasible point. Separation requires complete coverage.
* The device reason distinguishes outside XY, below, uncertain side, depth, work, invalid row, unsupported range and a completed decision. The row work limit counts root and descendant patches together. Depth is limited to 20. No fixed traversal stack is needed.
* The full wrapper copies back four i32 columns once. It uses the stable flatnonzero selection and original-row scatter convention of the solid screen. Only side, work and depth uncertainties enter the bounded CPU batch, up to review_budget. Set it to zero to skip review. reviewed_ids maps compact entries to source rows. The review column distinguishes skipped, resolved, threshold straddle, exhausted and ineligible. A withheld or inconclusive result stays unknown.

## Why a decision is conservative

Write the four corner vectors relative to the sphere center as a, b, c, d in increasing x then y. The graph height at the center XY relative to center z, times the positive cell area, is

    a.z d.x d.y − b.z a.x d.y − c.z d.x a.y + d.z a.x a.y

Its guarded sign tests the allowed side without dividing by a potentially small cell width. A zero vertical scale means the entire cell is at the queried height. Binary searches using stored knot order select the containing cell and a conservative closed XY slab. Each cell that could reach the threshold is visited unless a hit is already established or the result stays unknown.

On any dyadic subrectangle the restricted bilinear patch lies in the convex hull of its four new corners vᵢ. The squared distance to a point on it is Σᵢⱼ wᵢ wⱼ (vᵢ · vⱼ), with nonnegative weights summing to one. Thus the least of ten distinct dot products bounds the entire patch from below. The least diagonal term is a feasible upper bound. Uncertain patches split in Morton order. An unresolved cell cannot license a clear result even if later cells separate. A later hit can still settle the query.

### Arithmetic assumptions

The bounds apply to the stored knots and heights after the f32 base addition. The kernel assumes exact promotion, binary64 arithmetic with rounding error at most 2⁻⁵² relative per normal operation, ordinary multiply/add or contraction, and no unsafe reassociation. There is no rounded projection or square root in the decision. All supported f32 values are finite normal numbers or zero. Nonfinite rows and negative radii stay unknown. A stored f32 subnormal in the graph or query, or a positive margin outside [2⁻¹²⁶, 2¹²⁷], disables the affected decisions. Bad shapes, invalid scalar controls and malformed budgets raise before submission. Values already lost before storage cannot be recovered.

Let e = 2⁻⁵². All nonzero original f32 differences are at least 2⁻¹⁴⁹ and bounded by 2¹²⁹. A binary64 sum forms R. Slab exclusion compares an axis difference to R inflated by 2⁻⁴⁰ R, covering both rounded operations and the inflation itself. This inflation is used only for candidate enumeration. The radius in the final predicate is unchanged.

* For the side expression, each product has three rounded differences and two multiplies. Summing four terms costs at most three more roundings. The absolute error is below 40e times the product of the three maximum absolute component differences. Guard by 4096e times the corresponding computed scale.
* Let M be the maximum original corner norm or R. Dyadic coordinates through depth 20 are exact. Each subcorner is evaluated afresh by two successive linear interpolations of original differences. Each component error is bounded by 8e M using nonnegative interpolation weights and at most five roundings per term path. A dot product including both input errors, three multiplies, two additions, and subtraction of the rounded R² has error below 128e M². The guard uses 4096e times the largest computed original squared norm or R². The relative error of that scale is below 10e. The guard also covers its own rounding. With all vectors and R zero neither strict comparison succeeds.
* These operations stay well inside binary64 range. Even an original f32 difference scaled by two depth-20 factors is at least 2⁻¹⁸⁹ before cancellation. Corner interpolation uses only two stages and dot products have only three terms. Side products contain three coordinate differences. No repeated subdivision rounding accumulates. The proof is conditional on the backend arithmetic contract. Cross-backend tests sample that contract and do not certify arbitrary compiler options.

## Measurement

The script times one resident dispatch plus a fence, full host-array calls, separate replay of the host selection/review/scatter from a recorded output, and a triangle BVH estimate. Resident time includes submission. It excludes transfers and CPU review. Full time includes both and output packaging. These measurements are independent and should not be summed. The triangle estimate uses a different representation and has no conservative guarantee for the bilinear surface. The full host comparison uses the same stored inputs and a 10⁻⁹ distance tolerance. A 128-row sweep varies exact tangencies to expose review costs. Short-run p99 values are descriptive.

The screen adds no persistent tree. For n resident rows, q, budgets and raw output use 16n, 4n and 16n bytes. The full wrapper also keeps immutable result columns (24n bytes), compact source IDs and transient host review data. Reported byte counts exclude allocator overhead, the existing graph and host witness objects.

Add `--profile` for a separate instrumented run with 40 timed kernel invocations after four warm-ups. This collects backend kernel records only, summing the CPU serial prologue and range task per invocation when both are recorded.