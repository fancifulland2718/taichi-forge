# Thresholds for closed axes over bilinear graphs

This private experiment keeps the original [screen and bounded minimum](geometry_heightfield_segment.md). Use `threshold` for decisions only. It neither constructs witnesses nor searches time.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_threshold import threshold

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
grid = Heightfield(np.array([[0, 0], [0, 1]], "f"), (0, 1), (0, 1))
q = np.array([[0, 1, .375, 1, 0, .375, r] for r in (.0625, .109375)], "f")
batch = threshold(grid, q)
r = batch.check()
print(r.initial, r.raw, r.state)  # [-1 -1], [0 1], [0 1]
```

On this saddle the middle of the axis is a convex combination of the four corners with weights (3,1,1,3)/8. No direction can strictly separate that hull from the axis. The height along the diagonal never exceeds 1/4. The true distance is about 0.10060727. Subdivision changes the hull itself.

## Contract and work

Results follow input order. State codes are CLEAR (0), HIT (1) and UNKNOWN (−1). The decision is whether any point on the finite graph is within the closed radius plus margin of the closed axis, conditional on the entire axis being strictly above the graph. Use the batch's check method after terrain changes. Already extracted arrays carry no version checks.

1. Run the previous screen with review disabled. Keep its decisions as initial. Only undecided rows with positive cell visits have passed its endpoint and initial-side guards and are eligible for a second dispatch.
2. In those compact rows, traverse the guarded XY slab again. Test each root and split only inconclusive patches, never splitting the axis. Keep the tentative hit while visiting every remaining patch needed to prove nonintersection. Strictly positive distance everywhere and an initially positive side imply the required side by continuity. Device results are raw.
3. Stable compaction selects unresolved raw rows for host review. The host first rejects invalid endpoints and checks the full piecewise quadratic side exactly. The threshold test reuses exact segment-to-triangle distances. At each patch the graph differs vertically from its triangulation by at most |Δ|/4. A lower bound above the threshold excludes the half, an upper bound within it accepts, and a lifted feasible witness can also accept. Otherwise subdivide until resolved or limited. Radius comparisons use the stored f32 radius plus the supplied binary64 margin as exact rationals. The search slab uses world coordinates, while the patch predicates use integer ticks.

The final state and reason distinguish decisions, ineligible sides, exhausted host work, depth uncertainty and skipped review. reviewed_ids carries source indices. cells counts initial visits. patches and depth count device refinement, host_patches counts root and child tests after side review. The host side check also enumerates axis knots. cell_budget caps initial work, patch_budget caps the second pass per axis, and depth is limited to 20. Set patch_budget to zero for threshold-only host review of the original uncertainties. review_budget caps the number of reviewed rows. host_budget caps patch visits per reviewed row and the host depth cap is 24. A cap never licenses separation or a hit. In particular, a true equality can remain unknown.

## Quadratic bound

For corners xᵢ relative to A and D=B−A, at any fixed t the squared residual is the sum of the ten symmetric products (xᵢ−tD)·(xⱼ−tD) with nonnegative weights summing to one. The minimum of the ten separate closed-interval minima is a lower bound. Compute each using the squared distance from the pair midpoint to the axis minus one quarter of the squared pair difference. The diagonal terms and the patch center supply feasible upper bounds.

Use the original screen's supported input range and native f64 with fast math disabled. Parameters on the patch are dyadic and reconstructed from original corners, so deep updates do not accumulate interpolation drift. Zero D uses t=0. For nonzero D the least f32 difference is 2⁻¹⁴⁹, so the squared norm stays normal in f64. Compute the clamped projection before forming the residual. A small denominator can amplify parameter error, but multiplying by D bounds displacement. With M the largest original relative corner norm, axis length or threshold, the dot numerator has absolute error O(e M |D|), the denominator relative error O(e), and clamping cannot enlarge the parameter error. Under normal binary64 operations with e=2⁻⁵², a conservative 256e M covers the displacement including interpolated coordinates. The resulting absolute product and threshold errors fit within the 2⁻³⁸ M² guard. The guard withholds uncertain decisions and does not widen the contact threshold. These bounds depend on the stated arithmetic assumptions.

## Reproduction

Run `python -m benchmarks.geometry_heightfield_threshold cpu`, or select `cuda` or `vulkan`. The two 96-row inputs are different. The first uses seed 480 to generate a 5×7 height table followed by the rows. The second uses a 19×17 sinusoidal table and draws 96 rows at once from seed 48. It extends the earlier 16-row benchmark.

The script times the full minimum, the original screen and minimum review, threshold-only host review, and device refinement with residual host review. The latter peak is a separate Python allocation measurement. Timings include host-array transfers, compaction, synchronization and scatter. The untimed diagnosis recomputes all candidate cells and uses exact distances to the four triangular hull faces plus containment to distinguish a weak direction from an insufficient hull bound. Diagnostic counts overlap. A positive-threshold intersection with a hull cannot be remedied by optimizing a separating direction on that hull. The first dispatch of each kernel specialization includes compilation. Small repeat counts provide descriptive timing observations only.