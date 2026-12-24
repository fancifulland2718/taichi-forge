# Convex pair clearance over a straight stroke

Private experiment for offline checks. Run in a source checkout with its matching runtime.

```sh
python -m pytest -q tests/python/geometry/test_geometry_convex_pairs.py
python benchmarks/geometry_convex_pairs.py cpu --quick
python benchmarks/geometry_convex_pairs.py cpu --audit-all
python benchmarks/geometry_convex_pairs.py cuda --audit-all
python benchmarks/geometry_convex_pairs.py vulkan --audit-all
```

## One bound per query

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_convex_pairs import axial, batch, plate, square
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.convex_pairs import clearance

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
pins = Compound([square()], 1, axial([0., 45.], 0.))
part = Compound(plate(), 1)
instances, motions = batch(2)
hit = clearance(pins, part, instances, motions, exact_budget=2)
print(hit.state, hit.lower, hit.upper, hit.fraction)
```

Each row selects one stored pose from each Compound. Block indices refer to
each original piece sequence. Poses can be updated between calls. The final
four f32 inputs are the relative displacement of A and a closed nonnegative
margin. Use zero displacement for static geometry. The two linear maps stay
fixed. The existing Compound capacity covers its point probes. This separate
batch owns its per-row outputs.

For each convex pair, subtract translations before forming the difference.
Maximize the dot product along d by choosing a vertex of A along d, a vertex
of B along −d and the displaced endpoint when d·v is positive. A translated
convex block swept along v equals the hull of its two endpoint copies.
Process blocks separately to preserve holes.

GJK reduces a simplex of up to four support pairs. Boundary triangles use
the existing wide closed projection. The weights give feasible witnesses
and a stroke fraction equal to the weighted endpoint bits. Each positive
weight has a (piece-local vertex A, piece-local vertex B, endpoint) key.
`point_a` already includes the weighted displacement. Subtract fraction × v
to recover the point on the starting placement. The fraction is a witness
location, with no first-time guarantee. A minimizer need not be unique.

For a feasible difference u, its norm bounds the distance from above.
For nonzero u, the minimum dot product of the swept difference along
u / ‖u‖, clipped at zero, bounds it from below. Retain the largest dual
bound and smallest feasible upper bound. A swept box distance can also
raise the lower bound. For a compound, take the minimum over all block
pairs, retaining the smallest unresolved lower bound and possible ties.
A support plane alone need not give Euclidean distance. For two unit-half-width
cubes offset by (2 + 3/1024, 2 + 4/1024, 0), the largest box-axis gap is
4/1024 and the distance is 5/1024. A margin of 4.5/1024 leaves them apart.

## Evidence and limits

* `state` is 1 for distance at most the margin, 0 for certified separation
  and −1 for undecided. `converged` describes distance width. `intersect`
  is positive evidence of a common point, including exact touch.
  A zero lower bound alone cannot establish intersection. No penetration
  magnitude is computed. `axis` points from B towards A for a resolved
  positive separation. `ambiguous` flags potential block ties or an early
  exit, without testing uniqueness within one block.
* `decision=True` permits early termination. A clear row rejected by boxes
  alone has no chosen pair, NaN witnesses and infinite upper bound.
  `scan=True` disables box pruning and the cross-block early exit.
  The default distance mode checks all potential competitors. A threshold
  result may be known while another block can still improve the minimum.
* Use explicit f32 storage within the bounds of Compound, a positive
  determinant, native f64 and fast math off. The scale M covers eight
  times the source coordinate magnitudes, relative translation, stroke
  and a 2⁻⁴⁰ floor. Device dot products use f64. Length guards are
  2⁻⁴⁰ M. The default target width is 2⁻³² M. Strict signed tetrahedron
  sub-volumes beyond 2⁻³⁸ M³ certify enclosure. The returned coordinates
  and barycentrics still have rounding error. These guards are engineering
  filters tested against stored inputs, without a universal roundoff proof.
* Repeated support, near-zero residual or the step cap preserve bounds.
  `exact_budget` allows CPU retries of whole rows. Integer simplex
  projection enumerates all subsets and accepts only a supporting plane
  equal to the feasible objective. Margin comparison uses squared integer
  ratios. A retry is capped at 128 reductions per candidate pair. Failure
  leaves the original bounds intact. `work` reports first-pass box checks,
  visited block pairs, support calls, peak calls on a pair and unresolved
  pairs. `pending` can be finite even if the competitor cannot win.

## Checks in metres

The 1.5 mm square pin centered in a 2 mm opening clears by 250.00004 µm.
At 45° it extends 60.66012 µm outside the opening in cross-section. Both
endpoint placements are separated and the swept solids intersect. At the
nominal critical angle the stored data still have a 0.0537 nm gap. A common
axis permutation preserves distances. Adding (256, 32, −8) before f32 pose
storage changes a small offset enough to change classification.

For 96 held-out tilted, sheared six-sided probes, 56 met the margin and
53 intersected. All device states and bounds agreed with integer retry.
Independent SAT and vertex-face plus edge-edge enumeration differed by at
most 2.2e−19 m. The reference also tests exterior strokes against original
surface triangles individually. That test assumes an exterior start.

On the 32-piece sleeve and an octagonal pin the source and union disagreed
on 3 of 15 strokes, all extra obstructions. At 90 µm offset and zero angle
the original opening still clears by 6.02 µm. The outer hull blocks all 15.
A shared cut sample is 342.79 µm from the nearest original triangle.
Keep the source mesh for surface attributes and whole-object mass properties.

## Cost on a laptop

One batch has 512 pin placements against the same 32 blocks. Times are
milliseconds p50/p99 over 30 warm samples after three warmups, rotating jobs,
including transfers, host result construction and synchronization. Frame
includes re-uploading all 512 pin poses and one full distance call. Scan
visits every block. Retry8 budgets eight CPU row retries. Architecture
fallback was disabled on x64 and both RTX 4060 Laptop backends.

| Input | Backend | Full | Decision | Scan | Retry8 | Update | Frame |
|---|---|---|---|---|---|---|---|
| Far | CPU | 4.98/6.94 | 1.64/2.26 | 7.51/10.56 | 5.02/7.03 | 7.40/13.78 | 12.07/16.42 |
| Far | CUDA | 3.02/5.72 | 1.67/2.07 | 3.62/6.82 | 2.83/3.69 | 7.79/11.63 | 10.73/14.46 |
| Far | Vulkan | 2.52/6.34 | 1.19/5.23 | 3.24/5.57 | 2.42/5.08 | 4.98/14.63 | 7.35/16.67 |
| Critical | CPU | 23.41/37.44 | 10.70/23.00 | 26.93/46.59 | 184.17/208.23 | 7.42/8.61 | 30.13/45.37 |
| Critical | CUDA | 8.57/11.82 | 6.20/9.75 | 8.56/13.43 | 167.12/186.86 | 7.40/9.75 | 16.05/20.60 |
| Critical | Vulkan | 8.12/8.78 | 6.25/7.84 | 8.36/9.10 | 150.28/182.00 | 6.43/10.98 | 12.57/16.06 |
| Stroke | CPU | 23.42/29.67 | 12.58/15.86 | 28.81/35.70 | 23.88/31.59 | 7.87/10.17 | 31.68/41.59 |
| Stroke | CUDA | 6.93/9.49 | 5.37/8.61 | 7.00/10.39 | 6.84/10.73 | 7.72/10.43 | 14.88/21.37 |
| Stroke | Vulkan | 6.72/10.84 | 5.53/13.15 | 6.92/17.84 | 6.69/16.52 | 5.08/21.32 | 11.60/30.86 |

The critical batch sets two thirds of margins from a prior upper bound
rounded to f32. Nineteen rows remained undecided, eleven after eight retries.
The full integer audit found 259 blocked, with no incorrect committed decision.
The stroke had 138 intersections, zero undecided and 13,454 visited pairs
out of 16,384. Peak support calls per row at p50/p99/max were 9/10/10.
Decision mode visited 9950 pairs. Far decisions required no support calls.

Packing and first upload took 98/107/86 ms in CPU/CUDA/Vulkan order,
excluding partition and prior kernel compilation. Resident Compound payload
was 253,120 bytes. External output uses 224 bytes per row. Python-traced
peak on a warm stroke call was about 300 kB and on pose update about
419 kB. These figures exclude driver and allocator reserves. The
measurements support offline stroke checks, with a separate queue for
ambiguous margins. Rotating sweeps, contact manifolds and response are
outside the contract.
