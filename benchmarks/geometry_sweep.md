# Linear sphere sweep against the original solid

A private, opt-in check for a closed sphere moving along a line during
normalized time [0,1]. The target is one fixed placement of an admitted
source mesh. The result answers when a contact first exists. The caller
owns response, simultaneous constraints and any subsequent path.

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_acd_cross import shifted
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.sweep import sweep, UNKNOWN

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
x, triangles = shifted()
instance = Solid(x, triangles).place()
a = np.pi / 32
xy = [(4.900, 0), (4.910*np.cos(a), 4.910*np.sin(a))]
rows = (np.array([[*p, -3.2, *p, 3.2, .100, 0] for p in xy]) * .001).astype("f")
hit = sweep(instance, rows, exact_budget=2)
print(hit.state, hit.lower, hit.upper, hit.safe32)
print(hit.face, hit.ambiguous, hit.interpolate(x[triangles]))
assert not (hit.state == UNKNOWN).any()
```

Rows store start XYZ, end XYZ, nonnegative radius and nonnegative margin
in f32. The center interpolates those stored endpoints. Keep the same
[asset and placement](geometry_solid.md) across calls. For a translating
target transform both endpoints to its translating frame before storing
the inputs. This can introduce new rounding. Passing a changed placement
raises an error. No rotating target, deformation or proxy filter is used.

| State | Meaning |
|---|---|
| CLEAR (0) | Whole motion proved separate. Safe time is 1. |
| CONTACT (1) | First touch lies between lower and upper inclusive. |
| INITIAL (2) | Closed contact at 0. Exact tangency is flagged separately. |
| UNKNOWN (−1) | A possible earlier event or initial state remains unresolved. Never accept as clear. |

For CONTACT the lower bound excludes all strictly earlier times. Use
`safe` or `safe32` to step short of contact. They are zero for INITIAL.
UNKNOWN can still have a proved safe prefix. A hit returns original face
ID and weights, with overlapping candidate times marked ambiguous.
For a device bracket the witness is feasible at the upper end. For a CPU
root, weights display its isolated event rounded to floating point.
For INITIAL the witness is a nearest shell representative, even for a
center inside the solid. Only an unambiguous, positive-radius contact
with nonzero separation supplies a direction from witness to center.
Interpolation returns NaNs on rows without a face. A face chosen inside
a time overlap need not be the unique earliest feature.

## Why the prefix is safe

First classify the starting sphere on the occupied solid, including
interior points far from the boundary. Only separated moving rows enter
the mesh sweep. Traverse the existing heap near-child first. Intersect the
segment with boxes expanded by radius plus margin. Delay rejection until
the conservative entry exceeds the earliest confirmed upper bound. A
competitor with unresolved earlier time keeps the whole row unresolved.

For each finite triangle, propose a minimum from interval endpoints, a
plane intersection, vertex minima and stationary distances to finite
edges. A proposal can be inaccurate without causing a false rejection.
Project at the proposed time t, snap weights to the nonnegative dyadic
simplex, let y denote that point, u = p(t) − y, and
H = max(0, max over triangle corners a of u·(a−y)). For velocity v,

    distance(p(s), triangle)² ≥ u·u − 2H + 2(s−t) u·v.

This follows by dropping a nonnegative square. Both endpoints of this
affine lower bound must clear the threshold to discard the entire interval.
A feasible witness strictly inside the radius gives an upper time.
The closed contact set for one triangle is convex in time. Given a known
inside time, any earlier separated point therefore certifies its entire
preceding prefix. Bisect this bracket, trying neighboring points around
an uncertain sample. Stop at width 2⁻²² or leave the event undecided.
No uniform time or radius enlargement decides contact. The step limit
counts bisection rounds per candidate, with at most two extra probes in a
round. Setting it to zero keeps the initial checks and minimum proposals.

The guarded arithmetic requires strict binary64 and the stored-input
limits of the source queries. Let M bound the two relative endpoints,
the radius sum, and twice the maximum absolute source coordinate times
the maximum absolute row sum of the linear map. We can cap the geometry
term by the original 8× bound since each matrix entry is at most 2.
M is at least 2⁻⁴⁰. Translation is subtracted before interpolation.
The slab pad is 2⁻⁴⁰ M. Near-constant axes use an enclosing interval.
Other axes divide the padded bounds, whose slack covers roundoff over
unit time including when a computed entry is compared against an incumbent.
The squared guard is 2⁻⁴⁰ M² (8192 binary64 unit roundoffs times M²).
It covers the [static support calculation](geometry_compound.md), the
additional interpolation, slope dot product, threshold and affine sum.
The guards protect decisions. They do not guarantee an accurate feature
proposal in singular geometry.

An explicit CPU budget takes the first pending rows in input order.
Lift stored data and the forward map to a common integer grid. Intersect
each feature's affine domain with a quadratic distance sublevel, including
zero discriminants, constant polynomials and closed endpoints. Integer
square root isolates the first root to at most 2⁻¹¹² before outward
rounding to binary64. The exact initial check reuses the source winding
predicate. No host fallback occurs unless a nonzero budget is requested.

## Checks and measurements

```
python -m pytest -q tests/python/geometry/test_geometry_sweep.py
python -m benchmarks.geometry_sweep cuda --seed 940213 --repeats 50
```

Run cpu and vulkan in fresh processes too. The separate oracle uses
rational static triangle projection, the derivative of squared distance
and convex bisection. In a fixed active region that derivative is affine,
so it can locate non-dyadic grazing events without a sign change of the
gap. A second check on the axial fixture proves the minimum projected
distance occurs on the lowest cap before using the axial formula.

* The two axial paths both miss at both endpoints. The source gaps are
  +5.902428 and −4.085601 µm. Only the second touches at 0.026829384418.
  The proxy gaps are −6.771814 and +6.871131 µm. Only the first touches
  at 0.025597910938.
* The U-slot starts tangent and separating. Closed first contact is zero.
  Restart at the proved-clear midpoint to isolate the later impact at 7/8.
* The full 4096-row axial batch has 2692 contacts, no unresolved rows
  and no incorrect decisions on any backend. All intervals contain their
  reference roots. Rounding the root directly to f32 lands late 2294
  times. The conservative f32 times all precede contact.
* On 96 critical rows including repeated endpoint, grazing and nearly
  parallel controls, 80 require integer resolution. All 88 contacts and
  8 misses agree after refinement. Two independently seeded noncircular
  seats at two scales give 256 oblique paths, 215 contacts and 41 misses,
  all decided on device. The second seed also varies the approach radius.
* The earlier deforming point–triangle example still supports moving faces.
  It needs caller-supplied pairs. Its band status stays undecided. The
  static query integrates the heap and the initial solid check.

Hot p50/p99 in ms on one RTX 4060 Laptop system. Each ordinary column
has 50 batches including host validation, transfers, compaction, decisions
and witnesses. The last includes CPU resolution of 80 rows, 10 batches.

| Device | Sparse 8 | Axial 4096 | Critical 96 | Critical with CPU |
|---|---:|---:|---:|---:|
| CPU | 1.37/1.97 | 7.32/11.91 | 1.49/2.99 | 49.05/58.43 |
| CUDA | 2.72/5.18 | 18.73/25.02 | 2.34/4.50 | 51.16/55.28 |
| Vulkan | 3.58/10.63 | 22.64/34.06 | 3.68/10.12 | 48.13/61.88 |

On the axial batch each sweep visited 96.44 nodes, 5.30 triangles and
34.03 feature proposals on average, besides the initial classification.
The largest time width was 2.385e−7 or less and the largest absolute
witness gap was 7.63e−10 m. The immutable asset plus one placement uses
129280 B of device table payload. The 4096-row sweep transfers 557056 B
plus 180224 B for starting classification. Peak host allocations traced
during one hot query were about 1.82 MB. These counts exclude driver
and compiler allocations. Prefer CPU for the measured host-facing batches.
Budget exact rows separately on critical workloads.
