# Shared supports and motion of finite triangles

This private diagnostic certifies one point against all supplied triangles
in a single world. The host works on exact binary input values. Derivative
evaluation uses the existing device f32 operators. No default changes.

```python
import numpy as np
from taichi_forge.geometry._differential.support_motion import SupportMotion

x = np.array([[0,0,0], [1,0,0], [0,1,-1], [0,-1,-1]], "f")
p = np.array([.5, .25, 1.], "f")
s = SupportMotion(4, [[0,1,2], [1,0,3]])
h = s.resolve(x, p, (0, 1, 0, 0))
assert h.nodes == (0, 1) and h.sliding_ok and not h.corner_ok
dp = np.array([0., 1., 0.])
v = np.zeros_like(x)
assert s.trace(x, p, v, dp, .5).status == "stable"
assert s.trace(x, p, v, dp, 1.).status == "changed"

flat = x.copy()
flat[:, 2] = 0
h = s.resolve(flat, p - .25 * dp, (0, 2, 1, 0))
assert h.gap_ok and not h.sliding_ok
```

## What the result means

`resolve` enumerates all finite candidates, including disconnected components.
Keep the full possible set. A contact provider with independent constraint
rows should call it separately on each row. IDs refer to physical degrees of
freedom. In a WorldSurface use `SupportMotion.from_world(view, corners)`
to snapshot the selected faces and permutation. The optional corner table
is indexed by source face. Without it every corner is a separate variable.
The stamp is (world, pose epoch, query version, attribute version).
Rebuild after connectivity, mapping, slot or candidate changes.

Let q be a projection, p the center and n = (q − p)/|q − p|. At positive
distance a nondegenerate triangle has a unique minimizing barycentric row,
even at an active-set boundary. The envelope derivative of the gap is

    n · (Σ wᵢ δxᵢ − δp) − δradius.

The finite minimum is differentiable if all winning gradients coincide
on the same variables. For independent physical nodes the center term
requires the same n, and the node terms then require identical sparse
weights. Equal positive supports suffice here because projection onto
their common nondegenerate simplex is unique. Canonicalize by physical
node before comparing. Equal coordinates of independent nodes do not
suffice. Degenerate winners and zero distance stay unresolved.

* `gap_ok` admits this common distance derivative alone.
* `sliding_ok` additionally requires strict positive slack at **every**
  excluded corner of every winner. Then the same affine projection governs
  point, radial direction and nodal velocity observations locally.
* `corner_ok` also requires the same active attribute slots after matching
  physical nodes. Matching values alone cannot identify their pullbacks.

Upload `packet(hit)` to a `Packet.field` for the publishing view. Keep the
value query separate. In a kernel call `m = linearize(view, rec, stamp)`,
then `support_jvp(m, stamp, dx, dp, dr)` or
`support_vjp(m, stamp, weight_seed, point_seed, normal_seed, gap_seed)`.
Inspect the returned flags. Unavailable derivatives are placeholders.
Form dx with physical rows in rec.ids order. Compose the weight rate or
seed with the sliding module's vector attribute helpers, using rec.slots
only when corner_ok. Accumulate g.x by calling view.row(world, rec.ids[i])
for each local row. A fixed material load still uses the original frozen
row and virtual work. Do not scatter once per tied face.

Publish the exact same pose and input versions used for host resolution.
A packet holds one representative after checking all winners. Its f32
calculation may additionally decline poorly conditioned geometry. Exact
strict slack can resolve the inactive-corner exclusion band on a vertex
or edge only if the active weight count survives. Use representable local
coordinates. The owner is responsible for version updates and non-aliasing.

## A support certificate is not a time step controller

`trace(x, p, v, dp, duration, budget=...)` traces the real affine path
given by the stored numbers. Fractions in the result multiply the signed
duration. A stable result provides the original compact rows. Recompute
weights, geometry and derivative validity at every sample. A stable positive
support does not imply strict inactive slack. The result cannot certify
independently rounded poses, stale records, a prediction error or solver
safety. Recheck quantized samples unless their exact representation on
the path is known.

All relative vertex coordinates use a common integer scale. On each
interval, positive Gram determinant and active numerators certify the
affine projection. Nonnegative inactive residual dot products certify
optimality on all incident faces. Exclude other faces by a swept box,
then a fixed separating plane or a moving affine projection with all
excluded corners on its far side. Strictly separate their lower bounds
from the active squared distance. Denominators are positive before cross
multiplication. Integer Bernstein signs are sufficient. Failure to prove
a sign triggers subdivision or an unknown result. A change needs an
exact witness that excludes the original support. A witness need not
be the first change. The prefix is only the proved portion. Tangencies
and exhausted budgets can return unknown. Requery on failure.

Run `python -m benchmarks.geometry_support_motion cuda`, substituting
cpu or vulkan as needed. The old device scan skips shared derivatives.
The equal-output comparison uses full host resolution at every sample
versus one host proof followed by local resolution or full fallback.
Positions and moving centers at the benchmark's dyadic sample times
are exactly representable. All paths update the view, clear, evaluate,
scatter and read back. Two warmups precede 16 rotated measurements per
route. Cold calls are sequential and can share compiled kernels. The
Python allocation peak excludes native and device memory.
