# Sliding on a selected triangle

A material marker travels with its vertices. A point selected again by a
stationary ray can stay still while its UV changes. Save the following in
a Python file to see the two weight derivatives for the scalar attribute
(0, 1, 0). A frozen row would give zero.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._differential.sliding import OK, contact_frame, contact_jvp, ray_frame, ray_jvp

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
mesh = ti.Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f"), np.array([[0, 1, 2]]))
x, surface = mesh.positions, mesh.faces


@ti.kernel
def translate() -> ti.types.vector(5, ti.f32):
    p = ti.Vector([.25, .25, 1.])
    d = ti.Vector([0., 0., -1.])
    tag = ti.math.ivec4(0)
    k = surface.closest_point(p, x)
    t = surface.ray_cast(p, d, x, 0., 2.)
    # This surface has exactly one triangle in physical order.
    a, b, c = x[0], x[1], x[2]
    m = contact_frame(a, b, c, k.weights, k.point-p, tag, k.index >= 0)
    r = ray_frame(a, b, c, t.weights, t.t, d, 0., 2., tag, t.index >= 0)
    dx = ti.Matrix.rows([b, b, b])
    j = contact_jvp(m, tag, dx, a, 0.)
    y = ray_jvp(r, tag, dx, a, a)
    return ti.Vector([j.gap, y.t, j.weights.y, y.weights.y, ti.cast(j.status+y.status, ti.f32)])


np.testing.assert_allclose(translate(), [0., 0., -1., -1., OK])
```

## Conditional contract

These private f32 helpers consume an existing hit. Use finite local coordinates
with representable intermediate values. Keep selection, visibility and
attribute ownership in the caller. A local record cannot detect an unseen
competitor. A stable tie break by source ID does not certify differentiability.

* Select with the existing scan or BVH, or use a finite sphere row. Keep the
  original value on a miss or uncertain branch and skip its derivative.
  Feed `surface.indices(hit.index)` in winding order to position gathers
  and `scatter_positions`. Resolve an independent UV row with
  `uv_indices[hit.face]`. For `triangle_sphere`, use positions relative to
  the center for selection and pass `first` as the residual. The normal
  points from the center towards the triangle. A fixed thickness subtracts
  from the gap and has zero rate.
* Pass a caller-owned ivec4 identifying world, geometry, query and attribute
  snapshots. Include topology, permutation and pose in geometry identity,
  and radius or bounds in query identity. Retire saved hits on any change.
  Never relabel a saved hit with a new stamp. Build frames and gather values
  from one snapshot. JVP and VJP reject unequal stamps. Do not recycle
  versions or share stamp namespaces between owners. For a WorldSurface
  validate its token and epoch as well.
* Pass false for `selected` on a known tie, stale selection or unresolved
  competition. Require OK on both the frame and the derivative before any
  attribute reads or additive writes. Invalid outputs are placeholders.
  On an active edge or vertex, require strict separation from every inactive
  corner. Small positive weights and near-zero separation are unresolved.
  The dimensionless 2^-15 guards protect only the derivative path. They
  provide no bound on a safe finite step. Requery after a step.
* Zero distance makes the unsigned distance and radial direction singular.
  The projected point alone may remain smooth. The combined record declines
  it conservatively. A ray at a clip endpoint may only be valid on one side.
  Shared edges can have different attribute slopes or a jump at a UV seam.
  Thin faces, grazing directions and these boundary cases return no combined
  derivative. Discrete pixel selection and material filtering are external.

## Linearization

Let X and V contain positions and rates by row, w the selected weights,
G the active barycentric spatial gradients by row, and U = Vᵀw. The
active projector P = XᵀG has rank two, one or zero. With r = Xᵀw − p,
differentiating orthogonality to the moving span gives

    z = δp − U − Gᵀ V r
    δw = G z
    δq = U + P z
    δgap = n · (U − δp) − δradius
    δn = (I − nnᵀ)(δq − δp) / |r|

The tangential motion cancels in distance. A frozen load F has virtual work
F · U = Σ (wᵢ F) · Vᵢ. A resampled attribute A instead has rate
Aᵀδw + δAᵀw. Use `attribute_jvp` for vector data. In reverse,
`attribute_vjp` adds attribute gradients and supplies the weight seed to
`contact_vjp` or `ray_vjp`. Clear additive destinations once before use.

For a ray let L = δo + t δd and m be the face normal. Then
δt = m · (U − L) / (m · d), δq = L + d δt and δw = G(δq − U).
Signed physical travel is t |d|, with rate |d| δt + t d · δd / |d|.
For unsigned length take the absolute value and handle the kink at zero.

## Cost comparison

Run `python -m benchmarks.geometry_sliding cuda` with cpu or vulkan as
alternatives. One query pair includes a nearest point and a finite ray.
The value route produces gap, t and two scalar attributes. Both derivative
routes also produce directional observations and scatter the two position
pullbacks into a separate buffer for each seed. Both select once per pair.
The saved route adds a 64-byte hit record per pair and a kernel boundary.
All seeds in this experiment are available together. Delayed consumers
may benefit from saved records if they would otherwise repeat selection.

Each full frame updates positions, evaluates the queries, clears gradient
outputs when used, and reads back one result with synchronization. The
isolated forward and reverse measurements take saved hits, with clearing
included in reverse. The benchmark alternates order, warms up twice and
takes 32 samples per route by default. Interpret p99 as near the observed
maximum. Full-array comparisons run outside the timed sections.
