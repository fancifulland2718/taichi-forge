# One open chain for capsule queries and display

This internal example has a 200 mm edge. A 70 mm sphere 80 mm from the
axis misses both endpoint balls by 40.06 mm but penetrates the 18 mm
capsule by 8 mm. The same pose supplies a fixed material sample and a ray
pick on an open display tube.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._paths.chain import Chains
from taichi_forge.geometry._paths.tube import Tube

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
p = np.array([[0, 0, 0], [.2, 0, 0]], 'f')
x, v, out = [ti.Vector.field(3, ti.f32, shape=2) for _ in range(3)]
x.from_numpy(p)
v[1] = [0, 1, 0]
scalar = ti.field(ti.f32, shape=2)
scalar[1] = 1
path = Chains(p, [[0, 1]], [0, 1], [.018], 1, x, v, out)
segment, t = path.bind(0, .1)
tube = Tube(path, 0, 0, 16)


@ti.kernel
def probe() -> ti.math.vec4:
    h = path.sphere(0, 0, ti.Vector([.1, .08, 0.]), .07)
    a = path.sample(0, 0, segment, t)
    if h.normal_valid:
        path.scatter_add(h.sample, -h.normal)
    b = tube.pick(ti.Vector([.1, .08, .001]), ti.Vector([0., -1., 0.]), 0., .2, scalar)
    return ti.Vector([h.gap, a.velocity.y, b.sample.material, b.value])


path.update_all()
tube.update(reset=1)
out.fill(0)
np.testing.assert_allclose(probe(), [-.008, .5, .1, .5], atol=1e-6)
np.testing.assert_allclose(out.to_numpy()[:, 1], [-.5, -.5], atol=1e-6)
```

## Ownership and validity

* Reference positions and ordered Segment2 connectivity use physical storage
  IDs. The segment row is the source ID. Offsets split those rows into
  nonempty open chains. Repeated node IDs in a chain and zero reference
  lengths are rejected. Closed loops are unsupported. Give one constant
  radius per chain. For a linear radius, `envelope` only bounds the swept
  balls. Projecting onto the axis need not minimize distance minus radius.
* Borrow flat world-major vec3f Fields for current x, v and additive output.
  The owner commits the pose, then calls `update_all()` or calls
  `update(world, enabled)` inside a kernel. Serialize writes and publication.
  Republish after any local reset. A collapsed or unresolved f32 arc disables
  that chain. Old samples cannot scatter after publication. Bind reference
  length once per topology and resample the returned segment and parameter
  after movement. Current arclength is recomputed from the live lengths.
  For segment tables that fill a GPU block per world, `update_all()` first
  computes independent lengths in parallel using the existing arc table.
  The prefix is still accumulated in segment order, including the check
  that each nonzero length advances the sum. Smaller tables, CPU updates
  and explicit per-world updates compute lengths inline.
* `sphere` searches a single chain at one instant, with a closed projection
  on each finite edge. The normal points from the axis to the sphere.
  Only use the two surface witnesses when normal_valid is set. A point on
  the axis or equal minima on distinct supports have no direction. Ties
  use the lowest source ID. A shared endpoint is a single support.
  These are f32 decisions in local coordinates. Near ties can round together.
  The minimum component gap is not a penetration depth for the entire union.
* For many probes on a long chain, optionally build
  `tree = ChainIndex(path, world, chain)` from the same private module.
  Call `tree.refit()` after publication, then `tree.sphere(center, radius)`
  in the kernel. An out-of-date tree returns an invalid sample. The seed
  points only bound the search. The extra padding belongs to box culling.
  Use the scan as the reference for unfamiliar scales and folds.
* A normal impulse may be shifted onto the axis without changing torque.
  For an off-axis tangential impulse J, the missing couple is offset × J.
  The two nodal translations do not encode an independent twisting moment.

## Picking

Call `tube.update()` after each publication. Pass `reset=1` on a discontinuity
to discard temporal transport. An antipodal turn (dot ≤ −0.9999) invalidates
the frame. Check for a nonzero tube epoch matching the published world
before drawing. Picking checks this internally. With `indexed=True`, publish
a valid pose before construction. Initial Morton ordering reads back once
and subsequent updates refit the existing surface BVH on device.

Rings use averaged unit tangents and transported radial shading normals.
The last sector interpolates through u=1 using face corners. Picks report
the material parameter of the triangle strip, which can differ from the
closest axis parameter in a bend. The scalar Field uses the same layout
as the nodes. This mesh has no caps. It can self-intersect and does not
model the spherical ends or the exact capsule envelope at a joint.

Run `python -m benchmarks.geometry_chain cuda` (also cpu or vulkan) for
the subdivision sweep and comparisons with and without indices. Each hot
timing excludes two warmups, synchronizes and reports p50/p99 in ms.
The query frame includes publication, optional refit, clearing, queries,
normal impulse transfer and readback. Display includes ring generation,
optional refit and one pick with readback. They are separate consumers.
