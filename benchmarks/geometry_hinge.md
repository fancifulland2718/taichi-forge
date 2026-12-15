# Differentiating a fold

The private functions in `geometry._differential.hinge` take position vectors directly.
Here the reference is fixed at 0.25 radians. The shared edge has two
oppositely oriented faces. The last seed pulls back the wrapped difference.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._differential.hinge import HingeTable, hinge, scatter_hinge

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1]], "f")
mesh = ti.Mesh(p, np.array([[0, 1, 2], [1, 0, 3]]))
table = HingeTable(mesh.faces)
x = mesh.positions
out = ti.Vector.field(3, ti.f32, shape=4)


@ti.kernel
def pull() -> ti.f32:
    ids = table.ids[0]
    h = hinge(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], 0.25)
    if h.relative_ok:
        scatter_hinge(out, ids, h, 0., 0., 0., 1.)
    return h.relative


out.fill(0)
np.testing.assert_allclose(pull(), np.pi/2 - .25, atol=1e-6)
np.testing.assert_allclose(out.to_numpy().sum(0), 0., atol=1e-6)
```

## Fixed support and branches

* HingeTable snapshots incidence and the vertex permutation on the host.
  It reads connectivity and source IDs once. Use edge_rows to look up the
  original incidence edge, faces for the two source IDs, rows for the two
  compact indices and ids for the four physical nodes. The first source
  face defines the direction a to b. The opposite vertices are c and d,
  giving (a,b,c) and (b,a,d). Reverse just the edge or just the opposite
  pair to negate the angle. Reverse both to preserve it. Rebuild the
  table after topology, face order or physical mapping changes.
* Check status in incidence order for boundary, winding conflict,
  nonmanifold and repeated support. If count is zero no device ID table
  is allocated. Coordinates are checked by the local functions. A zero
  cross product is collapsed. Twice-area at most 2^-18 times the largest
  squared edge is singular. Use finite local f32 inputs with representable
  intermediate quantities and check status before consuming geometry.
* On a valid face use face_jvp for area and unit normal rates and face_vjp
  for the three position contributions. For a valid hinge the order of
  seeds is sine, cosine, principal angle, wrapped difference. Inspect
  raw_ok and relative_ok separately. Within 1e-4 radians of each cut the
  corresponding scalar derivative is suppressed. Sine and cosine survive
  both cuts. Suppression is a validity signal, never a zero physical
  derivative. Stay on one smooth branch during differentiation.
* hinge_jvp takes four nodal velocities. hinge_vjp returns four position
  contributions. scatter_hinge adds them to a caller-cleared physical
  vec3f Field. Use the same positions for both evaluations. A material
  tangent or a constrained degree-of-freedom map belongs to the consumer.

## Display observation

`geometry._differential.surface_observation.NormalObservation(surface)` sums raw
oriented face crosses and normalizes once per physical node. Supply
optional integer slots and nonnegative weights in compact face-corner
order to split creases or mask corners. A slot belongs to just one
physical node. UV splits alone need no change of physical support.
Weights stay fixed. Differentiating a changing corner angle would
require its own term.

Call forward(x, dx) to get normal, tangent and invalid. Then call
transpose(seed, out) for additive physical contributions. The stored edges
belong to that forward pose. Call forward again on a new pose. A bad
contributing face or a sum of length at most 2^-18 times the sum of
weighted cross lengths invalidates the slot. Invalid observations
contribute nothing. Do not use smoothing across a hard crease unless
that is the intended observation.

Run `python -m benchmarks.geometry_hinge cuda` with cpu or vulkan as
alternatives. Use `--resolution 32` or `--resolution 128` to isolate
one grid. The benchmark checks a hand-expanded kernel, inlined local
operators and a face cache refreshed once per frame. The cached comparison
uses a benchmark-local evaluator over experimental `shell.face` metrics.
The inline path calls the public `ti.geometry.hinge`. Each direction has
its own output. Forward and transpose timings exclude cache preparation.
Full timings include position update, clearing, optional preparation,
fused evaluation and a synchronized two-scalar readback. The benchmark
rotates execution order, discards two warmups and reports 24 samples
per route by default.
