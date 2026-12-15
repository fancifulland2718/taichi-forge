# Tri3 material and display geometry

This private example evaluates the energy of the coordinate field x on
two triangles, then doubles the height of one face. The nodal average
depends on which measure the face scalar represents.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._differential.tri3 import Tri3

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
rest = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, -9, 0]], "f")
mesh = ti.Mesh(rest, np.array([[0, 1, 2], [1, 0, 3]]))
x = ti.Vector.field(3, ti.f32, shape=4)
x.from_numpy(rest)
a = Tri3(mesh.faces, mesh.positions, x)
u = ti.field(ti.f32, shape=4)
u.from_numpy(rest[:, 0].copy())
load = ti.field(ti.f32, shape=4)
values = ti.field(ti.f32, shape=2)
values[1] = 1
mask = ti.field(ti.i32, shape=2)
mask.fill(1)


@ti.kernel
def stiffness():
    for i in range(a.m):
        a.add_transpose(i, a.gradient(i, u), load)


load.fill(0)
stiffness()
np.testing.assert_allclose(u.to_numpy() @ load.to_numpy(), 10., rtol=1e-6)
x[3] = [0, -18, 0]
a.update(x)
for mode, expected in (("equal", .5), ("reference", .9), ("current", 18/19)):
    a.project(values, mask, mode)
    np.testing.assert_allclose(a.value.to_numpy()[:2], expected, atol=1e-6)
```

## Contract

* Use compact face rows for every face field and physical vertex rows
  for nodal inputs and destinations. The view borrows the surface. It
  applies the physical map through surface.indices. Use source_face to
  reorder source attributes before calling project. UVs and split shading
  normals retain their own corner slots. The displayed smooth normals here
  use current area and are independent of the scalar validity mask.
* The constructor samples flat vec3f Fields into two geometry tables. Call
  update after current position changes, including in-place writes or a
  reset. It refreshes all faces. Use rebase(rest, x) after reference edits.
  Replace the view for a different topology, face order or vertex map.
  Project again before using display buffers after any such change.
  Submit these operations in order. There is no address-based tracking.
* F maps the reference tangent frame to the current ambient space. Its
  first basis direction follows the first edge. The second is normal
  cross first. The two stretches are descending singular values.
  gradient and jacobian default to current tangent gradients in ambient
  coordinates. Pass True as the final argument for reference gradients.
  A vector field has one Jacobian row per component.
* add_transpose accumulates the positive area-weighted adjoint into a
  separate, caller-cleared scalar or vec3 Field. It uses the same final
  argument to select geometry. Use a vector flux for scalar fields and
  a matrix with one row per component for vector fields. A constant flux
  on a planar patch retains its boundary conormal term. The negative of
  the stiffness action divided by lumped mass gives the coordinate
  Laplacian. Open boundaries require separate treatment.
* A face with unusable reference or current area contributes nothing.
  Check valid(i) before interpreting F or stretches. Work in local f32
  coordinates with representable differences and products. Near collapse
  can amplify noise. These are geometric diagnostics, with no material
  constitutive law or inversion policy.
* Equal weights count valid incident faces. Reference and current modes
  accumulate one third of the chosen triangle area per corner. Zero mass
  marks an unsupported vertex. The lumped projection preserves the integral
  in the chosen measure, but local nodal values can change under refinement.
  Averaging a stress scalar does not define a material density.

Run `python -m benchmarks.geometry_tri3 cuda` or use cpu or vulkan.
The benchmark compares a fused hand kernel for valid faces, refreshing
both geometry tables, and refreshing current geometry alone. All three
paths use `ti.geometry.principal_stretches` in descending order. The hand
kernel independently constructs the deformation gradient. It times
resident results and six output downloads separately. Each operation has
two warmups and 24 rotating synchronized samples. The nonuniform cylinder
test excludes both open end rings from curvature statistics.
