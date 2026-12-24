# Material points and nodal impulses in coincident worlds

Use the experimental [world surface view](geometry_world_surface.md) to borrow the
position, velocity and output Fields. For a moving triangle contact, call
`view.sample_hit(hit, request_id)` inside the kernel. It returns the
interpolated position and velocity, validity, original face, cell, world,
request, view token and pose epoch. Pass the same hit to
`view.scatter_add(hit, impulse)`. Check validity before consuming results.

For repeated support, store physical node rows once and supply independent
weights and impulses for the selected worlds. This example transfers a
distributed surface load through the split Tet4 binding.

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_tet_embedding import example
from taichi_forge.geometry import MaterialRows
from taichi_forge.geometry._material.tet_embedding import TetIndex
from taichi_forge.geometry.experimental import WorldSurface

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
x, t, q = example()
mesh = ti.Mesh(x, t)
b = TetIndex(mesh).split(q)
p, v, f = [ti.Vector.field(3, ti.f32, shape=(len(x), 2)) for _ in range(3)]
p.from_numpy(np.stack([x, x], axis=1))
speed = np.zeros_like(x)
speed[:, 2] = abs(x[:, 0])
v.from_numpy(np.stack([speed, -speed], axis=1))
view = WorldSurface(mesh.boundary, 2, p, v, f, layout="columns")
view.update_all()
rows = MaterialRows.from_binding(view, b, capacity=2 * len(b.cells))
w = np.stack([b.weights, b.weights]).astype("f")
j = b.reference_load([[0., 0., 1.]]).astype("f")
rows.refresh(np.stack([j, j]), weights=w, worlds=[1, 0])
f.fill(0)
rows.apply()
print((v.to_numpy() * f.to_numpy()).sum(axis=(0, 2)))  # [1/6, -1/6]
```

## Ownership and validity

* For explicit rows pass `MaterialRows(view, indices, faces, cells, capacity=...)`.
  Use nonempty Q×3 or Q×4 **physical** indices. Never apply the mesh permutation
  twice. Face and cell labels are supplied by the caller, with −1 for unknown.
  A split binding uses the original independent triangle ID and source cell.
  Check the Tet4 orientation contract before publishing a new pose.
* Capacity counts W×Q requests. Local slot q is the request ID. Read
  `position[w,q]` and `velocity[w,q]` only for selected worlds after a
  successful apply. The associated metadata is `face[q]`, `cell[q]`,
  `epoch[w]` and `view.token`. Unselected storage is untouched.
* `refresh` accepts f32 weights and impulses in the specified world order.
  Use None for impulses to retain them on an identical selection and support.
  It stamps the current pose. An update or local reset retires those stamps.
  A stale or disabled selected world rejects the whole apply before writing.
  Every method includes this scalar status read. Changes must be ordered.
  `replace` changes support for **all** worlds, invalidates both grouping
  plans and requires fresh inputs. Use individual hits for world-specific
  changing triangles. Do not mutate internal fields behind the view.
* Equal physical IDs within a row are summed before use. Four equal
  coefficients on [0,1,2,2] give a squared norm of 0.375. Independent
  requests contribute separately. Coefficients are never normalized.
  Supply finite data within the working range of f32 products and sums.
  The caller owns clearing, free/fixed projection and reaction accounting.
* Mixed nearest ties are ambiguous. Shared means all tied minima have one
  weighted support. Mixed ties publish no direction, regardless of grouping.
  The earlier f32 near-tie limitation still applies.

On CUDA, omitting `worlds` lets `refresh` upload the weights and any new
impulses directly to their fields if every row has distinct physical IDs.
Different rows can still share nodes. Explicit selections use the indexed
upload, as do supports that require merging and input arrays that may
overlap. This preserves the launcher's alias checks. Both routes retain the current
selection and pose checks. Passing `None` for impulses reuses the previous
loads only on the same ordered selection and support.

## Compare the three routes

The default `atomic` method gathers two vec3 attributes and adds directly.
`stable` expands world-specific destinations and terms, runs the existing
DeterministicScatterReducePlan and adds its flat sums to the borrowed output.
`shared` reuses one plan's local permutation and device offsets in every
world. It traverses the incident sources in stable order without a flat
term buffer. Both grouped methods are optional reproducibility controls.
Same-backend repeatability does not imply accuracy or bitwise agreement
between devices.

Run `python -m benchmarks.geometry_material_rows cuda` or substitute
`cpu` or `vulkan`. The default is 24 interleaved, synchronized samples,
64 requests per world. Fixed, weight-only refresh and replacement timings
include clearing and returning one vec3. The separate apply timing excludes
those two operations. Use `--reuse --reps 12` for alternating complete
8- and 128-use lifetimes, including construction of the grouping plan.
Run `python -m pytest -q tests/python/geometry/test_geometry_material_rows.py`
for physical mapping, virtual work, response and invalidation checks.
