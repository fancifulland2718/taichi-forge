# Material samples on a triangle reference surface

Locate each sample once on the host. Subsequent frame
values may change freely, including when independent layers cross. Neither
the mesh nor the device query defaults change.

```python
import numpy as np
from taichi_forge.geometry import bind_triangles

layout = dict(
    rest=np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0]]),
    triangles=[[0, 1, 2]],
    vertex_index=[4, 1, 2],
    points=np.array([[.5, .5, 0], [.5, .5, .125]]),
    source=[90],
)
table = bind_triangles(**layout, project=.125)
assert table.status.tolist() == ["attached", "projected"]
u = np.array([[0., 0, 0], [0, 0, 1], [0, 0, 1]])
moved = table.transport(u, **layout)
foot = table.gather(layout["rest"] + u, **layout)
np.testing.assert_allclose(moved - foot, table.residual)
force = table.transpose(np.ones((2, 3)), 5, **layout)
```

## What the reference means

Triangle indices address rows of the reference samples. Each sample maps to
a physical node through `vertex_index`, which defaults to the identity. Source face IDs default to input
face order. Supply stable IDs for a subset or a reordered table. `allowed`
restricts the candidate set at binding time. Keep the layout as shown for
checked operations. They compare the point sequence, reference coordinates,
connectivity, physical IDs and face IDs with immutable copies. Rebuild after
a change, including a new selection policy. A caller tracking coincident
observations with distinct identities must also preserve its own request IDs.

The default requires exact membership of the supplied binary coordinates.
Set `tolerance` to the admissible attachment distance in the input length
unit. All feet in this closed band compete equally. Only when the band is
empty can an explicit `project` limit admit the nearest orthogonal foot.
Both policies require the foot inside the closed source triangle. Neither
extends edges across a hole. A world-space distance cannot repair a bad
row mapping or recover information lost in storage. For instance, adding
2²⁰ to two layers separated by 2⁻¹⁸ preserves the split in binary64 and
collapses it in binary32. Subtract a shared origin before narrowing or
supply source IDs if the material is known separately.

The build screens outward-rounded boxes in binary64, one point at a time.
It reuses SurfaceTopology and the integer triangle distance routine. A
clamped feature is eligible only if its squared distance equals the squared
plane distance exactly. Candidate ranking and support comparison use integer
products and rational numbers before output rounding. Zero terms drop out,
and repeated physical IDs add. Aliases must agree in reference coordinates
and in sampled values. Only equal physical rows can coalesce. The smallest
source ID then records provenance. A single closest-face BVH winner cannot
make this decision for coincident independent sheets.

- `outside` means no eligible foot. `ambiguous` means distinct winning rows.
- `ill` conservatively blocks a query if an eligible triangle has altitude
  at most 2⁻⁴⁰ of its longest edge or a collapsed hull lies within range.
- `exhausted` means the number of overlapping boxes exceeded the per-point
  exact-test budget. Screening itself scans all selected boxes. Time scales
  with point count times face count plus exact work. The build avoids a
  dense point-by-face weight array.

For these four states, face and row IDs are invalid and interpolation gives
NaN. Reject nonzero loads on such rows. Use both frames' coverage masks when
differencing observations. Preserve point order even for identical counts.

## Applying W and its transpose

`gather(x)` returns the interpolated support. `transport(u)` returns the
reference point plus interpolated displacement. Their difference for
x = rest + u is the initial residual, fixed in world axes. There is no
offset rotation model. The transpose conserves virtual work and transfers
the moment about the interpolated support. A load applied at an offset
would require its own couple.

For fully covered observations use `ti.geometry.MaterialRows.from_fields(table, x, v, out)`
with physical fields, or `MaterialRows.from_binding(view, table, capacity=...)`
for an experimental WorldSurface. Upload f32 impulses with `refresh(loads)`.
The world path needs another refresh after each pose publication. Both paths
reuse the bound weights in f32. Quantization and atomic reduction order can
differ from the NumPy path. No per-frame BVH rebuild is needed.

Run `python -m benchmarks.geometry_triangle_binding` for a tilted two-layer
comparison with independent exhaustive QR projections and a force, torque
and work check. It uses well-separated interiors. The exact ties, layout
changes, holes, closed limits, conditioning, BVH control and device transfer
are covered by `python -m pytest -q tests/python/geometry/test_geometry_triangle_binding.py`.