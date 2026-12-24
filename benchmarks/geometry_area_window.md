# Static surface integrals over a rectangular window

Run `python -m benchmarks.geometry_area_window cuda` with this checkout on
PYTHONPATH. Use cpu or vulkan to select another backend. The private
implementation requires native f64 and fast math disabled. Run
`python -m pytest tests/python/geometry/test_geometry_area_window.py` for the
independent reference, failure cases and transpose checks.

```python
import taichi_forge as ti
from benchmarks.geometry_area_window import bind, square
from taichi_forge.geometry._material.area_window import AreaWindow

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
x, t = square(1)
view, reference = bind(x, t)
u = x.copy()
u[:, 2] = x[:, 0]
view.v.from_numpy(u)
table = AreaWindow(view, reference, (1., 1.), (1, 1))
table.forward((0, 0, 1))
print(table.integral.to_numpy(), table.positive.to_numpy())
full, on_surface = table.averages(positive=True)

pressure = ti.Vector.field(3, ti.f32, shape=table.integral.shape)
pressure.fill(1)
view.out.fill(0)
table.transpose_add(pressure)
print(view.out.to_numpy())
```

## Geometry and ownership

Choose the intended reference faces in a WorldSurface. Supply one
reference XYZ per physical storage row. Mesh.vertex_map is applied to
logical triangles once. An optional idempotent stitch map routes split
physical rows to explicitly selected coincident owner rows. Do not infer
identity from coordinate equality. All worlds share the reference chart,
with separate input and output fields. Publish active worlds with the
existing view.update mechanism.

The two orthonormal axes point toward increasing column and decreasing
row respectively. The origin is the window center. Size is (width,
height) in physical units. Shape is (rows, columns). The first row
is on the positive second-axis side. Each pixel has equal projected
area. A sloping face contributes projected area, with the actual
three-dimensional reference position retained for moment calculations.

Construction reads connectivity once. It projects and clips on the host
with rational arithmetic on the supplied binary coordinates and frame.
Each nonempty cell-face polygon is triangulated. For a fan triangle,
multiply its area by the mean of its three parent barycentric vectors.
The sum over the fan is the row of integrated shape functions. The
offsets index source face IDs, physical nodes, area and the three weights.
A separate fan table supports nonlinear integration.

A separating-axis test on convex polygons in the same cell rejects
positive-area double coverage even when a gap cancels it in total area.
Shared edges and points are legal. Gaps and holes are explicit in
`covered`. Only the window interior is checked for overlap. A degenerate
projection, invalid map or invalid input raises ValueError. A budget or
precision failure raises OverflowError. Do not consume a partial result.
The budget caps pixel count and separately limits candidate cell clips
plus pair tests. Projection, row scans and allocation are additional costs.
Keep the original surface for unresolved requests.

The table is a snapshot. Use `table = table.replace(new_reference, size,
shape, ...)` to change the chart. This retires the old binding even on
failure. Bind a new view for topology or storage changes. Order updates
and queries explicitly. Results are overwritten on forward, and host
averages read the last successful result. The caller owns all borrowed
fields and must keep them live.

## Readings and loads

For world w and cell c the vector integral is the sum of W_ci u_wi
over physical nodes. Full means divide by pixel area. Covered means
divide by measured coverage and return NaN for empty support. Empty
integrals and full means are zero.

The positive output integrates max(direction dot u, 0) pointwise.
On each mixed fan triangle the two zero crossings give either one
smaller triangle or a quadrilateral split into two triangles. No host
crossing retry is needed. On the centered unit square with d=x the
positive integral is 1/8. Clamping the integral gives zero, and clamping
the four nodal values first gives 1/4. A tent with unit center and zero
corners integrates to 1/3. Removing the center preserves geometry and
loses this signal.

Only the linear integral has the fixed transpose. Supply vector traction
per projected area. With meters and Pa, transpose_add adds newtons to
view.out. Clear it explicitly for an independent evaluation. For seeds
on means, divide the seeds by the corresponding nonzero denominator
before applying the transpose. Compute torque with the same nodal
positions as the virtual displacement. No constitutive model is implied.

Device rows factor binary64 area from binary32 normalized weights to
retain tiny overlaps. The linear gather uses the existing vec3f helper,
then accumulates scaled contributions in binary64. Fan coordinates and
positive-part arithmetic use binary64. Scatter scales traction to vec3f
and uses the existing atomic transpose. Expect order-dependent f32
roundoff and loss of forces outside the representable range. Inputs
must be finite and scaled for f32 field arithmetic. Validation reads a
device status before dispatch. These costs and host construction favor
reuse on fixed reference windows.
