# Picking across an instance world and a sampled scalar field

Run `python -m benchmarks.geometry_mixed_pick cuda` with the checkout on
PYTHONPATH. Substitute `cpu` or `vulkan` to select another device. The
example uses native f64 with fast math and architecture fallback disabled.
Run `python -m pytest tests/python/geometry/test_geometry_mixed_pick.py` for the
adversarial cases.

## Contract

`_mixed_pick.MixedPick(world, grid, object_id)` is a private host query
for occasional pointers. It binds one `_scene.Instances` world and takes
a host snapshot of a `ti.geometry.GridRays` field and optional mask.
Use a distinct grid ID. Call `picker.refresh(grid)` after every grid edit
or relocation. This reads all nodes again, even for the same field address.
A pose update or refresh invalidates old picks. Call `pick.check()` before
consuming a saved record. Serialize updates with queries.

```python
pick = picker.first(rows)[0]  # contiguous f32 rows [o.xyz, d.xyz, lo, hi]
while pick.state == 1:
    accepted = [hit for hit in pick.check().group if accept(hit)]
    if accepted:
        break  # caller resolves any ties among the survivors
    pick = picker.next(pick)
```

Each group is complete at one mathematical parameter. Keep both incident
faces on an edge and every coincident instance. The caller may collapse
faces within an object. Never resolve priority by array order. Continuation
recomputes the original closed interval by ordinal. A constant level run
is one event at its start with a separate end. A mesh in its interior is
a later event. The first root may be an exit. The original interval and
grid domain determine which sides exist.

* `t` and `end` parameterize o + t d. Two different groups can report the
  same binary64 t. Travel is (t − lo) times the direction norm. The camera
  owns conversion to display depth and visibility.
* TRIANGLE carries source face, barycentrics, front flag and geometric
  normal. Grid events carry source cell, local coordinates, strict
  before/after signs and the normalized scalar gradient in the arriving
  cell. Normal validity refers to the evaluated vector. Geometry attributes
  and depths are approximate even when the ordering is resolved.
* State 0 is a miss. Negative states publish no candidate. INVALID covers
  zero direction and missing or nonfinite samples. EXHAUSTED covers the
  per-ray cell cap, total mesh hit cap or group capacity. UNCERTAIN covers
  the batch exact-row budget and unresolved root isolation. A full scan
  can conservatively reject because of an invalid suffix. Raise a budget
  or repair the data and restart from the original row.

## Why refine the prefix

A rounded zero at a stationary point can hide two crossings or fabricate
a tangency. The native grid first hit provides no exclusion certificate.
Consequently this option runs the existing rational mesh retry for every
admitted row, and recomputes the grid restriction from stored f32 values.
It skips cells whose eight samples strictly exclude the level. For the
others, integer Bernstein subdivision isolates simple roots. Repeated
roots of degree at most three are rational and handled separately. The
subdivision depth cap is 160. A mesh depth in a one-root bracket is
compared by exact polynomial evaluation, including true equality.
Ranking uses the exact mesh layers and intervening gaps. Ordering within
a gap follows the isolated roots in traversal order.

`bounded=False` gathers independently. The default stops before a cell
starting strictly beyond the first rational mesh depth, extending through
a pending plateau. This keeps knot sidedness and avoids rounding a mesh
bound down. It still enumerates axis knots and the mesh retry scans
candidate assets. Cell counts measure inspected boxes, excluding knot
construction. Cost and storage grow with grid dimensions, faces, visited
cells and events. Use the native separate queries for throughput when
their numerical contract is sufficient.

The benchmark alternates the field and pose, and rotates submission
order. It includes updates, synchronization, host transfers, selection
and any retry. The device comparison combines the two native first hits
only on the analytic, separated example. All three paths check object
and depth against the plane equations. Only sort and bound provide the
complete mixed group contract. Totals count refined rows, cells and
polynomials (native grid tests for device). Python allocation peaks use
a separate tracemalloc pass and exclude device allocations.
