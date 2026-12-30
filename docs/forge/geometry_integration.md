# Geometry integration and migration

Stable entry points remain under `ti.geometry`. `ti.Mesh is ti.geometry.Mesh`.
Geometry owns the MeshTaichi builder, metadata loader and reordering
proxies. The old lang.mesh path only re-exports these objects. Ordinary
query kernels need no mesh extension. See the [1.7.4 compatibility
table and regression notes](legacy_geometry_api.md).

## Choosing an entry point

| Entry | Contract |
| --- | --- |
| `ti.math.rotation` | Scalar-first active rotations and rigid poses, in Python or a kernel |
| `ti.math.stable` | In-kernel norm increments, positive-square remainder and quadratic roots |
| `ti.linalg.small` | Fixed-size factorization and solve, cofactors and signed SVD in kernels |
| `ti.algorithms` | Workgroup scan, bounded reservation, device-count sort and grouped reduction plans |
| `ti.geometry` | Mesh, surface data, queries, grid sampling, fixed supports, perspective correction, forward lens mapping and fixed-side cylinder paths |
| `ti.geometry.curve` | [Ordered 3D segments, turns and vector differentials](#discrete-curves) |
| `ti.geometry.hinge`, `dihedral_angle`, `principal_stretches` | [Local signed angles and surface stretches](#local-geometry) |
| `ti.geometry.camera`, `shell`, `sliding` | Calibrated local inversion, oriented face topology and conditional derivatives |
| `ti.geometry.Tri3`, `WorldSurface`, `SphereBlocks` | Surface snapshots, versioned hits and blocked f32 queries |
| `ti.geometry.convex_distance_bounds` | Distance bounds between two convex hulls at fixed poses |

Import the lazy modules in Python scope before kernel capture, for example
`from taichi_forge.geometry import camera, shell, sliding`. The previous
`ti.geometry.experimental` paths remain available.

## Stable device functions

Use these functions directly under `ti.geometry`.

| Group | Stable names | Contract |
| --- | --- | --- |
| Fixed support | `interpolate`, `scatter_add` | Apply a nonempty row of weights or add its transpose to existing storage. Repeated indices contribute once per occurrence. |
| Perspective correction | `perspective`, `perspective_jvp`, `perspective_vjp` | Convert a clipped triangle's screen barycentrics using positive clip w. Differentiate both inputs on the same triangle. |
| Segment and box | `segment_box_interval` | For a closed segment and an origin-centered solid box with nonnegative half extents, return the minimizing parameter interval and midpoint witnesses. |

For example, in a kernel with a known triangle and three physical rows
`ids`, interpolate a velocity and distribute its conjugate load.

```python
h = ti.geometry.perspective(screen_weights, clip_w)
if h.valid:
    velocity = ti.geometry.interpolate(ids, h.weights, velocities)
    ti.geometry.scatter_add(ids, h.weights, load, forces)
```

For a 3D ray hit, use its weights directly. For screen weights `b` and
clip coordinates `depth`, the corrected weights are proportional to
`b / depth`. Pass the result record to `perspective_jvp(h, db, dz)`
or `perspective_vjp(h, seed)`. The former returns a weight tangent and
the latter returns the two input adjoints. Check `h.valid` before using
weights. Invalid records yield zero differentials.

`segment_box_interval(a, b, half_extents)` parameterizes the segment as
`a + t * (b - a)`. The result includes `lower`, `upper`, their midpoint
`t`, points `first` and `second`, and `distance_squared`. A collapsed
segment has interval [0, 1]. Zero distance does not give penetration depth.

### Forward lens mapping

Use finite f32 inputs and an f32 scale at which intermediate products and
derivatives are representable. `ti.geometry.brown_conrady(q, coeff)` takes
an undistorted normalized vec2 and returns the distorted vec2 and its
2×2 Jacobian with respect to q. Coefficients are a vec4 (k1, k2, p1, p2)
or a five-vector with k3 last. The shorter form omits the cubic radial
term. With t = x² + y² and p = (p2, p1), the map is
`q * (1 + k1*t + k2*t² + k3*t³ + 2*dot(p,q)) + t*p`.
This polynomial has no domain check. The caller owns calibration.

`ti.geometry.project_brown_conrady(p, focal, center, coeff, radius)`
uses a camera-local vec3 (X, Y, Z), positive optical depth Z and positive
focal lengths in pixels. The undistorted (X/Z, Y/Z) must be within the
closed disc of finite radius ≥ 0 in normalized units. On success
`pixel = focal * distorted + center`. Increasing X and Y point along
increasing pixel coordinates. There is no implicit half-pixel shift,
Y flip, visibility check or image clipping. Only when `valid` is true
use `pixel` and `jacobian`, the 2×3 derivative with respect to XYZ at
fixed calibration. Projection does not certify a unique inverse.

### Fixed-side cylindrical guide

`ti.geometry.cylinder_path(a, b, radius, side, margin=1e-5)` takes
finite f32 local vec3 endpoints strictly outside an infinite cylinder of
positive radius about +Z. The caller selects the wrapped path. Pass i32
+1 for counterclockwise about +Z or −1 for clockwise, with no extra turns.
The angular margin satisfies 0 ≤ margin < π. Only consume a valid result.
The computed `sweep` must lie strictly between margin and 2π − margin
in radians. Choose a margin large enough for the input precision near a
winding change.

`first` and `last` are local tangent points. The straight and helical
portions have one slope when unrolled. `length` includes the axial
displacement. Its derivatives `grad_a` and `grad_b` hold the branch
and guide fixed. `translation` and `rotation` differentiate length for
guide motion about its local origin with the endpoints fixed in space,
expressed in guide axes. Selection, release, on-cylinder endpoints and
tension belong to the application.

These functions are ordinary device helpers. The coefficient width is a
type choice. Pass changing calibration, side and margin as runtime values
in a JIT or AOT kernel. See `tests/python/geometry/test_geometry_aot.py` for a
frozen x64 kernel using both coefficient widths and changing inputs.

### Projection precision

Use `ti.geometry.closest_point_triangle(p, a, b, c, precision="f64")` or
`ti.geometry.closest_point_segment(p, a, b, precision="f64")` inside a kernel.
Both default to `"f32"`. The compile-time setting selects the arithmetic
and output precision, including points and squared distances. An explicit
f64 request requires device support. It cannot recover discarded input bits.

Both return `point`, `delta` (query minus projection) and `distance_squared`.
Triangles add input-order `weights`, segments add `t`. Interior triangle
distances use the normal residual before rounding the world-space witness.
The f64 path also constructs its witness independently in local coordinates.
Use the residual for a small gap. Reconstructing the witness by subtracting
a large gap from the query can erase its coordinates. See the linear_contact
and segment_contact examples.

For a surface scan or a fitted triangle BVH, request the winning f32
residual directly. The compile-time option defaults to `False` and leaves
the original hit fields unchanged when omitted.

```python
# Inside a kernel, with face_normals indexed by source face ID.
hit = tree.closest_point(p, positions, max_distance, with_delta=True)
if hit.index >= 0:
    gap = hit.delta.dot(face_normals[hit.face])
```

The same call works on `mesh.faces`. The residual is the query minus its
projection, computed before rounding an interior witness. It can differ
from `p - hit.point`. A miss has zero delta and infinite squared distance.
Use a suitable oriented normal at edges and vertices. This local component
alone does not establish containment in a solid.

`closest_segments` returns a point and a parameter on each closed segment.
A collapsed segment uses parameter zero. Parallel overlap selects its
midpoint. For f32 directions with `sin(angle) <= 2**-23`, the
query still resolves the crossing if the absolute cross-product terms,
added componentwise, have norm less than 64 times the cross norm.
Stronger cancellation keeps the parallel approximation. This limit concerns
the location of the witnesses even when the distance is accurate.

Round surface rays recompute the f32 cross product with split products near
tangency. A zero discriminant counts as contact subject to the ray interval.
For origins near a surface (`abs(dot(o,o) - r²) <= r² / 256` in sphere
coordinates), a separate f32 split recovers the small residual used in
the near root. Ellipsoids reuse the original input in units of the first
semi-axis. Both filters leave the closed ray interval and sign tests
unchanged. The calculation assumes normal representable products, including
the squared radius and ellipsoid axis ratios. Very small offsets can still
be lost through rounding of input coordinates or unequal-axis rescaling.

For physical grid gradients,
`sample_grid(..., gradient=True)` interpolates edge differences using the
same eight samples as the value. Validity remains component-specific.

### Spatial traversal

`ti.geometry.BoxIndex(boxes, sources=None, *, order=None)` snapshots pairs
of low/high vec3f rows. Omitting sources uses storage row IDs. Start at
cursor 1 and consume a match even if its next cursor is zero. Use the same
query and snapshot until traversal ends. Refit after changing boxes.

`ti.geometry.GridRays(values, first, spacing, ...)` reads a borrowed
zero-based XYZ scalar f32 Field and optional i32 mask. Values are live.
Call `event(origin, direction, t_min, t_max, ordinal=0, budget=4096)` with
the same data and closed interval for each successive ordinal. Check
`kind` against class constants ENTER, EXIT, TOUCH, LEVEL, ENDPOINT and
MISS. Stop on negative INVALID, EXHAUSTED or UNCERTAIN. Only use a
gradient when gradient_valid is set. The default precision is native f64.
Explicit f32 uses fewer bisections and a wider uncertainty screen. It
rescales extreme cell values by a common power of two for root isolation.
If the f32 interpolant at a segment boundary rounds to the level while
off-level corners contribute, the query reports UNCERTAIN. This can
include exact cancellations. For a definitive retry use native f64, when
available, with the original interval, data and ordinal. Check the new
status too. Boundaries supported entirely by level samples remain eligible.
Near a stationary point it samples the original corners again from registers
and centers the local polynomial at the extremum. The returned gradient
retains its physical units. Validity requires all contributing samples
and a finite, nonzero gradient, even if its squared length underflows.
Very close extrema or roots below the resolution of the ray parameter
can still be unresolved. This is a local f32 calculation with no host
readback or extra device storage.

### Fixed triangle samples

Bind observations once on the host. The default physical vertex IDs and
source face IDs are row numbers. Use `vertex_index` for split or reordered
rest vertices and `source` for persistent face IDs.

```python
binding = ti.geometry.bind_triangles(rest, triangles, points)
if not binding.covered.all():
    raise ValueError(binding.status[~binding.covered])
rows = ti.geometry.MaterialRows.from_fields(binding, x, v, out)
rows.refresh(loads)
rows.apply(method="stable")
```

`TriangleBinding` snapshots the reference data. Its `rows` index rest
storage and `indices` index physical vertices. Host `gather`, `transport`
and `transpose` require the reference layout as keywords so that a silent
permutation fails the check. Use `reordered` for new-to-old vertex,
face and corner permutations. Rebind for a different tessellation.
A projected rest offset in `transport` is fixed in world axes.

`from_fields` borrows live, zero-based rank-one vec3f Fields in physical
order. Keep the output separate and clear it when needed. Upload f32
loads of shape (requests, 3) on change. The default weights come from
the binding. Explicit weights replace them for that refresh only.
After in-place pose edits, `apply` reads current positions and velocities
without a host version check. It writes `position[0, q]` and
`velocity[0, q]` and adds the transposed loads to out. The default is
atomic addition. The ordered alternatives `stable` and `shared` prepare
permutations on first use. Replacing support invalidates both plans
and requires explicit weights. See [grouped writes](cooperative.md).

## Local geometry

The following f32 functions run inside kernels without a mesh object, persistent fields or a host update.
They carry geometric information only. The caller selects rest data, admissibility and material response.

| Call under `ti.geometry` | Returned data and validity |
| --- | --- |
| `turning_angle(a,b,c)` | Unsigned turn in radians. `valid` requires finite squared edge lengths above 1e-20. `chord` is the difference of the unit tangents along ab and bc. Its endpoint Jacobians `d0,d2` remain available at straight and reversed turns. Use `g0,g2` for the angle only if `smooth` is set. The derivative at b is minus the sum at a and c. |
| `hinge(a,b,c,d,rest,min_quality=2**-18)` | Rotation from face (a,b,c) to (b,a,d) about b−a. Quality is twice the area divided by the longest squared edge on each face. Zero allows the caller to apply its own absolute thresholds using `edge_squared`, `left_squared` and `right_squared`. The latter two measure squared cross product norms. |
| `dihedral_angle(p0,p1,p2,p3,rest,min_edge_squared=1e-20,min_normal_squared=1e-20)` | Rotation from (p0,p1,p2) to (p1,p2,p3) about p2−p1. Reordering a shell hinge without reversing the second face shifts the angle by π. |
| `principal_stretches(F)` | For a 3×2 matrix, check `valid` before using `minimum`, `maximum`, `normal`, `gram` and `half_gap` (half the Gram eigenvalue gap). The area must be positive and the Gram spectrum representable. Equal stretches have no preferred principal direction. |

Both four-point calls report `status == 0` for usable geometry. `g0` through `g3` follow the input order.
Use `raw_ok` and `relative_ok` independently for the principal angle and its difference from a fixed
rest angle. Each excludes a 1e-4 radian neighborhood of its own cut at ±π. Sine and cosine can have
well-defined derivatives across a cut. `hinge_jvp(h, da, db, dc, dd)` returns rates of sine, cosine,
raw angle and relative angle. `hinge_vjp(h, sine_seed, cosine_seed, raw_seed, relative_seed)` maps
the same channels back to the four positions. Masked angle channels contribute zero.

## Discrete curves

Use `ti.geometry.curve` inside a kernel for an ordered polyline in 3D. The input consists
of existing f32 vectors. The functions construct no mesh, topology, fields or runtime.
The caller owns vertex order, open or closed neighborhoods and the lifetime of any cached data.
The original `ti.geometry.turning_angle` and `ti.geometry.dihedral_angle` imports still refer
to the same functions.

```python
import taichi_forge as ti

curve = ti.geometry.curve

@ti.kernel
def rates(x: ti.template(), dx: ti.template(), out: ti.template(), ok: ti.template()):
    for i in out:  # len(out) == len(x) - 2
        h = curve.turning_angle(x[i], x[i + 1], x[i + 2])
        r = curve.turning_vector(h)
        ok[i] = ti.cast(r.smooth, ti.i32)
        if r.smooth:
            out[i] = curve.turning_vector_jvp(r, dx[i], dx[i + 1], dx[i + 2])
```

Only read rows with a set mask. For a reverse product, use
`ga, gb, gc = curve.turning_vector_vjp(r, seed)` under the same condition.
The caller accumulates overlapping vertex contributions. These are position
derivatives with the input point order held fixed.

* `segment(a, b)` returns `length`, `tangent` along b−a and `valid`. Check the
  squared edge length is finite and greater than 1e-20 in the working units.
  Lengths above about 1.84e19 overflow the squared norm. Use local coordinates
  if the world offset would erase vertex differences when stored as f32.
* `turning_angle(a, b, c)` also returns `u`, `v`, `length0`, `length1`.
  For repeated use of an edge, supply the two adjacent segments to
  `turning_angle_from_tangents(e.tangent, f.tangent, e.length, f.length)`.
  Supply finite, positive lengths and unit tangents from the same pose.
  The squared norm check allows 2⁻¹⁹ error. It cannot detect stale data.
* `turning_vector(h)` follows the existing chord orientation **u−v**.
  Its value has magnitude θ in radians. Reversing the vertex order negates
  and swaps the two tangents, so the vector is invariant. For the opposite
  convention negate both the vector and its JVP, and negate the VJP seed.
* `dihedral_angle(p0, p1, p2, p3, rest)` uses the same local differential
  as a hinge, in chain order. Check the plane normals and status as described
  above. A geometric turn between planes does not measure independent
  cross-section spin.

Let s = ‖u−v‖ and t = ‖u+v‖. The unsigned angle uses 2 atan2(s, t).
Below s = 1/64 the factor θ/s is evaluated as 1 + s²/24 + 3s⁴/640
and differentiated with the same polynomial. This preserves the angle-squared
measure to f32 accuracy. The vector and scalar tests differ at the endpoints.

| Input | Values | Scalar derivative | Vector differential |
| --- | --- | --- | --- |
| Invalid edge, nonfinite or overflowing squared length | Ignore both results | Invalid | Invalid |
| s ≤ 1e-6 | Angle and vector valid | Masked | Smooth, including s = 0 |
| s and t both > 1e-6 | Angle and vector valid | Smooth | Smooth |
| t ≤ 1e-6 | Angle and vector valid, θ = π at exact reversal | Masked | Masked |

Check `h.valid` and `r.valid` for values, `h.smooth` and `r.smooth` for derivatives.
Masked channels must never be interpreted as a known zero derivative.
At u = v, let P = I − uuᵀ. The vector is zero and its rate is
P[(δb−δa)/L₀ − (δc−δb)/L₁]. A nonzero preferred angle can still produce
a nonsmooth scalar energy there. The caller owns that decision.

The [array benchmark](../../benchmarks/geometry_turn.py) measures forward products and
Graph replay. The [curve tests](../../tests/python/geometry/test_geometry_turning_angle.py)
reuse segments on a nonuniform spatial curve, including a reversible invalid edge.

<a id="experimental-geometry-inventory"></a>
## Geometry compatibility and limits

The eight imports under `ti.geometry.experimental` also exist under
`ti.geometry`. Both paths use the same implementations.
See the [migration notes and reproductions (Chinese)](geometry_experimental.zh.md).

| Entry | Contract |
| --- | --- |
| `WorldSurface`, `SphereBlocks` | Publish after writes using one writer per world. Rebuild the view and dependent tables after epoch exhaustion. Run the f32 block preparation after pose or center changes and include it in timings. |
| `camera.unproject` | The caller certifies injectivity over the calibration disc. A small local residual cannot certify uniqueness. |
| `shell.HingeTable`, `sliding` | Check topology and branch-specific status. Differential results apply to the selected feature and version only. |
| `Tri3` | Call `project` after `update` or `rebase`. Check `projection_current` on the host or unpack `value, mass, normal = view.projection`. The latter rejects stale data. Raw fields remain reusable buffers. Notify the view after writing borrowed positions. |
| `convex_distance_bounds` | Requires native f64 and `fast_math=False`. An unresolved interval cannot prove separation. |
| `cylinder_path` | The caller selects the winding side and supplies endpoints strictly outside the cylinder. |

For earlier development snapshots use the stable
projection precision keyword in place of separate f64 names, read grid
status constants on `GridRays`, and use `interpolate` and `scatter_add`
for inline gather and transpose. Use `view.sample_hit(hit, request)`
for a versioned sphere or material ray hit.

## Pick a lifetime

1. Inline a local operation such as `closest_segments`, `ray_sphere` or
   `sample_grid`. A normal at a zero distance may be undefined.
2. Prepare a mesh from positions and logical connectivity. Use
   `faces` for all faces or `boundary` for the oriented exterior. A hit's
   index is a compact row and face is a source ID. Use the former with
   `surface.indices`. That already applies the mesh map. UVs can have
   their own corner indexing. Never remap a MeshTaichi proxy twice.
3. For repeated spatial queries prepare a BVH. After
   changing positions explicitly refit once before querying, including
   in a Graph via append_refit. For a rigid instance transform the query
   into mesh coordinates, preserving its interval parameter. A static
   mesh needs no recurring refit. Rebuild when connectivity changes.

For large changes in spatial order, a root Graph can rebuild a fixed
topology in place. Put `tree.append_rebuild(builder, pos)` or
`index.append_reorder(builder, boxes)` after the writer and before any
query. Pass a fixed vec3f field or the graph's vec3f ndarray argument.
Each replay computes the current extent, performs a stable device Morton
sort, and updates the full tree. For modest deformation, `append_refit`
avoids sorting. Keep the tree alive and serialize updates to the same tree.

A graph uses private sort scratch when persistent native recording is
available. Otherwise it records the ordinary prepared operation. Backend
and bindings determine the actual replay path. Recording a box reorder
also disables shortcuts that assume the initial world grouping.

On Vulkan, the optional binding-frame recipe can record the writer,
Morton sort, refit and queries together. It requires a persistent sort,
eligible dispatches and stable owned bindings. For a compute-only rebuild
graph with a vec3f ndarray argument named `pos`:

```python
definition = builder.freeze()
catalog = definition.recipe_catalog()
recipe = next(
    (entry.recipe for entry in catalog.entries()
     if len(entry.recipe.fragments) == 1
     and entry.recipe.fragments[0].provider_namespace.endswith(".binding_frames")),
    None,
)
if recipe is not None:
    with definition.materialize(recipe, provider_set=catalog.provider_set) as plan:
        graph = plan.executor
        binding = graph.bind({"pos": positions})
        for _ in range(steps):
            graph.run(binding)
        ti.sync()
```

Reuse the binding while the writer changes the contents. Use
`binding.update(pos=other)` to publish a new frame for a compatible array.
The sort's internal storage stays fixed. If no such recipe is offered,
use `definition.compile()` for ordinary execution. Measure the full loop
before selecting a recipe. Immutable frames avoid repeated descriptor
updates but publish work on each `run`, while ordinary execution can batch
multiple iterations in a single queue submission.

### Scheduling independent spatial queries

A surface BVH or a `BoxIndex` can build a stable Morton permutation of a
rank-one vec3f Field or Ndarray. This is optional. It can help large,
irregular GPU batches when nearby queries take similar paths through the
tree. Small batches, already coherent inputs and CPU workloads can be
faster in the original order. Include the cost of updating the permutation
when measuring a moving workload.

```python
# tree is a BVH for the current positions. points is a vec3f Field.
order = tree.build_query_order(points)
distance2 = ti.field(ti.f32, shape=order.count)

@ti.kernel
def query(pos: ti.types.ndarray(ti.math.vec3, 1)):
    for lane in range(order.count):
        i = order.index(lane)
        distance2[i] = tree.closest_point(points[i], pos).distance_squared

query(positions)
```

Use the original row for both reads and writes. This preserves row identity
for independent queries. Floating-point reductions and order-sensitive
writes may change when rescheduled. Building the order sorts two 32-bit
tables on the device using the current root bounds. Keys are clamped to
that cube, with ties in input order. The tree and input stay untouched.
A collapsed or empty root produces the identity permutation.

Reuse the order across kernels. After the points or tree change, the
permutation still covers every row of the same size. Call
`order.update(points)` to restore locality. This does not replace a tree
refit after changing geometry. Keep the order alive and serialize updates
with its readers.

To refresh inside a root Graph, insert `order.append_update(builder, points)`
after the writer and before the scheduled query. Use a fixed Field of the
original size or a symbolic vec3f Ndarray argument. For symbolic arrays the
first `min(order.count, points.shape[0])` lanes enumerate exactly that many
input rows. Missing rows sort last. Consume only the active prefix and
update the order again when that length changes. Handle any rows beyond
the original count separately. A persistent native sort can reserve its own
workspace in the graph.

## Known support

The common in-kernel pair is `ti.geometry.interpolate(ids, weights, values)`
and `ti.geometry.scatter_add(ids, weights, value, output)`. Both accept
optional `view` and `world` arguments. Without a view the IDs index storage
directly. With a view each ID is mapped once by `view.row(world, id)`.
These are linear actions with weights held fixed. The transpose adds
to existing storage. Keep physical IDs and attribute IDs distinct.
For visual vertices y=Bx, evaluate wB in registers or apply the two
transposes in reverse order. Unit row sums preserve total load. Moments
require the corresponding interpolated position. Use the actual Jacobian
for nonlinear skinning and offsets.

`g.WorldSurface` borrows vec3f Fields. Flat layouts index world*N+row
and columns use [row,world]. Optional physical_to_row[world,id] is a
permutation per world, copied once. Give two views the same surface
object and world numbering but separate maps and epochs. The owner commits
the field values and calls update(w,1) in launch order. Do not overwrite
a published snapshot with trial data. update(w,0) invalidates just w.
Use pick_material or sphere, then track(hit, previous, previous_epoch).
Keep the expected epoch at publication. The tracked point can be hidden,
so test occlusion separately. Camera history and instance identity belong
to the caller. A replacement topology needs new views and witnesses.

The optional world adapter `ti.geometry.MaterialRows.from_binding(view,
binding, capacity=...)` checks triangle provenance against the surface
once, reading device connectivity on the host. A split tetrahedral binding
requires its original boundary and explicit weights. Use
`refresh(loads, weights=..., worlds=...)` in selected world order with
an extra leading batch dimension. Refresh after publishing a new pose.
The checked world path reads a device error flag before writing anything.
For a captured graph use the inline pair above.

## Other opt-in functions

* `g.camera.unproject` uses the same camera convention and requires
  a positive calibrated radius. The solver uses
  bounded Newton steps and a normalized residual test. Its Jacobian holds
  optical depth fixed. Use depth one for a non-unit ray. Certify injectivity
  separately. Reject nonpositive depths, invalid iterates and out-of-domain
  points. The inverse can fail even for an in-domain point.
* Use `g.sliding` for a selected smooth contact or ray branch
  and attribute rates (including changes of weights). At a seam choose
  the relevant corner stream. Visibility switches have no implied derivative.
* `g.shell` holds face and hinge operations, including their directional
  and transpose actions. The oriented edge runs from a to b and the two
  incident faces use opposite edge directions. `g.Tri3` holds reference
  and current triangle metrics. Rebase only for reference changes.
* `grid_stencil(..., side=ivec3(...))` uses the left cell at an interior
  knot on negative axes.

## Reproduce locally

From the repository root with the matching candidate installed, check the
[hinge](../../benchmarks/geometry_hinge.md) and [Tri3](../../benchmarks/geometry_tri3.md) comparisons.
The cached hinge evaluator belongs to the benchmark. Applications can use the inline
`ti.geometry.hinge` without allocating a face cache.

```sh
python -m benchmarks.geometry_hinge cpu --resolution 32 --reps 1
python -m benchmarks.geometry_tri3 cpu --reps 1
python -m benchmarks.geometry_turn cpu --method public --strict
```

For end-to-end examples, run

```sh
python -m taichi_forge.examples.features.pose_trial
python -m taichi_forge.examples.features.material_history
python -m taichi_forge.examples.features.box_candidates cpu
```

The first compares a regularized six-component update with an independent
linear solve. The second changes vertex order and layout between frames,
retires one world and checks impulse, torque and virtual work. The same
point moves 8 pixels, or 5 in a moving camera. Reading history at today's
rows produces 24. A separate perspective regression produces (12, 6.67)
instead of (8, 0) if screen weights are reused without correction.

See [poses](rotation.md), [small operators](small_operators.md) and
[cooperative primitives](cooperative.md). These examples use generated
data and do not advance a downstream simulation.

## Implementation boundaries

| Area | Owns |
| --- | --- |
| _core | Storage checks, numbering, snapshots, budgets, device capabilities, corner streams, exact arithmetic and shell admission |
| _mesh | Public Mesh, native metadata and proxies, surface construction, device query adapters |
| _index | BVH, external boxes, radius indices and overlap work |
| _queries | Analytic shapes and rays, triangle predicates and grid events |
| _material | Bindings, world views, support tables, embedding and load transfer |
| _differential | Camera, perspective, sliding contact, shell metrics and derivatives |
| _paths | Chains, tubes and cylindrical guides |
| _processing | Surface extraction, simplification, partition and fitting |
| _terrain | Height snapshots, sweeps and display mapping |
| _collision | Solid and compound decisions, witnesses, patches, layered scene rays and mixed picks |

The Mesh class in `_mesh/__init__.py` connects to device operations in
`_mesh/operations.py` and native MeshTaichi in `_mesh/native.py`.
Device query exports load after the frontend has initialized its decorators. Foundation modules never import this adapter.
Triangle and grid operations have no dependency on a scene or renderer.
Bindings and shell differentials use the same register-level transpose
without importing collision or solver objects. The scene-specific solid
screen still uses the section builder to construct its actual proxy.

Compared with 374f2ddc16, the number of Geometry modules importing
solid / acd / compound_exact directly dropped from 25 / 20 / 18 to
3 / 2 / 1. This counts distinct files with Python from-imports at
any scope, including lazy imports. The remaining edges use actual
solid, partition or refinement operations. Import internal helpers from
their defining module inside Forge. External callers can use the
documented geometry namespace without depending on private paths.

The APIs here are Python source changes. Install or select a matching
development package before use. After source edits restart the process
before compiling more kernels. A long-lived interpreter may retain old
definition line numbers while the DSL reads a changed file.

## Validation on the development branch

The reference environment used Python 3.10.11, the Forge checkout with
its existing native runtime, x64, and an RTX 4060 Laptop GPU (driver
621.47) for CUDA and Vulkan. Use TI_WANTED_ARCHS=cpu, cuda or vulkan in
separate processes. Run pytest from the checkout with the matching
development environment. The following are separate, overlapping checks.

* CPU in three processes, distributing test_geometry*.py plus test_api,
  test_mesh, test_aot_mesh_resources, test_aot_graphics_mesh, test_math_pose,
  test_math_small, test_pose_trial and test_cooperative_primitives by file.
  411 passed, five GPU-only cases skipped. The subsequent bound-marker
  and worklist-runs tests passed separately.
* GPU regression covering Mesh, AOT Mesh, test_geometry and its support_arm,
  features, material_history, material_rows, sliding, hinge, tri3, box_index,
  bvh and rays suites. CUDA passed 56 with three skips. Vulkan passed 43
  with 16 skips. MeshTaichi tests require the mesh extension.
* Separate CUDA and Vulkan checks cover camera derivatives, fixed-side
  paths, f32 cell rays, pose and small operators, workgroup scans and
  device worklists. The prepared prefix sort and cooperative primitive
  suites passed 14 tests per GPU backend. For graph timings and the
  selection rule see [cooperative algorithms](cooperative.md).

This validates Forge-side contracts. It does not measure full simulation
steps, sensor frames or hardware lacking native double precision.

## Follow-up API and layer audit

On the same machine, at f13d047ec, the CPU sweep above also included
test_worklist_runs, the bound marker, export and architecture tests.
416 passed and five GPU-only cases skipped. A separate run of test_api,
test_geometry_architecture and test_geometry_imports passed all 27,
including first import in a fresh interpreter. The architecture test checks
static internal imports across the Geometry subpackages. Dynamic imports and
application policy still need code review.

A targeted GPU sweep ran test_geometry, its precision, grid_sides, layers,
mixed_pick, bound_marker, tri3 and material_history suites, test_mesh and
both AOT Mesh suites. CUDA passed 47 and skipped three Vulkan graphics
cases. Vulkan passed 34 and skipped 16 backend-specific cases. A separate
20-case run on each of CPU, CUDA and Vulkan passed exports, linear and
segment contact, poses, small operators and projection tests. These groups
overlap. The earlier GPU count above covers a different file list.
