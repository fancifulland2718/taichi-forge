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
| `ti.geometry` | Mesh, surface data, queries, grid sampling, fixed supports and perspective correction |
| `ti.geometry.experimental` | Opt-in camera, shell, binding, index and query APIs |

The experimental namespace loads on first access. Import it in Python
scope before capturing a kernel that uses it. Its nested modules expose
their supported names via `__all__`. For example, use
`from taichi_forge.geometry.experimental import camera`. No caller needs
to import the module that implements camera projections.

## Stable device functions

Use these functions directly under `ti.geometry`. Code from development
snapshots should replace the old experimental imports.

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

### Projection precision

Use `ti.geometry.closest_point_triangle(p, a, b, c, precision="f64")` or
`ti.geometry.closest_point_segment(p, a, b, precision="f64")` inside a kernel.
Both default to `"f32"`. The compile-time setting selects the arithmetic
and output precision, including points and squared distances. An explicit
f64 request requires device support. It cannot recover discarded input bits.

Both return `point`, `delta` (query minus projection) and `distance_squared`.
Triangles add input-order `weights`, segments add `t`. For f64 interior
triangles the normal residual and local witness are evaluated independently.
Use the residual for a small gap. Reconstructing the witness by subtracting
a large gap from the query can erase its coordinates. See the linear_contact
and segment_contact examples.

## Experimental geometry inventory

`from taichi_forge.geometry import experimental as g` has 16 experimental
entries (seven classes, five functions and four namespaces). `g.grid_rays.GridRays` and `g.GridRays`
refer to the same class.

| Group | Exported names | Decision before stabilizing |
| --- | --- | --- |
| Material mapping | `TriangleBinding`, `bind_triangles`, `MaterialRows`, `gather`, `transpose_add`, `sample_hit` | Separate reference binding from refreshed weights. Decide whether the view-specific wrappers merit separate public names. |
| World views | `WorldSurface`, `SphereBlocks` | Pin down snapshot publication and stale-hit rejection independently of the f32 block reduction and its capacity. |
| Spatial queries | `BoxIndex`, `GridRays`, `grid_rays` | Define continuation, invalidation and uncertainty independently of traversal order. The namespace also exports event and status constants. |
| Camera | `camera` | Specify lens calibration, pixel conventions and when an inverse may fail. |
| Surface derivatives | `sliding`, `shell`, `Tri3` | Keep invalidity, orientation, reference changes and branch switches visible. Derivatives apply to the selected smooth branch. |
| Guided paths | `cylinder_path` | The caller selects the winding side and handles switching. The current guide is infinite and aligned with local +Z. |

`g.gather` delegates to `ti.geometry.interpolate`, and `g.transpose_add`
targets `view.out` through `ti.geometry.scatter_add`. Keep these conveniences
experimental while evaluating the view contract. The private surface
specializations `_with_ray_precision` and `_with_contact_precision` are not
exports. The ranking option on the prefix sort plan is a separate
algorithm choice.

## Pick a lifetime

1. Inline a local operation such as `closest_segments`, `ray_sphere` or
   `sample_grid`. A normal at a zero distance may be undefined.
2. Prepare a mesh from positions and logical connectivity. Use
   `faces` for all faces or `boundary` for the oriented exterior. A hit's
   index is a compact row and face is a source ID. Use the former with
   `surface.indices`. That already applies the mesh map. UVs can have
   their own corner indexing. Never remap a MeshTaichi proxy twice.
3. For repeated queries prepare a BVH or a MaterialRows table. After
   changing positions explicitly refit once before querying, including
   in a Graph via append_refit. For a rigid instance transform the query
   into mesh coordinates, preserving its interval parameter. A static
   mesh needs no recurring refit. Rebuild when connectivity changes.
   BoxIndex borrows alternating low/high rows. Reversed or nonfinite
   boxes are inactive, a zero span is allowed. Refit after reordering or
   rebinding. Start traversal at cursor 1 and consume the last row even
   if the returned cursor is zero.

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
Use bind_triangles once on rest geometry. TriangleBinding.reordered
accepts new-to-old row, face and corner permutations without another
search. For a different tessellation rebind or explicitly transfer.
Use binding.material_rows(view, capacity=...) to match every source triangle
against the destination surface once at setup. This reads the device
connectivity on the host. Pass the binding's weights in f32, repeated for
each selected world, to refresh. MaterialRows supports 3 or 4 physical nodes.
Its checked apply observes a device error flag on the host. For a kernel
or captured graph use the inline pair above. See [grouped writes](cooperative.md).

## Other opt-in functions

* `g.camera` uses a positive optical Z, focal lengths in pixels and a
  normalized calibrated disc. Pass finite f32 inputs. Distortion parameters
  are k1,k2,p1,p2,k3. Project returns d(pixel)/d(XYZ). Unproject uses
  bounded Newton steps and a normalized residual test. Its Jacobian holds
  optical depth fixed. Use depth one for a non-unit ray. Certify injectivity
  separately. Reject nonpositive depths, invalid iterates and out-of-domain
  points. The inverse can fail even for an in-domain point.
* Use `g.sliding` for a selected smooth contact or ray branch
  and attribute rates (including changes of weights). At a seam choose
  the relevant corner stream. Visibility switches have no implied derivative.
* `g.cylinder_path` works on an infinite guide about local +Z with
  strictly external endpoints. Choose side explicitly. The straight and
  helical portions have a common slope on the unrolled path. Translation
  and rotation gradients are for guide motion about its origin, expressed
  in guide axes. Reject invalid or winding-switch results. Choose free
  versus wrapped paths and apply tension outside this function.
* `g.shell` holds face and hinge operations, including their directional
  and transpose actions. The oriented edge runs from a to b and the two
  incident faces use opposite edge directions. `g.Tri3` holds reference
  and current triangle metrics. Rebase only for reference changes.
* `grid_stencil(..., side=ivec3(...))` uses the left cell at an interior
  knot on negative axes. `g.GridRays` restricts trilinear data to a cubic
  per cell and partitions by stationary points. Use event ordinal on the
  same interval to continue. Handle negative status before consuming
  subsequent events. The default requires f64. Explicit precision="f32"
  uses fewer bisections and a wider uncertainty screen. Thin layers near
  cancellation or a multiple root can be unresolved or lost to rounding.
  Neither floating-point route is an exact root certificate.

## Reproduce locally

With the development package active, run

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
documented experimental namespace without depending on private paths.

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
