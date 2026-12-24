# Triangle topology and vertex identity

Use a logical ID for each degree of freedom. Texture seams and hard normals can be represented by the independent corner slots in [SurfaceData](geometry_surface_data.md). Equal positions alone cannot identify which rows should move together.

```python
import numpy as np
import taichi_forge as ti

data = ti.geometry.SurfaceData.cylinder(1, .5, segments=8)
view = data.render
corners = view.rows[view.indices]
np.testing.assert_array_equal(corners[:, :, 0], data.triangles)
np.testing.assert_array_equal(corners[:, :, 1], data.uv_indices)
np.testing.assert_array_equal(corners[:, :, 2], data.normal_indices)

# A raw triangle soup needs no rendering attributes or initialized runtime.
raw = ti.geometry.SurfaceTopology(len(view.rows), view.indices)
print(len(raw.incidence.boundary), len(data.incidence.boundary))  # 66, 0
facts = data.topology.diagnostics
frame = data.topology.measure(data.positions)
print(facts.components[0].euler, frame.signed_volumes)
```

## What is checked

`SurfaceTopology(vertex_count, triangles)` checks integer ranges before indexing and snapshots a nonempty triangle table. Vertex, face and local corner IDs are zero-based. The packed corner ID is `3 * face + k`. Use `divmod(c, 3)` to recover the source face and slot. No diagnostic permutes or removes faces.

- The shared incidence table gives each undirected edge, its corner list, each face's opposite edge IDs, two-sided adjacency and a vertex-to-corners index. Edge k joins corners k+1 and k+2 modulo three. `boundary`, `nonmanifold` and `winding` identify edges used once, more than twice, or twice in the same direction.
- Cached `diagnostics` reports repeated-index faces and corners, isolated vertices and all participants in same- and opposite-winding duplicate groups. A row may belong to both duplicate categories. Repeated-index triangles have no parity classification.
- `links` classifies a vertex as cycle, chain, multiple, branched, isolated or invalid. Invalid denotes an incident malformed or duplicate simplex. Consult `link_components` for the number of connected link pieces on valid simplices. `fans` walks only across two-sided edges, stopping at branches. `boundary_loops` gives undirected cycles as vertex sequences without a repeated last vertex. Boundary components containing a branch are omitted and the failing vertices appear in `boundary_failures`.
- `edge_components` and `point_components` are per-face labels for connectivity through an edge or any common vertex. Compare partitions after relabeling. Numeric component and edge IDs can change. Each edge component records source faces, V, E, Euler characteristic, edge closure, current winding and orientation feasibility. The latter uses binary flip constraints and is unknown for invalid simplices or overfull edges. This check never flips a face. A single flipped triangle and a half-twisted strip can both have winding conflicts, but only the first can be fixed by local flips.
- `measure(host_positions, near=1e-6)` recomputes in f64. Quality is twice the area divided by squared longest edge. Exact computed zeros have their own list. A computed zero with distinct positions gets a rational cross-product recheck from the original binary64 values. Very small nonzero triangles stay separate in `near`. Rescale when intermediates go outside f64 range. This is not an exact-arithmetic certification of the entire mesh.
- Signed volume uses a component-local origin. It is withheld for open, inconsistently oriented, malformed, pinched or zero-area components. Its sign describes the supplied winding. Overlap, nesting, inside/outside and normal usability are independent questions. `self_intersection` is always `"unchecked"`.

## Comparing identities

Prefer known render provenance. A single source vertex may have four render rows at the intersection of a texture cut and a hard rim. A consumer can recover position, UV and normal slots separately from `rows[indices]`. For externally reordered data, retain both the source-face permutation and source corner order, and apply the same corner permutation to weights and slots.

```python
candidate = raw.exact_f32(data.positions[view.rows[:, 0]])
offset, source_rows = candidate.new_to_old
j = candidate.old_to_new[0]
print(source_rows[offset[j]:offset[j + 1]])
print(candidate.affected_corners, candidate.changes.link_changes)
```

The candidate is detached. `groups=` optionally restricts equality to rows with the same integer group. Independent `layers=` labels audit cross-layer merges without preventing them. Both are per input vertex. `cross_layer` and `quantized_merges` name candidate IDs. The latter only identifies differences still present in supplied coordinates before f32 conversion. `affected_vertices`, `affected_faces`, `affected_corners` and `affected_layers` refer to original inputs. IDs may be renumbered even when nothing merges.

`changes` is lazy. It separates new zero-area faces after rounding from newly repeated logical indices after identification. Vertex and opposite-edge pseudonormal sums are compared on the same stored f32 geometry before normalization, in original vertex and face-corner order. Opposing contributions can cancel. No automatic tolerance, shell classification, face deletion or force remapping is applied.

Cache the connectivity while the logical IDs and corner order remain fixed. Recompute measurements, coordinate keys, normals and acceleration bounds explicitly for each relevant configuration. A cached proposal describes one snapshot only. The host checks never run inside query, refit or Graph submission. Device-resident state needs an explicit caller-managed host snapshot for inspection.

## Counterexamples and verification

Two outward unit tetrahedra on opposite sides of their common origin have 12 two-sided edges. With one shared origin ID they have two edge components, one point component and two cycles at the origin. With distinct IDs they have two separate neighborhoods. A gap of 2⁻¹⁵ survives local f32 storage and disappears after translation by 1024 in f64 followed by f32 storage. A gap of 2⁻¹² survives both. A layer label can protect distinct IDs but cannot recover lost position bits.

In [surface_identity.py](../python/taichi_forge/examples/features/surface_identity.py), opposite forces at a fixed point have zero total force and moment. Incorrectly combining the two layers changes virtual work from 3 to 0. The separate chart example traces both sides of a cut and a cap across four frames and compares indexed and expanded witnesses. The largest residual was 1.20e−7 over x64, CUDA and Vulkan, with device fallback disabled. This tests fixed scatter and geometry consumers only.

```sh
python -m pytest tests/python/geometry/test_geometry_topology.py tests/python/geometry/test_geometry_identity.py tests/python/geometry/test_geometry_identity_device.py
python python/taichi_forge/examples/features/surface_identity.py cpu
python python/taichi_forge/examples/features/surface_identity.py cuda
python python/taichi_forge/examples/features/surface_identity.py vulkan
python -X faulthandler -u benchmarks/geometry_topology.py costs.json
```

## Cost boundary

Single host samples in ms except for the mean cached lookup over 10,000 accesses in ns. First total includes associations and diagnostics. Measure is a subsequent deformation. Group uses already expanded rows. Effects includes the first diagnostic of both original and candidate row topologies. Retained MiB estimates count reachable Python and NumPy objects once per base array. Static is additional to the input. Candidate storage excludes the source and its caches. These are not peak process or device allocations.

| Input | Faces | Build | Edges + fans | First total | Reuse ns | Measure | Group | Effects | Static MiB | Map MiB | With effects MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere-32 | 1024 | 1.41 | 3.38 | 6.82 | 20.62 | 0.19 | 0.37 | 16.92 | 0.277 | 0.045 | 0.477 |
| sphere-256 | 65536 | 46.59 | 265.67 | 477.82 | 17.26 | 14.57 | 11.70 | 1080.71 | 17.257 | 2.421 | 29.464 |
| copies-8192 | 8192 | 0.43 | 45.07 | 84.48 | 16.10 | 1.53 | 0.33 | 120.30 | 2.570 | 0.096 | 3.690 |
| copies-65536 | 65536 | 2.43 | 266.31 | 518.20 | 21.33 | 11.50 | 1.17 | 1085.74 | 20.507 | 0.753 | 29.503 |

The 65,536-copy case has three edges with 65,536 incident faces each. Connecting each incidence to one representative avoids enumerating all pairs. Repeatedly searching for a surviving dictionary key also caused repeated scans of deleted entries. Iterating the seed list once reduced the observed association time from 2,306 to 266 ms. Full candidate effects are best kept in import or inspection workflows.

## Process isolation note

One Windows CUDA regression process exited with access violation 0xC0000005 at program creation in the fixture for the last backend-isolation test, before its body ran. A reduced two-test attempt with the same exit code stopped earlier, during third-party pytest plugin discovery. The isolated last test passed. With external plugin auto-loading disabled the pair and the original CUDA selection both passed. This does not identify the cause of the first fault. The 29-cycle init/reset control below also completed. No runtime changes were made.

To try the same order, set TI_WANTED_ARCHS to cuda in the process environment. Use a new process for each line. Compare with PYTEST_DISABLE_PLUGIN_AUTOLOAD set to 1. The failures were intermittent.

```sh
python -u -X faulthandler -m pytest -s -vv -p no:cacheprovider tests/python/geometry/test_geometry.py tests/python/geometry/test_geometry_topology.py tests/python/geometry/test_geometry_identity.py tests/python/geometry/test_geometry_identity_device.py tests/python/geometry/test_geometry_surfaces.py tests/python/geometry/test_geometry_corner_witnesses.py tests/python/geometry/test_geometry_corners.py tests/python/geometry/test_mesh.py tests/python/language/test_api.py tests/python/aot/storage/test_aot_mesh_resources.py tests/python/aot/graphics/test_aot_graphics_mesh.py
python -u -X faulthandler -m pytest -s -vv -p no:cacheprovider tests/python/aot/storage/test_aot_mesh_resources.py tests/python/aot/graphics/test_aot_graphics_mesh.py::test_aot_graphics_mesh_backend_isolation
```

```python
import taichi_forge as ti

for i in range(29):
    print(i + 1, flush=True)
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False, device_memory_GB=.3, cuda_stack_limit=1024)
    ti.reset()
```
