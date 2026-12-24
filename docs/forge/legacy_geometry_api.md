# Compatibility with Taichi 1.7.4

## Which entry should a caller use?

| Existing call | Implementation and recommended entry |
| --- | --- |
| `ti.Mesh`, `ti.lang.mesh.Mesh` | `ti.geometry.Mesh` owns host construction, typed attributes, position binding and the adapter from MeshInstance |
| `ti.MeshInstance`, `ti.lang.mesh.MeshMetadata` | `ti.geometry.MeshInstance`, `ti.geometry.MeshMetadata` |
| `ti.lang.mesh._TriMesh()`, `ti.lang.mesh._TetMesh()` | Both factories return a `ti.geometry.MeshBuilder` |
| `ti.mesh_local`, `ti.mesh_patch_idx` | `ti.geometry.mesh_local`, `ti.geometry.mesh_patch_idx` are the same callables |
| `ti.svd`, `ti.polar_decompose`, `ti.eig`, `ti.sym_eig`, `ti.solve` | Same spellings on `ti.linalg` |
| `ti.randn` | `ti.math.randn` |
| `ti.math.rot_by_axis`, `rot_yaw_pitch_roll`, `rotation2d`, `rotation3d` | Same spellings on `ti.math.rotation`, including the original homogeneous matrix conventions |
| `ti.algorithms.parallel_sort` | Compatibility dispatch to sort with the legacy method. Its odd-even network lives in _sort_network |
| `ti.algorithms.PrefixSumExecutor` | Same public name, implemented in _scan_executor. DevicePrefix uses the same executor and the workspace calculation is shared |

The ordinary mesh needs neither a patcher nor the native mesh extension.
The legacy namespace constructor `Mesh()`, JSON load_meta, generate_meta
and the external patcher hook `Mesh._create_instance(metadata)` remain
available. The following routes share allocation of native relation tables,
patch offsets and index maps. Run them on a mesh-capable backend.

```python
import taichi_forge as ti
ti.init(arch=ti.cpu)
meta = ti.geometry.Mesh.load_meta("tests/python/assets/ell.json")
model = ti.Mesh._create_instance(meta)
model.verts.place({"x": ti.i32}, reorder=True)

builder = ti.geometry.MeshBuilder()
builder.verts.place({"x": ti.i32}, reorder=True)
other = builder.build(meta)
```

The builder prepares attributes before construction. The patcher route
allows placement afterwards. Mesh-for and nested neighbor iteration use
the same typed proxies as indexed relation access. The native code keeps
the distinction between local, global and reordered indices.

`lang.mesh` and `_funcs` contain imports only. Other existing modules keep
their unrelated APIs and import or delegate the migrated names. For
example, the matrix class retains its usual operations, while the pivoted
elimination used by solve and large inverses lives in linalg. The
single-system interface `ti.linalg.solve(A, b, dt)` has the original
contract. `ti.linalg.small.solve(factor, b)` returns a vector and a status
for a previously prepared symmetric factor. See [small operators](small_operators.md)
and [rotation conventions](rotation.md).

## Verification

Run `python benchmarks/geometry_legacy_api.py` with the Forge development
package active and the original taichi==1.7.4 wheel installed. It reads
upstream Python source without loading another native runtime. It checks
65 methods, functions and properties in the selected API families, including
parameter names, kinds and optionality. The empty Mesh constructor accepts
additional optional arguments. The audit does not claim binary compatibility,
whole-package coverage or equality of every default value.

Regression files include test_mesh_compatibility, test_mesh, test_geometry,
test_aot_mesh_resources, test_aot_graphics_mesh, test_numerics_compatibility,
test_geometry_exports, test_math_module and test_scan_compatibility under
tests/python. The nested mesh test invokes the kernel and rejects all-zero
outputs. The default-i64 test keeps a wide literal while addressing vector
components with i32 offsets.

Rebuild the native runtime when updating from a checkout that predates
these fixes. Python-only changes cannot update emitted SPIR-V or IR.

### Same-invocation dependencies on Vulkan

Run `python benchmarks/legacy_component_probe.py vulkan field`. Both loops
must now copy all 512 entries. The previous runtime read the old x value
when the producer and consumer shared a loop. In a standalone Vulkan
replay of the JIT shader on an RTX 4060 Laptop (621.47), 127 of 128
entries were stale with a sentinel of 77 (one expected value was 77).
Reusing the store pointer for the load gave the same result. Marking
the storage buffer coherent reduced mismatches to zero.

SPIR-V generation marks typed descriptors of read/write storage buffers
coherent. A dense root can omit this decoration when direct scalar reads
and writes target disjoint fields. For mixed roots, Vulkan can route
proven read-only fields through a separate binding of the same allocation.
Fields with possible dependencies keep their coherent accesses.
Bit-structure and quantized-array stores read and update a physical
word. Even a partial assignment records both effects for dispatch barriers.
The [Vulkan comparison](../../benchmarks/vulkan_field_coherence.md)
describes the exclusions and measurements. No dispatch split or workgroup
barrier is inserted. This preserves single-invocation dependencies. It provides
no synchronization for races between threads. Regenerate affected AOT
artifacts. The compiled-cache revision invalidates old JIT shaders.
`test_field_read_after_write.py` uses nonzero initial values, offset fields,
repeated launches and in-place updates. The original scan and sort tests
remain unchanged.

### Indexing a temporary slice or swizzle

Run `python benchmarks/legacy_component_probe.py cpu temporary`. The frontend
resolves nested indices before the list of component pointers disappears.
A constant selects an existing lvalue. A runtime index selects its source
offset and per-axis metadata, so the same path works for writes. Selection
cost is linear in the number of components of the temporary view. A checked
access tests the view dimensions before remapping. A clamped ndarray access
clamps the view index first and retains the source-axis clamp.
`test_tensor_view_index.py` covers these cases, including pairs of invalid
indices whose flattened offsets would look valid.

When a configured type such as `ti.math.ivec3` spans a change to
`default_ip`, its scalar type can change in place. Kernel argument and
return signatures now resolve the tensor type using the current scalar
type. Explicitly typed vectors and matrices keep their chosen width.
See `test_math_alias_width.py` for a round trip above the i32 range.
