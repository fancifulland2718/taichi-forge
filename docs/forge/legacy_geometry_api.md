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
meta = ti.geometry.Mesh.load_meta("tests/python/ell.json")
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

### Reproducers on the RTX 4060 Laptop

* `python benchmarks/legacy_component_probe.py vulkan field` reproduces a
  failure before invoking any scan or sort. Separate producer and copy loops
  agree on 512 entries. Writing x[i] and immediately using x[i] to populate
  y[i] within one loop leaves all 512 y entries zero here. The original
  test_scan, test_scan_with_offset and test_sort checks remain enabled.
  This produced 23 Vulkan failures. The base checkout at 74393c6c0 also
  failed test_scan and test_sort with the same native runtime. The independent
  test_scan_compatibility suite checks all 21 scan size/offset combinations
  against NumPy and checks separately permuted sort payloads at sizes 1,
  256 and 100001. Those checks passed on Vulkan and CUDA. They do not
  establish correctness of the failing cross-field program.
* `python benchmarks/legacy_component_probe.py cpu temporary` isolates
  direct chained indexing of a swizzle or slice in debug mode. The lowering
  assertion also occurs with default i32. Assign the intermediate vector
  to a local variable before indexing it. This is separate from typing
  literal component offsets under default_ip=i64.

The probes deliberately fail on affected runtimes. No backend fallback
or skip has been introduced for either failure.
