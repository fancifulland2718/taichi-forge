# Taichi Forge API Reference

[中文](forge_api_reference.zh.md) · [Documentation](index.en.md)

This reference covers Taichi Forge 0.7.3 and additions in the current source. See the
[installed-version guidance](index.en.md#versions-and-installation).
Initialization and compile options belong in [Forge options](forge_options.en.md).

> **Current source names**　The [primitives](native_algorithms.en.md) and
> [solver plans](linear_operator.en.md) below use the new names. In 0.7.3,
> use `ti.algorithms.experimental_*` for the 14 primitives and
> `ti.linalg.experimental` for solver execution objects. Both older paths
> remain available in the current source.

> Current source supports `ti.ndarray_view` and `ti.ResourceScope`. On 0.7.3
> use `ti.experimental.ndarray_view` and `ti.experimental.ResourceScope`.
> These aliases remain available. Views borrow storage. Definition-based
> AOT package host code accepts whole-storage views only, without slices.

## Navigation

| Need | Section / guide |
| --- | --- |
| Basic AMD GPU backend (`ti.amdgpu`) | [ROCm/HIP setup and limits](rocm_backend.en.md) |
| Hardware, texture, ray and graphics | [Top-level APIs](#taichi_forge-top-level-apis), [provider setup](external_hardware_providers.en.md) |
| Runtime diagnostics | [Runtime](#taichi_forgeruntime), [execution diagnostics](execution_diagnostics.en.md) |
| `ti.geometry` | [Curves and vector differentials](geometry_integration.md#discrete-curves), [dihedrals and stretches](geometry_integration.md#local-geometry), [compatibility and limits](geometry_integration.md#geometry-compatibility-and-limits) |
| Sort, scan, reductions and prepared plans | [Algorithms](#taichi_forgealgorithms), [usage guide](native_algorithms.en.md) |
| Graph construction, control and completion | [Kernel and Graph APIs](#kernel-and-graph-apis), [execution guide](graph_runtime_optimization.en.md) |
| Recipe search, report, resume and restore | [Integration guide](graph_recipe_integration.en.md) |
| Display and UI | [UI](#taichi_forgeui) |
| Operators and solvers | [Sparse linear algebra](#taichi_forgelinalg-sparse-linear-algebra), [usage guide](linear_operator.en.md) |
| AOT | [AOT APIs](#aot-apis) |

Code fragments assume the application objects named in their accompanying text.
Signature-only blocks are marked as text. Use the [quick start](quickstart.en.md)
for a complete executable example.


## `taichi_forge` Top-Level APIs

Import Forge as:

```python
import taichi_forge as ti
```

### `ti.hardware` capabilities and explicit probes (0.6.3)

- `ti.hardware.status(operation_id)`, `provider_status(provider_id)` and
  `execution_report()` are passive queries. They do not load, enable, benchmark
  or select an optional provider.
- `operations()`, `capability(operation_id)`, `providers()` and `report()`
  expose detailed operation, resource, numerical and deployment contracts.
- `probe(provider_id, ...)` explicitly checks library discovery and supported
  symbols. It is not a numerical test, plan creation or an automatic selection.
- `graph_integration` and `recipe_search` are independent. A `root_ordered`
  command executes in Graph order but is not necessarily backend-captured.
- cuSPARSELt and cuTENSOR provide the documented recorded operations and complete
  recipe providers; AmgX remains explicit execution without a general Graph route.
  Do not infer operation support from a successful library probe.

For supported library versions, installation, exact operation limits and examples,
use [Optional external providers](external_hardware_providers.en.md).
Library installation alone does not select an algorithm.

### Core kernel hardware routes (0.6.3)

The hardware catalog also describes existing CUDA/Vulkan kernel routes.
They add no dependency, wheel variant, Python native executable, or new DSL
syntax. The call boundary is part of the contract:

- Explicit inside `@ti.kernel`: `ti.atomic_*`, `ti.simt.warp` on CUDA,
  the implemented `ti.simt.subgroup` subset on Vulkan,
  `ti.simt.block.SharedArray`, and `ti.block_local`. These operations lower
  inline and cannot be called from Python as native commands. Unsupported
  dtype/operation/device combinations fail during admission or compilation.
- Automatic compiler/runtime selection: recognized CUDA block and Vulkan
  subgroup reductions aggregate lane values before publishing fewer global
  atomics. Vulkan list generation can use subgroup ballot aggregation only
  when `spirv_listgen_subgroup_ballot=True` and the device qualifies. Both
  retain their ordinary atomic fallbacks and expose no public call.
- Layered selection: `ti.block_local` is an explicit cache hint, while the
  later choice of PTX `cp.async` for a qualified read-only copy is automatic.
  The current block-local qualification covers supported gather/read-cache
  patterns; sparse pointer-SNode scatter/write-back is excluded by the supported input contract.

All catalog entries use `hardware_acceleration="implementation_defined"`:
code generation may choose native atomics, CAS, subgroup instructions, or
shared memory according to the exact operation and device. An API name alone
is not evidence of a particular instruction.

### `ti.hardware.linalg.gemm_f32` (0.6.3)

An explicit cuBLAS provider for compact row-major f32 matrices:

```python
if ti.hardware.linalg.is_available():  # explicit transient provider probe
    ti.hardware.linalg.gemm_f32(a, b, output, alpha=1.0, beta=0.0)

    recording = ti.hardware.linalg.CublasGemmRecording(
        rows, columns, inner, alpha=1.0, beta=0.0
    )
    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="auto")
    builder.compile().run({"a": a, "b": b, "output": output})
```

The operation is `output = alpha * a @ b + beta * output`; inputs have shapes
`(rows, inner)` and `(inner, columns)`, and output has shape
`(rows, columns)`. All arrays are distinct, compact scalar f32 ndarrays on the
current CUDA runtime. Execution uses a column-major cuBLAS SGEMM with swapped
operands to preserve the documented row-major result, binds the Program's
default CUDA stream, and reuses one handle per Program.

The compatible cuBLAS shared library is lazy-loaded only by real execution;
`cublas_is_available()` uses the explicit transient probe (`is_available()` is
its compatibility alias), and passive `report()`
does not load it. Forge copies the stable ABI declarations but includes no
Toolkit header, link dependency, bundled library, package dependency, build
switch, or wheel variant. The API is direct/root-Graph only: it is not
kernel-callable and ordinary matrix multiplication is never rewritten.

### CUDA sparse provider selection, explicit SpMV, and cuDSS (0.6.3)

Two existing `ti.linalg` domain APIs already select optional vendor libraries
on CUDA:

- `SparseMatrix.spmv(ndarray, method="auto")` considers f32 scalar-CSR
  cuSPARSE SpMV (and the qualified fixed-block BSR slice). Without matching,
  stable matrix-scoped cost evidence, automatic selection fails closed to the
  embedded CUDA CSR/BSR kernel. `method="provider"` remains the explicit
  provider request. The matrix resource caches its provider
  handle, dense-vector descriptors, workspace, and optional SpMV preprocessing
  across calls. This automatic domain route remains direct Python execution.
- `SparseMatrix @ ndarray` uses the same automatic route.
- `ti.hardware.load_provider_admission_evidence(path, case="cuda-spmv")`
  accepts only a strict Forge fresh-process qualification artifact. Attach the
  immutable result with `matrix.set_provider_profile(profile)`, or pass `None`
  to clear it. Admission-schema-v2 profiles match the exact sparse-topology
  fingerprint, device UUID, Python extension, split native runtime and runtime
  bitcode build identity, Python provider-contract hash, provider ABI/version,
  and amortization scope; older profiles fail closed. Users cannot install
  handwritten timing fields. `matrix.set_provider_profile(profile,
  expected_reuse=N)` may supply the current positive reuse count and
  re-evaluates both provider and embedded-baseline first-use costs; omitting it
  adopts the evidence assumption.
- `ti.hardware.linalg.spmv_f32(matrix, input, output)` executes the same stored
  matrix operation into caller-owned output. `CusparseSpmvRecording(matrix)`
  makes that manual operation a root-Graph backend command with explicit
  read/write effects and a matrix-generation lifetime lease. It re-records one
  runtime-ordered cuSPARSE command per Graph run and reuses the matrix-owned
  handle, descriptors, workspace, and preprocessing.
- `ti.hardware.load_provider_admission_evidence(path,
  case="cuda-cudss-solve")` can supply the exact-workload profile to
  `ti.linalg.SparseSolver(provider="auto", provider_profile=profile)`. Auto
  considers user-managed cuDSS 0.8.x only after the profile additionally
  matches both the wheel-internal adapter and loaded vendor-runtime binaries,
  the solver contract, and expected solve
  reuse, and its amortized cost clears the conservative margin against
  cuSOLVERSp. `expected_reuse=N` on `SparseSolver` may replace the evidence
  assumption for the current workload and re-evaluates both routes. Both providers'
  first analysis/factorization cost is
  included. Without a profile, auto does not probe or load cuDSS and stays on
  embedded cuSOLVERSp. CUDA 11 and older, missing/incompatible cuDSS, f64,
  ineligible layouts, or a scope/cost mismatch also retain cuSOLVERSp.
  `provider="cudss"` and `provider="cusolver_sp"` are explicit,
  non-performance-gated choices.
- `ti.hardware.linalg.CudssPlan` exposes explicit `analyze()`, `factorize()` /
  `refactorize()`, and `solve(rhs, solution)` stages. `CudssSolveRecording` is
  a `root_ordered` action over factors produced from the plan's stored matrix:
  each root-Graph run reissues one runtime-ordered solve.
  `plan.record_refactor_solve(values="matrix_values", rhs="rhs",
  solution="solution")` instead records one fixed-pattern f32 action that
  reads current CSR values and the right-hand side, invalidates the old
  factors, refactorizes, and writes the solution as one provider transaction.
  The values, rhs, and solution arrays must be distinct. A plan permits only
  one unretired refactorize-and-solve transaction; overlapping reuse fails
  closed. A provider execution failure invalidates the factors and keeps the
  transaction reserved until submission retirement; after retirement the same
  action can recover by fully factorizing the bound values. Factors produced
  from explicit Graph values cannot be consumed by a
  later solve-only recording until the stored matrix is refactorized. Neither
  recording is stream capture or kernel-callable, and both are unsupported in
  structured Graph and AOT. Explicit cuDSS also requires CUDA Driver API 12.0
  or newer.

All routes lazy-load user-provided compatible libraries only when their domain
objects or explicit plans are used. An explicit cuDSS `library_path` is
exclusive: probing and execution do not fall back to an environment or default
library candidate. Forge does not install cuDSS, add a Python
package requirement, link or bundle a vendor library, or create a wheel
variant. The existing runtime wheel carries the Forge-owned thin C-ABI adapter;
public `library_path` always names the vendor runtime and cannot override that
internal adapter. This is domain-level or explicit-plan selection, not a
compiler rewrite of arbitrary kernels. None is kernel-callable. Provider
analysis, factorization, and numerical failures after explicit selection stay
visible rather than silently falling back.

### `ti.hardware.tensor` and `ti.hardware.linalg.AmgxProvider` (0.6.3)

Three user-runtime adapters expose explicit retained execution resources:

- `CusparseLtProvider(library_path=None).matmul_plan(m, n, k)` creates an FP16
  row-major 2:4 plan. Call `compress(a)` for an already-valid sparse `(m, k)`
  operand, then `execute(b_transposed, c, d, alpha=..., beta=...)`.
  `b_transposed` has shape `(n, k)`; dimensions are multiples of 16.
- `CutensorProvider(library_path=None).contraction_plan(...)` creates a compact
  scalar-f32 contraction from explicit shape/mode pairs for A, B, C, and D.
  `compute="f32"` and `compute="tf32"` are supported; the plan reports and owns
  its exact workspace.
- `AmgxProvider(library_path=None).solver(row_offsets, column_indices, values,
  config, config_file=False)` creates a scalar f32/f64 host-CSR solver.
  `solve(rhs, solution=None, zero_initial_guess=True)` returns the host solution
  and immutable convergence facts; `replace_coefficients(values)` reuses the
  fixed topology and refreshes solver setup. The adapter uses the optional
  vendor `AMGX_solver_resetup` fast path when exported and otherwise falls back
  to a full `AMGX_solver_setup`; hierarchy reuse remains controlled by the
  application-owned AmgX configuration.
  Numeric values may also be CUDA scalar ndarrays. `bind_device(rhs, solution,
  values=None, zero_initial_guess=True)` returns an `AmgxDeviceBinding` whose
  `solve()` and explicit `replace_coefficients()` reuse fixed device buffers.
  Topology remains host i32 CSR; binding does not imply asynchronous execution,
  zero-copy storage, Graph recording or automatic search.

All require an initialized CUDA runtime and load the user library only when the
provider is constructed. Child plans/solvers must close before their provider;
all objects become invalid after `ti.reset()`. AmgX remains a direct Python
call with no Graph route. cuSPARSELt and cuTENSOR also have separate explicit
recording interfaces; none becomes an automatic provider choice merely by
installing its runtime. See the external-provider guide for installation, path,
numeric, and memory gates.

### `ti.graph.VulkanBufferCommand` and `VulkanBufferCommandRecording` (0.6.3)

These APIs describe and submit one Vulkan RHI buffer-command sequence:
`fill_u32()`, `copy()`, `buffer_barrier()`, and `memory_barrier()`. Execute it
manually with `recording.execute(bindings)`, or append it to a root Graph with
`GraphBuilder.append_native(recording, admission="auto")`.

The current contract accepts runtime-owned Vulkan `ti.ndarray`, canonical dense
fields, and compact program-owned `ti.ndarray_view` ranges. Byte
offsets are relative to the supplied view; disjoint ranges in one allocation
are permitted, but overlapping copies and noncompact views are rejected. No
implicit packing or field-to-ndarray copy is performed. `graph.bind()` prepares
fixed command packets without executing them; layout/range checks occur there,
not on each qualified replay. Tree destruction or runtime reset invalidates old
bindings; content-only updates do not require rebinding.

The contract requires four-byte-aligned ranges, explicit barriers, the runtime-ordered compute queue,
and `rerecord` replay. It is not callable inside `@ti.kernel`, is not qualified
inside a structured `Sequential`, and is not itself a
RasterPass or AS provider. Bounds errors, overlapping copies, backend/device
mismatches, and Graph use after reset fail. Version 0.7.0 removes the previous
4096-command software limit; command storage remains subject to available memory.
The route uses only runtime code already present in official wheels and does
not add a wheel variant.

In 0.7.0, `Module.add_execution_plan()` exports this concrete recording through
the shared `vulkan_rhi/buffer_commands@1` operation, including explicit barriers
and barrier-only sequences. Public arrays use `source_bindings`; retained dense
Field/view state uses the existing `snapshot_state=True` contract. Preparation
checks finite ranges, physical copy aliases and transfer usage once. Existing
execution owners retain operands until submitted work retires. See the
[AOT buffer command contract](aot_sdk.en.md#vulkan-buffer-command-sequences).

### `ti.hardware.image.VulkanImageCopyRecording` (0.6.3)

This low-level command copies one complete, format- and extent-matched
Vulkan color `ti.Texture` into another:

```python
ti.hardware.image.copy(destination, source)

recording = ti.hardware.image.VulkanImageCopyRecording(
    source="input", destination="output"
)
builder = ti.graph.GraphBuilder()
builder.append_native(recording, admission="auto")
graph = builder.compile()
graph.run({"input": source, "output": destination})
```

The recording declares a source READ and destination WRITE, retains Texture
leases through submission, and orders adjacent kernels without host readback.
Copies require matching color formats and region extents on the active Vulkan
runtime. The physical copy engine is `implementation_defined`.

For direct `ti.hardware.image.copy` and `blit`, source and destination can be
the same texture when their `VulkanImageRegion` values select distinct allocated
mip levels. For example, `ti.hardware.image.blit(tex, tex, destination_region=ti.hardware.image.VulkanImageRegion(mip_level=1), filter="linear")`
scales level zero into level one on devices supporting linear blits for the
format. The recording manages the layout and preserves other levels. Same-level
self-transfers, array layers and depth/stencil transfers remain unsupported.
Standalone AOT image transfer operations still require separate images.

For a 2D RGBA8 texture, `from_image` converts a PIL image to RGB and uploads
opaque alpha. Use `from_ndarray` to preserve a supplied alpha channel.
`to_image` returns a PIL RGB image in the original orientation.
`ti.tools.imwrite` scales unsigned channels to 8 bits by flooring
`value * 255 / dtype_max`, including alpha. It promotes f16 to f32 before
clipping and scaling.

### Dense storage and Vulkan image transfers

On Vulkan, `Texture.from_ndarray` and `Texture.from_field` require matching spatial
shapes and copy raw bytes into mip zero by default. For tightly packed scalar data shaped
`(W, H, D)`, texel `(x, y, z)` reads element `x + W * (y + H * z)` of the flat buffer.
An ordinary contiguous array varies fastest along its last axis, so even a
square image can swap coordinates. CUDA has a separate logical-axis contract.

For a grid already on the device, write each texel at the corresponding array
index to preserve coordinates. This example uses a 2D r32f image. Set both
dimension counts to 3 for a volume.

```python
@ti.kernel
def store_grid(grid: ti.types.ndarray(dtype=ti.f32, ndim=2),
               dst: ti.types.rw_texture(num_dimensions=2, fmt=ti.Format.r32f, lod=0)):
    for p in ti.grouped(grid):
        dst.store(p, ti.Vector([grid[p], 0.0, 0.0, 1.0]))
```

For a scalar NumPy grid `a` already on the host, pack with
`np.ascontiguousarray(a.T).reshape(a.shape)` before filling a matching ndarray
or tightly packed root-dense field. For vectors reverse only the spatial
axes and leave the channel axis last.

`copy_buffer_to_image(image, pixels, ...)` and
`copy_image_to_buffer(pixels, image, ...)` accept program-owned ndarrays or
compact dense field/views. These are byte copies: no packing, type conversion,
axis transpose or hidden staging. Texels are x-fastest, then y, then z. For a
2D RGBA32F image, scalar storage shaped `(height, width, 4)` has this layout;
an application field shaped `(width, height, 4)` must not be treated as equivalent.

```python
pixels = ti.field(ti.f32, shape=(height, width, 4))
image = ti.Texture(ti.Format.rgba32f, (width, height))
upload = ti.hardware.image.VulkanBufferToImageRecording(
    source="pixels", destination="image",
    buffer_layout=ti.hardware.image.VulkanBufferImageLayout(row_length=width),
)
builder = ti.graph.GraphBuilder()
builder.append_native(upload, admission="auto")
graph = builder.compile()
bindings = graph.bind({"pixels": ti.ndarray_view(pixels), "image": image})
graph.run(bindings)  # Reads current device contents; does not wait for the host.
# Update pixels in place and reuse bindings; close graph when finished.
```

`VulkanImageToBufferRecording` provides the reverse transfer. `byte_offset` is
relative to the supplied buffer view; `row_length` and `image_height` are in
texels (zero means tightly packed). The region must fit the image and the final
accessed byte must fit the view. View/base offsets must satisfy the image texel
block alignment. Noncompact/overlapping views and read-only destinations are
rejected, not silently packed. Bytes outside the copied region remain untouched.

Binding publication prepares layout and ranges once. Keep resource owners alive;
tree destruction and runtime reset invalidate affected bindings. These transfers
use runtime-ordered native **rerecording**, not immutable Vulkan binding frames.
Combining them with a sampled kernel preserves ordering but does not promise an
immutable backend replay for the whole graph.

### `ti.Texture`: sampling and mip control

Explicit `ti.Texture.sample_lod()` and `fetch()` calls inside Vulkan kernels
are automatically lowered to SPIR-V image/sampler instructions. Query the
contract with `ti.hardware.capability("sampling.texture.vulkan")`. The current
slice covers 1D/2D/3D sampled textures and format-matched `rw_texture` storage
images. `ti.hardware.sampling.SamplerConfig` selects immutable filtering,
addressing and LOD state at texture creation:

```python
sampler = ti.hardware.sampling.SamplerConfig(
    min_filter="nearest",
    mag_filter="nearest",
    address_mode_u="clamp_to_edge",
    address_mode_v="clamp_to_edge",
)
grid = ti.Texture(ti.Format.r32f, (nx, ny), sampler=sampler)
```

The current choices are `nearest`/`linear` filtering and `repeat`,
`mirrored_repeat`, or `clamp_to_edge` independently per axis. On Vulkan,
`SamplerConfig(reduction_mode="min")` or `"max"` returns component-wise
extrema over texels with nonzero filter weight. For a 2×2 bound, use linear
filtering and sample halfway between adjacent texel centres on each axis.
Creation checks the enabled device feature and optimal-tiling format feature.
Depth comparison requires the default `"weighted_average"` mode. Vulkan sampler
objects are cached by immutable configuration. 2D Vulkan textures can explicitly
allocate `ti.Texture(fmt, (width, height), mip_levels=N)`; the default remains one
level. `mip_shape(level)` returns each allocated extent, rounding odd dimensions
down and clamping to one. Levels are not populated automatically. Sampling uses
normalized coordinates. Vulkan defaults to `mip_filter="nearest"`;
`mip_filter="linear"` interpolates between levels. `min_filter="linear"` alone
only interpolates texels within a level. Two-dimensional Vulkan `depth32f`
textures support comparison sampling; see the shadow-depth path below.
`sample_lod()` uses the sampler while exact integer-coordinate
`fetch()` ignores it. Floating filtering does not promise cross-device
bitwise determinism.

Vulkan also accepts `lod_bias=0.0`, `min_lod=0.0`, `max_lod=None` (unbounded),
and `max_anisotropy=1.0` (disabled). Requesting a value above the device limit,
or anisotropy without the required feature, fails at texture creation; Forge
does not silently reduce the requested quality.

CUDA supports 2D mip chains on NVIDIA drivers with mipmapped array support.
The following example uses a non-square height map. Each level preserves
logical ndarray indices and can be replaced independently.

```python
sampler = ti.hardware.sampling.SamplerConfig(mip_filter="linear")
height = ti.Texture(ti.Format.r32f, (9, 5), mip_levels=4, sampler=sampler)
for level in range(height.mip_levels):
    pixels = ti.ndarray(ti.f32, height.mip_shape(level))
    pixels.fill(float(level))
    height.from_ndarray(pixels, mip_level=level)
```

Within a kernel, `height.fetch(ti.Vector([3, 1]), 1).x` reads 1 exactly.
`height.sample_lod(ti.Vector([0.5, 0.5]), 1.25).x` reads 1.25. The sampler
clamps the requested LOD to its configured interval and the available levels.
The default mip filter picks the nearest level. Integer fetch ignores the
sampler and returns zero for an unallocated CUDA level. Use in-range indices.
CUDA supports one, two or four f16/f32 or normalized u8/u16 channels and
requires matching min/mag filters. Single levels retain the basic sampler.
LOD bias, comparison and min/max reduction require Vulkan.
Run `python -m taichi_forge.examples.graph.cuda_texture_mips` to update a
nonzero level and replay a bound Graph.

Inside a CUDA or Vulkan kernel, `grid.sample_grad(uv, duvdx, duvdy)` supplies an explicit
2D footprint. All three arguments are f32 vectors of length two. Gradients are
in normalized UV units per output sample, with the same axis order as `uv`.
The application supplies both derivatives. On both backends this method also works
on a 2D `TextureCollection` member.
Use explicit gradients for anisotropic footprints, or `sample_lod(uv, lod)`
when the application already has an LOD. Populate all potentially accessed
mips before sampling. Vulkan applies sampler bias and clamps to either the
explicit or gradient-derived LOD, as defined by its
[LOD operation](https://docs.vulkan.org/spec/latest/chapters/textures.html#textures-level-of-detail-operation).

For a CUDA 2D mip chain, set `SamplerConfig(max_anisotropy=8)` to allow
directional filtering. The default is 1 (off). CUDA accepts integer limits
from 2 to 16 with linear min/mag filters. Creation fails if the driver
cannot return the requested limit and filters via `cuTexObjectGetTextureDesc`.
The hardware chooses the sample pattern for each footprint. Adjacent limits
can give the same result. A scalar LOD alone carries no orientation.

Run `python -m taichi_forge.examples.graph.texture_grad` on CUDA, or add
`--vulkan` on a Vulkan device supporting 8x anisotropy. Add `--isotropic`
for the default sampler. On a 64 × 32 image, derivatives `(8/64, 0)` and
`(0, 1/32)` span a vertical stripe horizontally. Changing them to
`(1/64, 0)` and `(0, 8/32)` follows the stripe. The same bound Graph also
updates a patch on level one. At fixed 2 × 2 footprint, the sample follows
the patch while an exact fetch next to it stays unchanged.
Filter/LOD requirements are quality semantics, not
parameters an optimizer may lower without caller consent.

`ti.hardware.image.VulkanImageRegion(mip_level=N)` selects a level for explicit
buffer/image copies or blits. Omitted extent means the remainder of that level,
not the base image. Copies without a region and convenience `from_ndarray()` /
`from_field()` uploads target level zero by default. Pass `mip_level=N` to
`from_ndarray` to replace only level N. Vulkan buffer-image transfers are raw, x-fastest texels; a NumPy
`(height, width, channels)` buffer is not a logical `(x, y)` array transpose.
Mipped convenience uploads require matching tightly packed texels; field uploads
currently accept matching root-dense storage. Repacking unsupported layouts is
explicit. On Vulkan, `ti.types.rw_texture(num_dimensions=2, fmt=fmt, lod=N)` binds one
allocated level as a storage view; `.shape` and iteration use that level's extent.
The LOD is compile-time metadata, not a replay parameter. Sampled arguments retain
the full-chain view. Distinct storage views may use the same allocation in one
task, but callers remain responsible for race-free accesses. Bindings validate
allocated levels before publication and retain the existing Texture owner, not
one allocation per view. Array layers and restricted sampled-view ranges are
not exposed. Generating coarser levels is an explicit operation.
Ordinary field or ndarray access is never converted to texture sampling. CUDA
also supports explicit sampled textures over Driver-API arrays/texture objects,
including cached Graph capture with generation-owned sampler lifetimes. Fixed
`Graph.bind()` validates Texture type and dimensions before publication. In-place
uploads preserve the capture; replacing the Texture selects or captures another
bounded executable slot. Uploads retain their existing explicit synchronization
behavior; this does not introduce a captured upload command. On capable runtimes,
the immutable-binding-frame complete recipe also accepts sampled textures and
dispatch labels. Each published frame retains the sampled resource and uploads
its argument image only during preparation; switching prepared frames reuses one
Graph executable. In-place content updates remain visible. Published frames own
their resource leases until frame/executor retirement, even if the source wrapper
is retired; preparing a new frame still requires a live source.
AOT Graph export records the sampled image description.
Supply `pixels_0` through `pixels_N` for all allocated levels to the
`image/upload_mips` operation, or import a live initialized Texture into the
same Program's borrowed Runtime. The archive contains no CUDA handles.

#### Update a texture and sample it on CPU, CUDA or Vulkan

All three backends accept managed single-level 2D and 3D `r32f` and `rgba32f`
images through `ti.types.rw_texture(rank, fmt=fmt)`. Match the rank and format
of the texture. CUDA writes require NVIDIA surface objects, physical extents
within the device's surface limits and a signed 32-bit byte offset. CUDA
rejects 1D, other storage formats and mip chains for this access mode.
Vulkan needs storage, sampling and linear filtering support for the format.
Read-only sampling and Vulkan's other storage formats and mip views remain available.

```python
import taichi_forge as ti
from taichi_forge.examples.graph.rw_texture import run

ti.init(arch=ti.cpu, enable_fallback=False)  # or use ti.cuda or ti.vulkan
for delta, values, paths in run(deltas=(4.0, -1.0, 0.0)):
    print(delta, values[:4], paths)
```

The example seeds a 3×5 texture with `10*y+x`. CPU and CUDA preserve logical (x, y)
ndarray indexing with y contiguous. Vulkan uploads raw pixels with x contiguous.
Each frame samples first, adds the increment at (1,3) in a second kernel and
reads the result in a third kernel. The first frame reports 31 before, 35 after,
12 at the untouched (2,1) and 27.5 for the linear sample at (2/3,3/5). Both
later frames return 34 after the update and 27.25 for the filtered sample.

* For this 2D scalar example, `.shape` gives width and height. For in-range i32 coordinates,
  `.load()` returns (r,0,0,1) and `.store()` writes the first component of an
  f32 vector of length four. Initialize every texel that will be read before
  partial updates. One thread can read and then update its own location.
* Ordered kernels may use different views of the same image. All three backends reject
  aliasing a writable single-level image with another argument or sampled collection member
  in one dispatch. Read newly written values in a later kernel. Across threads,
  parallel branches or streams, keep conflicting accesses disjoint or order
  them explicitly. Retain resources until completion and update all relevant
  bindings when replacing an image.
* Use `run(eager=True)` for ordinary calls. `run("update.tcm")` exports `step`
  and `public` for the current backend. Initialize the first plan once from
  `pixels`, then update only `delta`. The second plan accepts an initialized
  `image/sampled` resource with `storage=True`. Borrowed CUDA sampled images
  remain read-only. Archives contain reconstruction metadata and no live handles.

#### Feed a filtered field back into a volume

```python
from taichi_forge.examples.graph import texture_feedback

# After initializing ti.cpu, ti.cuda or ti.vulkan
for values, paths in texture_feedback.run(3, rgba=True, archive="volume.tcm"):
    print(paths, values[:4], values[4:8], values[12:16], values[24:])
```

The same kernels handle 3D scalar fields (`rgba=False`) and 2D vectors
(`run(2)`). Use `eager=True` without an archive for ordinary calls. The device
kernel `seed` fills both textures once by logical index. Each frame updates
one texel of A, samples A with spatial linear filtering into B, then fetches B
and writes it back to A. Each step has its own ordered dispatch. The next
frame loads the previous filtered value. Only a small observation array is
read back. For (3,4,5), the first update at (1,1,2) yields (9,-2,0,128).
Sampling (2/3,1/2,3/5) averages eight neighbors at level zero, giving
(2.5,2.5,-2.25,169.5). Scalar results are 120 and 168.5.

* `.shape` and coordinates use logical (x,y[,z]). For packed uploads, CPU and CUDA
  expect y fastest in 2D and z fastest in 3D. Vulkan expects x fastest,
  then y, then z. Each texel contains one f32 or four consecutive RGBA f32s
  (4 or 16 bytes). Use the red component for scalar sampling. Keep the
  filter and coordinates in the kernel to avoid repacking between frames.
* Export separately for each target. In the standalone Runtime, prepare
  `step` with `pixels_a`, `pixels_b` and `out` (24 + rank f32s), initialize
  once, then submit repeatedly. Alternatively prepare `public` with `a` and
  `b` bound to distinct initialized writable sampled images plus `out`.
  See `tests/python/aot/graphics/rw_texture_update_probe.py` for both calls.
  CUDA Graph JIT can replay a captured graph. Vulkan JIT submits ordered
  kernels on the same device. On these GPUs, prepared Runtime calls use CUDA graphs or
  Vulkan command buffers.

#### CPU software sampling

Choose `ti.init(arch=ti.cpu, enable_fallback=False)` for compiled CPU kernels.
Use a logical-index store or `image.from_ndarray(pixels)` with an identically
shaped scalar or packed four-component f32 ndarray. Use `ti.types.texture(rank)`
for sampling. No graphics context or GPU provider is required. GPU requests
retain their own backend contracts. The hardware capability report describes
the GPU providers separately.

* Integer `load`, `store` and `fetch` use i32 indices in `[0, extent)` per axis,
  independent of filtering. On CPU an invalid index reads four zeros or drops
  the write. A valid scalar read gives (r,0,0,1). RGBA preserves all channels.
* Use `sample_lod(uv, 0.0)` with normalized f32 coordinates. For size N on one
  axis, linear interpolation uses adjacent centers around `u*N - 0.5`.
  Combine four taps in 2D or eight in 3D. Nearest uses `floor(u*N)`.
  The default is linear with repeat. To clamp the first axis, pass
  `sampler=ti.hardware.sampling.SamplerConfig(address_mode_u="clamp_to_edge")`.
  For nearest, set both `min_filter` and `mag_filter` to `"nearest"`.
  Each axis wraps or clamps independently. For a single-level CPU
  texture, fetch and sampling at nonzero levels return zero.
* For `100*x+10*y+z` on (3,4,5), sampling (-1/8,3/8,1/2) gives 187 with
  linear repeat, 12 with x clamped, and 212 with nearest repeat. Check
  interpolation with a tolerance for f32 rounding. Integer readback of a
  stored f32 is exact.

Run `python -m taichi_forge.examples.graph.texture_feedback --arch cpu --archive volume.tcm`.
With only the matching Runtime installed, run
`python tests/python/aot/graphics/rw_texture_update_probe.py cpu volume.tcm`.
The CPU Graph submits kernels in order. The standalone plan uses `cpu_batch`
and retains each instance's image contents until release.

#### Generate a height texture on CPU, CUDA or Vulkan

CPU mip chains use sampled 2D `r32f` textures. Allocate between two and
`max(shape).bit_length()` levels, including level zero. Each extent at
level L is `max(1, n >> L)`. Use `image.from_ndarray(p, mip_level=L)`
with scalar f32 pixels in logical order and exactly `image.mip_shape(L)`.
An upload replaces only that level. CPU `rw_texture` stays single-level.

* `fetch(xy, L)` reads an i32 level and integer coordinates exactly.
  Invalid indices, missing levels or out-of-range levels return four zeros.
  A genuine zero height returns (0,0,0,1).
* `sample_lod(uv, lod)` clamps finite LOD to [0, count − 1] for a chain.
  The default picks the nearest level, rounding halves up. Set
  `SamplerConfig(mip_filter="linear")` to blend the two neighboring levels
  by the fractional part. Spatial filters and address modes apply at each
  level's own size. A missing contributor or nonfinite LOD returns four
  zeros. CPU sampling excludes LOD bias, custom LOD limits and anisotropy.

Run `python -m taichi_forge.examples.graph.texture_mip_generation --arch cpu --filtered --archive edge.tcm`.
A 5×3 image with only the last column set to 9 yields (0,3), then 1.5.
At (0.75,0.5), LOD 1.25 blends 3 and 1.5 to give 2.625. Reusing the binding
with −9 yields −2.625. In a Runtime-only environment, run
`python tests/python/aot/graphics/aot_mip_generation_probe.py cpu edge.tcm`.

For a managed 2D `r32f` texture, supply one complete scalar f32 ndarray in
logical `pixels[x, y]` order on all three backends. No other level needs a seed.

```python
image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=4)
base = ti.ndarray(ti.f32, image.shape)
base.fill(3.0)
image.generate_mips(base)

builder = ti.graph.GraphBuilder()
target = ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2)
pixels = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "base", ti.f32, ndim=2)
builder.generate_mips(target, pixels, shape=image.shape, mip_levels=image.mip_levels)
# A later dispatch can fetch any level of target.
```

The two calls above are independent. The Graph can start with a fresh texture.
Bind `image` and `base`, or produce the base in a Graph-private array. Device
kernels reduce successive levels in f32 using private arrays. One ordered
transfer sequence writes the original texture. Vulkan packs x-fast texels
on device. The existing raw layout of `from_ndarray` stays unchanged.

Each axis shrinks to `max(1, n // 2)`. Average adjacent pairs, combining the
last **three** samples on an odd axis. For length five the groups are (0, 1)
and (2, 3, 4). A singleton contributes once. Take the arithmetic mean over
the Cartesian product of these groups. This rule applies at each step, so
an odd-sized chain's final texel can differ from the overall base mean.
Generation stops at the last allocated level and ignores sampler filtering.

To preserve levels 0 through 1 and regenerate only levels 2 and up, call
`image.generate_mips(source_level=1)` or
`builder.generate_mips(target, shape=image.shape, mip_levels=4, source_level=1)`.
Omit the pixel buffer when reading an existing level. First fully upload the
source and all finer levels before the call or JIT binding. The source must
have a coarser successor. A Vulkan pass can then draw into the initialized
source before the reduction. A single upload or draw never triggers generation.

For AOT, pass `source_bindings={"image": image}`. With base pixels, every
submission runs the kernels and `image/upload_mips` in the plan body. Reading
an existing level instead requires an initialized image, e.g. supply all
levels once through `resource_bindings`. The later updates only write the
coarser levels. Run `python -m taichi_forge.examples.graph.texture_mip_generation
--arch cuda --archive heights.tcm` or select `--arch cpu` or `--arch vulkan`. With left and
right halves 1 and 5, the 2×1 result is (1, 5) and the 1×1 result is 3.
Changing the right half to 9 gives (1, 9) and 5 on the same binding.

#### Query conservative height bounds

Use `reduction="min"` or `"max"` independently on either `generate_mips` entry
point. Both use the groups above. Omitting the option preserves `"mean"`.
Given a scalar f32 ndarray `base` of shape (11, 5), build two distinct chains.

```python
lower, upper = (ti.Texture(ti.Format.r32f, (11, 5), mip_levels=4) for _ in range(2))
lower.generate_mips(base, reduction="min")
upper.generate_mips(base, reduction="max")

@ti.kernel
def check(lo: ti.types.texture(2), hi: ti.types.texture(2)) -> ti.i32:
    a, b, valid = ti.algorithms.height_bounds(
        lo, hi, ti.Vector([11, 5]), 4, ti.Vector([9, 3]), ti.Vector([11, 5]), 2
    )
    return ti.cast(valid and b <= 6.0, ti.i32)
```

In a Graph, use `builder.generate_height_bounds(lo, hi, pixels, shape=(11, 5), mip_levels=4)`
with two distinct TEXTURE symbols and a common base. Dispatch a consumer in
the same Graph. The paired operation rejects aliasing. Export with
`source_bindings={"lo": lower, "hi": upper}` for symbols named lo and hi.
The Runtime owns both images. Both uploads run on every submission including
the first, with no initial image data. To regenerate a suffix, omit pixels
and pass `source_level=1` after initializing both chains as described above.
Each chain reads its own level 1. Its values must already bound the finer
data for the result to be conservative. Generation cannot verify that premise.

Pass the real base shape and allocated count. Coordinates are i32 and the
end is exclusive. The device function fetches every intersecting mip cell
at integer coordinates. For an axis of length n at level L there are
`m = max(1, n >> L)` cells. Pixel i maps to `min(i >> L, m - 1)`.
Each cell j starts at `j << L` and ends before `(j + 1) << L`, except that
the last cell extends to n. Thus the result covers the rectangle rounded
outward to those boundaries. Cost scales with the number of covered cells.

Extrema select finite f32 values by bit order, with −0 before +0. A NaN
or infinity opens the affected coarse bound to −∞ for min or +∞ for max.
The base stays unchanged. Missing or inverted bounds, empty or out-of-range
rectangles and invalid levels return (−∞, +∞, 0). Only exclude with a valid
interval. The caller supplies matching chain metadata and order. These
contracts apply to managed CPU, CUDA and Vulkan 2D r32f images.
CPU plans use `image/refresh_mip` only after full initialization. CPU
height queries treat a missing level as unknown, including a missing
upper bound over a zero height.

Run `python -m taichi_forge.examples.graph.height_bounds --arch cpu --archive bounds.tcm`
and replay with `python tests/python/aot/graphics/aot_height_bounds_probe.py cpu bounds.tcm`.
CUDA and Vulkan use separate target archives. With 2 everywhere except −3 at (0,0) and 9 at (10,4),
the right query covers [4,11) × [0,5) at level 2. Its interval [2,9]
becomes [−5,2] when the corner changes to −5. Only then can it exclude
heights above 6. A NaN corner makes the interval unknown. Restoring 9
restores [2,9] on the same binding. The crossing rectangle [3,5) × [1,2) touches both cells
at level 2. At level 1 it covers [2,6) × [0,2), giving [2,2] on both runs.

#### Update one mip between two kernels

Initialize **every level** once. Between the producer and sampling dispatches
append a device copy to the same Graph. This example writes a 3 × 2 rectangle
at (2, 1) in level 1 of a 16 × 8 r32f texture.

```python
update = ti.hardware.image.CudaBufferToImageRecording(
    source="pixels", destination="image", mip_level=1, offset=(2, 1), extent=(3, 2)
)
builder.append_native(update, admission="auto")
```

Use a packed CUDA ndarray of shape `(3, 2)`. The producer writes
`pixels[x, y]`, and the consumer reads `image.fetch(ti.Vector([x + 2, y + 1]), 1)`.
Offsets and extents are in texels of the target mip. With no offset or extent
the command replaces one complete level. With just an offset it copies the
remaining rectangle. The source shape must match exactly. The default format
is `ti.Format.r32f`. For packed RGBA8 pass `fmt=ti.Format.rgba8` and use
four-component u8 vectors. Ordinary uploads still use `Texture.from_ndarray`.

For Vulkan use `VulkanBufferToImageRecording` with the same binding names and
`image_region=ti.hardware.image.VulkanImageRegion(mip_level=1, offset=(2, 1), extent=(3, 2))`.
Use a packed `(2, 3)` array written as `pixels[y, x]` for this x-fastest raw copy.
Vulkan records an ordered transfer between dispatches. The CUDA command uses
stream capture with fixed copy endpoints. In-place changes reuse the binding.
Changing the source or image requires a new binding and changing the region
requires a new recording. No transfer transposes or converts the pixels.
For CUDA's selected immutable binding frames, keep both copy endpoints
fixed for the lifetime of the shared executable. A change needs an independent
execution. The ordinary CUDA Graph can capture a new pair on rebind.

For AOT, bind the texture via `source_bindings={"image": image}` and supply
`resource_bindings={image: {f"pixels_{i}": f"seed{i}" for i in range(image.mip_levels)}}`.
The standalone Runtime initializes its own image once with `image/upload_mips`.
The replay body uses `image/update_region` on CUDA or `image/buffer_to_image`
on Vulkan. Neither a patch nor an entire level initializes a mip chain.
CUDA region updates use Runtime-owned sampled images. Imported textures
remain available for sampling.
Run `python -m taichi_forge.examples.graph.texture_mip_update` for the CUDA example.

On capable Vulkan runtimes, the default complete-recipe provider set also offers
immutable secondary-command frames for flat buffer/image Graphs. Sampled and
storage images retain their existing Program owners; arguments, descriptors and
commands are prepared at `Graph.bind()` publication. The recording closes its
image-layout cycle. Uploads, direct kernels or graphics use may require an entry
transition on the next execution, but unchanged replay does not scan image
bindings or reupload arguments. Graphics output can therefore feed the recorded
compute consumer without a host readback; the existing graphics/compute queue
bridge remains. This does not add graphics draws to the same secondary command.
2D texture composition includes full-chain sampling and fixed storage mip views.
Simultaneous sampled/storage aliasing of one image within one task, SNode bindings and texture AOT remain
outside this route. Ordinary Vulkan Graph execution is unchanged; selecting this
complete recipe trades retained commands/descriptors and device barriers for
lower host preparation cost, not guaranteed device acceleration.

### `ti.TextureCollection`: device-indexed sampled textures

A collection binds a fixed, nonempty tuple of managed sampled textures.
CUDA supports 2D members. Vulkan requires sampled-image nonuniform indexing.

```python
table = ti.TextureCollection((albedo_a, albedo_b, albedo_c))

@ti.kernel
def lookup(textures: ti.types.texture_collection(ndim=2, capacity=3),
           indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
           result: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in result:
        result[i] = textures[indices[i]].sample_lod(ti.Vector([0.5, 0.5]), 0.0).x

lookup(table, indices, result)
```

Use i32 or u32 indices in `0 <= index < capacity`. Threads may choose
different members in the same dispatch. CUDA returns a zero vector for
an invalid slot without reading a descriptor. Vulkan requires valid indices.
Members must be live textures from the same runtime, with equal dimensionality
and floating or normalized sampled formats. Each member keeps its own size,
mip count and sampler for `fetch`, `sample_lod` and 2D `sample_grad`.
The table is read-only. Upload all CUDA levels before sampling.

Capacity is a positive signed 32-bit specialization parameter. Vulkan also
applies its combined sampler/image descriptor limits across bindings. CUDA
allocates 32 bytes of device memory per slot, subject to available memory.
Run `python -m taichi_forge.examples.graph.texture_collection` on CUDA or
add `--vulkan`. A device kernel produces alternating IDs. The next kernel
mixes two samples at one UV after a single-texel update to one member.

Graph dispatch uses `ti.graph.Arg(ti.graph.ArgKind.TEXTURE_COLLECTION,
"textures", ndim=2, capacity=3)`. Uploading new contents preserves a collection;
replacing membership creates a new collection and requires explicit
`bindings.update(textures=new_table)`. Its `snapshot_id` identifies that local
resource instance, not a portable recipe or executable plan. Do not reuse the
collection after runtime reset. Vulkan JIT and explicit AOT kernel bindings through
managed `image/collection` resources are supported; AOT requires target capabilities
and GFX metadata v5, as described in the [AOT SDK](aot_sdk.en.md). Ordinary and
selected Vulkan whole-graph binding recipes reconstruct tables using explicit
member pixel inputs or public resources. CUDA supports bound JIT replay and
reconstructs the device table from the ordered `image/collection` bindings in
an exported execution plan. Archives contain no live texture handles.

For repeated complete graphs, the Vulkan immutable binding-frame recipe also
accepts collections. Selecting that recipe through complete-Graph search and
materializing it lets `graph.bind(...)` retain the descriptor table and member
leases; unchanged frames reuse secondary commands. Ordinary Graph execution
keeps its conservative resource path. A stable `GraphBindingSet` alone does not
mean this physical recipe was selected; inspect the materialization report.

### `ti.hardware.image.VulkanSpdPlan` (explicit single-pass downsampling)

```python
source = raster.color_texture  # Or a managed RGBA32F 2D Texture; use R32F output for R32F source.
levels = min(source.shape).bit_length() - 1
output = ti.Texture(ti.Format.rgba32f, tuple(n // 2 for n in source.shape),
                    mip_levels=levels)
with ti.hardware.image.VulkanSpdPlan(
    source, output, reduction="mean",
    source_path="/path/to/FidelityFX-SPD/ffx-spd",
    compiler_path="/path/to/glslangValidator",
) as plan:
    plan.run()  # Asynchronous; no readback or base-level copy.
    # builder.append_native(plan.record(source="color", output="pyramid"))
```

Install [standalone SPD v2.0](https://github.com/GPUOpen-Effects/FidelityFX-SPD/tree/v2.0)
and glslangValidator explicitly. Forge supplies its callbacks, cold JIT and
native adapter, not the vendor SDK/runtime or compiler. Statistics record the
actual source/compiler/shader hashes; no dependency is discovered or compiled
during passive capability reporting or replay.

Supported sources are 2D R32F, RGBA8 UNORM and RGBA32F. A separate output
stores the generated levels in R32F or RGBA32F with matching channel count.
With the default `boundary="crop"`, both source axes are 2..4096. Each level
halves with floor division and discards odd trailing rows and columns. The
maximum number of output levels is `floor(log2(min(width,height)))`.
`mean`, `min` and `max` reduce finite values componentwise in FP32.

For conservative extrema, use `boundary="clamp"` with `min` or `max`. Each
logical level halves with ceiling division until both axes reach one. Source
axes can be 1..4096 with at least one axis larger than one. Allocate the
physical mip chain using the plan's layout helper, for example for R32F depth:

```python
SPD = ti.hardware.image.VulkanSpdPlan
size, levels = SPD.output_layout(source.shape, boundary="clamp")
output = ti.Texture(ti.Format.r32f, size, mip_levels=levels)
with SPD(source, output, reduction="max", boundary="clamp",
         source_path=spd_dir, compiler_path=glslang) as plan:
    plan.run()
    logical_sizes = plan.level_shapes  # (width, height) per output LOD
```

The shader reads the original source and fills the power-of-two output by
repeating edge values. Consumers address the logical rectangle at each level.
For example, 2049×1537 has a 1025×769 first logical level stored in a
2048×1024 physical mip. Include this padding in the output memory budget.

Consumer LODs must account for the separate output: `output` level `k` is
the original image's level `k + 1`. Bind `source` separately when level zero is
needed; this plan does not write a subresource range of the original texture.
Reusing the plan requires the same source/output objects. In-place content
updates are supported; replacing either texture requires a new plan and Graph
binding, not just a different value for the existing recording's binding name.

For color mipmaps, provide linear-light values and choose the alpha convention
in the application. RGBA8 UNORM does not imply sRGB decoding. Include the output
texture bytes in memory comparisons: RGBA8 input produces RGBA32F output, so the
usual same-format pyramid storage ratio does not describe this conversion.
Compare against a multi-pass chain with identical formats, levels, edge and
alpha policies, including the actual mip consumer. Depth/Hi-Z consumers must
separately define forward/reverse-Z and conservative min/max semantics;
`reduction="mean"` is not a general depth-pyramid policy.

One dispatch writes every allocated output level. A four-byte counter is
initialized once on-device and reset by the shader; dependencies and image
layout transitions remain device commands. Workspace reporting excludes the
caller textures and opaque driver allocations. Close stops new plan calls;
pending commands retain resources and caller output textures remain usable.

`record()` provides an automatically admissible, fixed-binding root native
node. Whole-Graph binding-frame recipes can inline it with eligible kernels
and close the image-layout cycle at bind time. Ordinary root execution remains
available; the native-only path is not itself one enclosing replay. This adds
no automatic mip generation or structured control-region support. A fixed-image
SPD Graph can be exported for standalone or borrowed Vulkan AOT replay. The
package carries the shader and the selected boundary contract. Consumers can
replay it without the producer's shader compiler or SPD headers.

### `ti.hardware.graphics.VulkanGraphicsPipeline` (0.6.3)

This is the low-level, renderer-neutral Vulkan raster interface. The caller
provides SPIR-V shader binaries, exact vertex layouts, runtime-owned
`ti.ndarray` vertex/index buffers, and runtime-owned `ti.Texture` color/depth
attachments:

```python
with ti.hardware.graphics.VulkanGraphicsPipeline(
    vertex_spirv,
    fragment_spirv,
    vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 20),),
    vertex_attributes=(
        ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rg32f, 0),
        ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 8),
    ),
) as pipeline:
    pipeline.draw(
        color_target,
        {0: vertices},
        draw=ti.hardware.graphics.Draw(3),
    )
```

`record()` creates an automatically admissible root-Graph backend-command
node with exact read effects for vertex/index buffers and write effects for
attachments. Kernel work that produces geometry, graphics submission, and
later kernel reads are ordered without an implicit host wait. The API exposes
pipeline state and draw recording only: it has no camera, material, light,
scene, mesh ownership, shader compiler, presentation, or renderer policy.
It is Vulkan-only, is not callable from `@ti.kernel`, accepts precompiled
SPIR-V rather than adding a shader-toolchain dependency, and adds no official
wheel variant. Driver-owned pipeline and shader-module memory is reported as
opaque rather than estimated.

Fixed storage-buffer descriptor arrays use `ShaderBufferArrayBinding` and the
device's `bindless_buffer_capabilities()["max_fixed_count"]`; 0.7.0 removes the
former 64-element provider cap. This is a per-array ceiling, not a guarantee that
several such arrays fit together. Preparation checks the merged shader layout,
including shared binding type/count agreement and ordinary/update-after-bind
storage descriptor limits. Passes require at least one draw and have no fixed
software draw-count cap; individual commands retain their device and integer
range checks. AOT raster arrays use `pass_direct` v3; see the [SDK contract](aot_sdk.en.md).

AOT direct mesh/task exports use graphics `pipeline` v2 and `pass_direct` v4,
sharing the same preparation and recording core. Ordinary and selected complete
graphics-queue Graphs are covered. Classic `IndirectDraw` exports use
`pass_indirect` v1, including mixed direct/indirect passes and finite command/count
views. Mesh indirect and segmented/fork-join routes retain their existing
boundaries. See the [SDK contract](aot_sdk.en.md) for bindings and
device qualification.

On devices with indirect-count support, `IndirectDraw(..., count_offset=0)`
can bind `extent.state` from `ti.DeviceExtent` directly as the count buffer.
Vulkan reads the first nonnegative 32-bit count and leaves the sticky overflow
word intact. Command records use `u32`. The declared maximum draw count still
bounds execution in both live and exported Graphs.

Vertex/fragment storage writes require the corresponding Vulkan device feature;
Forge enables it when supported and rejects writable shader interfaces when it
is disabled. JIT/AOT share dependencies at pass boundaries, including surrounding
compute access to shader buffers and vertex/index inputs. Put dependent buffer
producer/consumer draws in separate passes: these boundaries do not establish
dependencies between draws inside one pass. Graphics shaders remain outside AD;
downstream numeric kernel gradients use the existing explicit bindings.

Shader inputs also accept `graphics.SpirvShader(code, stage, entry_point="main",
build=graphics.ShaderBuildInfo(...))`. Graphics requires `main` in the declared
vertex/fragment/task/mesh stage. `SpirvShader.from_file(path, stage=...)` reads a
precompiled module; it never invokes a compiler. Optional build facts include
target, compiler/version, ordered options, and a source SHA256. Unknown facts
remain `None`. `pipeline.shader_artifacts()` returns detached source facts.
Identical code and pipeline state retain the same execution identity even when
build labels differ; neither file paths nor allocations identify a program.

To build a fixed variant explicitly, use `variant = shader.specialize({0: 32,
1: True})`, where keys are the shader's scalar `SpecId` values. Accepted values
are Python bool, int, or finite float; the declaration supplies the type and
width. Unknown IDs and incompatible/out-of-range values raise an error. Bundled
SPIRV-Tools freezes the supplied values and remaining defaults into a new
immutable shader, folds supported constant expressions, and validates source
and result for Vulkan 1.3. This cold operation requires no GPU or external shader
compiler. Keep the original shader to create other variants: frozen IDs are no
longer adjustable in the result. Build provenance is retained; `to_dict()` also
records the immediate source hash and supplied values.

Pass the result to existing pipeline constructors. Reflection, local-size
checks, execution identity and AOT all consume its effective bytes, including
specialized descriptor-array lengths. AOT loads those bytes without repeating
specialization or carrying a separate value override. Ordinary construction and
replay never trigger this transform automatically. Dynamic per-frame data still
belongs in buffers/descriptors. Vulkan device features and resource limits are
checked separately; specialization does not prove shader access safety or that
two variants produce equivalent images.

`graphics.VulkanMeshPipeline(mesh_spirv, fragment_spirv, task_spirv=None, ...)`
uses optional `VK_EXT_mesh_shader` support, independently of Vulkan 1.3 core
support. Query `graphics.mesh_shader_capabilities()` before choosing this path.
`max_mesh_group_size_x/y/z` and `max_task_group_size_x/y/z` limit threads per
workgroup; `max_*_group_count_x/y/z` limit dispatched groups (`MeshDraw`). They
are different quantities. Pipeline creation checks known local sizes, invocation
products, and declared mesh output vertex/primitive counts against the device,
using the same path for JIT and AOT reconstruction. WorkgroupSize constants take
precedence over LocalSize/LocalSizeId. Literal 32-bit constants and specialization
defaults are checked; unresolved constant expressions, shared/payload/output
memory totals, and dynamic shader accesses still require shader validation.
This admission does not rewrite shaders or add draw/replay checks. It requires
no Vulkan core functionality newer than 1.3; mesh/task features remain optional.

For explicit local compilation, a source checkout provides
`scripts/compile_hardware_shader.py`. For example:

```text
python scripts/compile_hardware_shader.py --kind spirv --compiler /path/to/glslc --source shader.frag --output shader.spv --target vulkan1.2 --stage fragment --option=-O
```

The tool emits a binary and `.json` build record. It also accepts
`--kind optix-ptx --compiler /path/to/nvcc --target compute_75 --include /path/to/OptiX/include`
for caller-owned OptiX source (omit `--stage`). Select a compatible CUDA host
compiler via `--option=--compiler-bindir=/path/to/compiler` when necessary.
These tools/SDKs are caller-provided and are not added to the runtime wheel.
Compiler success, header inspection, and descriptor reflection do not prove
shader correctness, resource bounds, or driver compatibility. The caller owns
those contracts. Include dependencies are not hashed; the record is not a build cache.

For sampled images in caller-provided SPIR-V, add
`shader_image_bindings=(ti.hardware.graphics.ShaderImageBinding(set_index=0, binding=0),)`
to the pipeline and bind the corresponding scalar **combined image sampler**
in a pass draw:

```python
draw = pipeline.pass_draw(
    ti.hardware.graphics.Draw(3), vertex_buffers={0: "vertices"},
    shader_images={(0, 0): "source"},
)
recording = pipeline.record_pass((draw,), color="target")
builder = ti.graph.GraphBuilder()
builder.append_native(recording, admission="auto")
graph = builder.compile()
bindings = graph.bind(dict(vertices=vertices, source=source_texture,
                           target=color_target))
graph.run(bindings)
ti.sync()
graph.close()
```

The texture supplies its sampler; the SPIR-V image type and descriptor layout
must match the declarations. Buffer and image bindings cannot share a set/binding
pair. The source is a managed floating/normalized or depth texture and cannot alias
a pass attachment. A later pass may sample a completed depth attachment.
Storage-image writes and graphics descriptor arrays are not part of this interface. Kernel-produced textures,
the draw, and later kernel consumers are ordered without a host readback.

`Graph.bind()` prepares layout/range/descriptor metadata once. Updating data in
place reuses it; resource replacement needs an explicit binding update. Preparation
rejects missing/extra descriptor sets or bindings, mismatched types or array
counts, and buffer ranges that exceed the buffer or violate device usage,
alignment or range limits. Vertex/index draw bounds use the declared logical
view, excluding allocator padding; no index values are read back.
Pipeline and runtime lifetime checks still apply. Execution is a native **rerecord** action,
not an immutable draw-command replay promise; normal graphics/compute queue
bridges remain. Prepared host packets do not keep a closed pipeline executable
or extend its lifetime beyond `ti.reset()`.

#### Acceleration structures in graphics shaders

On a Vulkan device with ray-query support, a caller shader can read the same
managed `ti.hardware.ray.InstanceTLAS` used by compute queries. Declare
`shader_acceleration_structure_bindings=(graphics.ShaderAccelerationStructureBinding(0, 2),)`
when creating the pipeline, then pass
`shader_acceleration_structures={(0, 2): "scene"}` to `pipeline.pass_draw()`.
Include `scene=tlas` with the pass's image and buffer bindings. The SPIR-V must
declare a scalar acceleration-structure descriptor at that exact set/binding;
AS, buffer and image declarations cannot overlap. Raw handles, BLAS bindings
and AS descriptor arrays are not accepted.

Use `recording.prepare_graph_execute(bindings)` for repeated direct execution,
or append the recording to a Graph and bind it once. Device refits preserve the
binding; replacing a TLAS requires `bound.update(scene=replacement)`. The existing
ordered refit command remains a separate boundary unless the selected complete
recipe supports its composition. Closing a TLAS invalidates its prepared draws
and recorded Graphs; commands already submitted retain their native resources
until completion. No additional ray/hit staging buffers are required by this
graphics binding, and the application still owns its shader and shadow policy.
This uses the existing Vulkan runtime; no external ray library is needed.

#### Depth state and multiple color attachments

Pipeline construction accepts `depth_test`, `depth_write`, `depth_compare`,
`depth_bias_constant` and `depth_bias_slope`. Comparisons are `never`, `less`,
`equal`, `less_equal`, `greater`, `not_equal`, `greater_equal`, and `always`.
The existing default remains `greater_equal`, zero bias and reverse-Z clear
`0.0`. A conventional depth path can request `depth_compare="less"` and pass
`clear_depth=1.0` to `record_pass(...)`. Set the compare, clear, projection and
write policy consistently; equal-depth primitive selection need not match a
software renderer. Bias values are fixed pipeline state; bias clamp is not
exposed.

For MRT, fragment output locations must be consecutive from zero and match
the number and numeric type of the supplied targets:

```python
gfx = ti.hardware.graphics
# pipeline's fragment shader writes vec4 at location 0 and uint at location 1.
recording = pipeline.record_pass(
    (pipeline.pass_draw(gfx.Draw(3), vertex_buffers={0: "vertices"}),),
    colors=(
        gfx.ColorAttachment("hdr", clear_value=(0.0, 0.0, 0.0, 1.0)),
        gfx.ColorAttachment("object_id", clear_value=(0xFFFFFFFF, 0, 0, 0)),
    ),
    depth="depth", clear_depth=0.0,
)
# Bind hdr=RGBA32F, object_id=R32U and depth=D32F textures of equal size.
```

`colors=` replaces the legacy single `color=`/color-clear arguments. Each
`ColorAttachment` selects `load_op="clear"|"load"`, `store_op="store"`, and
four typed clear components. Integer targets require integers within the
format's range, without float conversion. Missing channels still use a
four-component clear tuple. Pipeline `color_targets=(ColorTarget(...), ...)`
optionally sets per-target `blending` and `write_mask` (RGBA bits 1/2/4/8;
default 15). Defaults are no blending and all channels writable. Integer
blending is rejected; differing target states require independent-blend
support. Use legacy `blending=` or `color_targets=`, not both.

Set RGB through `src_color_factor`, `dst_color_factor`, `color_op`, and alpha
through `src_alpha_factor`, `dst_alpha_factor`, `alpha_op`. Factors are `zero`,
`one`, `src_color`, `dst_color`, `src_alpha`, `dst_alpha`, and `one_minus_...`
for the last four. Operations are `add`, `subtract`, `reverse_subtract`, `min`,
and `max`; `min/max` ignore factors. Blend constants and dual-source blending
are not exposed. Defaults retain `src_alpha` / `one_minus_src_alpha` + `add`
for both RGB and alpha, not an implicit premultiplied-alpha convention.

```python
# The application's fragment RGB must already be premultiplied.
premultiplied = gfx.ColorTarget(
    blending=True, src_color_factor="one", dst_color_factor="one_minus_src_alpha",
    src_alpha_factor="one", dst_alpha_factor="one_minus_src_alpha",
)
# An independent accumulation target can use one/one. Integer IDs cannot blend.
```

To draw into a managed 2D color mip, first upload **every** level with
`image.from_ndarray(pixels, mip_level=i)`. Select the level explicitly, including
level 0 on a chain. Omitting it still requires a single level.

```python
pipeline.draw(image, buffers, draw=gfx.Draw(3), mip_level=1)
overlay = pipeline.record_pass(
    (draw,), colors=(gfx.ColorAttachment("image", mip_level=1, load_op="load"),)
)
```

`pipeline.record(..., mip_level=1)` also fixes the selection at recording time.
Clear, load, store and viewport use the selected level. A subsequent kernel can
fetch any level of the same texture. Other levels stay unchanged. Use distinct
live single-sample 2D textures with attachment usage and matching **selected**
extents. Each color can select a different level. Depth requires single-level
`depth32f`. Whole-image dependencies and exclusive ownership still apply.

Run `python -m taichi_forge.examples.graph.graphics_mip --archive preview.tcm`
for a 16×8 image with an 8×4 preview. Its AOT plan binds one input per level
(`pixels_0`, `pixels_1`, `pixels_2`) for `image/upload_mips` at initialization.
Use the matching Runtime for the new color field. The plan uses a private
texture in both ordinary execution and an explicit graphics domain.

Preparation checks the actual image/view, framebuffer and viewport device limits, and queries
format capabilities once per distinct format in the pass. Blending checks reuse
those results. Aliasing sampled inputs with attachments,
MSAA resolves, sparse output locations and array-layer attachment views are not
exposed. Limits are checked during preparation, not every draw. A prepared
MRT call returns its color textures as a tuple; single-color calls keep their
single-Texture result. Subsequent kernels can consume float targets through
`Texture.fetch`, and integer IDs through a matching typed `rw_texture.load`
(for example `fmt=ti.Format.r32u`). No readback or ID packing is necessary.
Include all attachment bytes and complete producer/draw/consumer costs when
comparing MRT with separate passes. MRT is not an automatic draw rewrite.

#### Shadow-depth path (Vulkan)

`record_pass(colors=(), depth="shadow", ...)` explicitly requests a pass without
color attachments. A depth binding is required. Its fragment SPIR-V must declare
no color outputs (an empty fragment `main` is sufficient); enable `depth_test`
and `depth_write` on the pipeline. This uses existing prepared/Graph execution,
without a dummy color image.

```python
shadow = ti.Texture(
    ti.Format.depth32f, (width, height),
    sampler=ti.hardware.sampling.SamplerConfig(
        compare_op="less_equal", min_filter="linear", mag_filter="linear",
        address_mode_u="clamp_to_edge", address_mode_v="clamp_to_edge",
    ),
)
write_shadow = depth_pipeline.record_pass(
    (depth_pipeline.pass_draw(gfx.Draw(vertex_count), vertex_buffers={0: "vertices"}),),
    colors=(), depth="shadow", clear_depth=1.0,
)
# Construct depth_pipeline with depth_compare="less". Append write_shadow to
# the Graph before a graphics/kernel consumer of shadow. No intermediate ti.sync().

@ti.kernel
def read_shadow(image: ti.types.texture(2), out: ti.types.ndarray()):
    out[0] = image.sample_compare(ti.Vector([0.5, 0.5]), 0.7)
```

`sample_compare(uv, reference)` returns one f32: it compares **reference against
stored depth** using `compare_op`, then filters comparison results. Explicit LOD
zero is used, subject to sampler LOD settings. Linear comparison filtering is
not a comparison against averaged depth. Currently this supports a single 2D
Vulkan `depth32f` texture, not CUDA or texture collections. Use `fetch(...).x`
for exact raw depth; do not use `sample_lod/sample_grad` with a comparison sampler.

A graphics consumer supplies matching SPIR-V (for example GLSL `sampler2DShadow`)
and binds the same texture through `ShaderImageBinding`. Ordinary depth sampling
uses `compare_op=None` and a regular sampler. Sampling comparison and raster
`depth_compare` are independent. Projection, reverse-Z, receiver bias, shadow-map
bounds and transparency rules belong to the application. Clamp-to-edge does not
automatically mark points outside the light projection as lit.

A depth-only prepared call returns its depth Texture. Fixed bindings can be
reused after in-place data changes; replacing a texture requires rebinding.
Later passes may read an earlier depth output, but attachment/input aliasing
within one pass remains unsupported. Device layout transitions and resource
lifetimes remain managed; multiple graphics passes are not promised to become
one submission.

### `ti.hardware.raster.RasterPass` (0.6.3)

A compatibility and qualification adapter over the existing GGUI renderer:

```python
with ti.hardware.raster.RasterPass((1280, 720)) as raster:
    raster.set_camera(camera).ambient_light((0.2, 0.2, 0.2))
    raster.mesh(vertices, indices=indices, normals=normals, two_sided=True)

    recording = raster.record()  # freezes draw topology and resource bindings
    recording.execute()          # graphics submission without host readback
    color = raster.color_texture # managed RGBA8; a kernel can sample it directly
    depth = raster.depth_texture # managed D32F; reverse-Z, clear value 0
    rgba = raster.color_numpy()  # separate explicit synchronous observation

    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="explicit")
    graph = builder.compile()     # explicit segmented root-Graph execution
```

`mesh_instance()`, `particles()`, `lines()`, `point_light()`, and `clear()` are
also available. A recording binds the same resource objects but rereads their
latest contents on replay. The Vulkan-only adapter uses built-in GGUI shaders
and Program-owned, single-level 2D RGBA8/D32F Texture targets. Optional
`color_target=` and `depth_target=` accept live matching textures with the
same resolution and runtime. Targets are fixed at construction; changing
attachments requires a new pass. There is no second resident hidden framebuffer.

The output textures can be bound before rendering and become valid after
execution. Subsequent Graph kernels or low-level graphics can consume them
without readback; references remain usable after `destroy()` until runtime
reset. Depth is reverse-Z with clear value **0**, not world-space distance.
Texture coordinates follow the regular Vulkan texture convention. Explicit
`color_numpy()` and `depth_numpy()` preserve the width-first host layout
and flip the y axis relative to raw Texture fetch. Each can be called once
per execution, in either order. Both read the same frame when called before
the next execution. No HDR, picking ID, or automatic mip generation
is implied. The memory report counts the two logical image allocations;
GGUI draw buffers, driver alignment, and pipeline bytes remain unknown.
This is a Python native executable and is not kernel-callable.
An explicit root `GraphBuilder.append_native(..., admission="explicit")`
records it as an opaque segmented node and preserves ordering and lifetime;
it does not fuse GGUI helper dispatches into the enclosing backend Graph.
Color/depth writes are declared in the recording's effects. `admission="auto"`,
structured Graph regions, and AOT still reject this segmented GGUI route;
managed outputs alone do not make its helper dispatches backend-capturable.
This API adds no dependency or wheel variant.

`record()` prepares persistent device VBO/index/transform staging and compiles
its packing helpers. Replay rereads in-place field/ndarray contents on device;
it does not route geometry through NumPy. Missing mesh normals are recomputed
on device with the existing equal-face-weight convention. The recording's
memory report additionally counts its prepared staging. Host NumPy geometry
is direct-execution only: upload it to device storage before recording a Graph.
Changing explicit execution bindings prepares a new staging set; retain a
recording with fixed bindings for repeat submission.

### `ti.hardware.ray` BLAS/TLAS and batch query (0.6.3)

`ti.hardware.ray.triangle_scene(vertices, indices, backend="auto")` selects the
existing native batch route on the active Vulkan/CUDA backend. It does not switch
devices or fall back to software. For factory ownership, user SPIR-V/PTX programs,
SBT, direct/Graph execution and complete examples, see
[native raster and ray programs](native_ray_programs.en.md).

The low-level Vulkan hardware ray-query API separates fixed-topology
triangle BLAS resources from a fixed-order instance TLAS:

```python
with ti.hardware.ray.TriangleBLAS(vertices, indices) as blas:
    instances = (
        ti.hardware.ray.RayInstance(blas, transform=transform_a, mask=0xFF),
        ti.hardware.ray.RayInstance(blas, transform=transform_b, custom_index=1),
    )
    with ti.hardware.ray.InstanceTLAS(instances) as tlas:
        tlas.trace(rays, hits)
        tlas.refit(updated_instances)  # same BLAS count and order

        builder = ti.graph.GraphBuilder()
        builder.append_native(tlas.record(ray_count), admission="auto")
        graph = builder.compile()
        graph.run({"rays": rays, "hits": hits})
```

`TriangleBLAS.record_build()`/`record_refit()` and
`InstanceTLAS.record_build()`/`record_refit()` are `root_ordered` native
actions. A `RayInstance` contains one BLAS reference, a finite row-major 3x4
transform, an 8-bit mask, and a 24-bit custom index. TLAS build/refit preserves
the number and order of referenced BLAS resources; BLAS refit is vertex-only
and preserves vertex count and index topology. Batch query reads the TLAS and
writes caller-owned hits without host readback.

`RayInstance(..., sbt_record_offset=0)` optionally sets a 24-bit offset in hit
records, not bytes or custom IDs. `tlas.sbt_record_offsets` exposes the immutable
mapping. Both host and device refits preserve it; create another TLAS to change
the mapping. Inline and batch queries ignore these offsets. All-zero mappings
retain the existing behavior. Independent BLAS/TLAS construction requires
acceleration structures and buffer device addresses; batch/inline queries still
require ray-query support, independently of RT-pipeline support.

For fixed topology with **device-produced transforms**, use
`tlas.refit_transforms(transforms)` or `tlas.record_refit_transforms()`:

```python
# transforms: compact f32 scalar (N, 3, 4)/(N, 12), or AOS matrix-3x4 (N,).
builder = ti.graph.GraphBuilder()
builder.append_native(tlas.record_refit_transforms(), admission="auto")
builder.append_native(tlas.record_typed(ray_count), admission="auto")
graph = builder.compile()
bindings = graph.bind(dict(transforms=transforms, rays=rays,
                           hits=hits, hit_indices=hit_indices))
graph.run(bindings)
```

The transform producer must supply finite row-major matrices with an invertible
upper 3x3. Forge does not read them back to validate values. Ndarrays and compact
dense field/views are supported; changing the count/layout requires a new binding.
The GPU updates transforms in the retained instance buffer, then refits the TLAS;
mask, custom index, BLAS order and topology remain unchanged. To change those
metadata, use the existing host `RayInstance` route. The recording reuses existing
instance/scratch allocations, adds a packing dispatch, and is runtime-ordered
native rerecording, not immutable Graph replay. Keep the TLAS and input owners
alive; closing the TLAS, destroying an input tree or resetting the runtime makes
its prepared execution unavailable. OptiX is a separate provider and does not
inherit this Vulkan API.

`TriangleScene` remains the single identity-instance compatibility wrapper:

```python
with ti.hardware.ray.TriangleScene(vertices, indices) as scene:
    scene.trace(rays, hits)

    # Vertex-only BLAS update; count and index topology stay fixed.
    scene.refit(updated_vertices)

    recording = scene.record(ray_count)
    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="auto")
    graph = builder.compile()
    graph.run({"rays": rays, "hits": hits})

    refit = scene.record_refit(vertices="positions")
    builder = ti.graph.GraphBuilder()
    builder.append_native(refit, admission="auto")
    builder.compile().run({"positions": updated_vertices})
```

Vertices are f32 and indices are i32, using scalar `(N, 3)` or AOS vector-3
layout. Rays are f32 `(N, 8)` values
`[ox, oy, oz, tmin, dx, dy, dz, tmax]`; hits are f32 `(N, 4)` values
`[t, primitive_id, instance_custom_index, hit_flag]`, with misses encoded as
`[-1, -1, -1, 0]`. Input indices must be nonnegative and in range; the provider
does not read them back to validate mesh topology.

For integer IDs and triangle barycentrics, both `TriangleScene` and `InstanceTLAS`
provide `trace_typed(rays, hits, hit_indices)` and `record_typed(ray_count)`.
The caller supplies non-overlapping device ranges: f32 `hits` `(N, 4)` contains
`[t, u, v, 0]`, and i32/u32 `hit_indices` `(N, 4)` contains
`[primitive_index, instance_index, instance_custom_index, hit_flag]`.
AOS vector-4 arrays are also accepted. `instance_index` is the zero-based TLAS
ordinal, not the caller's custom index; the single-instance wrapper uses zero
for both. Triangle vertex weights are `[1-u-v, u, v]`; `t` is a ray parameter,
not a metric distance unless the direction is normalized. Misses write
`[-1, 0, 0, 0]` and `[-1, -1, -1, 0]` respectively.
Use u32 for the full unsigned index range (absent indices are `UINT32_MAX`);
i32 interprets the same bits as signed integers.
Typed output is written directly by the ray shader. It uses 16 additional
caller-owned bytes per ray and no intermediate conversion buffer.
Append `scene.record_typed(count)` as a root native Graph node and bind
`rays`, `hits`, and `hit_indices`; subsequent kernels can consume both outputs.
This remains runtime-ordered native rerecording, not Vulkan command-buffer
replay. Legacy `trace` / `record` retain their float4 output contract.
Query inputs and outputs also accept canonical dense fields and compact
program-owned `ndarray_view` subranges, including disjoint regions of one
SNodeTree. Shape/dtype contracts are unchanged; there is no implicit packing.
Only 4-byte data alignment is required: descriptor offsets are aligned during
preparation and a subrange shader addresses the remaining offset. Unaligned
output uses 2 KiB (4 KiB typed) of workgroup memory to coalesce writes, not an extra
global conversion buffer. Tree destruction invalidates prepared query bindings.
Geometry construction, BLAS build/refit, and `TriangleScene.refit` accept the same
compact storage kinds with f32 vertices and i32 indices in scalar `(N, 3)` or
packed vector-3 `(N,)` layout. Subranges retain their byte offsets. Geometry is
copied device-to-device into the provider's retained build buffers; field inputs
do not require an intermediate ndarray or host readback. Fixed shape/counts are
qualified when preparing the native packet, not rescanned on bound execution.
`TriangleScene.refit` refreshes both its BLAS and one-instance TLAS bounds.
With independent owners, record BLAS build/refit followed by TLAS build/refit
before querying displaced geometry; Forge does not discover external TLAS users.
`graph.bind(...)` prepares immutable native packets without tracing rays or
building acceleration structures.
Reusing that binding does not revalidate shapes, dtypes, or non-aliasing;
`binding.update(...)` prepares a replacement. Provider close/reset and in-flight
resource retention remain enforced by the native owner.

The provider requires Vulkan 1.2 plus buffer-device-address,
`VK_KHR_acceleration_structure`, and `VK_KHR_ray_query`. Its SPIR-V shader is
embedded at build time, so it adds no Vulkan SDK runtime dependency and no
official wheel variant. These batch methods are not callable inside
`@ti.kernel`; inline queries instead use `ti.ray_query` with `InstanceTLAS`.
Neither route replaces ordinary kernels or collision detection automatically.
Topology-changing updates and procedural geometry remain outside this contract.

Inline query kernels may declare `scene: ti.types.acceleration_structure()` and
receive `InstanceTLAS` through a JIT Graph slot:

```python
scene_arg = ti.graph.Arg(ti.graph.ArgKind.ACCELERATION_STRUCTURE, "scene")
# Match scene_arg to the kernel's acceleration-structure argument in dispatch().
# Bind the actual InstanceTLAS under "scene", alongside the other runtime slots.
```

The existing `GraphBindingFrameRecipeProvider` can produce an immutable Vulkan
secondary-command recipe for flat kernel Graphs containing these bindings.
`Graph.bind()` prepares descriptors once and retains the actual TLAS, referenced
BLAS, and backing resources until frame/command retirement. Explicitly closing
the bound AS retires dependent frames: already submitted work keeps its resources
until completion, but further replay and new preparation are rejected. Close
Graphs before their AS owners when possible. Runtime reset retires all frames.
Refit/build changes to the same
resource are visible without rebinding, through the existing ordered AS command
and device barriers. AS builds are not embedded in the read-only frame; topology
changes require a new resource and binding. No Python AS descriptor checks or
host readback are added to immutable replay. Ordinary Graph execution is still
available and does not implicitly switch to the recipe. AOT export rejects AS
arguments instead of serializing process-local handles. The typed hit fields
remain integer indices and f32 distances/barycentrics, not float-packed IDs.

#### Vulkan inline candidate filtering

`scene.trace_closest_filtered(origin, direction, accept, args=(), t_min=0.0,
t_max=1e30, cull_mask=0xff, respect_opacity=False)` returns the closest **accepted** triangle hit.
`trace_any_filtered(...)` returns the first accepted hit for occlusion, not
necessarily the closest. These methods run inside `@ti.kernel`; they do not
change the batch `record_typed` or opaque `trace_closest` methods.

The predicate is an inlined `@ti.func`, not a Python callback or `@ti.real_func`.
For example, with one shared BLAS and three f32-vector2 UVs per primitive:

```python
@ti.func
def accept_alpha(candidate: ti.template(), uvs: ti.template(), alpha: ti.template()):
    base = 3 * ti.cast(candidate.primitive_index, ti.i32)
    u, v = candidate.barycentric_u, candidate.barycentric_v
    uv = (1.0 - u - v) * uvs[base] + u * uvs[base + 1] + v * uvs[base + 2]
    return alpha.sample_lod(uv, 0.0).x >= 0.5

# Inside a kernel with acceleration_structure, UV-array and Texture arguments:
# hit = scene.trace_closest_filtered(origin, direction, accept_alpha,
#                                    args=(uvs, alpha))
# Use hit.hit before consuming hit.t or integer index fields.
```

The candidate exposes `primitive_index`, `instance_id` (TLAS ordinal),
`instance_custom_index`, `geometry_index`, `t`, barycentrics and `front_face`.
For distinct meshes, use these fields to select the application's UV/material
region. Resource reads and private local computation are allowed; external or
shared writes, random state, synchronization and nested queries are rejected
at compilation. Candidates/query state cannot escape the predicate scope.
Traversal order is unspecified: rejecting a candidate continues traversal,
and accepting one does not assume it is nearest.

Bind AS, UV/material arrays and textures through normal Graph arguments.
In-place device updates are visible under normal ordering; replacement needs
explicit rebinding. By default, without micromaps, filtered queries expose every triangle to the predicate,
including triangles declared opaque in the AS. They may therefore cost more
than the unchanged opaque fast path even when every hit is accepted. This is
alpha-mask/occlusion support, not multi-layer transparency or an automatic
material system. OptiX uses a separate bounded mask API described in the
[external provider guide](external_hardware_providers.en.md#optix-alpha-mask-queries).

#### Vulkan opacity declarations and baked micromaps

Use `respect_opacity=True` on either filtered query to accept hardware-classified
opaque hits without running the predicate. For non-OMM geometry, create an opaque
`TriangleBLAS(vertices, indices)` for fully opaque surfaces, or use `opaque=False`
for surfaces whose candidates must run the predicate. These declarations are fixed
at BLAS creation; refit only changes positions. Ordinary unfiltered queries are
not an alpha-filtering replacement.

For a baked opacity micromap (OMM), initialize Vulkan and check
`ti.hardware.ray.is_opacity_micromap_available()`. This requires the active device
to enable `VK_EXT_opacity_micromap` and its dependencies; ordinary ray-query support
alone is insufficient. No external baker is loaded by this check.

```python
# baked_data, descriptors and optional triangle_indices come from the application
# or an external baker. This is host baked-data import, not a borrowed GPU handle.
asset = ti.hardware.ray.VulkanOpacityMicromap(
    baked_data, descriptors, triangle_indices
)
blas = ti.hardware.ray.TriangleBLAS(vertices, indices, opacity_micromap=asset)
scene = ti.hardware.ray.InstanceTLAS([ti.hardware.ray.RayInstance(blas)])

# Inside a kernel, use the existing inlined alpha predicate only for unknown cells:
# hit = scene.trace_closest_filtered(origin, direction, accept_alpha,
#     args=(uvs, alpha), respect_opacity=True)
# ... bind/execute Graph, consume results, then close Graph, scene and BLAS.
```

Inputs use the [native Vulkan micromap encoding](https://docs.vulkan.org/refpages/latest/refpages/source/VkMicromapBuildInfoEXT.html):
`data` is a bytes-like bitstream in Vulkan microtriangle order; descriptors are
`(byte_offset, subdivision_level, format)` triples or packed little-endian
`u32/u16/u16` bytes. Format `1` is two-state and `2` four-state. An omitted
`triangle_indices` means one micromap per geometry triangle; otherwise supply
signed int32 indices, optionally reusing entries. Native indices `-1`, `-2`,
`-3`, `-4` denote uniform transparent, opaque, unknown-transparent and
unknown-opaque triangles. An all-predefined mapping can use empty data/descriptors.
Forge copies host inputs once and owns the built device resources in the BLAS.

With `respect_opacity=True`, transparent cells miss, opaque cells are accepted
without the predicate, and unknown cells call it. The same query respects ordinary
opaque geometry in the TLAS: declare unbaked alpha geometry `opaque=False`.
`respect_opacity=False` forces remaining candidates through the predicate; it does
**not** disable OMM or restore already-transparent cells. Four-state unknowns are
not implicitly forced into two-state classification. `opaque=True` and an OMM
are incompatible.

The caller/baker owns agreement with topology, UVs, alpha values, sampling rules
and cutoff. Position-only BLAS/TLAS refit can reuse the OMM. Changed classification
requires a new BLAS/TLAS and new bindings; do not reuse a stale OMM after editing
its alpha texture. Import validates formats and bounds, not classification accuracy.
Closing the original BLAS does not discard geometry retained by an existing TLAS.
Closing that TLAS or resetting the runtime invalidates its old Graph bindings.
Reports separate resident OMM storage/indices from released import
scratch; driver-private VRAM remains unknown.

The wheel adds Forge's driver-backed import code, not a baker, vendor runtime or
Vulkan SDK dependency. The application supplies baked data and any external baker.
Build cost and extra memory must be amortized; unknown-heavy maps can lose performance.
Measure the complete rendering/query-consumer window rather than assuming a speedup.

### Symmetric eigensystems and modal projection

Solve A Q = Q Λ or K Q = M Q Λ for small real dense matrices. The complete
column basis includes zero modes. Eigenvalues are signed and sorted in ascending
order. The generalized call below overwrites the standard result. GraphBuilder
offers the same methods.

```python
modes = values, q, dual, eig_status
ti.linalg.device_eigh(a, *modes)  # M = I
ti.linalg.device_cholesky_factor(m, L, metric_status)
ti.linalg.device_eigh(k, *modes, metric_factor=L, metric_status=metric_status)
ti.linalg.device_modal_project(*modes, x, y, status, lower=1.5)
```

- Use disjoint compact scalar ndarrays. All square matrices including L, Q and
  dual have shape (N,N), values has shape (N,), and X and Y have shape (N,R).
  Add a common leading batch dimension P if needed. Use positive dimensions and
  at most 2³¹−1 bytes per array. Each i32 status has shape (1,) or (P,) in a batch.
  Use one precision, f32 or f64, on CPU, CUDA or Vulkan. Vulkan doubles need
  shaderFloat64 and shaderInt64, including both capabilities at export.
  No autodiff. Keep bindings alive and free of concurrent writes until completion.
- Only the lower triangles of A, K and M define the symmetric inputs. K may be
  indefinite or singular. Factor the positive definite M = L Lᵀ whenever it changes.
  Reuse L and its status for new K. Two triangular solves form C = L⁻¹ K L⁻ᵀ.
  For its orthogonal eigenbasis U, solve Lᵀ Q = U and return dual = M Q = L U.
  For a standard problem C = A and dual = Q.
- One work item runs cyclic Jacobi per system for up to `max_sweeps` passes
  (positive i32, default 32). Rotate entries larger in magnitude than twice
  machine epsilon times the initial maximum absolute entry of C. Stop after a
  rotation-free sweep. Any off-diagonal still above threshold after the last
  pass fails convergence. Also require entrywise error in Qᵀ dual against
  identity at most min(0.01, 64Nε). The 2N²+N output scalars include dual as
  scratch. A retained metric factor takes N² more. Projection writes directly to Y.
- For new X read just the four matched mode outputs and X. Return Y = Qᵣ dualᵣᵀ X
  for eigenvalues in `[lower, upper)`. Each optional bound defaults to None
  (unbounded). Use zero or a finite normal value with lower strictly below upper
  after rounding. Bounds and sweep limit are fixed in their respective plans.
  Place bounds in spectral gaps. Compare subspaces for repeated eigenvalues,
  allowing arbitrary signs and rotations.
- Check all relevant statuses per system for zero before consumption. Eigensystem
  errors clear values and both bases. Codes are 1 for nonconvergence, −1 for
  numerical failure and −2 for unusable metric. Projection errors clear Y, with
  −1 for numerical failure or −2 for unusable modes. Checks cannot establish
  provenance of supplied factors, modes and statuses. Ill-conditioned metrics
  and extreme scales can lose accuracy or overflow. Subnormal arithmetic and
  resolution of tiny spectral gaps are not guaranteed.

The [example](../../python/taichi_forge/examples/graph/device_eigh.py) combines
metric factorization, modes and projection in `refresh`. Use `stiffness` for the
last two and `project` for just the last. Export all three with
`python -m taichi_forge.examples.graph.device_eigh --arch cpu --archive eigh.tcm`
or replace `--archive eigh.tcm` with `--eager` to run ordinary calls.

### Batched SVD and minimum-norm least squares

Factor small real dense matrices of any aspect ratio as A = U diag(s) Vᵀ on CPU,
CUDA and capable Vulkan devices. GraphBuilder exposes the same two operations.

```python
svd = u, s, v, factor_status
ti.linalg.device_svd_factor(a, *svd)
ti.linalg.device_svd_solve(*svd, b, x, rank, status)
# Reuse the same read-only factors with a different cutoff.
ti.linalg.device_svd_solve(*svd, b, x, rank, status, rcond=1e-3)
```

Let K = min(M,N) and L = max(M,N). Use A (M,N), U (M,K), s (K,), V (N,K),
B (M,R) and X (N,R). Use R = 1 for a single column. Prepend a common P for batches.
The two status arrays and rank are i32 of shape (1,) or (P,). Use f32 throughout
or f64 throughout. Vulkan f64 requires both Float64 and Int64, including at export.
Dimensions must be positive. Each array is limited to 2³¹−1 bytes. Use disjoint
compact scalar ndarrays, kept alive and externally unchanged in flight.
Both A and B are preserved. Refactor after changing A.

One-sided Jacobi rotates the columns of A or Aᵀ without forming normal equations.
Singular values are nonnegative and sorted in descending order. Corresponding
positive directions are orthonormal columns of U and V. Both columns are zero
for a zero singular value, with no null-space completion. Signs and bases within
repeated subspaces may vary. A pair rotates if the absolute normalized inner
product exceeds min(0.001, 2Lε), where ε is machine epsilon. Stop after a sweep
without rotations or at the positive signed i32 limit `max_sweeps` (default 32).
Both sets of directions must pass a final orthogonality check. Each system uses
one device work item. Factorization uses the (M+N+1)K floating output elements
as scratch. Solves accumulate directly into X without extra workspace arrays.

Rank counts sⱼ > rcond × s₀. The keyword `rcond` defaults to min(1, Lε).
Supply a real in [0,1], at least the smallest positive normal of the working
dtype if nonzero. Each keyword is fixed in its respective plan. Solves accumulate
Vᵣ Σᵣ⁻¹ Uᵣᵀ B directly without damping or an explicit pseudoinverse. Discarding
positive singular values solves the truncated model. Zero matrices succeed with
zero rank and solution. During a rotation, a smaller column reduced to at most
ε times its previous norm is treated as cancellation. Very large dynamic ranges
can still lose small components or overflow. Subnormal singular values are unsupported.

Check both statuses per system before consuming X or its fit. Factor status is
0 for success, 1 for failed orthogonality and −1 for numerical failure. Failure
clears the factors. Solve status is 0 for success, −1 for numerical failure and
−2 for unusable factors. Failure clears X and sets rank to −1. Solves check
spectrum and directions. The caller must keep outputs of one factorization together.

The [example](../../python/taichi_forge/examples/graph/device_svd.py) exports
`refresh` (factor, solve, compute AX) and `solve` (replace B only).
Run `python -m taichi_forge.examples.graph.device_svd --arch cpu --archive svd.tcm`
or replace `--archive svd.tcm` with `--eager` for ordinary calls.

### Batched QR and undamped least squares

For a real full-column-rank matrix A (M ≥ N), minimize ‖AX − B‖²_F using compact Householder QR.
On CPU, CUDA or capable Vulkan devices use the calls below or the same methods on GraphBuilder.

```python
qr = factor, tau, factor_status
ti.linalg.device_qr_factor(a, *qr)
ti.linalg.device_qr_solve(*qr, b, x, work, status)
ti.linalg.device_qr_apply(*qr, b, qt_b, qt_status, transpose=True)
ti.linalg.device_qr_apply(*qr, qt_b, restored, q_status)
```

Use disjoint compact scalar ndarrays. The table shows one system. For a batch prepend the same
dimension P to each non-status shape and use length P for each status. Dimensions must be positive.
Each array is limited to 2³¹−1 bytes. Use f32 or f64 throughout. Vulkan f64 requires Float64 and
Int64 including both declarations at AOT export.

| Arrays | Shape | Role |
| --- | --- | --- |
| `a`, `factor` | (M,N) | Original matrix and separate factor output |
| `tau` | (N,) | Reflector coefficients |
| `b`, `qt_b`, `restored`, `work` | (M,R) | RHS, transform outputs and solve workspace. Use R = 1 for a single column |
| `x` | (N,R) | Least-squares solution |
| Each status | (1,) | i32, check per system |

A = Q [R; 0]. Store R on and above the diagonal. Column k stores the tail of vₖ below the diagonal,
with k leading zeros and an implicit one at index k (zero-based). Hₖ = I − τₖvₖvₖᵀ.
A zero tail uses τₖ = 0. Q = H₀ … H_{N−1}. Apply Qᵀ on the left starting at column zero and Q in
reverse order. Solve applies Qᵀ to B and back-substitutes with the first N rows. This preserves
A and B without forming a full Q, normal equations or an inverse. Keep factor, coefficients and
factor status together. Refactor whenever A changes. Keep resources live and unchanged externally
until completion.

Status 0 means success and −1 indicates numerical failure. A positive factor status gives the first
deficient column (one-based). The test is |Rₖₖ| ≤ min(0.5, M ε) max(i ≤ k) |Rᵢₖ| with machine epsilon ε.
Solve and apply return −2 for failed or unusable factors. Checks cover finite values, diagonals and
consistency of reflector tails and coefficients. The caller owns the correspondence to A.
Failure clears that operation's floating outputs for the affected system. A bad RHS leaves the
factors intact. Use chained outputs only when all relevant statuses succeed. Unpivoted QR does
not reliably reveal arbitrary rank loss or ensure accuracy on ill-conditioned inputs. Subnormal
diagonals are unsupported. Extreme dynamic range can still lose small components.

One worker handles each small system. Factorization costs O(MN²). Application and solve cost
O(MNR). Solve needs MR extra floats and apply needs no workspace. The [example](../../python/taichi_forge/examples/graph/device_qr.py)
factors, solves and computes AX in `refresh`, changes only the RHS in `solve` and checks a round
trip in `transform`. Run `python -m taichi_forge.examples.graph.device_qr --arch cpu --archive qr.tcm`
to export the three plans. Replace `--archive qr.tcm` with `--eager` for ordinary calls.

### Batched LU factorization and transposed solves

On CPU, CUDA or capable Vulkan devices, factor a real nonsingular square matrix with partial row
pivoting. Reuse the same factors for AX = B and AᵀY = C. Use disjoint compact scalar ndarrays.

```python
lu = factor, perm, factor_status
ti.linalg.device_lu_factor(a, *lu)
ti.linalg.device_lu_solve(*lu, b, x, status)
ti.linalg.device_lu_solve(*lu, c, y, t_status, transpose=True)
```

- Use (N,N) or (P,N,N) for `a` and `factor`, (N,) or (P,N) for i32 `perm`, and (N,R) or
  (P,N,R) for each RHS and its solution. A single RHS and its output can also use (N,) or (P,N). Status arrays are i32
  of length P (one for a single system). Dimensions must be positive. Each array is limited to
  2³¹−1 bytes. Use f32 or f64 throughout. Vulkan f64 requires Float64 and Int64, including
  both capability declarations at AOT export.
- The input matrix stays intact. In each column choose the largest remaining absolute value,
  breaking ties by the first current row. Each zero-based `perm[i]` gives the original row now at i.
  Gathering A in this order gives PA = LU. Store L below the diagonal with implicit unit diagonal,
  and U on and above the diagonal.
- Check status per system. Factorization returns 0 on success, a positive one-based step for the
  first zero pivot or −1 on numerical failure. Failure zeros the factor and fills the permutation
  with −1. Solve returns 0 on success, −2 for failed or invalid factors or permutation, and −1
  for invalid RHS or arithmetic failure. Failure clears all output columns of that solve for that
  system. The factors remain available for another solve.
- There is no regularization or absolute cutoff. Nonfinite values, detected flushing of nonzero
  inputs and subnormal pivots are unsupported. Tiny intermediates can still underflow. Success
  does not guarantee accuracy on ill-conditioned inputs. For external factors the solver checks
  values, U diagonal and permutation range and uniqueness. Keep the factors, permutation and
  status together and refactor explicitly whenever A changes.

GraphBuilder supports the same methods. Keep resources live and unchanged externally until completion.
A solve-only plan can read the same factor, permutation and factor status while the RHS changes.
The [example](../../python/taichi_forge/examples/graph/device_lu.py) computes XᵀY in the first
submission. Use this product only when both solves succeed. Run
`python -m taichi_forge.examples.graph.device_lu --arch cpu --archive lu.tcm` to export
`refresh` and `solve`. Replace `--archive lu.tcm` with `--eager` for ordinary calls.

One device worker handles each system. This targets batches of small matrices. Each factor takes
N² floats and N permutation indices. Factorization costs O(N³), substitution including validation
costs O(N²R). Substitution uses the output as workspace.

### Batched Cholesky factorization and multiple right-hand sides

On CPU, CUDA or capable Vulkan devices, `ti.linalg.device_cholesky_factor(a, factor, factor_status)`
reads the lower triangle of a symmetric positive definite A and writes L such that A = LLᵀ.
It clears the upper triangle of L. `ti.linalg.device_cholesky_solve(factor, factor_status, rhs, out, status)`
solves LY = B and then LᵀX = Y, writing X to `out`. Neither operation forms an inverse,
checks symmetry or adds regularization.

```python
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, l = (ti.ndarray(ti.f64, (3, 3)) for _ in range(2))
b, x = (ti.ndarray(ti.f64, (3, 2)) for _ in range(2))
fs, status = (ti.ndarray(ti.i32, (1,)) for _ in range(2))
a.fill(0)
for i in range(3):
    a[i, i] = 4
ti.linalg.device_cholesky_factor(a, l, fs)
for value in (8, 12):
    b.fill(value)
    ti.linalg.device_cholesky_solve(l, fs, b, x, status)
    ti.sync()
    assert status[0] == 0 and abs(x[0, 0] - value / 4) < 1e-12
```

| Storage | Single system | Independent batch |
| --- | --- | --- |
| A and L | (N,N) | (P,N,N) |
| B and X (same shape) | (N,) or (N,R) | (P,N) or (P,N,R) |
| Two distinct i32 status arrays | (1,) | (P,) |

Use positive dimensions and one column per right-hand side. A single vector may retain R=1.
Use separate compact scalar ndarrays for every argument. Choose one dtype, f32 or f64,
for all matrices, right-hand sides, results and arithmetic. Vulkan f64 requires both
`shaderFloat64` and `shaderInt64`. Each array must fit in 2³¹−1 bytes and within device limits.
One worker processes a system sequentially. Work is O(PN³) for factorization and O(PN²R)
for substitution. The forward pass uses X as scratch. No extra workspace is required.
Use small systems as large orders or many columns can exceed device execution time limits.
Automatic differentiation is unsupported.

- Check each system separately. Zero means success. Each computed pivot must be positive,
  finite and normal. A nonpositive or subnormal pivot gives the first failing one-based
  index. A nonfinite value gives −1. A failed system gets an all-zero L.
- The solve reads L, factor status and B. A nonzero factor status, a nonfinite lower triangle
  or a diagonal entry that is not positive, finite and normal gives −2. A nonfinite RHS
  or solve result gives −1. Failure in any column clears all of X for that system only.
- Use well-scaled, well-conditioned systems with representable intermediates. Avoid reliance
  on subnormal arithmetic. Rounding may change a marginal pivot decision. Check the residual
  when accuracy matters. Success does not certify conditioning.

The matching `GraphBuilder` methods take the same arguments. L and factor status belong together
and describe A as read at the last factorization. Preserve both to change B and run only the solve.
Changes to A require explicit refactorization. Structural checks cannot detect stale but plausible factors.
Keep arrays alive through completion, wait between dependent submissions and name the arrays used
by each exported plan in `source_bindings`.

Run `python -m taichi_forge.examples.graph.device_cholesky --arch cpu --archive fit.tcm`.
The example supplies a shift of 0.5 in the weights and assembles two JWJᵀ + 0.5I systems on device.
The `refresh` plan assembles, factors and solves. The `solve` plan binds just L, factor status, B, X
and solve status. Both use the same device factors. Export separately for each backend.
Use `--eager` in place of the archive option for direct calls.

### Portable dense matrix products

`ti.linalg.device_matmul(a, b, out, *, transpose_a=False, transpose_b=False, alpha=1.0, beta=0.0)`
and `GraphBuilder.device_matmul` compute D ← α op(A) op(B) + β D, where D is `out`.
Each boolean flag swaps the final two indices of its input. After these choices use (M,K) and (K,N)
matrices. Two 2D inputs produce (M,N). If either input has a batch dimension, the output is (P,M,N)
and every 3D input must have exactly P batches. A 2D input is shared. A 3D input of leading size
one represents exactly one batch.

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_matmul as gram

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a = gram.buffers(ti.f64)
a["j"].fill(1)
a["weight"].fill(1)
a["out"].fill(2)
ti.linalg.device_matmul(a["j"], a["weight"], a["tmp"])
ti.linalg.device_matmul(a["tmp"], a["j"], a["out"], transpose_b=True, beta=0.5)
ti.sync()
assert a["out"][0, 0, 0] == 26
```

Two 3×5 matrices J share one 5×5 weight W. The intermediate T = JW and output D have shapes
(2,3,5) and (2,3,3). Run `python -m taichi_forge.examples.graph.device_matmul --arch cpu --archive gram.tcm`
to export plan `gram` and run two frames with a non-diagonal weight matrix. Export separately for
`cuda` or `vulkan`. Replace the archive option with `--eager` for direct calls. Add `--dtype f32`
for single precision.

* Use compact real scalar ndarrays with positive extents and at most 2³¹−1 bytes per array.
  Both inputs may reference one read-only array. The output must be separate from both inputs.
  The operator needs no external scratch. Output cells run in parallel with O(PMNK) total work.
* CPU, CUDA and Vulkan use one dtype (f32 or f64) for inputs, coefficients, dot accumulation and
  output. Vulkan f64 requires shaderFloat64 and shaderInt64. Coefficients are fixed at preparation
  and must be zero or round to finite normal values in the array dtype. Zero beta ignores the old
  output even if it contains NaNs. Otherwise each cell incorporates its prior value once.
  Supply finite operands and representable intermediates. There is no per-frame scan. A backend
  may fuse multiply-adds. Error depends on scale, dot length and cancellation. Use `fast_math=False`
  for double precision checks.
* Graphs fix shapes, precision, transpose flags and coefficients. Contents may change between
  submissions. Name every array, including intermediates, in AOT `source_bindings`. Keep arrays
  alive through completion. Order submissions using the same output and wait before host updates
  or reads. Automatic differentiation is unavailable. `ti.hardware.linalg.gemm_f32` and
  `ti.linalg.record_matmul` keep their vendor-specific contracts.

### Batched 1D FFT and circular filtering

`ti.linalg.device_fft(src, dst, workspace, *, transform="c2c", direction=None, output_scale=1.0, spatial_rank=..., auxiliary=None, axes=None)`
and `ti.graph.GraphBuilder.device_fft` take the same arguments. They run a
portable FFT on the current CPU, CUDA or Vulkan device without requiring cuFFT
or VkFFT. The existing `record_fft`, `CufftPlan1D` and `VulkanFftPlan` APIs keep
their own contracts and provider selection.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
samples = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0], np.float32)
n = len(samples)
x, y = (ti.ndarray(ti.f32, n) for _ in range(2))
bins = ti.ndarray(ti.f32, (n // 2 + 1, 2))
work = ti.ndarray(ti.f32, (n, 2))
x.from_numpy(samples)
ti.linalg.device_fft(x, bins, work, transform="r2c")
ti.linalg.device_fft(bins, y, work, transform="c2r", output_scale=1 / n)
ti.sync()
print(bins.to_numpy()[-1], y.to_numpy())
```

The final bin k = 4 is approximately [−0.93969, −0.34202]. Shorten the input
to eight samples with the same impulse and this bin becomes [−1, 0]. Both
half-spectra have five pairs. The workspace and real signal shapes determine
the original length. Both inverses recover a unit pulse at index 1.
The forward exponent has a negative sign, the inverse a positive sign. Both
are unnormalized by default. Each output is multiplied by `output_scale`,
which must be zero or round to a finite normal value in the array dtype.
For a round trip, scale one direction by 1/N.

| transform | direction | src | dst |
|---|---|---|---|
| `c2c` | `forward` (default) or `inverse` | (N, 2) | (N, 2) |
| `r2c` | `forward` only | (N,) | (N//2+1, 2) |
| `c2r` | `inverse` only | (N//2+1, 2) | (N,) |

* Use N >= 2. For factors beyond 2, 3, 5 and 7 provide the auxiliary array described below.
  Use workspace of shape (N, 2). For independent
  batches, prepend the same positive B to all three shapes, e.g. real input
  (B, N) and workspace (B, N, 2). Supply disjoint compact scalar ndarrays,
  all f32 or all f64. Pairs store the real component first. Workspace occupies
  8BN (f32) or 16BN (f64) bytes within the signed 32-bit byte range.
  The external period stays unchanged.
* Use finite inputs. For real signals, negative frequencies are the conjugates
  of positive frequencies. DC is self-conjugate. Only even N has a
  self-conjugate Nyquist bin at N/2. A nonzero imaginary part at either
  self-conjugate bin makes the C2R output NaN throughout that batch member.
  The last bin for odd N may be complex. All transforms preserve their input.
* Each call overwrites scratch before the butterfly stages. Work is
  O(BN log N). Recording fixes the shapes, direction and scale. Reuse scratch
  in execution order and use separate workspaces for concurrent transforms.
  Keep buffers alive and wait for completion before host access or release.
  Recreate the arrays and graph after a runtime reset. Name all arrays,
  including workspace, in `source_bindings` for AOT export. Plans also fix
  dtype and spatial rank. Automatic differentiation is unavailable.

Run `python -m taichi_forge.examples.graph.device_fft --arch cpu --archive filter.tcm`
to filter two signals and compute residuals. Export separately for `cuda` or
`vulkan`, or replace the archive option with `--eager`. The example generates
filter taps on device and multiplies two half-spectra before reconstruction.
Filtering a pulse at index 7 with [1, 2] wraps the value 2 to index 0.

The example places each user kernel in a single-dispatch segment. Vulkan
statistics can show `ordinary_fallback` for these segments. The kernels still
execute on Vulkan, so the example needs no global recording policy change.
Recheck the printed paths if segmentation or single-dispatch recording changes.

### Periodic FFTs with large prime factors

For C2C, R2C and C2R in one to three dimensions, each spatial axis may have any integer length
of at least two within the storage limits. Pass the full complex workspace shape to
`ti.linalg.device_fft_aux_shape`, including the optional batch and trailing pair.
Axes with only the prime factors 2, 3, 5 and 7 keep their mixed-radix stages. If this covers
all axes the query returns `None` and existing calls are unchanged. Otherwise allocate a disjoint
`auxiliary` array of the returned shape in the same precision. GraphBuilder takes the same arguments.

```python
shape = (2, 17, 19, 2)
work = ti.ndarray(ti.f64, shape)
extra = ti.linalg.device_fft_aux_shape(shape, spatial_rank=2, dtype=ti.f64)
aux = ti.ndarray(ti.f64, extra)  # (2496, 2)
x, y = (ti.ndarray(ti.f64, shape[:-1]) for _ in range(2))
bins = ti.ndarray(ti.f64, (2, 17, 10, 2))
options = dict(workspace=work, auxiliary=aux, spatial_rank=2)
ti.linalg.device_fft(x, bins, transform="r2c", **options)
ti.linalg.device_fft(bins, y, transform="c2r", output_scale=1 / 323, **options)
```

Other axes use Bluestein's algorithm. For each such axis of length N, let M be the smallest power
of two at least 2N−1 and L the total point count including batches divided by N. The axis uses
(L+1)M complex pairs, including one shared convolution kernel row. Sequential axes reuse the same
allocation of shape (max((L+1)M), 2). Each pair takes 8 or 16 bytes. Pass the actual dtype to
the shape query (default f32). Each array must fit within 2³¹−1 bytes and device limits.
Missing, unnecessary, mismatched or aliased storage fails preparation. Include the extra array
in AOT `source_bindings`. Use separate scratch for concurrent runs.

Each such axis generates its phases on the device and uses O((L+1)M log M) work in O(log M)
parallel loops. Internal convolution normalization leaves the original N frequency grid and
half-spectrum boundaries intact. A round trip for two 17 by 19 planes needs just one factor of 1/323.
Run `python -m taichi_forge.examples.graph.device_fft_general --arch vulkan --archive periodic.tcm`
to export and execute plan `periodic`. Adding a scaled one-cell shift along both axes to a pulse
at (16,18) yields the gain at the origin. The example defaults to f64. Add `--dtype f32` or
replace the archive option with `--eager`.

### Multichannel FFTs on selected axes

Pass the same ordered tuple or list of one to three distinct `axes` to `ti.linalg.device_fft`,
`GraphBuilder.device_fft` and `device_fft_aux_shape`. Number the logical dimensions from zero,
excluding the trailing complex pair. Negative indices count from the end of the logical shape.
Each selected extent must be at least two. Other extents may be one. Each combination of
unselected coordinates is an independent signal. All dimensions keep their positions.
Omitting `axes` selects the trailing `spatial_rank` dimensions (default one) with at most one
leading batch. If supplied alongside `axes`, `spatial_rank` must equal `len(axes)`.

```python
axes = (1, 2)
shape = (2, 17, 18, 3)
x, y = (ti.ndarray(ti.f64, shape) for _ in range(2))
work = ti.ndarray(ti.f64, (*shape, 2))
extra = ti.linalg.device_fft_aux_shape(work.shape, axes=axes, dtype=ti.f64)
aux = ti.ndarray(ti.f64, extra) if extra else None
bins = ti.ndarray(ti.f64, (2, 17, 10, 3, 2))
options = dict(workspace=work, axes=axes, auxiliary=aux)
ti.linalg.device_fft(x, bins, transform="r2c", **options)
ti.linalg.device_fft(bins, y, transform="c2r", output_scale=1 / 306, **options)
```

The two batches and three channels give six independent planes. Real transforms shorten
only the last selected axis. The full workspace fixes its original length. For `axes=(2, 1)`,
change the shape of `bins` to (2, 9, 18, 3, 2). Both orders use 1/(17×18) for a round trip.
On the zero and even-length Nyquist planes, negate only the other selected frequency indices
to find the conjugate partner. An invalid boundary produces NaNs only for the affected
channel in its batch. A subsequent submission can recover.

The workspace rank including the pair must fit the ndarray index limit. Use only selected axes
in the auxiliary size calculation, counting all dimensions toward the total point count.
Both orders above need (6976, 2) auxiliary storage. Graph recording fixes the axis order,
layout and precision. Bind disjoint AOT buffers of the recorded shapes as described above.
Run `python -m taichi_forge.examples.graph.device_fft_axes --arch cpu --archive channels.tcm`
to export a circular filter that changes channel gains and resubmits the same bindings.

### Multidimensional FFTs for planes and volumes

Both `ti.linalg.device_fft` and `GraphBuilder.device_fft` accept `spatial_rank`.
The default 1 preserves the 1D layouts above. For a real array of shape (4, 8)
it computes four independent length-8 transforms. Select 2 for a single 2D
transform, or 3 for volume data. Each spatial axis has its own butterfly stages.
Its length must be >= 2. An optional batch axis precedes the signal and full
workspace dimensions. Size auxiliary storage for the whole batch.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
x = ti.ndarray(ti.f32, (4, 8))
y = ti.ndarray(ti.f32, (4, 8))
bins = ti.ndarray(ti.f32, (4, 5, 2))
work = ti.ndarray(ti.f32, (4, 8, 2))
pulse = np.zeros((4, 8), np.float32)
pulse[1, 7] = 1
x.from_numpy(pulse)
ti.linalg.device_fft(x, bins, work, transform="r2c", spatial_rank=2)
ti.linalg.device_fft(bins, y, work, transform="c2r", spatial_rank=2, output_scale=1 / 32)
ti.sync()
print(bins.to_numpy()[[1, 3, 1], [0, 0, 4]], y[1, 7])
```

The shifted impulse has values −i, +i and +i at (1, 0), (3, 0) and (1, 4).
The inverse recovers 1 at (1, 7). Clearing the imaginary parts across entire
boundary planes would lose this phase information.

| spatial_rank | Real signal | Full complex signal and workspace | Half-spectrum |
|---|---|---|---|
| 2 | (H, W) | (H, W, 2) | (H, W//2+1, 2) |
| 3 | (D, H, W) | (D, H, W, 2) | (D, H, W//2+1, 2) |

* Only the last spatial axis is compressed. C2C uses full complex shapes in
  both directions. For P spatial points per grid, apply 1/P once for a round
  trip, excluding the batch count. Scratch uses 8BP (f32) or 16BP (f64) bytes
  within the signed 32-bit byte range. The 1D binding,
  lifetime and disjointness rules still apply.
* Use finite input. To reconstruct omitted frequencies in scratch, C2R negates
  all spatial coordinates modulo their respective extents and conjugates the
  result. Both partners are stored at last-axis frequency zero and, only for
  even W, W/2. R2C emits exact conjugate pairs on these planes.
* Points where every axis is at zero or half its even length must be real, with
  either sign of imaginary zero. For other pairs compare the real components
  and the imaginary components with one sign reversed. The allowed difference
  is `tol * max(1, abs(a), abs(b))` per component with `tol` equal to 1e-5
  for f32 and 1e-12 for f64. Within tolerance, C2R
  preserves input and takes the real part of the inverse. Nonfinite boundary
  values, excessive mismatches or imaginary self-conjugate points produce NaNs
  throughout that batch member. Interior bins have no finiteness precheck.

Run `python -m taichi_forge.examples.graph.device_fft_nd --arch cpu --archive volume.tcm`
to filter two 2×4×8 volumes. Device kernels update a frequency response that
adds a weighted copy shifted by one cell on each axis, then compute a residual
against a unit impulse. The first volume's residual at the origin changes from
−1 to 1 to −1.5. Replace the archive option with `--eager` or export separately
for `cuda` and `vulkan`.

Run `python -m taichi_forge.examples.graph.device_fft_nd --plane --arch cpu --archive plane.tcm`
for two 15×21 planes. The half-spectrum has shape (2, 15, 11, 2) and the
inverse scale is 1/315. The device response shifts an impulse at (14, 20)
one cell along each axis. The wrapped contribution at the origin changes
from 2 to −0.5 when the gain changes. Padding to 16×32 and cropping would
change the period.

### Double precision periodic filtering

Use `ti.f64` for every array in the example above and `np.float64` for host
data. The transform uses f64 even with `default_fp=ti.f32`. For precision
checks, set `fast_math=False`. Vulkan requires shaderFloat64 and shaderInt64.
Export with `ti.aot.Module(caps=["spirv_has_float64", "spirv_has_int64"])`.

Run `python -m taichi_forge.examples.graph.device_fft_f64 --arch cpu --archive filter64.tcm`.
The graph runs R2C, spectral multiplication and C2R on device, reusing one
workspace and applying 1/315 only on the inverse. A pulse of amplitude A at
(1, 2) produces A at (1, 2) and gA at (2, 3). The second frame uses
A = 1 + 2⁻³³ and g = −1 + 2⁻³³. The product spectrum has DC value A·2⁻³³.
Check other signal scales, sizes and fast math settings independently.

### `ti.hardware.fft.CufftPlan1D` / `CufftPlanND` (0.6.3)

An explicit single-GPU cuFFT provider for C2C, R2C, and C2R transforms:

```python
if ti.hardware.fft.is_available():  # explicit transient provider probe
    with ti.hardware.fft.CufftPlan1D(length, batch_count=batch) as plan:
        plan.execute(source, spectrum, direction="forward")

        recording = plan.record(
            direction="inverse", input="spectrum", output="signal"
        )
        builder = ti.graph.GraphBuilder()
        builder.append_native(recording, admission="auto")
```

Complex values use a final scalar-f32 pair axis storing `[real, imag]`; R2C/C2R
use the Hermitian `length // 2 + 1` extent. `CufftPlan1D` covers compact 1D
transforms, while `CufftPlanND` covers batched rank-2/rank-3 transforms with
explicit embed, element stride, and batch distance. Inverse C2C and C2R output
is unnormalized. The fixed-size plan owns cuFFT's internal workspace, binds the
runtime default CUDA stream, and can be replayed through a root Graph. Closing
the plan invalidates its recordings.

`is_available()` is an explicit transient probe. Actual provider enablement
happens only when a plan is created; a missing or incompatible library fails
that plan without disabling the CUDA backend. Forge neither bundles nor links
cuFFT, adds no mandatory package, and adds no official wheel variant. Users
install and expose a compatible shared library separately. In-place operation,
independently arbitrary per-axis strides, callbacks, LTO, multi-GPU, kernel
invocation, and AOT serialization remain unsupported.

### `ti.ResourceScope(owner, *, builder=None, initialization="consumer_explicit")`

Declare fields and configuration on an existing owner. Assigning a field
through the scope stores it on that same object. For example, inside the
owner's constructor, use `scope = ti.ResourceScope(self)` followed by
`scope.x = scope.field(ti.f32, shape=scope.dim("n"))` after assigning
`self.n`. See [AOT resource declarations](package_aot.en.md#resource-declarations-and-storage-views)
for the supported host syntax and binding limits.

### `ti.ndarray_view(obj, *, slices=None, access="readwrite")`

Creates an explicit non-owning zero-copy dense storage view over a qualified
Forge `Ndarray`, `DenseNdarrayView`, or root-dense field. `slices` optionally
supplies one positive-step Python `slice` per logical index axis and preserves
rank. View composition combines byte offsets and per-axis strides without
allocation or copy.

The returned view is accepted by `ti.types.ndarray(...)` kernel arguments on
CPU, CUDA, and Vulkan. Compact internal storage is eligible for CUDA Graph
capture/replay; positive affine views use ordinary CUDA Graph execution and
Vulkan command record/replay. Unsupported layouts raise before submission;
there is no staging fallback. The current contract is read-write, binds no
gradient owner, and does not support ArgPack nesting, negative or broadcast
strides, overlap, axis permutation, integer indexing, or external ownership.
Ordinary compact ndarray calls and positive-affine views use separate compiled
specializations: compact calls keep canonical addressing in the generated
kernel, while affine views load the validated runtime offset/stride metadata.
Symbolic Graph ndarray arguments use the runtime-affine specialization so one
compiled Graph may safely bind either qualified layout.

See [Zero-copy dense storage views](storage_views.en.md) for the
layout matrix, lifetime behavior, Graph paths, and examples.

### `ti.interop.from_dlpack(source, *, element_shape=(), access="readwrite", copy=False)`

Imports a qualified DLPack producer as a managed, strict zero-copy `ExternalDenseView`. CPU and CUDA-host storage are accepted by a CPU runtime; CUDA and CUDA-managed storage are accepted by a CUDA runtime. Vulkan, cross-device import, noncompact external affine layout, `copy=True`, and unsupported access modes raise instead of materializing a copy.

The returned view can be used as a compatible ndarray kernel argument and supports `close()` plus the context-manager protocol. It keeps the DLPack capsule owner alive through in-flight work and remains safe to close after runtime reset.

### `ti.interop.launch_torch_batch(commands)`

Submit an iterable of `(kernel, args)` pairs. Ordinary void CUDA kernels borrow compact Torch-owned tensors on the current device. Each batch orders the caller stream and the Forge default stream in both directions. The caller handles packing, autograd and saved values. Unsupported layouts and capture raise.

Forge pointer writes bypass Torch version counters. Keep every alias of bytes needed by backward read-only until the last use, including non-gradient inputs. See [when storage can be reused](zero_copy_interop.en.md#when-can-i-write-to-a-view-again).

### `ti.interop.torch_cuda_saved_values(*, snapshot=())`

Wrap Torch forward operations to protect CUDA storage needed by backward. Borrow by default, or snapshot saves overlapping explicitly selected buffers. Use the returned object's `consume()` or `consume(pipeline=pipe)` for backward reads. Pass `reads=(late,)` to borrow late labels or upstream gradients in the same stage. These inputs are read only during this stage and add no snapshots. Python JIT Graph submissions check possible writes through the current bindings. Waiting on a ticket does not release a saved value. See [saved values and stream dependencies](zero_copy_interop.en.md#protecting-values-needed-for-backward).

### `ti.interop.torch_cuda_view(array)`

Prepare a fixed Torch alias of an eligible Forge CUDA ndarray without copying. This pins the original allocation and does not order streams. Use a handoff scope on non-default streams. Prepare a new view after storage replacement. See [lifetime and supported storage](zero_copy_interop.en.md#using-torch-on-forge-owned-arrays).

### `ti.interop.torch_cuda_access(*tensors)`

Enqueue a Torch consumer between ordinary Forge CUDA submissions. Pass Torch tensors, prepared views or eligible native arrays. With any native array, entry yields a tuple of Torch tensors in argument order. Keep all external work on the current Torch stream. Scope exit orders subsequent Forge work after that stream, including on exceptions.

### `ti.interop.torch_cuda_pipeline()`

Order cross-stream dependencies by tensor byte range within a scope. Use `pipe.launch_batch(commands)` for strict kernel borrowing, `pipe.apply(operation, *inputs)` for a read-only Torch operation returning one fresh tensor, and `pipe.access(reads=(), writes=())` to declare access to existing buffers. Exit joins outstanding work on Forge and the entering stream. See [staged submission and limitations](zero_copy_interop.en.md#deferring-waits-until-stages-conflict).

### `ti.interop.from_external(source, *, provider=None, element_shape=(), access="readwrite", copy=False)`

Provider-neutral managed-tensor entry point. `provider=None` and
`provider="dlpack"` currently delegate to the same strict implementation as
`from_dlpack()`. Passing an existing open `ExternalDenseView` returns that
view; reinterpretation options are rejected.

### `ti.interop.import_external_allocation(provider, memory_handle, **options)`

Imports a raw external allocation through a qualified provider. The current
`"vulkan_cuda"` provider requires `arch=ti.cuda`, a dedicated
Vulkan-exported buffer allocation, its byte size and 16-byte physical-device
UUID, plus paired binary-semaphore handles. `opaque_win32` is accepted on
Windows and `opaque_fd` on Linux. `allow_unsynchronized=True` permits an
explicit caller-synchronized import. No copy fallback is provided.

The returned `VulkanCudaExternalAllocation` creates compact AOS typed-offset
views with
`allocation.view(dtype=..., shape=..., element_shape=(), offset_bytes=0)`.
Views share one Graph access epoch. `import_vulkan_cuda_allocation()` remains
as the provider-specific compatibility spelling, and
`current_cuda_device_uuid()` returns the active CUDA device's 16-byte UUID.

### `ti.interop.prepare_readback(sources, *, slots=3, delivery="latest")`

Create a bounded stream for sampled CPU, CUDA or Vulkan observations.
Use an integer `slots` from 1 to 256 (default 3).
Use compact ndarrays, scalar/vector/matrix Fields or `(source, rows)` pairs
with fixed positions in a one-dimensional source. Use the stream as a
context manager. The optional zero-argument callback to `submit(before_capture=None)`
runs only on admission. By default samples can be missed and `poll()` returns
the newest completed `ReadbackSnapshot(index, values)` once or `None`.
With `delivery="ordered"`, `poll()` only checks the oldest packet and `wait_next()`
waits for it or returns `None` on an empty queue. A full stream raises `BufferError`.
Consume a packet and retry the same step. Drain before closing or explicitly call
`close(discard=True)`. Inspect `stats()` for delivery counts. See [batch readback](zero_copy_interop.en.md#latest-completed-batch-readback).

Three to eight balanced scalar or short vector Field columns of one dtype can share one
packet gather for fixed slices (including reverse strides) or a shared list of indices.
Selections preserve order and repeated rows. A skipped observation must never suppress a required solver decision.

### `ti.interop.readback_batch(sources)`

Capture compact ndarrays on the active Vulkan compute queue and return a
`ReadbackTicket`. Poll GPU completion with `done()`. `wait()` returns a tuple
of NumPy arrays in input order. Consumers can submit more work before waiting.
Check `capabilities()["providers"]["vulkan_readback"]["available"]` for support.

### `ti.interop.TorchVulkanBuffer(dtype, shape, *, device=None, graphics=False)`

Allocate dedicated Vulkan storage shared with PyTorch CUDA. Pass `buffer.ndarray`
to Vulkan kernels and use the same storage in Torch with
`with buffer.torch_access(stream) as tensor`. Use a context manager or
`close()` for retirement. Check `capabilities()["providers"]["torch_vulkan"]["candidate"]`
for hardware eligibility. Opening the buffer validates handles, device UUID and CUDA context.

Set `graphics=True` when allocating a shared vertex, index, uniform, shader
storage, indirect-command or draw-count buffer. Pass `buffer.ndarray` directly
to a Forge graphics pass or its bound Graph. The Torch access scope orders
preceding graphics writes before its CUDA stream and orders subsequent Forge
draws after that stream's writes. A group may mix graphics and compute buffers.
Check `capabilities()["providers"]["torch_vulkan"]["graphics_buffers"]` for
device eligibility. Torch operations on additional streams must join the
selected stream before the scope exits. Standalone AOT accepts runtime-owned
bindings and packages the graphics pass independently of the eager Torch scope.

### `ti.interop.torch_access(buffers, stream=None)`

Give one eager CUDA stream access to distinct open `TorchVulkanBuffer` objects from the same Vulkan Program and CUDA device. The context yields a tuple in input order. Each buffer has its own ownership barrier. The group shares one signal and one wait in each direction. Overlapping groups reject busy members. Join work on side streams before exiting. The `torch_vulkan` provider reports binding support in `grouped_access`.

### `ti.interop.capabilities()`

Preserves the schema-v1 top-level DLPack fields and adds
`interop_schema_version=2` plus a `providers` map. Provider records report
availability, accepted handles/layouts, synchronization modes, Graph access
epochs, and strict copy-fallback policy.

Historical NumPy, PyTorch, and Paddle kernel-argument signatures remain supported. The explicit interop API is strict; historical adapters preserve their established fallback behavior. See [Zero-copy dense storage and interoperability](zero_copy_interop.en.md) for the support matrix and synchronization contract.

### `ti.compile_kernels(kernels)`

Location: `taichi_forge.lang.misc`; exported as `ti.compile_kernels`.

Pre-materializes and submits a batch of kernel specializations before a hot
loop.

```python
ti.compile_kernels([
    init_kernel,
    (step_kernel, (positions, velocities, dt)),
    (render_kernel, (frame,), {"exposure": 1.0}),
])
```

Parameters:

| Parameter | Meaning |
| --- | --- |
| `kernels` | Iterable of `kernel`, `(kernel, args)`, or `(kernel, args, kwargs)` tasks. `args` must be a tuple/list and `kwargs` must be a dict. |

Returns: number of kernel specializations submitted.

Limits:

- The Python frontend still materializes each specialization on the calling
  thread because AST transformation mutates frontend runtime state.
- Arguments determine the specialization and cache key.
- Reuse is limited to the current runtime, arch, compile options, source hash,
  and backend cache partition.

Alias: `ti.parallel_compile(kernels)`.

### Extended `ti.ad.FwdMode` field seeds

Taichi Forge 0.6.0 accepts one dense `ScalarField`, `VectorField`,
or `MatrixField` as the `param` group. The field must have dual storage. `seed`
may be either:

- an array shaped as `param.shape + element_shape`, where `element_shape` is
  `()` for scalar, `(n,)` for vector, and `(n, m)` for matrix fields; or
- a flat sequence with the same number of values, interpreted in C row-major
  order with field indices before element indices.

This host contract is identical for AoS and SoA placement and covers 0-D and
N-D fields. The default seed is available only when the whole parameter group
contains one scalar value. `FwdMode` still accepts exactly one parameter group
per context; use multiple contexts for multiple groups. Loss entries remain
scalar fields.

### Automatic-differentiation order boundary

Forward and reverse AD use zero derivatives for `floor`, `ceil`, and native
`round`, and a unit derivative for `fract(x) = x - floor(x)`. These conventions
extend to the jumps, where ordinary derivatives do not exist. Comparison and
logical masks and integer bit views used to inspect a sign bit have zero
tangents. Selected numeric values still propagate
derivatives. Division reuses the primal quotient and `atan2` normalizes its
arguments before differentiating. A zero divisor and `atan2(0, 0)` remain
undefined.

Forge currently supports first-order reverse AD through `ti.ad.Tape()` or a
manual `kernel.grad()` call, and first-order forward AD through
`ti.ad.FwdMode()`. First-order forward and reverse results are regression-tested
against finite differences on CPU, CUDA, and Vulkan.

Arbitrary higher-order AD is not part of the current contract. Nested or
concurrent Tape/FwdMode contexts, `kernel.grad()` inside Tape, and
forward-on-reverse (`kernel.grad()` inside FwdMode) raise `TaichiRuntimeError`
before compiling or submitting the unsupported operation. A Tape whose body
raises performs cleanup but does not run adjoints from a partial primal trace.
Dynamic `return` inside a non-static `if` or loop remains a frontend error;
compile-time `ti.static` specialization does not imply a general higher-order
control-flow guarantee. Explicit gradient Graphs remain manual, first-order
operations and must run outside automatic AD contexts.

### Integer values in <code>ti.types.rw_texture</code>

On Vulkan, storage-image load/store follows the shader-visible sampled type of
the declared format:

| Format family | <code>load()</code> element type | Required <code>store()</code> element type |
| --- | --- | --- |
| r16u, rg16u, rgba16u, r32u, rg32u, rgba32u | <code>ti.u32</code> | <code>ti.u32</code> |
| r16i, rg16i, rgba16i, r32i, rg32i, rgba32i | <code>ti.i32</code> | <code>ti.i32</code> |
| supported normalized and floating-point formats | <code>ti.f32</code> | <code>ti.f32</code> |

The 32-bit value type is the shader ABI; it does not change the physical
channel width. Values written to a 16-bit image must remain representable by
that image format. Three-channel RGB storage images are not part of this
contract.

### Argument and quantized-type boundaries

- Ndarray tensor elements are scalar, rank-1 vector, or rank-2 matrix values.
  Arbitrary rank tensor elements are rejected by ordinary kernel annotations,
  Graph, and low-level Graph Args before backend compilation. StructNdarray is
  supported by ordinary kernels but not by the current serialized Graph schema.
- Quantized integer and fixed-point widths are in `[1, 32]`. Quantized float
  exponent width is in `[1, 8]`; its significand field is at most 24 bits when
  signed and 23 bits when unsigned, and its compute type must be `ti.f32`.
  A `ti.f64` quant-float/shared-exponent contract is not supported.
- External NumPy/Torch arrays must be contiguous. C-contiguous values are used
  directly; Fortran-contiguous NumPy arrays use an explicit copy/copy-back
  adapter. Arbitrary-stride views are rejected instead of reaching a backend
  `TI_NOT_IMPLEMENTED` path.
- Graph sampled textures validate dimension, and Graph RWTextures validate both
  dimension and format against the kernel annotation before compilation.

### `ti.compile_profile(clear_on_enter=True)`

Location: `taichi_forge.tools.compile_profile`; exported as
`ti.compile_profile`. The returned type is also exported as
`ti.CompileProfile`.

Context manager for compile-time profiling.

```python
with ti.compile_profile() as prof:
    ti.compile_kernels([(step_kernel, (x, y))])

prof.dump_csv("compile.csv")
prof.dump_chrome_trace("compile.json")
```

Parameters:

| Parameter | Meaning |
| --- | --- |
| `clear_on_enter` | Clear existing compile timing records when entering the context. |

Useful methods:

| Method | Meaning |
| --- | --- |
| `dump_csv(path)` | Write C++ compile timing records as CSV. |
| `dump_chrome_trace(path)` | Write Chrome trace JSON. |
| `python_events()` | Return recorded Python-side compile events. |
| `dump_python_csv(path)` | Write Python-side compile events as CSV. |
| `records(include_cpp=True, include_python=True)` | Return merged timing records. |
| `top_n(n=10, include_python=True)` | Return the largest timing records. |

Limits:

- This is a development and diagnosis API. It is not meant to be left in a
  hot loop.
- Availability of C++ pass-level timing depends on the active runtime build.
- While profiling is active, SNode tree add/destroy records include coarse
  lifecycle-lock, backend materialization/synchronization/resource-release,
  executable-retirement, and kernel-definition-retirement scopes. They are
  diagnostic phase boundaries, not stable per-pass ABI names.

### Compensated and checked updates in Taichi scope

`x, carry = ti.math.compensated_add(x, dx, carry)` advances f32 scalars or vectors.
Start with zero carry. Save, restore and reset it with its value. The update adds
`x` and `dx` before folding in the carry, so opposite steps can reveal a small
residual. For example, adding `2**-26` to `1` and then subtracting `1` leaves
`2**-26`. Use finite inputs and finite intermediate results. Device subnormal rules apply.

`ti.math.isfinite(x)` classifies floating-point components by their exponent bits.
`value, ok = ti.math.checked_update(previous, candidate, lower, upper)` accepts
the entire scalar or vector only if every component is finite and in the closed
interval. On rejection it returns the previous value. Save any associated carry
only on acceptance.

Pass an optional fifth argument `rejected`, a zero-dimensional i32 ndarray,
to collect failure reasons across rows. Clear `rejected[None]` before each trial.
Failing rows atomically OR in 1 for a bound violation and 2 for a nonfinite value.
NaN alone sets 2. Infinity outside the bounds sets both bits. Check the mask
after the parallel loop. The caller owns the snapshot and whole-step rollback.

For independent rows the [checked update benchmark](../../benchmarks/graph_checked_update.py)
shows how to save each row alongside its update and run a zero-length recovery
loop on success (`guarded`). For dependent rows take a complete snapshot before
writing. For uniform full-block sums and extrema see [cooperative algorithms](cooperative.md).

## `taichi_forge.runtime`

Runtime observability is available as `ti.runtime`. Startup attribution is
available before `ti.init()`; Program statistics and capabilities require an
active Program. These APIs do not change kernel, Graph, or submission
semantics.

### `ti.runtime.configure_startup_profile()` and `startup_profile()`

Startup profiling is disabled by default. Set `TI_STARTUP_PROFILE=1` before
import to include Python import, split-runtime discovery/load, pybind import,
and runtime-bitcode configuration. Alternatively call
`ti.runtime.configure_startup_profile(True, clear=True)` or pass
`ti.init(startup_profile=True)` to attribute subsequent init phases. The
immutable schema-v1 snapshot contains ordered timestamp events and matched
phase durations for reset, configuration, backend selection, Program creation,
runtime materialization, and primitive-capability registration.

The disabled path does not read a clock. The profiler is a low-frequency
diagnostic, not a steady-state kernel/Graph tracer; enabling it after package
import cannot reconstruct import or native-loader time. `startup_profile()`
does not require a CUDA driver or active Program.

### `ti.runtime.fault_snapshot()`

Returns immutable first-fault state for the active Program: `state`,
`first_fatal_faults`, `rejected_submissions`, and optional `first_fault`
(`backend`, `backend_code`, `sequence`, `operation`, `message`). The records
support `dataclasses.asdict`. The query reads only the existing host fault domain;
it makes no device call or wait and does not require admission for new work.
Use it when deciding whether teardown can synchronize after a fatal error.
Full `stats()` may consult resources that reject access in a faulted Program.
This query does not recover the backend or permit further submissions.

### `ti.runtime.submit_pending()`

Call this host-side hint after a group of eager kernels when the CPU has independent work to do.
On Vulkan it submits the pending compute command list with its existing barriers and queue
dependencies. It returns `True` when it submits work. CPU and CUDA return `False`, as do an
empty list and an active submission batch. A busy producer or concurrent reset can decline the
hint. The call requires an initialized Program. Completion and storage ownership still follow
their usual ticket, stream handoff or `ti.sync()` boundaries.

```python
transform(src, tmp)
ti.runtime.submit_pending()
gain = prepare_gain_on_cpu(host_inputs)
finish(tmp, dst, gain)
```

Forge also makes this attempt before lowering a new JIT specialization, after checking for a
reusable definition. Warm launches and AOT export keep their batching. Keep adjacent short
kernels together. An extra submission is most useful when both the pending GPU work and the
independent host stage are long enough to overlap.

On an RTX 5090 with Python 3.14, a 262,144-element GPU transform followed by a host FFT and a
second GPU kernel took 3.765 ms per completed step with deferred submission and 2.484 ms with
the hint (32,768 transform iterations). At 144 iterations the same comparison was
1.478 and 1.547 ms. Each number averages two fresh-process step medians in forward and reverse
order. To reproduce, run each policy in a fresh process with
`python benchmarks/runtime_early_submit_bench.py early --rounds 32768` and repeat with `deferred`.

### `ti.runtime.stats()`

Returns an immutable `RuntimeStatistics` snapshot:

```python
snapshot = ti.runtime.stats()
print(snapshot.backend, snapshot.program_domain)
print(snapshot.submission.kernel_submissions)
print(snapshot.memory.device_raw_bytes)
```

Statistics schema v2 groups submission, synchronization, memory, transfer,
Graph, display, first-fault, and trace counters. Counters are cumulative for
one Program generation and a snapshot remains valid after a later
`ti.reset()`. A new Program has a different `program_domain` and fresh
Program-owned counters.

An optional measurement is `None` when the active backend or build cannot
observe it. Zero means that the measurement is available and no activity was
observed. In particular, do not convert unavailable device-memory or backend
wait data into a measured zero. Taking a snapshot does not intentionally wait
for GPU completion.

`snapshot.memory.host_allocator` is a process-owned host-pool snapshot:

| Fields | Meaning |
| --- | --- |
| `requested_live_bytes`, `peak_requested_live_bytes` | Requested bytes not yet released through the pool, and its lifetime peak. This is not RSS. |
| `reserved_bytes`, `committed_bytes` | Current OS mapping size; committed bytes equal reserved bytes for Windows reserve+commit. Linux reports `None` because anonymous-mapping residency needs an OS RSS/page query. |
| `capacity_bytes`, `used_bytes`, `available_bytes` | Allocator-owned capacity, bump-cursor consumption including alignment, and still-allocatable tails. |
| `alignment_waste_bytes`, `unreclaimed_released_bytes`, `wasted_bytes` | Alignment loss, released slab bytes that the current policy cannot reuse, and their sum. |
| `*_chunk_count` | Current total, adaptive slab, request-larger-than-the-next-slab, and exclusive mapping counts. |
| `peak_reserved_bytes`, `peak_used_bytes`, `peak_wasted_bytes`, `peak_chunk_count` | Owning host-pool lifetime peaks; a new LLVM executor starts new counters after retirement. |

The older flat `host_requested_live_bytes`, `host_raw_bytes`, and
`host_capacity_bytes` fields remain compatibility aliases. New measurement
code should prefer `host_allocator`. `ti.tools.memory_pool_stats()` exposes
the same host values in its legacy dictionary and remains a diagnostic
snapshot, not a reset or allocator-control API.
LLVM host statistics cover the current executor and exclude independent AOT
runtimes. Non-LLVM paths retain the legacy host-pool scope. Compare snapshots
within the same owner and pool lifetime when measuring across resets.

The default host policy sizes its first reusable slab from the request and
alignment, starting at a page and doubling as needed up to the existing
16 MiB initial-slab bound. Later slabs grow geometrically up to the existing
1 GiB slab ceiling. A request larger than the next slab receives a
request-sized, alignment-safe large mapping without advancing that sequence.


#### Memory growth and ownership boundaries

The current runtime applies these bounded contracts to long-lived state that
it owns:

- An OS mapping is released after every valid request in a non-exclusive host
  allocator chunk has been released. A partially live chunk is not unmapped at
  the cost of invalidating pointers.
- Python kernel specialization defaults to 1,024 resident entries per Program
  generation. Set a positive budget with
  `ti.init(kernel_specialization_limit=...)`. At the limit, compiled paths keep
  working and only new specializations are rejected. `ti.reset()` establishes a
  new Program generation and budget. Destroying an SNodeTree returns an
  unpinned generation binding to this budget after its runtime and backend
  owners retire. On CPU/CUDA/Vulkan, a direct root-dense Field template of the
  same Python kernel can reuse an executable across serial tree generations
  when layout, dtype, runtime-local places, compile policy, and native
  dependencies all match; the new generation creates only a validated
  binding. Pointer/bitmasked/dynamic/hash SNodes, hidden field captures,
  grad/dual, data-oriented templates, and layout mismatches remain fail-closed
  and generation-compiled. A stale Graph lease pins its old executable until
  release but is never retargeted.
- Temporary-source LRUs, compile/timeline traces, and raw kernel-profiler
  history have fixed capacities. Capacity exhaustion evicts, counts drops, or
  reports a clear error instead of growing without bound. Long-running profiler
  sessions should call `ti.profiler.clear_kernel_profiler_info()` periodically.
- Execution state for a destroyed SNodeTree is reclaimed at a safe
  synchronization boundary, the Python runtime-object registry does not hold
  dead wrappers strongly, and the weekly version-check thread starts at most
  once per Python process.

SNodeTree lifecycle churn and executable-producing kernel churn are separate
contracts. Repeated create/destroy cycles with a bounded peak live topology
reuse tree slots and keep tree metadata bounded. The root-dense intersection
above also makes compile cardinality follow unique kernel/layout identities,
not historical generation count; unsupported intersections still repeat
frontend/backend compilation.  Lifecycle telemetry distinguishes historical
materializations, resident specializations, template hits, binding creation,
reclaims, retired/pinned handles, and budget rejections.

Ordinary `ti.init()`, kernel, Graph, and UI runtime paths use in-process worker
threads and do not launch persistent helper subprocesses. The `ti` CLI,
diagnostic tools, source builder, and application-created child processes are
explicit caller-visible operations; applications still own the lifetime of
their multiprocessing workers.

Bounded does not mean constant RSS. Live fields, ndarrays, and Graphs, chunks
with live allocations, driver context/pool high-water marks, and the selected
number of specializations still consume memory. The on-disk offline cache is
not host RSS. Leak diagnosis should compare `requested_live_bytes`, current and
peak chunk statistics, OS RSS, and application object lifetimes instead of
using the process peak alone.

### `ti.runtime.capabilities()`

Returns immutable `RuntimeCapabilities` for the active Program. It describes
which observability mechanisms are implemented, including bounded tracing,
Chrome trace export, backend wait/lock telemetry, device-memory telemetry, and
CUDA mempool telemetry. It is not a hardware feature query and does not
predict whether a particular algorithm or kernel is supported.

### `ti.runtime.trace(path, *, max_threads=16, events_per_thread=4096)`

Creates a one-shot context manager that records bounded host-side runtime
events and exports Chrome/Perfetto-compatible JSON:

```python
with ti.runtime.trace("runtime.json") as trace:
    graph.run(arguments)
    render_kernel(frame)

print(trace.summary.recorded_events, trace.summary.dropped_events)
```

Tracing is disabled by default. An enabled session allocates a fixed
`max_threads * events_per_thread` event buffer; it never grows or blocks
when full. At most 64 thread shards and 1,048,576 total events are accepted.
Threads that cannot claim a shard and events that exceed capacity increment
`dropped_events`.

Trace events cover host preparation, kernel and Graph calls, tracked native
methods, ndarray lifetime, completion recording, synchronization and bulk
transfers. Distinguish duration events (`X`) from instant markers (`i`).
Use `ti.runtime.trace_tag(text)` to check a 32-bit correlation hint locally.
Use short windows to limit timing interference.

Only one runtime trace context may be active in a Python process; nested and
concurrent contexts are rejected. The context preserves a workload exception
while still attempting stop/export. If `ti.reset()` occurs inside the
context, the trace finishes and exports the Program generation active on
entry; work on a newly initialized Program is not mixed into that session.

The legacy `ti.compile_profile()` and C++ timeline facilities have separate
owners, schemas, and purposes. Compile profiling measures compilation;
`ti.runtime.trace()` measures bounded runtime host events. Private Program
methods whose names begin with `_runtime_` are implementation details, not
public APIs.

### `ti.runtime.diagnostic_report(*, tasks=(), ticket=None, error=None, collect_profiler=False, include_sensitive=False)`

Return a JSON-ready report for the current Program. An optional JIT `ticket` identifies its Program and sequence without polling or waiting. Pass previously captured
task manifests. File digests are computed on demand. By default application
text is omitted and no profiling wait is requested. Standalone Runtime users
can call `rt.diagnostic_report(artifact=path, error=exc)`.

### `ti.profiler.kernel_profiler_summary(*, include_names=False, include_records=False)`

Collect recorded intervals by name and return timing coverage. Pass `include_records` for individual intervals. An empty record set yields `sum_ms=None`. Check `window_state`. Collection
can wait. Check the duration domain and coverage reasons before interpreting
the unscaled sum. See [Execution diagnostics](execution_diagnostics.en.md).

### CPU scheduler telemetry

`ti.profiler.set_cpu_scheduler_telemetry(True, reset=True)` opens an explicit
diagnostic window for the CPU ThreadPool. Query it with
`ti.profiler.query_cpu_scheduler_telemetry()` and close it by setting `False`.
The schema-v1 mapping reports submitted/completed/queued jobs, requested and
completed chunks, requested and joined workers, underfilled and nested-serial
jobs, exceptions, maximum queue/thread occupancy, and aggregate queue,
execution, and submitter-wait nanoseconds.

Telemetry is disabled by default. The disabled scheduler path performs one
relaxed flag load per ThreadPool invocation and does not read a clock or update
per-chunk counters. Enabled telemetry is intentionally observable and is for
short CPU investigations, not continuous production monitoring. A reset
returns the preceding counter window; resetting while jobs are active is a
diagnostic boundary rather than a transactional event partition. The API does
not alter thread admission or infer NUMA/CCD topology.

### `ti.real_func(fn)`

Location: `taichi_forge.lang.kernel_impl`; exported as `ti.real_func`.

Decorator for compiling a Taichi function as a real callable function instead
of always inlining it like `@ti.func`.

```python
@ti.real_func
def bsdf_eval(normal: ti.types.vector(3, ti.f32), wi: ti.types.vector(3, ti.f32)):
    return max(0.0, normal.dot(wi))
```

Parameters: a Python function using Taichi function syntax.

Limits:

- Intended for reducing compile pressure from large repeatedly used functions;
  it is not a general runtime acceleration switch.
- Current support is LLVM-oriented and non-autodiff.
- `ti.experimental.real_func` remains as a deprecated alias. Use
  `ti.real_func`.

## `taichi_forge.algorithms`

Import through:

```python
import taichi_forge as ti

ti.algorithms.reduce(...)
```

These APIs are Python-scope native primitives. They cannot be called inside
`@ti.kernel` or `@ti.func`. When the current backend and input layout support a
native path, they call CUDA device APIs, native Vulkan code/shaders, or native
CPU/C++ implementations directly. Otherwise, supported routes fall back to
Taichi helper kernels.

### CompileIQ boundary (0.6.3)

The algorithms module has no independent CompileIQ search API. Use
`definition.search_recipes(...)` for complete Graph recipes; ordinary
primitives keep their explicit and `auto` contracts.
See [search, reports and reuse](graph_recipe_integration.en.md).

### Primitive capability queries

| API | Return | Contract |
| --- | --- | --- |
| `primitive_capability(name)` | `PrimitiveCapability` | Static immutable schema-v1 contract for one family; valid before `ti.init()`. |
| `primitive_capabilities()` | tuple of `PrimitiveCapability` | All current families in stable catalog order. |
| `resolve_primitive_capability(name)` | `ResolvedPrimitiveCapability` | Current Program/backend provider resolution; requires `ti.init()`. |

`PrimitiveCapability` exposes `schema_version`, `name`, `entry_points`,
aggregate `dtypes/ranks/layouts/storages`, role-specific `operands`,
`methods`, `stability`, `determinism`, `atomic_order_dependent`, `ad`,
`graph_replay`, `aot`, `workspace`, and `fallback`. Each
`PrimitiveOperandCapability` exposes `name`, access mode, dtype/rank/layout/
storage tuples, and machine-readable constraints. Each
`PrimitiveMethodCapability` exposes its public method name, backend set,
provider probes, implementation kind, and whether final support depends on the
concrete input.

Each `ResolvedPrimitiveMethod` reports `program_available`. This is a
provider-level result, not concrete request validation. The operation still
checks dtype, shape, layout, storage, device features, and workspace capacity
before writing. The returned dataclasses are frozen snapshots.

Automatic-AD behavior is part of the descriptor. Tape keeps the established
complete-primal-plus-adjoint gate. FwdMode uses verified helper-kernel
fallbacks for transform, reduce-sum, gather, scatter, and scatter-add; scan and
grouped-reduce reject. Discrete/non-differentiable families reject automatic AD
before writing. See [Native algorithms](native_algorithms.en.md) for the full
matrix.

### Sort

#### `ti.algorithms.sort(keys, values=None, *, stable=True, descending=False, method="auto", precision="exact", workspace=None)`

Stable sort dispatcher for 1D key arrays, optionally carrying values.

Parameters:

| Parameter | Meaning |
| --- | --- |
| `keys` | 1D ndarray, dense field, or supported member view containing sort keys. |
| `values` | Optional payload array with matching length. |
| `stable` | Require stable ordering. |
| `descending` | Sort in descending order when the selected method supports it. |
| `method` | `"auto"` or an explicit backend route such as legacy, CPU native, CUDA native, or Vulkan native where available. |
| `precision` | Sort precision policy. `"exact"` is the portable default. |
| `workspace` | Optional `SortWorkspace` for repeated calls. |

Limits:

- Method support depends on arch, dtype, and input layout.
- Some explicit native methods may reject unsupported dtypes, descending order,
  or non-contiguous inputs.
- The vanilla-compatible `parallel_sort()` entry point is still available.

#### `ti.algorithms.sort_by_key(key_parts, values=None, *, stable=True, order="lexicographic", method="auto", workspace=None)`

Sort by one or more key arrays.

Limits:

- `order="lexicographic"` is the current supported ordering.
- Key parts must be scalar 1D arrays with matching length.
- Whole StructNdarray payloads are not treated as sort keys; member views may
  be accepted by supported native paths.

#### `ti.algorithms.prepare_sort(keys, values=None, *, nan_policy="last")`

Returns `PreparedSortPlan` with `run()`, `record()`, `report()` and idempotent
`close()` (also a context manager). Fixed compact, naturally aligned 1D scalar
CPU/CUDA/Vulkan storage is validated without executing the sort; contents may then
change in place. Workspace remains lazy, owned by the CPU plan or GPU Program arena. Recording is
a runtime-ordered Graph action, not a capture-safe CUDA sort. See
[prepared sort](native_algorithms.en.md#prepared-sort-063) for dtype, alignment,
NaN policy and lifetime boundaries.

#### `ti.algorithms.prepare_compact(values, flags, output, count)`
#### `ti.algorithms.prepare_compact_columns(columns, flags, count)`

Returns `PreparedCompactPlan` for stable nonzero-i32-flag selection over fixed
CUDA/Vulkan dense bindings. Scalar/vector/matrix records use 32/64-bit lanes;
the count stays on device. Preparation does not execute the operation.
The columns variant (0.7.0) freezes a nonempty iterable of `(values, output)` pairs
and shares one flag scan and device count. Columns can have different record
types; each input matches the flag capacity. Output tails remain undefined.
Direct execution, root Graph recording and AOT export use the same definition;
existing workspace ownership and capture restrictions remain unchanged.

#### `ti.algorithms.prepare_unique(values, output, count, *, size=None)`
#### `ti.algorithms.prepare_unique_by_key(keys, values, unique_keys, unique_values, count, *, size=None)`

Return `PreparedUniquePlan` for consecutive integer-key runs, retaining their first
item/payload without sorting. `size` is fixed at preparation; key/payload outputs
share one native prefix calculation. The plan owns flags and expands into root
Graph actions, not a fully captured operation or a structured-control node. Both
plan types expose the prepared lifecycle above. See
[prepared compact and unique](native_algorithms.en.md#prepared-compact-and-consecutive-unique-063)
for storage, output-prefix, workspace and recording boundaries.

### Prefix Sum

#### `ti.algorithms.PrefixSumExecutor(length).run(input_arr)`

Inclusive in-place prefix sum over `input_arr`.

Parameters:

| Parameter | Meaning |
| --- | --- |
| `length` | Number of items handled by this executor. Fixed at construction. |
| `input_arr` | 1D numeric input/output array, dense field, or supported member view. |

Limits:

- Native scan paths support CPU, CUDA, and Vulkan where the runtime primitive
  is available.
- Native numeric inputs support common scalar integer and float types.
- Fallback field helper support is narrower.

### Device-resident valid-prefix composition

#### `ti.algorithms.device_prefix(values, extent, *, workspace=None)`

`DevicePrefix` pairs a fixed-capacity scalar 1D ndarray with a
`ti.DeviceExtent`. Its `compact()`, `scan()`, `reduce()`, `sort()`, `unique()`,
`run_length_encode()`, `grouped_reduce()`, and `stable_bucket_indices()` methods pass
the device-written valid count from one operation to the next without reading
it in Python:

```python
workspace = ti.algorithms.DevicePrefixWorkspace(capacity)
source = ti.algorithms.device_prefix(values, source_extent, workspace=workspace)
active = source.compact(flags, compacted, compacted_extent)
active.sort()
active.scan(scanned)
```

The arrays retain their fixed physical capacity. Only entries below the paired
extent count are semantically defined; providers may overwrite the inactive
suffix with neutral values or sort sentinels. The wrapper reuses existing
CPU/CUDA/Vulkan primitive providers and workspace objects and does not claim
that every provider executes only the active count. Supported scalar dtypes
are `i32/u32/i64/u64/f32/f64`; individual operations keep the narrower dtype
and semantic constraints of the underlying primitive. A workspace is reusable
but must not be used concurrently. `clear()` releases its Python-owned staging
and child workspaces.

`ti.algorithms.DevicePrefixSequence(capacity)` records the same operations as
one logical fixed-topology native Graph node. Declare symbolic inputs with
`sequence.input(values_arg, extent_arg)`, chain the returned prefix methods,
then append the sequence with `builder.append_native(sequence)`. Counts remain
on device across every recorded operation; runtime arguments still use the
normal Graph ndarray names. A sequence becomes immutable after it is appended
and compiled, and its workspace must not be shared by concurrent sequences.
Provider selection, workspace topology, and operation routing are fixed when
the native node is materialized, so steady-state replay does not repeat the
operation-kind/provider decision. `memory_report()` exposes current/peak
workspace bytes and confirms zero replay allocations. The current core Prefix
providers do not expose a complete enclosing-backend command recipe.
`append_native(..., admission="auto")` therefore rejects the fragmented plan;
the default explicit admission keeps a diagnostic segmented route whose
manifest and `physical_plan()` report loose helpers and queue topology. This
contract does not imply backend Graph recording or cross-operation kernel
fusion.

### Stable groups of input indices

For four groups, seven i32 keys and a one-element i32 sum output, the following
calls compute the sum of the valid original positions without reading the count
in Python. In a kernel use `indices[j]` for `j` in `range(offsets[g], offsets[g + 1])` to look up
multiple columns in the same input order within each group.

```python
source, target = ti.DeviceExtent(7), ti.DeviceExtent(7)
source.set(7)
offsets, indices = ti.ndarray(ti.i32, 5), ti.ndarray(ti.i32, 7)
result = ti.algorithms.stable_bucket_indices(keys, offsets, indices, target, extent=source)
result.reduce(total)
```

Omit `extent` for full capacity. To use an existing key prefix call
`ti.algorithms.device_prefix(keys, source).stable_bucket_indices(offsets, indices, target)`.
The same method on a `DevicePrefixSequence` input accepts symbolic arguments.
For JIT and AOT use `builder.stable_bucket_indices(keys, offsets, indices, target, extent=source)`.
Name the fixed arrays and the participating extent states in `source_bindings`
when exporting an execution plan.

Use disjoint one-dimensional i32 arrays and separate input and output extents.
Keys, indices and both extents share a positive capacity. For G groups the
offsets array has G+1 entries. Capacity and array lengths must fit i32. The
first offset is zero. The last equals the output count. Repeated offsets
denote empty groups. Invalid keys and inactive input slots are ignored.
The result retains repeated keys and points. It preserves upstream overflow.
Discarding out-of-range keys alone does not set overflow. The index tail
is left untouched and must not be consumed. A single device writer reuses
offsets as cursors on CPU, CUDA and Vulkan. Automatic differentiation is
unsupported.

The existing `DevicePrefix.bucket_builder` and recorded equivalent preserve
the input extent and do not promise stable ordering across backends. Only
chain the returned prefix if every active key is valid. Otherwise consume
the offset ranges or use the explicit stable operation above.

Run `python -m taichi_forge.examples.graph.stable_bucket_indices --arch cpu --archive groups.tcm`
or select `cuda` or `vulkan`. On the second frame, four active keys yield
three valid indices [3, 0, 2], point IDs [502, 101, 208] and group weight sums
[0, 0, −2, 3].

### Indexing whole vector and matrix records on device

`device_scatter_sum` and `device_gather` accept a single packed 1D ndarray or a mix of
scalar, vector and matrix columns. Match the scalar type and ordered element dimensions
within each pair. Four mat2 records have capacity four. A vec4 cannot replace a mat2.
Use disjoint, program-owned arrays within each operation. Index and state arrays stay scalar.

```python
ops = ti.algorithms  # Use the builder here to record the operations.
ops.device_scatter_sum(
    (mass, momentum, matrix), indices, (total_mass, total_momentum, total_matrix),
    summed, status, contribution_extent=records, target_extent=targets,
)
ops.device_gather(
    total_matrix, indices, matrices, sampled, gather_status,
    source_extent=summed, index_extent=records,
)
```

Both operations validate the active index prefix before processing any column. Sums follow
contribution order for every component. An invalid frame clears all output columns and
publishes [0,1]. Publish valid inputs to recover. Static type, capacity and storage conflicts
raise before any device state changes.

The [mixed example](../../python/taichi_forge/examples/graph/device_indexed_tensors.py)
computes velocity between these steps and samples mass, velocity and matrix together.
Run `python -m taichi_forge.examples.graph.device_indexed_tensors --arch cuda --archive records.tcm`.
Pass `cuda records.tcm` to the [standalone consumer](../../tests/python/aot/algorithms/aot_device_indexed_tensors_probe.py)
with the matching Runtime. Allocate four matrix records with
`runtime.ndarray("i32", 4, element_shape=(2, 2))`. Export each backend separately.

### Gather columns from a variable device index prefix

Use `ti.algorithms.device_gather` or `builder.device_gather` with the same
arguments. Pass one input and output array or matching nonempty tuples or
lists. The producer fills the two columns, indices and input extents before
this example runs.

```python
source = ti.DeviceExtent(7)
selected, packed = ti.DeviceExtent(4), ti.DeviceExtent(4)
ids, weights = ti.ndarray(ti.i32, 7), ti.ndarray(ti.f32, 7)
order = ti.ndarray(ti.i32, 4)
out_ids, out_weights = ti.ndarray(ti.i32, 4), ti.ndarray(ti.f32, 4)
status = ti.ndarray(ti.i32, 1)

builder = ti.graph.GraphBuilder()
builder.device_gather(
    (ids, weights), order, (out_ids, out_weights), packed, status,
    source_extent=source, index_extent=selected,
)
```

The source and index extents have independent positive capacities and live
counts n and m. Each source column has the source capacity. The i32 index table,
each output column and the output extent all have the index capacity. Use
disjoint packed 1D ndarrays, including the three extent states and a one-element
i32 status. Match element shape and scalar type (i32, u32, f32, i64, u64 or f64) per pair.
CPU, CUDA and Vulkan are supported. On Vulkan, 64-bit integers require
shaderInt64 and f64 arrays also require shaderFloat64. Declare the corresponding
capabilities in `ti.aot.Module(caps=...)` at export.

Only the first m indices are checked. Each must satisfy `0 <= order[j] < n`.
Indices may repeat or arrive out of order and m may exceed n. After validation,
each column writes `out[j] = src[order[j]]` and zeroes the remaining tail.
CUDA and Vulkan may check indices in parallel. CPU gathers may adjust the
worker count based on output column size.
Inputs are preserved. Keep bindings alive and inputs stable through completion.

| `status[0]` | Meaning | Output state | Output columns |
| --- | --- | --- | --- |
| 0 | Success, including an empty batch | [m, 0] | Gathered prefix with a zero tail |
| 1 | Invalid count or upstream overflow | [0, 1] | All zero |
| 2 | Invalid active index | [0, 1] | All zero |

For n = 4 and indices [3, 0, 3, 4], m = 3 selects source slots 3, 0 and 3.
Changing only m to 4 rejects the entire frame even if physical slot 4 exists.
The producer can restore valid counts and clear upstream overflow on the next
frame. Pass the output extent `packed` downstream to distinguish failure
from a valid empty batch.

The [bucket example](../../python/taichi_forge/examples/graph/device_gather.py)
gathers IDs and weights, reduces the original segments and reads each winning
ID from its packed slot. Name fixed arrays and all three `.state` buffers in
`source_bindings`. Run
`python -m taichi_forge.examples.graph.device_gather --arch cpu --archive gather.tcm`
and pass `cpu gather.tcm` to the
[Runtime consumer](../../tests/python/aot/algorithms/aot_device_gather_probe.py).
Export each backend separately. Fixed-length `gather` is unchanged.

### Sum contributions by device target index

Use `ti.algorithms.device_scatter_sum` or `builder.device_scatter_sum` with
the same arguments. Pass one array per side or matching nonempty tuples or
lists of columns. Upstream producers write the contributions, shared i32
indices, record count m and target count n on each frame. Downstream
operators use the independent `summed` extent.

```python
records, targets, summed = ti.DeviceExtent(4), ti.DeviceExtent(7), ti.DeviceExtent(7)
indices, status = ti.ndarray(ti.i32, 4), ti.ndarray(ti.i32, 1)
mass, momentum = ti.ndarray(ti.f32, 4), ti.ndarray(ti.f32, 4)
total_mass, total_momentum = ti.ndarray(ti.f32, 7), ti.ndarray(ti.f32, 7)

builder = ti.graph.GraphBuilder()
builder.device_scatter_sum(
    (mass, momentum), indices, (total_mass, total_momentum), summed, status,
    contribution_extent=records, target_extent=targets,
)
```

Each contribution column and the index table have positive capacity M.
Each output column and its extent have positive capacity N. M and N can
differ. Use disjoint packed one-dimensional ndarrays, including all three
extent states and the single i32 status element. Keep inputs and bindings
stable until completion. Each submission validates the frame before summing
from zero. Only the first m records contribute. Indices may repeat in any
order, even with m greater than n. Untouched targets and the output tail
are zero. Existing `scatter_add` accumulation is unchanged.

| `status[0]` | Condition | `summed.state` | Result |
| --- | --- | --- | --- |
| 0 | Success, including m equal to zero | [n, 0] | Sums by target and column |
| 1 | Count outside capacity or upstream overflow | [0, 1] | All zeros |
| 2 | Any active index outside `0 <= indices[j] < n` | [0, 1] | All zeros |

Zero targets require zero contributions. Failure preserves upstream state.
Publish valid inputs to recover on the same binding. Match the element shape and scalar type
(i32, u32, i64, u64, f32 or f64) within each pair. One device thread per column
adds contributions in input order without atomics. All integer partial sums
must fit the dtype. Status does not detect arithmetic overflow. CUDA and Vulkan
may check indices and initialize outputs in parallel. Each column retains
its input order. Floating addition uses the column precision. For long sequences or cancellation,
scale the error tolerance with the number and absolute sum of terms.
Vulkan 64-bit storage requires shaderInt64. Declare it and, for f64, also
shaderFloat64 when exporting.

The [velocity example](../../python/taichi_forge/examples/graph/device_scatter_sum.py)
produces indices and contributions on device, sums mass and momentum,
computes velocity and samples it with `device_gather`. With [3, 0, 3, 4],
m=3 and n=4 the samples are approximately [1.8, −2, 1.8]. The example
checks relative error within 1e−6 and exact zeros. Raising m to 4 rejects
the frame. Raising n to 5 then gives a fourth velocity of −3.
Name the fixed arrays and extent states in `source_bindings`. Run
`python -m taichi_forge.examples.graph.device_scatter_sum --arch cpu --archive transfer.tcm`
then pass `cpu transfer.tcm` to the [Runtime consumer](../../tests/python/aot/algorithms/aot_device_scatter_sum_probe.py).
Export separate archives for CUDA and Vulkan.

The ordinary `ti.algorithms.device_scatter_min` and `device_scatter_max` take the
same arguments as `device_scatter_sum` for one or more scalar columns. Empty
active targets receive NaN for floats or the integer upper bound for min and
lower bound for max. Numbers precede NaNs and negative zero sorts below positive
zero. Padding and failed frames receive zeros. With a fixed target capacity,
validation reuses one kernel across index buffer lengths. Changing target
capacity can still trigger compilation.

### Reduce mutable device segments and locate extrema

Use `ti.algorithms.device_segmented_reduce` or `builder.device_segmented_reduce`
for scalar sum, min and max on CPU, CUDA or Vulkan. Each invocation reads the
current device length and boundaries. Output length fixes the number of groups.
Ordinary calls can change capacity and group count within one runtime. The CPU
may compile a second kernel when switching between serial and parallel work.

```python
# The producer supplies seven values, five offsets and a ti.DeviceExtent(7).
sums, peaks = ti.ndarray(ti.f32, 4), ti.ndarray(ti.f32, 4)
slots = ti.ndarray(ti.i32, 4)
sum_status, max_status = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.algorithms.device_segmented_reduce(values, offsets, sums, sum_status, extent=extent)
ti.algorithms.device_segmented_reduce(
    values, offsets, peaks, max_status, extent=extent, op="max", indices=slots
)
```

Ordinary calls also support `op="mean"` (f32/f64 ordered sum divided by length)
and `op="sum_sq"` (square and accumulate in the input dtype with integer wrap).
Empty or failed segments receive NaN for mean and zero for sum of squares.
Neither accepts indices. Ordinary sum also accepts matching vector or matrix
records. It adds components in input order and zeros empty or failed segments.

Scalar `sum`, `min` and `max` can process independent segments in parallel.
One thread still folds each segment in input order. No extra workspace is
required. Scheduling uses the backend, segment count and capacity without
a host read of the active length. Reuse the same buffers with updated
device offsets and counts. Crossing from a serial to a parallel schedule
can incur a first-use compilation cost.

Use disjoint 1D scalar arrays for scalar reductions. The input length equals the
positive capacity. Input and output share an i32, u32, i64, u64, f32 or f64
dtype. Capacity and the number of groups plus one must each fit i32. On Vulkan,
64-bit integers need shaderInt64 and f64 arrays need both shaderInt64 and
shaderFloat64. Declare both for f64 export with
`ti.aot.Module(caps=["spirv_has_int64", "spirv_has_float64"])`. Name fixed
buffers including `extent.state` in `source_bindings`. Keep them alive until
the completion ticket finishes.

Supply one more i32 offset than groups, nondecreasing from zero through the
active count. Equal adjacent offsets give an empty group. For a single group
publish `[0, n]`. Sums visit each segment in input order. Integers wrap at
element width and floating results need not be bitwise equal across devices.
For `op="min"` or `"max"`, numbers take priority over NaNs and negative zero
sorts below positive zero. Optional i32 `indices` has the output shape and
stores the smallest global input index on ties. All-NaN extrema give NaN and −1.

Check `status[0]` on device. Zero means success, 1 means an invalid count or
upstream overflow, and 2 means malformed offsets. The whole partition is
checked before reading values by offset. On failure every group gets the
empty result. Empty sums are zero. Empty extrema give NaN for floats or the
upper (min) or lower (max) integer bound, with index −1. The operation leaves
all inputs unchanged. The producer must publish a fresh count and overflow
flag for recovery.

The [bucket example](../../python/taichi_forge/examples/graph/device_segmented_reduce.py)
changes the request from 7 to 4. The second frame gives sums [0, 0, −2, 3]
and slots [−1, −1, 0, 1]. On success, map each nonnegative slot through
`points[order[slot]]` to get point IDs [−1, −1, 502, 101]. Equal weights select
the earlier slot. Run
`python -m taichi_forge.examples.graph.device_segmented_reduce --arch cpu --archive buckets.tcm`
and pass `cpu buckets.tcm` to the
[Runtime consumer](../../tests/python/aot/algorithms/aot_device_segmented_reduce_probe.py).
Export separately for each backend. The current implementation uses one device
thread per reduction and has no large-batch throughput guarantee.

### Segment sums from mutable device offsets

Use `ti.algorithms.device_segmented_scan` or
`builder.device_segmented_scan` with the same arguments. Each call reads
the current offsets and extent on CPU, CUDA or Vulkan. The default is
exclusive sum. Set `inclusive=True` to include the current value. Both
forms also write the sum of each segment into a separate array.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu)
values, offsets, starts, totals, status = (ti.ndarray(ti.i32, n) for n in (7, 5, 7, 4, 1))
values.from_numpy(np.array([1, 2, 2, 3, 4, 99, 99], np.int32))
offsets.from_numpy(np.array([0, 2, 4, 5, 5], np.int32))
extent = ti.DeviceExtent(7)
extent.set(5)
ti.algorithms.device_segmented_scan(
    values, offsets, starts, totals, status, extent=extent, segment_capacity=5
)
```

Here the active starts are [0, 1, 0, 2, 0] and totals are [3, 5, 4, 0].
A kernel can produce new offsets, values and extent state on every replay.
Use separate rank-one arrays. Values, output and totals share an i32 or u32
dtype. Values and output match the positive extent capacity. For G segments
supply G totals and G+1 i32 offsets. Boundaries start at zero, never decrease
and end at the active count. Consecutive empty segments are valid.

Check the one-element i32 `status[0]` on device before using the result.

| Code | Meaning |
|---|---|
| 0 | Success. Padding and empty totals are zero. |
| 1 | Count outside capacity or upstream overflow. |
| 2 | Invalid boundaries. |
| 3 | A running sum would exceed the integer type. |
| 4 | Negative record count or segment capacity exceeded in allocation mode. |

On any error the entire output and all totals become zero. The input state
is preserved. Each submission overwrites status, so valid data recovers on
the same binding. For general signed sums omit `segment_capacity`. For
allocation set it to the number of slots per group, use exclusive prefixes
and allocate G times that many slots. This product must fit signed i32.
The capacity check precedes addition. Writes must be guarded by status.

For AOT name all fixed arrays including `extent.state` in `source_bindings`.
Keep distinct buffers for the full chain. The existing immutable
`SegmentedLayout` API retains its own methods. The mutable path checks
all boundaries before scanning. Segments may run in parallel, with input
order preserved within each segment. Automatic differentiation is unsupported.

Run `python -m taichi_forge.examples.graph.device_segmented_scan --arch cpu --archive allocate.tcm`
or select `cuda` or `vulkan`. The example buckets keys, gathers record counts,
writes point IDs into group slots and sums the IDs. An overfull group rejects
the frame. The same graph accepts the next valid input.

### Expand device counts into records

Use `ti.algorithms.expand_counts` or `builder.expand_counts` on CPU, CUDA or Vulkan.
Each call reads the active input prefix and packs the records into one shared capacity.
Buckets are optional.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
items = ti.DeviceExtent(3).set(3)
records = ti.DeviceExtent(5)
counts = ti.ndarray(ti.i32, 3)
counts.from_numpy(np.array([2, 0, 3], np.int32))
offsets, status = ti.ndarray(ti.i32, 4), ti.ndarray(ti.i32, 1)
sources, ordinals = ti.ndarray(ti.i32, 5), ti.ndarray(ti.i32, 5)
ti.algorithms.expand_counts(
    counts, offsets, records, status, extent=items,
    sources=sources, ordinals=ordinals,
)
```

Here `offsets` is `[0, 2, 2, 5]`, `sources` is `[0, 0, 2, 2, 2]` and
`ordinals` is `[0, 1, 0, 1, 2]`. The empty range belongs to item 1.

* Use disjoint one-dimensional scalar i32 ndarrays, including both extent states.
  Input capacity N must be positive and N+1 must fit i32. Provide `counts[N]`,
  `offsets[N+1]`, `status[1]` and an independent output extent of capacity M.
  Supply both reverse arrays of length M or omit both for ranges only.
* Item i owns `[offsets[i], offsets[i+1])`. Inactive counts are ignored.
  Unused offsets repeat the record count. Unused reverse entries are −1.
  For a reordered input, `sources[j]` is a position in that input. Use
  `order[sources[j]]` for the original index. Each item starts at ordinal zero.
* Status 0 means success, including empty output. Status 1 indicates an invalid
  input length or upstream overflow. The first failing active item gives 2 for
  a negative count or 3 for exceeding the remaining capacity, checked before addition.
  On failure the input remains intact, the output state is `[0, 1]`, all offsets
  are zero and both reverse arrays contain only −1. A valid replay clears the error.
* Consume only the prefix given by `ti.device_extent_count(records.state)`.
  Keep bindings live and wait for completion before host reads or reuse. For AOT,
  name all fixed arrays and both extent states in `source_bindings`. This path
  uses one device writer and does not support automatic differentiation.

Run `python -m taichi_forge.examples.graph.expand_counts --arch cpu --archive expand.tcm`
to map stable bucket boundaries through the offsets and sum original point IDs
per group. The example shares 13 slots across four groups. Use
`device_segmented_scan(..., segment_capacity=...)` for fixed per-group limits.

### Stable top-k from device segment boundaries

Use `ti.algorithms.device_segmented_topk` or `builder.device_segmented_topk` with
the same arguments on CPU, CUDA and Vulkan. Each call reads fresh scores, segment
boundaries and the active input length. It returns packed zero-based indices into
the current score array. Use them to gather any per-record attributes.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
records, selected = ti.DeviceExtent(6).set(6), ti.DeviceExtent(3)
scores = ti.ndarray(ti.f32, 6)
scores.from_numpy(np.array([3, 1, 1, np.nan, 5, np.nan], np.float32))
offsets, indices, groups, status = (ti.ndarray(ti.i32, n) for n in (4, 3, 4, 1))
offsets.from_numpy(np.array([0, 3, 3, 6], np.int32))
ti.algorithms.device_segmented_topk(
    scores, offsets, indices, groups, selected, status, extent=records, k=2
)
```

This selects indices `[1, 2, 4]` with boundaries `[0, 2, 2, 3]`. The middle
segment is empty. The last one contains only one eligible record.

* The default selects the smallest scores in ascending order. Set `largest=True`
  for descending order. Skip NaNs, include infinities and order −0 below +0.
  Both directions prefer the smaller input index on ties, including at the cutoff.
  Each record can appear once. Distinct records may share a source.
* Use disjoint one-dimensional scalar ndarrays, including both extent states.
  Compare f32, i32, u32, f64, i64 or u64 scores in their original dtype.
  The remaining arrays use i32. Input and output
  capacities are positive and match the lengths of scores and indices respectively.
  For G positive segments, both offset arrays have G+1 entries and their lengths
  must fit i32. Input offsets start at zero, never decrease and end at the current
  input length. Repeated offsets represent empty segments.
* Fix direction and the Python integer `k` in [0, 2³¹−1] when building a graph.
  The result length is the sum of the smaller of k and the eligible count in
  each segment. Empty and all-NaN segments retain repeated boundaries. Setting
  k to zero still validates the input. Unused indices are −1.
* The one-element status array reports 0 on success, including empty selections,
  1 for invalid input length or upstream overflow, 2 for invalid boundaries
  and 3 when the actual winners exceed output capacity. Failures preserve input,
  set the output state to `[0, 1]`, zero all output offsets and fill indices with −1.
  The next valid replay clears the error.
* Gather only the prefix given by `ti.device_extent_count(selected.state)`.
  Keep buffers alive through completion and wait before host access or reuse.
  For AOT name all retained arrays and both states in `source_bindings`.
  Selection uses one device writer and the output itself for insertion.
  Work per segment of length L can reach O(L × min(k, L)) comparisons.
  Prefer small k. Automatic differentiation is unsupported.

Run `python -m taichi_forge.examples.graph.device_segmented_topk --arch cpu --archive select.tcm`
for a complete graph using stable buckets, expansion, selection, tag lookup
and segmented tag sums. Add `--largest` to reverse the score order.

### Match records across frames by group and ID

Use `ti.algorithms.device_segmented_match` or `builder.device_segmented_match`
with the same arguments on CPU, CUDA or Vulkan. Match a pair of unsorted
lists by group position and caller-supplied stable record ID. Keep the
same group order across frames. An ID must be unique within its group in
each frame. It may occur in multiple groups. A slot or rank can change
after reordering. If a point has several records, give them distinct
stable IDs within that group.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)

def put(values):
    buf = ti.ndarray(ti.i32, len(values))
    buf.from_numpy(np.array(values, np.int32))
    return buf

prev, curr = ti.DeviceExtent(5).set(5), ti.DeviceExtent(5).set(5)
old_ids, old_bounds = put([40, 10, 20, 40, 70]), put([0, 2, 4, 4, 5])
new_ids, new_bounds = put([10, 50, 40, 40, 70]), put([0, 3, 4, 5, 5])
to_old, to_new, status = (ti.ndarray(ti.i32, n) for n in (5, 5, 1))
ti.algorithms.device_segmented_match(
    old_ids, old_bounds, new_ids, new_bounds, to_old, to_new, status,
    previous_extent=prev, current_extent=curr,
)
```

`to_old` is `[1, -1, 0, 3, -1]` in current order. `to_new` is
`[2, 0, -1, 3, -1]` in previous order. Each entry is a global zero-based
index into the other list. The two occurrences of ID 40 match within their
own groups. ID 70 leaves one group and enters another as a new record.

* Use disjoint one-dimensional scalar ndarrays. Both ID arrays use the same
  dtype (i32, i64 or u64). Other arrays use i32. Input capacities P and C are independently positive.
  The previous IDs and `to_new` have length P. Current IDs and `to_old` have
  length C. Both offset arrays have G+1 entries for G positive groups.
  Lengths fit i32. Each set of boundaries starts at zero, never decreases and
  ends at that list's active count. Empty groups use repeated boundaries.
* The operation preserves both inputs and ignores their inactive tails.
  All ID bit patterns are legal, including all ones. In a map, −1 marks a miss or unused
  tail. Test the one-element status before treating a miss as an entry or exit.
  Zero means success, including one or both lists empty. Code 1 means an
  invalid count or upstream overflow, 2 invalid boundaries, 3 a duplicate
  within a previous group and 4 a duplicate within a current group.
  Any error fills both maps with −1. Replay with valid inputs to recover.
* Store history separately. On success, gather only nonnegative indices in
  the current prefix, initialize new records and finish all reads of old
  history before saving the new frame. On failure, leave history untouched.
  For AOT name retained arrays and both extent states in `source_bindings`.
  Keep buffers alive through completion and wait before host reuse.
* One device writer compares records within each group. For active group
  sizes p and c, validation and matching cost O(p² + c² + pc) per group,
  plus linear boundary checks and map initialization. Prefer small groups.
  Output storage is O(P+C), independent of the ID range. No additional
  workspace or automatic differentiation is provided.

Run `python -m taichi_forge.examples.graph.device_segmented_match --arch cpu --archive history.tcm`
to bucket current IDs, transfer state, process exits and consume the updated
history on a later replay. Choose `cuda` or `vulkan` for a GPU.

#### Combine contributions by sparse ID within each group

Use `ti.algorithms.device_segmented_coalesce` or the same arguments with
`builder.device_segmented_coalesce` on CPU, CUDA or Vulkan. A repeated ID
within one group denotes another contribution to the same record. Assign
distinct stable IDs to different records even when they share a source.
For data that should already be unique, use `device_segmented_match`
directly to detect duplicates.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
src, dst = ti.DeviceExtent(8).set(8), ti.DeviceExtent(6)
def vector(n):
    return ti.ndarray(ti.i32, n)

ids, offsets, values = vector(8), vector(5), vector(8)
ids.from_numpy(np.array([40, -1, 40, 10, 40, 7, 40, -1], np.int32))
offsets.from_numpy(np.array([0, 4, 4, 7, 8], np.int32))
values.from_numpy(np.array([2, 3, 5, 7, 11, 13, 17, 19], np.int32))
unique, ends, counts, sums = vector(6), vector(5), vector(6), vector(6)
inverse, status = vector(8), vector(1)
ti.algorithms.device_segmented_coalesce(
    ids, offsets, values, unique, ends, counts, sums, inverse, status,
    extent=src, output_extent=dst,
)
assert dst.check() == 6 and status[0] == 0
print(ends.to_numpy(), sums.to_numpy(), inverse.to_numpy())
```

The four groups produce boundaries `[0, 3, 3, 5, 6]`, IDs
`[40, -1, 10, 40, 7, -1]`, counts `[2, 1, 1, 2, 1, 1]` and sums
`[7, 3, 7, 28, 13, 19]`. The inverse map `[0, 1, 0, 2, 3, 4, 3, 5]`
points from each input row to its global zero-based output position.

* Use disjoint rank-one scalar ndarrays, including the two extent states.
  IDs, values and inverse have input capacity N. Unique IDs, counts and
  sums have independent capacity M. Both capacities are positive. Offsets
  for G ≥ 1 groups have length G+1, start at zero, never decrease and end
  at the active count. Empty groups repeat a boundary.
* Input and unique IDs share one dtype (i32, i64 or u64). Independently,
  values and sums share i32, f32 or f64. Other arrays use i32. Integer sums
  wrap modulo 2³². Each float sum starts at zero and accumulates in
  input order in the chosen dtype. Allow for rounding and subnormal handling.
  Nonfinite active values or partial sums reject the frame. Input tails
  are ignored. All ID bit patterns are valid.
* Groups stay in order. Within each group the first occurrence selects
  the output slot. Only distinct records consume slots. Read the prefix
  published in `output_extent`. ID, count and sum tails are zero. The
  inverse tail is −1.
* Check the single i32 status before consuming. Zero means success, 1 an
  invalid count or upstream overflow, 2 invalid offsets, 3 insufficient
  unique capacity and 4 a nonfinite value or sum. Failures zero all output
  boundaries and records, fill inverse with −1 and publish count zero
  **with overflow**. A valid empty frame publishes zero without overflow.
* One writer searches the current group's output. Work is O(N + M + G +
  Σ nᵍuᵍ) for group lengths nᵍ and distinct counts uᵍ, suited to small
  groups. Storage is linear in capacities and group count, independent of
  ID range. No additional workspace or automatic differentiation.

Pass `unique`, `ends` and `dst` as the current list to
`device_segmented_match`. It rejects an overflowing extent. On success,
gather the previous value or zero, add the sum once, then read
`updated[inverse[i]]` for each active input. Finish all old-state reads
before saving history. The example replaces history on valid empty frames
and leaves it untouched on failure. Keep all buffers alive and disjoint
through completion, including application history and scratch arrays.
Wait before host access or reuse. For AOT, name arrays and extent states
in `source_bindings` and prepare the plan once.

Run `python -m taichi_forge.examples.graph.device_segmented_coalesce --arch cpu --archive contributions.tcm`
for the full pipeline. Choose `cuda` or `vulkan` for a GPU. Replace the
archive option with `--eager` to exercise ordinary calls.

#### Transfer history by full ID after selection

Run `python -m taichi_forge.examples.graph.device_segmented_records --arch cpu --archive records.tcm`.
Replace the archive option with `--eager` for ordinary calls. Export separately for
`cuda` or `vulkan`. The example adds f64 contributions per group, keeps the top two
and uses `device_gather` to collect u64 IDs and scores together. Match against
the last successful frame. Finish all history reads before saving the new state.
Upstream errors propagate through extent overflow. A failed match preserves the
snapshot and a valid empty frame clears it.

In the first group, 5 and 2³²+5 share their low 32 bits. Both score 1+2⁻³³,
beating the earlier ID 2⁶⁴−1 with score 1. Their selected indices are [1, 2].
When their ranks swap, both maps start with [1, 0]. The second group maintains
its own history for ID 5.

Coalesce, selection and matching limit each array to 2³¹−1 bytes at its actual
element width. Offsets, lengths, counts, status, maps and CSR column indices stay
i32. Vulkan i64 and u64 require `shaderInt64`. The f64 path additionally needs
`shaderFloat64`. Declare `spirv_has_int64` and, for f64, `spirv_has_float64` in
`ti.aot.Module(caps=...)`. Keep history and output arrays separate. Name every
array in `source_bindings` and prepare the `records` plan once per binding set.
The floating accumulation example uses `fast_math=False`.

### Device worklists

#### `ti.algorithms.DeviceWorklist(capacity, dtype=ti.i32, *, workspace=None, telemetry=True, transition_mode="staged", unique_key_capacity=None)`

Owns fixed-capacity front/back scalar storage, paired `DeviceExtent` state,
mandatory publication state, optional counters, and reusable primitive
workspace. Supported value dtypes are
`i32/u32/i64/u64/f32/f64`; capacity is a positive Python integer no greater
than `2^31-1`. The object is tied to the active runtime generation and rejects
use after `ti.reset()`.

The direct atomic-producer lifecycle is:

1. `prepare_next()` resets back extent and counters on device.
2. A kernel calls `device_worklist_append()` using
   `*worklist.append_arguments()`.
3. `commit_next(dispatch_state=None)` finalizes count/counters and swaps front
   and back without synchronizing.

`telemetry=False` does not allocate, bind, or write accepted/rejected/conflict/
winner counters. Staged mode retains generated/overflow/generation in 12 bytes.
`transition_mode="direct"` requires `telemetry=False`, retains only overflow
and generation (8 bytes), and uses `device_worklist_append_direct()` so the
producer publishes its extent during reservation. It supports only atomic
append transitions; `finalize_next()` is invalid in this mode.

`unique_key_capacity` is an explicit direct-mode contract for a bounded dense
integer key domain. It allocates one persistent i32 generation tag per key and
one scalar epoch. A producer calls
`device_worklist_append_unique_direct(*worklist.unique_append_arguments(), key,
value)` to append each emitted key at most once in the current transition.
Tags are not cleared between transitions. Invalid keys, an ABI mismatch,
capacity overflow, source overflow, and epoch exhaustion fail closed through
sticky overflow. Output order remains unspecified.

`graph_args()` preserves that ABI. `transition_arguments(step)` returns the
alternating source/target pair for a static multi-stage Graph, and
`DeviceWorklistSequence(args).prepare(target=...)` advances the epoch before
each bounded producer. `commit_direct_transitions(steps)` changes Python front
ownership only after completion. This enables incremental frontier and halo
generation but does not itself remove an application full-domain copy/select;
the caller must update retired/default state as part of its own active-domain
kernel. A worklist has one completion-ordered lane and cannot be written by
concurrent submissions.

On Vulkan, an adjacent recordable `prepare()` and bounded consumer are lowered
into one backend Graph region. The prepare kernel resets the target and
publishes the source extent's indirect packet in the same dispatch, so the
steady-state pair contains two physical dispatches and no loose/helper launch.

A direct worklist can eliminate a later standalone `prepare_next()` when an
already globally ordered boundary kernel calls
`device_worklist_recycle_direct(*worklist.recycle_arguments())` exactly once
after the preceding producer has finished and after that boundary has consumed
the old front. Call `commit_recycled_next()` after the boundary dispatch to
swap the host-side front identity. This is a low-level ordering contract: it
does not insert a device-wide barrier inside a producer, cannot be mixed with
staged transitions, and resets the lean shared overflow statistic while the
published `next_extent` retains that transition's overflow state. Explicit
`statistics()` merges the current published extent, so the latest overflow
remains observable without adding work to submission.

For a unique direct worklist, use
`device_worklist_recycle_unique_direct(*worklist.unique_recycle_arguments())`.
It advances both generation and the dense-tag epoch and fails closed on either
counter's exhaustion. The ordinary recycle argument accessor rejects a unique
worklist.

`fixed_graph_args(builder, name)` is the provider-owned counterpart to
`graph_args(name)`. It privately binds address-stable worklist resources into
that builder and removes them from the public runtime argument dictionary.
The compiled Graph is generation/front-parity qualified, supports only one
workspace lane, and runtime-orders asynchronous reuse, adding a completion
fence when the backend exposes pending work. After an odd number
of committed transitions, use the separately compiled Graph for the other
front parity. This form expresses ownership; it does not skip native resource
retention or promise a speedup.

`device_worklist_append(values, extent_state, generated, overflow, capacity,
value)` is a `@ti.func` and returns the reserved slot or `-1` on overflow. The
overflow-free path performs one reservation atomic per item. The append order
is unspecified, so consumers that require order must call stable `select()` or
deterministic `resolve_conflicts()`. One producer owns each transition; the
worklist does not serialize independent Graph submissions that write it. The
capacity scalar must equal the physical values capacity; a mismatched Graph
binding fails closed with sticky overflow before any value write.

`select(flags, *, method="auto", dispatch_state=None)` stably filters the
current front into the back and commits it. `resolve_conflicts(keys, *,
priorities=None, ordinals=None, policy="first", method="auto",
strategy="auto", sort_method=None, key_capacity=None,
dispatch_state=None, output_shape="compact_winner_list")` accepts integer keys
and chooses one winner per key.
Policies are `first`, `claim`, `min_priority`, and `max_priority`; priority
policies require an i32 priority ndarray. Ties are resolved by ordinal, then
source index. The returned `DeviceConflictResult` exposes device-owned keys,
values, priorities, ordinals, extent, counter arrays, selected `strategy`, sort
provider, and key capacity.

Conflict algorithm selection and sort-provider selection are independent.
`strategy="radix_grouped"` uses the CPU/CUDA/Vulkan native stable-sort
provider selected by `sort_method`; the legacy `method` argument remains its
backward-compatible alias. `strategy="dense_atomic"` requires a bounded
integer `key_capacity` and uses deterministic multi-pass arbitration followed
by a key-domain scan. Out-of-domain keys are rejected and set overflow rather
than accessing scratch out of bounds. `strategy="auto"` admits the dense path
only for a sufficiently compact declared key domain and uses a conservative
small-CPU crossover; otherwise it selects radix. The dense path currently owns
extent publication and therefore rejects `dispatch_state`. Neither strategy
silently falls back to a host round trip. Radix winner reduction assigns one
scan to each sorted key run; a few exceptionally long runs reduce parallelism
and should be treated as a separate workload shape when benchmarking.

`output_shape="dense_winner_table"` requires explicit `dense_atomic`, a
bounded `key_capacity`, and `telemetry=False`. It returns only a dense
source-index table with `0x7fffffff` for empty keys. The worklist front is not
replaced, and no compact extent, scan, compact, or winner-list materialization
is created.

`resolve_conflicts_from_mask(keys, active_flags, *, priorities=None,
ordinals=None, policy="first", key_capacity=...)` is the fixed-domain form of
that contract. `keys`, `active_flags`, and any attributes have worklist
capacity; inactive slots are ignored and winner values are original source
indices. It skips candidate compaction and attribute gathering. Omitting
`ordinals` uses source index as the deterministic final tie break and removes
the ordinal arbitration pass and buffer. This explicit low-level path requires
`telemetry=False`, returns only `dense_winner_sources`, reports an active
out-of-domain key through overflow, and does not imply that a generic dense
claim is faster than a fused workload-specific atomic kernel.
For `min_priority`/`max_priority`/`claim` without custom ordinals, CPU and CUDA
use a packed 64-bit priority/source arbitration route; signed priority order
and source-index tie breaking are preserved exactly. Vulkan uses the portable
32-bit multi-pass route. `DeviceConflictResult.arbitration_route` reports
`packed_priority_source_u64` or `portable_multi_pass`. The packed route removes
one arbitration dispatch and adds four scratch bytes per key; route selection
does not change the result contract.

#### `ti.algorithms.DenseConflictClaimTable(key_capacity, source_capacity, *, priority_range=None, policy="min_priority")`

Owns a packed dense claim table for callers that already have reset, producer,
and materialization kernels and therefore cannot benefit from a self-contained
multi-pass resolver. `policy` is `min_priority` or `max_priority`; source index
is the deterministic final tie break. A declared signed-i32 `priority_range`
selects a portable u32 encoding when the complete priority/source domain fits.
That route is supported on CPU, CUDA, and Vulkan. Wider or full-i32 domains use
u64 on CPU/CUDA; Vulkan rejects them explicitly and callers may retain
`resolve_conflicts_from_mask()` as the portable fallback.

The low-level functions are fusion points, not hidden dispatches:

- call `device_dense_conflict_reset_slot(claims, key)` for every key in an
  already ordered dense reset kernel;
- call `device_dense_conflict_begin(overflow, generation)` exactly once in the
  same reset kernel;
- call `device_dense_conflict_claim(*table.claim_arguments, key, priority,
  source)` directly in the candidate producer;
- call `device_dense_conflict_winner_source(*table.winner_arguments, key)` in
  the consumer/materializer; it returns `-1` for an empty key.

There is no device-wide barrier between reset and claim inside one kernel, so
they must remain globally ordered dispatches; each may be fused with existing
work on its side of that boundary. Invalid keys, sources, priorities, or a
forged capacity set sticky overflow without accessing the table. `reset()` is
the standalone convenience path. `statistics()` is an explicit synchronized
overflow/generation snapshot. `graph_args(name)` and `runtime_arguments(name)`
provide a stable symbolic Graph ABI with no replay allocation. The table owns
one packed value per key plus two i32 scalars; no decoded i32 winner table is
materialized.

`statistics()` and `snapshot()` are explicit synchronized observations.
`execution_report(dispatch=None, target="current")` additionally joins the
latest counters with a bounded-dispatch snapshot and reports useful, executed,
skipped, encoded, overflow, and exact-grid state. `memory_report()` reports
owned front/back, extent, counter, and reusable workspace bytes.

#### `ti.algorithms.DeviceWorklistSequence(args, *, workspace=None)`

Records exactly one transition over the symbolic bundle returned by
`worklist.graph_args(name)`: `prepare_next()`, `finalize_next()`, `select()`,
`resolve_conflicts()`, or `resolve_conflict_winner_table()`. Direct mode records
`prepare_next()` but intentionally rejects `finalize_next()`. Append the result with
`GraphBuilder.append_native()`. Staging is allocated before submission and the
compiled action neither allocates nor reads the count on host during
steady-state replay. The first execution may still compile kernels and prepare
native provider workspace.
The sequence fixes its conflict strategy, sort provider, and workspace at
materialization. It is immutable after compilation and its workspace is
serially reusable, not concurrently shareable.

Bind runtime values with `worklist.runtime_arguments(name)`. Atomic-producer
graphs also pass `include_capacity=True` because `append_arguments()` includes
a scalar capacity argument. With full telemetry,
`DeviceWorklistGraphArgs.observe(builder, name=...)` attaches counters to
terminal Graph observation; lean arguments reject observation rather than
materializing hidden state.
`decode_observation(mapping)` returns `DeviceWorklistStatistics` after ticket
completion. On Vulkan, an adjacent recorded `finalize_next()` and matching
bounded consumer automatically share a Graph-owned packet and remove the
consumer preparation dispatch. A matching producer-owned
`DeviceDispatchState` on both sides remains supported for explicit
finalize/select/claim packet publication. On CUDA, `launch_state` is only a
compatibility adapter for capacity, extent identity, and block geometry; the
exact Driver API 12.4 route reads the extent through Graph-owned controls and
does not consume the external packet. Inspect
`dynamic_work_capabilities()` for the selected physical route.

### Primitive Algorithms

#### `ti.algorithms.DeterministicScatterReducePlan(indices, num_groups)`

Builds an explicit reusable reduction topology from host-visible integer
destination indices. Valid sources are stably grouped by destination while
preserving source ordinal within each group; negative and out-of-range indices
are ignored. `plan.bind(values, output)` accepts matching one-dimensional
scalar or vector ndarrays/root-dense fields with component dtype
`i32/u32/i64/u64/f32/f64`, and reduces each group left-to-right in one indexed
dispatch on CPU, CUDA, and Vulkan. `binding.run()` executes it and
`binding.graph_action()` returns a native Graph action.

This is an opt-in reproducibility and qualification route. It never replaces
atomic scatter-add automatically and is not differentiable. Independent
concurrent execution requires independent bindings. The order is repeatable
for the same backend/build contract; the API does not promise identical bits
across backends/compiler modes or improved numerical accuracy. `report()`
exposes stable topology bytes, component shape, implementation route, and zero
ordered-value/workspace bytes. Atomic assembly remains the default performance
route; use this stable-serial plan only when reproducibility is required.

These functions return a workspace when a workspace object is useful for replay
or reuse. Pass an explicit workspace to keep scratch buffers and native plans
alive across frames.

| API | Purpose |
| --- | --- |
| `compact(values, flags, output, count, *, method="auto", workspace=None)` | Stable compact. Writes items whose `flags[i] != 0` into `output`, and writes the count to a device scalar. |
| `run_length_encode(keys, unique_keys, run_lengths, run_count, *, size=None, method="auto", workspace=None)` | Encode consecutive equal integer-key runs into unique keys and i32 lengths. |
| `unique(values, output, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | Select the first value from each consecutive equal-value run. |
| `unique_by_key(keys, values, unique_keys, unique_values, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | Select one key and the first payload from each consecutive key run. |
| `segmented_reduce(values, layout, output, *, op="sum", indices=None, method="auto", workspace=None)` | Segment sums or ndarray min/max with optional original indices. |
| `argmin(values, output, indices, *, count=None)`, `argmax(...)` | Write the extremum and first original index of a positive prefix. |
| `segmented_scan(values, layout, output, *, inclusive=True, op="sum", method="auto", workspace=None)` | Inclusive or exclusive sum within each segment. |
| `reduce(values, output, *, op="sum", method="auto", workspace=None)` | Reduce 1D `values` into scalar `output[0]`. `op` supports `"sum"`, `"min"`, and `"max"` where the selected backend supports them. |
| `histogram(values, bins, *, method="auto", workspace=None)` | Histogram integer values into fixed bins. |
| `transform(src, dst, *, scale=1, bias=0, method="auto", workspace=None)` | Compute `dst = src * scale + bias`. |
| `gather(src, indices, dst, *, method="auto", workspace=None)` | Indexed read: `dst[i] = src[indices[i]]`. |
| `scatter(src, indices, dst, *, method="auto", workspace=None)` | Indexed write: `dst[indices[i]] = src[i]`. |
| `scatter_add(src, indices, dst, *, method="auto", workspace=None)` | Indexed add: `dst[indices[i]] += src[i]`. |
| `bucket_builder(keys, values, offsets, output, *, method="auto", workspace=None)` | Build grouped output for integer bucket keys. |
| `grouped_reduce(keys, values, output, *, op="sum", method="auto", workspace=None, indices=None, extent=None)` | Sum or select extrema with optional original positions per integer key. |

Common limits:

- Inputs are expected to be dense, contiguous, and shape-compatible on native
  paths. Sparse and complex SNode trees are not treated as native-compatible.
- StructNdarray support is member-view based; whole tensor/member semantics are
  intentionally narrower than ndarray scalar paths.
- `scatter_add()` with duplicate floating-point targets can differ
  across backends because atomics do not guarantee the same accumulation order.

#### Consecutive RLE and Unique

RLE/Unique has deliberately explicit consecutive semantics. It never sorts or
hashes implicitly. Arbitrary input preserves run order; sorted input therefore
produces global sorted unique keys. `unique_by_key` selects the first payload
in each run. StructNdarray raw payloads are accepted by unique-by-key. Dense
MatrixField payloads currently require matching input/output shapes and
`ti.i32` elements.

The current RLE/Unique contract supports integer keys (`i32/u32/i64/u64`).
`size` is an optional Python integer selecting the active prefix
`[0, size)` of fixed-capacity storage. It defaults to the full input capacity;
`size=0` represents a logical empty input even though Taichi dense arrays
cannot have physical shape zero. Output capacity must still be at least the
physical input capacity.

`size` changes logical results but not physical scratch capacity or compact
dispatch extent: the boundary kernel clears the inactive tail and the compact
provider still processes fixed-capacity arrays. This avoids Graph rebuilds and
reallocations. If active sizes are usually much smaller than capacity, bucket
workloads by capacity or use smaller storage/workspaces.

`run_count`/`count` remains on device (one-element i32 ndarray or scalar i32
field). Only output entries below that count are defined; reading the count in
Python synchronizes that scalar. Input/output aliasing is rejected before
submission. These discrete operations reject Tape/FwdMode before writing.

`method="auto"` composes a boundary kernel with the existing CPU native,
CUDA driver-only, or Vulkan native compact provider; dense-field fallback uses
`field_scan`. `RunLengthWorkspace(max_items=None)` owns reusable flags and,
for RLE, start buffers. The minimum scratch is 4 bytes/item for Unique and
12 bytes/item for RLE, plus the selected compact provider's temporary storage.
One workspace is not safe for concurrent calls; give each concurrent producer
or Graph its own workspace.

#### Segmented Reduce and Scan

`SegmentedLayout` validates reusable topology on the host and normalizes it to
device-resident i32 offsets and segment IDs:

```python
layout = ti.algorithms.SegmentedLayout.from_offsets(
    np.array([0, 4, 4, 11], np.int32),
    capacity=16,
)
workspace = ti.algorithms.SegmentedWorkspace(
    max_items=16, max_segments=3
)
ti.algorithms.segmented_scan(
    values, layout, scanned, workspace=workspace
)
```

`from_offsets()` requires at least `[0, end]`, starts at zero, accepts
nondecreasing offsets and repeated offsets for empty segments, and treats the
last offset as `num_items`. `from_segment_ids(ids, num_segments, size=None,
capacity=None)` accepts a nondecreasing active prefix of IDs in
`[0, num_segments)`; missing IDs represent empty segments and the inactive
fixed-capacity tail is normalized to `-1`. Construction from a Taichi
array/field reads topology to the host and therefore synchronizes. Construction
is intended to be outside the hot loop; reuse does not read topology back.

The public properties are `encoding`, `num_items`, `capacity`,
`num_segments`, `max_segment_length`, and `topology_bytes`. Both operations
require matching scalar 1D plain ndarrays or root-dense fields with
`i32/u32/i64/u64/f32/f64` elements. Reduce output has exactly one element per
segment and must be disjoint from input. Scan output has exactly `capacity`
elements and may be exactly in-place or disjoint. Only the scan prefix below
`num_items` is defined; the padded tail is capacity storage, not another
segment. Matrix fields, StructNdarray views/raw payloads, and sparse SNodes are
not supported by the current contract. For ndarray min/max, auto and serial
use the same ordered device fold as Graph segmented reduction. Omit
`indices` to request just the value. Grouped reduction and fields require sum.

For sum, reduce `method="auto"` uses the grouped ndarray provider where possible and
the stable segment-local `serial` method for dense fields. Integer results are
exact; grouped floating sum can vary with backend atomic order, while explicit
`serial` follows stable left-to-right segment order. Reverse AD is supported
only by the grouped ndarray sum path; FwdMode and serial/dense-field AD reject
before writing.

Scan accepts `auto`, `serial`, and integer-only `global_scan`. Float scan
always uses stable left-to-right accumulation. Integer auto uses the
zero-scratch serial path on CPU/Vulkan and on ordinary short CUDA segments; it
uses global scan only for a CUDA layout with at least 65,536 active items and
a segment of at least 4,096 items. The coarse choice is observable through
`SegmentedWorkspace.last_scan_method`, and explicit `method=` remains
available for controlled tuning. Scan rejects automatic AD before writing.

`SegmentedWorkspace` reuses child scan/reduce plans and scratch.
`workspace_bytes_current` / `workspace_bytes_peak` exclude immutable
`layout.topology_bytes`. A short serial scan needs no workspace allocation;
global scan may allocate provider scratch and one value per segment. A
workspace is not concurrently shareable. Share the immutable layout but use
one workspace per producer or Graph.

### Device-Side Numeric Checks

These APIs launch device-side checks from Python scope and return a result
object whose read method synchronizes one scalar.

| API | Return | Purpose |
| --- | --- | --- |
| `count_if(flags, *, method="auto", workspace=None)` | `DeviceCheckResult` | Count nonzero predicate values. |
| `any_if(flags, *, method="auto", workspace=None)` | `DeviceCheckResult` | Check whether any predicate is true. |
| `all_if(flags, *, method="auto", workspace=None)` | `DeviceCheckResult` | Check whether all predicates are true. |
| `nan_count(values, *, method="auto", workspace=None)` | `DeviceCheckResult` | Count NaN values. |
| `inf_count(values, *, method="auto", workspace=None)` | `DeviceCheckResult` | Count infinite values. |
| `all_finite(values, *, method="auto", workspace=None)` | `DeviceCheckResult` | Check that all values are finite. |
| `index_bounds_check(indices, upper, *, lower=0, method="auto", workspace=None)` | `DeviceCheckResult` | Count integer indices outside `[lower, upper)`. Each finite fractional endpoint is rounded up to preserve the comparison. The resulting bounds must fit signed i32. |
| `max_abs(values, *, method="auto", workspace=None)` | `DeviceMetricResult` | Compute max absolute value. |
| `max_abs_delta(values, reference, *, method="auto", workspace=None)` | `DeviceMetricResult` | Compute max absolute difference. |

Result objects:

| Type | Methods / fields |
| --- | --- |
| `DeviceCheckResult` | `device_scalar`, `kind`, `to_int()`, `to_bool()`, `ok()` |
| `DeviceMetricResult` | `device_scalar`, `kind`, `to_float()` |

Limits:

- These calls are Python-scope native methods, not kernel-scope DSL functions.
- `to_int()`, `to_bool()`, `ok()`, and `to_float()` read one scalar back to the
  host and therefore synchronize that scalar.
- Check counts use i32 device scalars. Negative values mark an unrepresentable
  count: `to_int()` raises `OverflowError`; zero/nonzero tests through `to_bool()`
  and `ok()` remain valid. This does not impose a limit on total input size.
- Native routes cover dense ndarray, dense field, and supported StructNdarray
  member views. Non-dense and sparse SNode trees are not native check targets.
- Vulkan `max_abs` and `max_abs_delta` support `f32` and, with shaderFloat64,
  `f64`. The double-precision reduction requires no 64-bit atomics.

The same check functions are also available under `ti.algorithms.check`.

`PrimitiveSequence` and result-object Graph nodes export to AOT through the
shared `builtin/check_count` / `builtin/metric_reduce` v1 routes. Export currently
requires packed scalars and preserves device counts without Boolean conversion.
Metrics support f32/f64 on all three backends. Vulkan f64 requires shaderFloat64.
Outputs may be privately
reconstructed or explicitly named; preparation does not execute diagnostics.
See the [native algorithm AOT contract](native_algorithms.en.md).

### Workspaces

Reusable workspace classes:

```python
workspace = ti.algorithms.ReduceWorkspace(max_items=n)
ti.algorithms.reduce(values, out, workspace=workspace)
```

| Workspace | Used by |
| --- | --- |
| `SortWorkspace(max_items=None, device=None)` | `sort()`, `sort_by_key()` |
| `CompactWorkspace(max_items=None)` | `compact()` |
| `RunLengthWorkspace(max_items=None)` | `run_length_encode()`, `unique()`, `unique_by_key()` |
| `SegmentedWorkspace(max_items=None, max_segments=None)` | `segmented_reduce()`, `segmented_scan()` |
| `ReduceWorkspace(max_items=None, cache_native_plans=True)` | `reduce()` |
| `HistogramWorkspace(max_items=None, max_bins=None)` | `histogram()` |
| `TransformWorkspace(max_items=None, cache_native_plans=True)` | `transform()` |
| `IndexedCopyWorkspace(max_items=None, cache_native_plans=True)` | `gather()`, `scatter()` |
| `ScatterAddWorkspace(max_items=None, max_groups=None)` | `scatter_add()` |
| `BucketBuilderWorkspace(max_items=None, max_bins=None)` | `bucket_builder()` |
| `GroupedReduceWorkspace(max_items=None, max_groups=None)` | `grouped_reduce()` |
| `CheckWorkspace(max_items=None)` | device-side checks returning `DeviceCheckResult` |
| `MetricWorkspace(max_items=None)` | device-side metrics returning `DeviceMetricResult` |

Common fields and methods:

- `workspace_bytes_current`
- `workspace_bytes_peak`
- `clear()`

### Primitive Sequences

#### `ti.algorithms.primitive_sequence()`

Creates a replayable sequence of Forge-defined native primitives.

```python
seq = ti.algorithms.primitive_sequence()
err = seq.max_abs_delta(values, reference)
seq.prewarm()
seq.run()
print(err.to_float())
```

Common methods:

| Method | Purpose |
| --- | --- |
| `prewarm(repeat=1)` | Build and warm native plans without treating the run as a measured hot replay. |
| `run(repeat=1)` | Replay the recorded native sequence. |
| `scan(input_arr, *, executor=None)` | Add an in-place prefix-sum primitive. |
| `count_if(...)`, `any_if(...)`, `all_if(...)`, `nan_count(...)`, `inf_count(...)`, `all_finite(...)`, `index_bounds_check(...)` | Add device check primitives. |
| `max_abs(...)`, `max_abs_delta(...)` | Add metric primitives. |
| `sort(...)`, `sort_by_key(...)` | Add sort primitives where supported. |
| `reduce(values, output, *, op="sum", method="auto", workspace=None)` | Add a reduce primitive. |
| `histogram(values, bins, *, method="auto", workspace=None)` | Add a histogram primitive. |
| `transform(src, dst, *, scale=1, bias=0, method="auto", workspace=None)` | Add an affine transform/copy primitive. |
| `gather(src, indices, dst, *, method="auto", workspace=None)` | Add an indexed read primitive. |
| `scatter(src, indices, dst, *, method="auto", workspace=None)` | Add an indexed write primitive. |
| `scatter_add(src, indices, dst, *, method="auto", workspace=None)` | Add an indexed add primitive. |
| `compact(values, flags, output, count, *, method="auto", workspace=None)` | Add a compact primitive. |
| `run_length_encode(keys, unique_keys, run_lengths, run_count, *, size=None, method="auto", workspace=None)` | Add a consecutive RLE primitive. |
| `unique(values, output, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | Add a consecutive unique primitive. |
| `unique_by_key(keys, values, unique_keys, unique_values, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | Add consecutive unique-by-key with first-payload semantics. |
| `segmented_reduce(values, layout, output, *, op="sum", method="auto", workspace=None)` | Add a fixed-topology segmented sum. |
| `segmented_scan(values, layout, output, *, inclusive=True, op="sum", method="auto", workspace=None)` | Add an inclusive/exclusive segmented sum scan. |
| `bucket_builder(keys, values, offsets, output, *, method="auto", workspace=None)` | Add a bucket-builder primitive. |
| `grouped_reduce(keys, values, output, *, op="sum", method="auto", workspace=None)` | Add a grouped-reduce primitive. |
| `clear()` | Clear owned workspaces and captured native plans. |

Useful properties include `call_count`, `direct_plan_count`,
`fused_plan_count`, `fused_plan_method`, `workspace_bytes_peak`, and
`workspaces`.

Limits:

- Primitive sequences are for Forge-defined native primitives only.
- They are not arbitrary user native callbacks.
- Sequence contents must keep the underlying arrays/workspaces alive for replay.

### Diagnostics and Cache Helpers

| API | Purpose |
| --- | --- |
| `clear_default_workspaces()` | After submissions quiesce, clear default workspace caches isolated by Program and Python thread. |
| `legacy_helper_auto_fallback_enabled()` | Query whether legacy helper fallback is enabled. |
| `set_legacy_helper_auto_fallback_enabled(enabled)` | Enable or disable automatic legacy helper fallback. |
| `reset_legacy_helper_auto_fallback_policy()` | Restore the default fallback policy. |
| `legacy_helper_fallback_counting_enabled()` | Query fallback counting state. |
| `set_legacy_helper_fallback_counting_enabled(enabled, clear=False)` | Enable fallback counting and optionally clear existing counts. |
| `clear_legacy_helper_fallback_counts()` | Clear fallback counters. |
| `get_legacy_helper_fallback_counts(reset=False)` | Read fallback counters. |
| `clear_primitive_diagnostics()` | Clear primitive diagnostics. |
| `set_primitive_diagnostics_enabled(enabled, clear=False)` | Enable primitive diagnostics and optionally clear existing records. |
| `get_primitive_diagnostics(reset=False)` | Read primitive diagnostics. |
| `get_primitive_runtime_diagnostics(reset=False)` | Return a schema-v1 provider/dependency/fallback/counter/workspace snapshot without waiting for the device. |
| `get_primitive_workspace_statistics()` | Return schema-v1 Program provider bytes, aliases/errors, and logical per-thread default-cache statistics without waiting for the device. |

These helpers are intended for validation and deployment diagnostics. They are
not performance-critical hot-loop APIs. Provider invocation counts are complete
only for an interval where `set_primitive_diagnostics_enabled(True)` was active.
The `program_provider_bytes*` and `default_cache.logical_workspace_bytes_*`
fields returned by `get_primitive_workspace_statistics()` are different
ownership views that can refer to the same resource and must not be added.
`clear_default_workspaces()` is not supported concurrently with submissions
using the same workspace; stop producers and establish a quiescent boundary
first.

See also [Native algorithms](native_algorithms.en.md).

## AOT APIs

### `ti.aot.Module(arch=None, caps=None, *, compile_options=None, artifact_format=None)`

Current Forge AOT compilation is same-target only. Omitting `arch` uses the
active runtime architecture; an explicit value must equal the architecture
selected by `ti.init()`. A mismatch raises `TaichiRuntimeError` before creating
the backend builder. Forge does not silently replace the requested target and
does not currently claim cross-architecture compilation.

Formats use the target-qualified names `x64-bitcode`, `arm64-bitcode`,
`cuda-bitcode`, `x64-bitcode-library`, `cuda-bitcode-library`, `cuda-ptx`,
`cuda-cubin` and `vulkan-spirv`. Portable IR uses `unified-bitcode-library`.
Legacy names remain accepted with unchanged archive and cache identities.
See [artifact formats](aot_deployment_profiles.en.md) for architecture and support limits.

CUDA AOT uses an explicit artifact target instead of treating the build GPU as
the distribution contract. The default target is compute capability 80 with
PTX 70 (Ampere and newer). Select an exact deployment target with, for example,
`caps=[ti.DeviceCapability.cuda_compute_capability(86)]`. The target must be at
least 60 and must be supported exactly by Forge's bundled LLVM NVPTX backend.
Forge records both values in `aot_metadata.json`; the LLVM AOT loader validates
the active device and its selected PTX target before registering any kernel.
Choosing a newer target can enable target-specific codegen but deliberately
narrows the set of loadable GPUs. This mechanism uses the CUDA Driver API and
does not add a CUDART or CUDA Toolkit runtime dependency. CUDA LLVM AOT
artifacts created before this metadata contract must be rebuilt; the loader
rejects a missing sidecar rather than guessing requirements from the build
machine.

`artifact_format="cuda-ptx"` performs CUDA user-kernel LLVM optimization and PTX
generation at export time. Consumers load that PTX directly; driver compilation
and runtime initialization still occur. The default CPU/CUDA representation is
LLVM bitcode. `compile_options` provides frozen export-only compilation
overrides. See [Standalone AOT SDK](aot_sdk.en.md) for deployment, integrity and
support boundaries.

LLVM AOT schema 2 also preserves exact Graph storage-image formats (for example,
RGBA8 UNORM versus RGBA8 UINT). Rebuild schema-1 binary Graph artifacts before
loading them with this runtime; the existing metadata check rejects the old
schema before decoding. This artifact version is not a wheel/commit pin.

GFX AOT artifacts now preserve dense SNodeTree layout identity explicitly.
metadata.json stores every artifact-local root-buffer size, each field's tree
id, and each kernel's sorted tree dependencies. The C API loader allocates all
serialized roots and passes the recorded tree count to kernel registration;
it no longer assumes one root. The builder retains the resource closure of
exported kernels, Graphs and explicitly named fields, and compacts producer
tree IDs (including destroyed-tree holes) into contiguous artifact-local IDs.
The loader binds these to independently owned roots in each loaded module;
artifact IDs do not encode process-local tree generations. The
legacy C++ get_root_size() view still returns the first root; multi-tree
loaders must use get_root_sizes(). This support remains limited to dense AOT
fields; sparse SNode AOT is outside this contract.

AOT kernel-template instantiation accepts ndarray exemplars on CPU, CUDA, and
Vulkan. Supported exemplars are ordinary scalar/vector/matrix Taichi ndarrays,
C-contiguous NumPy arrays, and contiguous Torch tensors. The specialization
key records element dtype/shape, logical ndim, AOS contiguous byte stride,
gradient presence, and boundary mode. Runtime capacity is deliberately
excluded, so the same ABI at different lengths reuses one artifact. SOA or
structured ndarray views, non-contiguous host arrays, textures, and arbitrary
Python objects fail before compilation. Keys use the filesystem-safe
__tmpl__ convention; signatures over 180 UTF-8 bytes use a deterministic
SHA-256 key to avoid Windows path-length failures.

### Loading GFX artifacts

The GFX C API loader reads metadata and checks device capabilities when creating
a module. It reads and registers only the shaders needed by
`ti_get_aot_module_kernel()` or `ti_get_aot_module_compute_graph()`. Prepare these
handles before a latency-sensitive loop; replay does not read artifact files.
An invalid unused shader no longer prevents loading an independent valid kernel.
Payload failures are cached until the module is recreated and report
`TI_ERROR_CORRUPTED_DATA`; a missing exported name reports `TI_ERROR_NAME_NOT_FOUND`.

Directory files must remain unchanged and available until the module is
destroyed. Relative paths are resolved when opening the source. ZIP sources own
compressed data and expand individual requested entries; the caller may release
the input buffer after `ti_create_aot_module()` returns. Root buffers are still
allocated at module creation. Module/kernel handle lifetime and synchronization
requirements are unchanged; concurrent first lookup is not a new guarantee.
The legacy borrowed C++ `AotModuleParams.dir` path keeps eager shader reads.

### Explicit reverse kernels

`module.add_kernel(evaluate.grad, name="evaluate_backward")` exports a reverse
kernel. Omitting `name` uses `evaluate_grad`; the primal keeps `evaluate`.
Kernel templates and bound data-oriented methods also accept explicit `.grad`.
Bound owners are frozen for that export. Reusing a name for a different
specialization raises an error; repeating the same export is idempotent.

Dense-field forward and reverse kernels can be deployed through the C API as
ordinary kernels or an explicit AOT Graph on CPU, CUDA and Vulkan. Export and
call initialization, gradient clearing/seeding, primal, reverse and readback
in the required order. LLVM artifacts automatically include the SNodeTree
layouts actually referenced by exported kernels, including gradient storage;
the C API honors serialized tree IDs even when they are not consecutive.
`add_field()` remains available for explicit field publication.

This exports the existing backend reverse implementation. It does not serialize
Python `Tape`, recover overwritten primal history, or add Vulkan autodiff-stack
support. The deployment regression covers dense polynomial fields, separate
primal/gradient storage, repeated seeding and ordinary AOT Graph replay. The
C API is a separate native build; this does not change wheel SDK packaging.

### Explicit ndarray gradient bindings (0.7.0)

Export kernels with `ti.types.ndarray(..., needs_grad=True)` and export their
explicit `.grad` targets. Deployment uses additive C API extensions:

- `ti_launch_kernel_with_gradients_ext()` takes positional
  `TiNdArrayGradientBinding` descriptors.
- `ti_launch_compute_graph_with_gradients_ext()` takes named
  `TiNamedNdArrayGradientBinding` descriptors.

Each descriptor pairs a primal argument with a separate `TiNdArray` gradient.
The existing `TiNdArray` and `TiArgument` layouts are unchanged. Every argument
specialized with `needs_grad=True` requires a gradient binding, including the
forward kernel. Element dtype, element shape and logical shape must match the
primal and the exported ABI. Missing, duplicate, unknown and mismatched gradient
bindings fail before device submission; Graph checks cover all dispatches before
the first one runs. The original launch entry points reject a specialization
that requires unbound gradients.

The C++ wrapper exposes `Kernel::launch_with_gradients()` and
`ComputeGraph::launch_with_gradients()` using their stored primal arguments:

```cpp
forward.push_arg(x);
forward.push_arg(y);
backward.push_arg(x);
backward.push_arg(y);
std::vector<TiNdArrayGradientBinding> grads{{0, dx.ndarray()}, {1, dy.ndarray()}};
forward.launch_with_gradients(grads);
backward.launch_with_gradients(grads);
runtime.wait();
// For a Graph whose primal arguments are named x and y:
// graph.launch_with_gradients({{"x", dx.ndarray()}, {"y", dy.ndarray()}});
```

Before launch, initialize primal storage, clear input gradients and seed output
gradients as required by the computation. These operations are explicit; launch
does not clear or seed gradients. Descriptor arrays need only survive the call,
but primal and gradient memory, the module and runtime must remain valid until
execution completes. Rebind or release memory after synchronization.

Independent native deployment tests on Windows CPU, CUDA and Vulkan cover f32
scalar/vector/matrix elements, explicit forward/reverse calls, ordinary AOT
Graph replay, zero and negative seeds, rebinding and retirement. This does not
add Python `Tape` serialization, arbitrary ndarray views, or a JIT Graph gradient
binding API. JIT Graph preparation rejects ndarray gradient specializations;
Python direct kernel autodiff remains available. Vulkan autodiff-stack support
is unchanged.

## Kernel and Graph APIs

Dense Field-specific layouts, lifetime, concurrency, AD, and backend behavior
are documented in [Dense Field Graph](dense_field_graph.en.md).

### `GraphBuilder.reduce(values, output, *, count, capacity=None, op="sum", indices=None, absolute_tolerance=None, relative_tolerance=None, label=None)`

Reduce the first `count` elements of `values` into `output[0]`. Each replay
overwrites this element. A later dispatch can read it on the same device.

```python
values = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "values", ti.u32, ndim=1)
peak = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "peak", ti.u32, ndim=1)
builder = ti.graph.GraphBuilder()
builder.reduce(values, peak, count=67, op="max")
graph = builder.compile()
```

- CPU, CUDA and Vulkan support `sum`, `min` and `max`. Use disjoint rank-one scalar arrays with matching `i32`, `u32`, `f32`, `i64`, `u64` or `f64` elements. A fixed count must be in `[1, 2**31 - 1]`. Vulkan needs the corresponding 64-bit shader capability. Floating-point 64-bit extrema also need shaderInt64 for bit comparisons.
- Integer sums wrap at the element width. Floating sums allow reassociation and require explicit finite, nonnegative absolute and relative tolerances, at least one positive. Other operations require zero or omitted tolerances.
- Floating extrema ignore NaNs when any number is present, return NaN for all-NaN input and order negative zero below positive zero. For fixed counts CUDA retains its specialized i32 and f32 sum recipes. The portable path uses disjoint stripes and a Graph-owned intermediate for counts above 32.

#### Reduce a variable prefix

Reuse the two array symbols above and supply a public i32 scalar. A preceding
dispatch is optional. Allocate at least `capacity` inputs and one element per
output. The count and array names must be distinct.

```python
n = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n", ti.i32)
winner = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "winner", ti.i32, ndim=1)
builder = ti.graph.GraphBuilder()
builder.reduce(values, peak, count=n, capacity=65, op="max", indices=winner)
graph = builder.compile()
```

For a positive i32 capacity, every submission clamps the signed i32 count to
`[0, capacity]` once. All reductions, `dispatch_bounded` and ordinary
dispatches using that name see the same value. Conflicting capacities fail.
Shorter prefixes never read the old tail. Ties select the smallest original
index. Check the index before gathering. Empty sums write zero. Empty extrema
write NaN for floats or the largest (min) or smallest (max) representable
integer. Empty or all-NaN extrema write index −1.

The CPU folds in order. CUDA and Vulkan use one 64-lane workgroup per
reduction and combine only live stripes. The kernel runs even for zero
elements, with no persistent scratch. Vulkan f64 arrays require both
shaderFloat64 and shaderInt64. This path makes no throughput guarantee.

Use `Module.add_execution_plan` for a flat graph with public buffers. Plan
version 30 retains the existing `bounded_count` guard. Raw `add_graph`
cannot preserve it. The [example](../../python/taichi_forge/examples/graph/prefix_reduction.py)
transforms the prefix, computes the sum and both extrema, then reads the winning
attribute on device. The [Runtime consumer](../../tests/python/aot/graph/aot_prefix_reduction_probe.py)
prepares fixed bindings and a second instance with `mutable_parameters=("n", "gain")`.

#### Locate extrema and gather properties

The following ordinary calls and Graph recording are independent. Use
`ti.algorithms.argmax` and `op="max"` for maxima. Omitting `count` in an
ordinary argmin or argmax reduces the entire nonempty input.

```python
import numpy as np

layout = ti.algorithms.SegmentedLayout.from_offsets(np.array([0, 3, 3, 6], np.int32))
values = ti.ndarray(ti.f32, 6)
values.from_numpy(np.array([4, 1, 1, 7, -2, 5], np.float32))
best, index = ti.ndarray(ti.f32, 1), ti.ndarray(ti.i32, 1)
spans, indices = ti.ndarray(ti.f32, 3), ti.ndarray(ti.i32, 3)

ti.algorithms.argmin(values, best, index, count=6)
ti.algorithms.segmented_reduce(values, layout, spans, op="min", indices=indices)

builder = ti.graph.GraphBuilder()
builder.reduce(values, best, count=6, op="min", indices=index)
builder.segmented_reduce(values, layout, spans, op="min", indices=indices)
```

The minimum is −2 at index 4. The segment values are [1, NaN, −2] with
indices [1, −1, 4]. Ties always select the smallest **original** zero-based
index, including across stripes. Infinities are numbers. Negative zero
precedes positive zero. All-NaN inputs and empty floating segments yield
(NaN, −1). An empty integer segment yields the dtype maximum for min or
minimum for max, with index −1. A real candidate at that same limit has a
valid index. Always test `index >= 0` before reading a property.

Use disjoint rank-one scalar ndarrays. The value output retains the input
dtype. Indices are i32. Global calls overwrite element zero of both outputs.
Each segment overwrites one entry of each output, even without a hit. Ignore
padding beyond the last offset. The indexed global Graph accepts symbolic
arrays or fixed arrays. Segmented Graph calls retain fixed arrays and a
host-published immutable layout. For AOT name the fixed arrays in
`source_bindings`. Offsets are reconstructed from the archive. The indexed
forms support neither sum nor automatic differentiation.

Run `python -m taichi_forge.examples.graph.extremum_location --arch cpu --archive points.tcm`
or select `cuda` or `vulkan`. The example produces gaps and loads business
point IDs in the same Graph. On replay the first tied gap increases to 6 and
the last segment becomes all NaN. The global and first-segment minima both
select index 2 (ID 208). The last segment clears its ID to −1.

### Selecting a point per unordered key

Use any one of these calls with i32 keys, matching scalar values and a dense
output of one value per group. Each optional i32 index refers to a position
in the current input. After compaction, use the matching compacted attribute
table. Guard each lookup with `index >= 0`.

```python
extent = ti.DeviceExtent(7)
extent.set(7)
ti.algorithms.grouped_reduce(keys, gaps, output, op="min", indices=indices, extent=extent)
ti.algorithms.DevicePrefix(gaps, extent).grouped_reduce(keys, output, op="min", indices=indices)
builder.keyed_reduce(keys, gaps, output, op="min", indices=indices, extent=extent)
```

Min and max accept f32, i32, u32, f64, i64 and u64 on CPU, CUDA and capable
Vulkan devices. Vulkan 64-bit extrema require shaderInt64 and f64 also needs
shaderFloat64. Use disjoint rank-one ndarrays and the default method.
Keys outside `[0, output.shape[0])` are ignored. Equal extrema select the
earliest input, with −0 below +0. Numbers including infinities outrank NaN.
Each replay overwrites every group. Empty and all-NaN groups return −1 with
NaN for floats or the integer reduction identity.

Omit `extent` to read the full capacity. A producer can call
`ti.device_extent_publish(state, capacity, n)` with `extent.state` in a kernel.
The consumer reads only the active prefix, preserves overflow and requires
the same positive capacity for keys, values and extent. The indexed and
bounded paths use a single device writer. The native sum and recorded
DevicePrefix sequence APIs retain their existing scope. Extrema are forward only.

Run `python -m taichi_forge.examples.graph.keyed_extrema --arch cuda --archive keyed.tcm`
(or select `cpu` or `vulkan`). The Graph retains the arrays. Name them, including
the state when used, in `source_bindings` for AOT. Shrinking from seven points
to four excludes ID 409 in slot four. Group zero selects ID 305 instead.

### `GraphBuilder.dispatch(kernel, *args, template_args=None, label=None)`

`Sequential.dispatch()` provides the same keyword-only `template_args` and
`label` parameters. `template_args` binds a data-oriented `self`, a Field, or another
`ti.template()` parameter at graph definition/compile time. These objects do
not become `Graph.run()` runtime arguments.

```python
builder.dispatch(
    solver.step_kernel,
    slot_arg,
    template_args={"self": solver, "state": solver.state},
)
graph = builder.compile()
graph.run({"slot": 3})
```

Contract:

- Every `ti.template()` parameter must be provided by kernel argument name.
  Unknown, missing, or ordinary scalar/matrix names raise
  `TaichiCompilationError` while the graph is built.
- A Field closed over by a kernel or bound through `template_args` is a
  definition-time binding. Its contents may change between runs, but that
  static Field does not appear in the runtime argument dictionary.
- A JIT Graph `ArgKind.NDARRAY` runtime slot accepts a compatible `ti.ndarray`,
  canonical compact dense scalar/vector/matrix Field, or explicit
  `ti.ndarray_view()`. Graph creates the runtime storage argument
  automatically. Dtype, ndim, element-shape, or layout mismatches fail
  explicitly without copying or implicit staging. AOT Graph currently still
  requires an owning Ndarray.
- Dense Field dependencies are tracked by SNodeTree id and generation.
  Destroying a referenced tree invalidates the Graph; a later tree that reuses
  the numeric id does not revive it.
- An ndarray or texture may provide a compile exemplar in `template_args`, but
  it still needs a matching `ti.graph.Arg` and a real runtime resource in each
  `run()` call.
- An ndarray exemplar must match the symbolic Arg's dtype, ndim, and element
  shape.
- Lazy CUDA memory/offload recipe sources retain a shallow snapshot of
  `template_args` (including `self`) for candidate compilation. No object or
  Field storage is cloned or serialized. Keep definition-time attributes
  unchanged while searching; changed candidate semantics are rejected against
  the frozen baseline. Changing Field contents in place is supported.
- CUDA complete-recipe search supports template-specialized ndarray stencils
  and exact pointwise dense-Field range-phase fusion, including `self.field`.
  Field staging, sparse template traversal, cross-lane phase fusion, and mixed
  captured-Field/runtime-ndarray fusion without a proven alias contract remain
  outside this subset. Their baseline execution is unaffected. Template
  parameters are not new CompileIQ axes; providers operate on specialized IR.
- `kernel` is normally a decorated primal kernel. An explicit `kernel.grad`
  object is also accepted for a manually managed gradient Graph; run that
  Graph outside `ti.ad.Tape()` / `ti.ad.FwdMode()`.
- `label` is an optional invocation label (for example,
  `"sweep=3/color=red"`). A label is kept on the Graph dispatch rather than
  the shared compiled kernel. It prevents that dispatch from being composed
  with another dispatch, but it does not disable CUDA/Vulkan backend replay.
  Labels remain stable task metadata; per-replay timing or event evidence
  requires explicit telemetry/profiling rather than an ordinary launch path.

### Task manifests and dispatch labels

`kernel.task_manifest(*args, **kwargs)` returns an immutable tuple with one
`OffloadedTaskManifest` for every compiled backend task in the selected
specialization. `Graph.task_manifest()` returns the corresponding
`GraphTaskManifest` tuple for a Graph containing one JIT CGraph segment.
Graphs with native, observation, or structured-control nodes reject this
query until those node kinds share one serializable task list.

Each manifest separates compiler-requested, backend-selected, and proven
actual grid/block geometry. CPU leaves GPU-shaped selected/actual values
unset and reports `actual_geometry_kind="cpu_runtime_scheduler"`. A Vulkan
device-indirect dispatch reports its static selected capacity but leaves
actual grid/block unset with `actual_geometry_kind="runtime_indirect"`, since
the device packet determines each invocation without host readback. Static
and dynamic shared-memory byte counts are reported separately. Ordinary CUDA/Vulkan
range tasks whose workload is proven from host arguments report
`actual_geometry_kind="host_argument_bound"`: selected grid is the compiled upper
bound and actual grid is unset because it depends on invocation/preparation arguments;
the block size retains its selected value. The
`range_mapping` field is `cpu_scheduler`, `grid_stride`,
`device_bounded_grid_stride`, `one_to_one`, or `not_applicable`. The CUDA
device-bounded mapping has a device-loaded logical end while retaining a
saturation-capped grid-stride worker envelope. In particular, `one_to_one` is a compiler proof that reducing
an indirect grid also reduces the logical range indices visited by the task;
ordinary GPU range kernels remain grid-strided.

`range_bounds` describes the final physical task and is `None` for non-range
tasks. Each `begin/end` reports `constant_i32` (a signed constant),
`global_tmp_i32` (a byte offset loading an i32), or `unknown` (`value=None`,
including argument/shape expressions without a modeled source). These facts
do not certify that reducing the grid is safe. CPU scheduler demotion can also
change the physical range relative to the source loop. Two constant bounds
produce `constant_range_size` using a 64-bit difference, with empty or reversed
intervals reporting zero. Reporting adds no device readback or synchronization.
Host-bound selection also covers constant addition, subtraction and multiplication
over supported scalar/shape bounds. This common affine path uses a normalized
transform and input interval. Composite bounds also support `min`/`max`, addition,
subtraction and division by a positive compile-time integer. Their frozen DAG
checks each original i32 arithmetic step, including signed floor division; a
later clamp cannot hide an earlier overflow. Unsupported or overflowing bounds
retain the original grid. The descriptor never reads device memory. CPU keeps
its existing scheduler; CUDA/Vulkan can also eliminate the serial transport of
immutable begin/end expressions. Mutable prepared parameters retain the compiled
envelope when they overlap any bound input.

CUDA's `empty_group_elision="cuda_block_collective"` retains the participating
lanes of shared-memory operations and verified block/warp synchronization,
shuffles and ballot/all votes. It removes whole empty blocks only when immutable
host bounds are nonnegative, ordered and aligned to the selected block size.
The block size and computation inside productive blocks remain unchanged. Empty
ranges retain one block; larger workloads retain grid-stride coverage. Unknown
calls, physical-thread queries, BLS, auxiliary regions and TLS combinations remain
conservative. This proof does not qualify device-range controllers, Vulkan, or
capture updates with mutable bounds.

See the [0.7.3 upgrade guidance](release_notes.en.md#073) for the current LLVM/GFX
metadata, JIT cache and native ABI versions used by task layouts and entry policies.
Re-export older candidate artifacts and use a paired frontend and runtime package.

CUDA's selected device-range task policy can now be consumed by an ordinary
flat `Graph.run()` recording and by a borrowed-domain `Graph.prepare()`.
It reuses the compiled payload and inserts one device controller and 48 bytes
of control storage per selected task. The controller reads that task's frozen
range snapshot, preserves the logical loop bounds, and caps the physical grid
at the existing compiled/device limit. Ordinary recordings borrow the runtime
temporary workspace; independent instances keep their private workspace.
This remains an explicit internal task-plan policy, with no default change.
`Module.add_execution_plan()` can export the selected policy. Ordinary and selected
entries with identical effective code share their payload, while each instance keeps
its own control storage. A native WHILE's prefix, body and suffix can also compose
in one recording for JIT, AOT and independent instances; repeated conditions retain
separate controls for each physical capture site. Masked, branch, parallel and
binding-frame combinations remain outside this qualification. An unavailable
recording cannot silently run with a different range strategy. This is not a
general application speedup claim.

`task_id` is stable for the same specialization cache identity, task ordinal,
task kind, compile configuration, device capabilities, and backend. It is not
a cross-backend, cross-configuration, or cross-release identifier. Manifest
objects are read-only observations: querying them may compile a cold
specialization, but it does not launch work, allocate device telemetry, copy
memory, synchronize, or override launch geometry.

Use `label=` on `GraphBuilder.dispatch()` / `Sequential.dispatch()` when the
same compiled kernel represents different sweeps, colors, or phases. For an
ordinary direct call, `ti.profiler.dispatch_label("phase=...")` is a nestable,
thread-local context manager. Labeled kernel-profiler and optional NVTX names
retain the original task name and append `tf.task=<task_id> label=<label>`.
Labels reject NUL and line breaks; there is no fixed byte-length limit.
`AOT Module.add_graph()` still rejects labeled Graphs. The separate
[`Module.add_execution_plan()`](aot_sdk.en.md) path preserves kernel labels in
its persistent operations and preparation context, without automatically enabling
per-kernel profiling during fixed replay.

### Direct-kernel `TaskLaunchPolicy`

For actual JIT shader export, optional pre-pipeline SPIR-V validation and
independent pipeline-cache controls, see [Vulkan diagnostics](vulkan_diagnostics.md).

`kernel.with_launch_policy(policy)` creates a reusable view of a direct JIT
kernel without changing ordinary calls to that kernel. On CUDA/Vulkan it requests
a uniform block size for one or more eligible top-level parallel range tasks:

```python
tuned = update.with_launch_policy(
    ti.TaskLaunchPolicy.block(256, mode="require")
)
report = tuned.report(x, y)  # may compile; never enqueues work
assert report.status == "applied"
tuned(x, y)
```

`TaskLaunchPolicy.auto()` retains compiler/backend selection. A `hint` requests
a block size but preserves an explicit source-level
`ti.loop_config(block_dim=...)`; its report then uses
`status="hint_not_applied"`. A `require` must resolve to the requested block or
fails before device enqueue. `block_dim` accepts values from 1 through 1024
that are powers of two or multiples of 32, matching Taichi's existing loop
configuration contract; device and kernel resource limits may still reject a specialization.
The report exposes the immutable policy, backend, status/reason, and the
task manifests containing requested, selected, and actual geometry.
`report.resources` adds one immutable `TaskLaunchResourceReport` per task. It
reports compile-time shared-memory use, the source and value of an exposed
backend block limit, representative geometry-valid block sizes, and a
structured reason when a requested candidate was not selected. These sizes
are probes, not tuning recommendations. CUDA register/local-memory allocation
requires a materialized native function, while SPIR-V register allocation is
driver owned; the no-submit report leaves those fields as `None` and explains
why instead of launching a profiler query.

This contract is deliberately narrower than a raw CUDA/Vulkan launch API. It
does not expose grid truncation. Primal direct-JIT kernels may contain multiple
ordinary range, ndarray or demotable dense Field loops; the uniform request
applies to each, preserving serial prefixes, task dependencies and epilogues.
Hints preserve source-owned blocks per loop; requirements check every loop.
Mixed selections and rejection reasons are reported per task. Direct policy
wrapper integration with Graph/AOT/autodiff, and sparse/mesh traversal, remain
outside this contract. If the policy actually
changes the block size, kernels using `SharedArray`, block barriers, or other
block-sensitive intrinsics fail closed. A source-owned block declaration that
already equals a `require` remains valid because the policy does not change its
geometry.

Compile-time `[block-advice]` messages concern proven independent short loops,
such as work that fits within one subgroup while the explicit block reserves
additional idle lanes. They identify the kernel/task and suggest a value while
retaining the user's configuration. They do not claim measured speedups, and
neither multiple tasks nor a different heuristic preference alone triggers a
warning. Warm execution does not repeat the advice; cache hits need not recreate
it. CPU has no GPU block advice. Existing log levels control its visibility.

On CPU, `hint` reports `fallback_auto` and uses the normal worker scheduler;
`require` fails rather than inventing GPU geometry. A cold CUDA/Vulkan policy
specialization must be prepared on the Python main thread. Call
`tuned.report(...)` before launching it concurrently from worker threads.
Validation is performed once without submission; warm calls reuse the normal
launch path and allocate no telemetry buffer. Each distinct policy is a normal
compiled specialization, participates in the runtime specialization budget
and offline-cache identity, and must be prepared again after `ti.reset()`.
Block tuning is backend- and workload-specific, so always compare against
`auto` with end-of-work synchronization.

The internal qualification-owned workload-profile path also accepts Vulkan.
Its exact record identity includes the device/driver UUIDs, driver version,
subgroup capabilities, physical workgroup limits, the actual JIT shader hashes,
and workload/IR/oracle/replay identities. Vulkan profiles use `spirv_identity`;
CUDA's existing `ptx_identity` records retain their identities. Vulkan candidates
are drawn from 32/64/128/256/512 and filtered by compiled shader semantics and
device limits. Shared-memory and synchronization constraints still apply.
Records require correctness evidence, at least five independent AB/BA blocks,
a worst candidate/baseline ratio below one, and explicitly synchronized
`completion_time` evidence. Enqueue time or occupancy alone cannot admit a
record. These are qualification-tool inputs, not measurements made by ordinary
kernel calls. Missing/rejected records retain the compiler default, cache
directories are isolated, and pre-enqueue specialization failures retain their
reason in the report. This does not enable Graph/AOT launch-policy tuning.

### Complete Graph execution-recipe search with modified CompileIQ

Use `GraphBuilder.freeze()` and the public whole-Graph objects
`GraphOptimizationTarget`, `GraphSearchBudget`, `GraphRecipeHandle`,
`GraphRecipeManifest`, `GraphRecipeSearchStrategy`, `GraphWorkloadContext`,
`GraphEvaluationContract`, `GraphBackendEnvironment`,
`GraphOptimizationDecision`, and `GraphOptimizationReport` for new code:

```python
definition = builder.freeze()
target = ti.graph.GraphOptimizationTarget(
    objectives=(("device_time_ns", "min"), ("materialized_memory_bytes", "min")),
)
workload = ti.graph.GraphWorkloadContext({"case": "representative-a", "size": n})
evaluation = ti.graph.GraphEvaluationContract(
    {"timing": "steady-replay", "synchronize": "after-sample"}
)
environment = ti.graph.GraphBackendEnvironment(
    {"backend": "cuda", "device": device_identity, "driver": driver_identity}
)
session = definition.search_recipes(
    engine="compileiq",
    target=target,
    budget=ti.graph.GraphSearchBudget(evaluation_limit=32, repeat_count=3),
    strategy=ti.graph.GraphRecipeSearchStrategy(mode="staged"),
    workload_context=workload,
    evaluation_contract=evaluation,
    backend_environment=environment,
)
decision = session.run(evaluator)
json_facts = decision.report.to_json()
human_summary = decision.report.to_markdown()

if decision.status == "selected":
    materialized = definition.materialize(decision.selection)
    portable_selection = decision.selection_artifact.to_dict()
```

`evaluator(graph, recipe_handle)` returns named finite metrics. The reserved
`materialized_memory_bytes` metric is filled from the observed physical
manifest when requested. Compatible independent fragments may be composed into
one candidate up to the evaluation budget. Public recipe summaries never expose
raw provider, block, tile, padding, lane, workgroup, or PTXAS knobs. Multi-
objective results retain a Pareto frontier; declaration order is only a
deterministic final preference. Runtime `auto` and ordinary compile remain
unchanged.

`decision.status` is `selected`, `resumable`, `no_feasible_candidate`, or
`failed`; `decision.next_action` distinguishes applying a selection, resuming
from `decision.checkpoint`, and reviewing incomplete or failed evidence. Resume
must recreate the same definition, provider set, target, workload, evaluation,
and backend-environment contracts. The report embeds a summary of the original
CompileIQ facts, Pareto trade-offs, recipe/physical annotations, structured
failures, termination reason, provenance, and the checkpoint. JSON is the
canonical fact source; Markdown is generated from it.

Persist `decision.selection_artifact`, not a Python materializer. A new process
recreates an equivalent frozen definition and provider catalog, calls
`check_recipe_applicability(...)` with current workload/evaluation/environment
facts to decide whether old measurements still apply, and calls
`resolve_recipe(artifact, providers=...)` to reconstruct the structurally
identical recipe. Contract drift is explicit; Forge never unpickles executable
objects. This is report, search, and selection reuse, not AOT binary reuse.

`ti.graph.compileiq_recipe_search(graph)` is the lower-level complete-recipe
API for callers that manage batches, checkpoints, and materialization contexts
directly. The Graph must be backed by a frozen `GraphDefinition`; the API uses
that definition's whole-Graph catalog and has no fallback to the historical
family executable-space adapter. A Graph without a definition is rejected
instead of exposing map width, control route, provider, block, workgroup, or
backend parameters to CompileIQ. Exact fusion partitions, memory staging,
structured control, recording topology, and other low-level decisions remain
available to Forge materializers and may be composed when their fragments are
compatible. The modified CompileIQ boundary receives only complete opaque
recipe tokens, and materialization always crosses the definition-owned
transactional context.

CompileIQ evaluates complete recipes, not raw workgroup, register or PTXAS parameters.

The modified CompileIQ wheel is accepted by the V2 protocol/capability contract,
not by an exact fork commit or wheel hash. The installed Python source identity
is nevertheless recorded and bound to checkpoints, so code drift invalidates
resume rather than silently reusing measurements.

### Device-resident bounded workloads with `DeviceExtent`

`ti.DeviceExtent(capacity)` owns one stable two-element `i32` device state: a
bounded count and sticky overflow status. The capacity, runtime generation,
and allocation identity are immutable, so the same state can be passed to
ordinary kernels, JIT Graph ndarray arguments, and existing Forge primitives
that write a one-element count ndarray:

```python
extent = ti.DeviceExtent(capacity)

@ti.kernel
def publish(requested: ti.i32, state: ti.types.ndarray()):
    ti.device_extent_publish(state, capacity, requested)

@ti.kernel
def consume(state: ti.types.ndarray(), out: ti.types.ndarray()):
    for i in range(capacity):
        if i < ti.device_extent_count(state):
            out[i] = i

publish(requested_count, extent.state)
consume(extent.state, output)
```

`device_extent_publish()` is a single-writer Taichi-scope operation. It stores
`min(max(requested, 0), capacity)` and sets overflow when clamping is needed,
without host observation. `device_extent_overflowed()` reads the status in
Taichi scope. `extent.reset()` clears both values on device. For an existing
producer that writes element zero directly (including a compatible primitive
called with `extent.count`), `extent.normalize()` enqueues one small clamp and
status kernel without readback. Integrating `device_extent_publish()` into a
producer avoids that extra launch and is preferred on hot paths.

`extent.runtime_arguments("extent")` returns a zero-copy runtime mapping for a
Graph ndarray argument. Count churn keeps the same binding and therefore does
not require Graph reconstruction or workspace allocation. `snapshot()` and
`check()` are explicit host observation boundaries; `check()` raises on
overflow. Bindings fail closed after `ti.reset()` or owner replacement.

`DeviceExtent` does not by itself change a kernel's grid or suppress a command.
A current consumer may use the bounded count inside a fixed-capacity kernel;
backend-specific exact-indirect or masked-capacity dispatch remains a separate
capability and must not be inferred from this state object.

`extent.dispatch_state(block_dim)` creates a 16-byte
`DeviceDispatchState` for a producer and one bounded consumer. Passing it as
`dispatch_state=` to `DevicePrefix.compact()` and as `launch_state=` to
`GraphBuilder.dispatch_bounded()` lets the Vulkan compact scatter publish the
count and indirect grid together. This removes the consumer-side packet
preparation dispatch. CPU and CUDA do not consume the packet; CUDA uses its
exact logical range and may select 12.4+ adaptive physical control. The state, extent,
capacity, and block dimension must match and stale
runtime generations fail closed.

New recorded worklist pipelines normally do not need that adapter. When an
adjacent `DeviceWorklistSequence.finalize_next()` publishes the same extent,
Graph lowering supplies a Graph-instance-owned four-u32 packet to the
producer, records no preparation dispatch, and reuses that packet for
consecutive consumers with the same capacity and block dimension.

Under the default Vulkan JIT policy, ordinary scalar/ndarray dispatches
may separate the recorded finalizer and the first consumer. The compiler
checks their effects. Before replay, the Graph checks that the actual
writers cannot alias the extent. A proven read of the count is safe.
Uncertain effects, extent writes, overlapping storage, control boundaries and unqualified
producers retain preparation. No payload changes order. The handle and
logical dispatch count describe the conservative recording. Inspect
`compiled_task_count` on `graph.execution_stats()` for the last execution.
Opt-in submission telemetry uses the conservative recording. Set
`TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY=reuse_consecutive` at build time
to compare the adjacency-only policy. Both recordings can retain argument
storage once exercised. `DeviceDispatchState` remains supported for
explicit packet producers and backward compatibility.

### Graph-owned private ndarray storage

`GraphBuilder.private_ndarray(name, dtype, shape)` declares address-stable
storage owned by each compiled Graph instance. The returned symbolic ndarray
can be passed to ordinary dispatches, but its name is removed from the public
run schema and callers must not bind it:

```python
builder = ti.graph.GraphBuilder()
scratch = builder.private_ndarray("scratch", ti.f32, count)
builder.dispatch(stage, input_arg, scratch)
builder.dispatch(consume, scratch, output_arg)
graph = builder.compile(workspace_lanes=2)
graph.run({"input": values, "output": result})
```

`Sequential.private_ndarray()` provides the same contract for a recorded
provider region. A provider that constructs a `RecordableGraphAction` directly
can place `ti.graph.GraphOwnedNdarray(dtype, shape)` in `fixed_bindings`.
Materialization happens per Graph instance, identical declaration objects are
shared across composed regions, and memory appears in
`execution_stats().memory.persistent_internal_storage_bytes`.

Mutable private storage is exclusive by default. An asynchronous replay keeps
its lane leased until the completion fence retires; `workspace_lanes=N`
materializes independent copies for genuine overlap. Set
`exclusive_submission=False` only for storage whose contents are immutable
during every overlapping submission. Runtime reset, duplicate bindings, public
argument injection, and stale instance reuse fail closed.

### Bounded and ordered segmented Graph dispatch

`GraphBuilder.dispatch_bounded()` accepts exactly one dynamic-count source:
a symbolic `extent=` backed at run time by the matching `DeviceExtent`, or a
host-known symbolic i32 `count=`. `capacity` is fixed when the Graph is built.
The payload must include the chosen count argument and have exactly one
provable scalar range task. A device-known payload must mask its semantic body
with `ti.device_extent_count(extent)`:

```python
handle = builder.dispatch_bounded(
    consume,
    extent_arg,
    input_arg,
    output_arg,
    extent=extent_arg,
    capacity=capacity,
    block_dim=128,
    physical_grid="extent",
)
graph = builder.compile()
graph.run({"extent": extent, "input": values, "output": output})
```

`physical_grid` is a per-dispatch policy. `"auto"` keeps the backend's
conservative default, `"extent"` requires physical work to track the clamped
device extent without host readback, and `"capacity"` records the explicit
fixed-capacity baseline. `ti.graph.bounded_dispatch_capabilities(policy)`
reports the route for the same policy before construction. An unavailable
explicit `"extent"` route fails closed instead of silently becoming a capacity
launch.

For a host count, use the same symbolic i32 as the sole loop bound and as
the kernel argument. Every use of that name in the graph, including ordinary
dispatches, sees `min(max(raw, 0), capacity)`. Bounded consumers must agree on
one positive i32 capacity. Use a separate symbol to pass an unclamped value.
Booleans, floats and integers outside signed i32 are rejected before launch.
On JIT, `handle.snapshot(raw)` reports the useful count and flags either end
of the clamp as overflow. The logical range is exactly `[0, n)`. Zero executes
no loop iterations. CPU scheduling and GPU setup, grid rounding or striding
can still occur. Allocate enough storage for each kernel's accesses at capacity.

```python
n = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n", ti.i32)
builder.dispatch_bounded(transform, n, x, y, count=n, capacity=65)
builder.dispatch_bounded(reduce_prefix, n, y, state, count=n, capacity=65)
module.add_execution_plan("batch", builder.compile())
```

In a separate Runtime process, bind ordinary arrays from the loaded module's
runtime. This example serializes submissions so the parameter frame is free.

```python
plan = loaded.execution_plan("batch")
args = dict(n=70, x=x, y=y, state=state)
with plan.prepare(loaded, args) as fixed:
    fixed()
with plan.prepare(loaded, args, mutable_parameters=("n",)) as call:
    call.initialize()
    for raw in (33, 0, -1, 70, 1, 33):
        with call.submit(values={"n": raw}) as ticket:
            ticket.wait()
```

The CPU, CUDA and Vulkan ordinary queues accept flat kernels with public
scalar and ndarray bindings. The plan stores a version 30 `bounded_count`
constraint. Older readers reject it. Plans without it retain their previous
minimum version. Keep the arrays alive through completion. A busy frame may
return `None` from `submit`. Wait for the earlier ticket before retrying.
An invalid update leaves the previous output intact. This path excludes
independent domains, nested control, indirect launches and gradient recipes.
See [the batch example](../../python/taichi_forge/examples/graph/host_bounded.py)
and [the standalone consumer](../../tests/python/aot/graph/aot_host_bounded_probe.py).

**Updating floating coefficients on the ordinary queue**

The [step example](../../python/taichi_forge/examples/graph/step_parameters.py)
updates a count and an f32 coefficient together. For each active row it writes
`y[i] = gain * x[i] + bias`. Only the count is clamped. The fixed bias stays
at 0.25. The [Runtime consumer](../../tests/python/aot/graph/aot_step_parameters_probe.py)
reuses the same arrays and waits for each ticket before reusing its frame.

```python
from taichi_forge_runtime.aot import Scalar

plan = loaded.execution_plan("batch")
args = dict(x=x, y=y, state=state, n=0, gain=Scalar("f32", 0), bias=0.25)
with plan.prepare(loaded, args, mutable_parameters=("n", "gain")) as call:
    call.initialize()
    for raw, gain in ((33, 0.5), (0, -0.25), (70, -0.25), (1, 2.0)):
        with call.submit(values={"n": raw, "gain": gain}) as ticket:
            ticket.wait()
```

Use replay-only scalars. A Python float binds f32 at preparation. For f64
bind `Scalar("f64", initial)`. Each submission takes a mapping of exactly
the mutable names to numeric values, encoded once at their bound widths.
All uses of a name share that snapshot. Negative zero, infinities and NaNs
can be passed. Kernel arithmetic may change their representation. Invalid
values such as booleans and text fail before any command runs. A plain
kernel plan can update only a coefficient without a count.

On current CPU, CUDA and Vulkan runtimes check
`runtime.execution_control_capabilities()` for `ordinary_parameters_f32` or
`ordinary_parameters_f64`. The independent-domain manifest flags do not
qualify ordinary queues. Older builds can lack both names even when CUDA
accepts these updates. Check preparation on that exact runtime or use a
matched pair advertising the route. The parameter update adds no plan
version requirement. Vulkan f64 scalar arithmetic needs `spirv_has_float64`.
The current f64 ndarray storage path also needs `spirv_has_int64`.
Keep the f32 module separate for devices without double precision.

The lowering contract is backend-honest:

- A host-known count is clamped to `[0, capacity]` before enqueue and uses the
  actual scalar range on CPU, CUDA, and Vulkan. No device readback is involved.
- A standalone Vulkan device-known dispatch writes a three-u32 packet on
  device and uses an exact `dispatchIndirect` grid. A qualified adjacent
  recordable producer can instead publish a shared Graph-owned four-u32 packet
  directly. Both payload specializations use `one_to_one` range mapping, so a
  smaller grid really visits fewer logical indices and a zero count skips the
  payload command.
- CUDA defaults to an exact logical-range specialization on every supported
  driver. It loads and clamps `DeviceExtent` on device, then uses the ordinary
  saturation-capped grid-stride scheduler; no host readback or 12.4 symbol is
  required. The physical thread envelope is not an exact grid, but only
  `[0, count)` enters the range body. With Driver API 12.4 or newer,
  `physical_grid="extent"` additionally trims the physical
  node grid to `min(ceil(count / block_dim), saturation_grid)` and disables the
  payload at zero. Correctness does not depend on that update. The forced
  `physical_grid="capacity"` route remains an A/B and diagnostic baseline.
  `TI_CUDA_BOUNDED_DISPATCH_MODE` remains only as a process-wide diagnostic
  override for callers that leave the policy at `"auto"`. None of these
  routes claims CUDA indirect dispatch or conditional termination.
- CPU defaults to the exact scheduler route. It snapshots and clamps the
  device extent once, skips a zero range, and submits positive work as adaptive
  contiguous JIT loops. CPU chunking is independent of GPU `block_dim`, so LLVM
  retains its loop-vectorization opportunity. Set
  `physical_grid="capacity"` only to force the conservative fixed-capacity
  fallback or to run an A/B diagnostic. `TI_CPU_BOUNDED_DISPATCH_MODE` remains
  a process-wide diagnostic override for `"auto"`. CPU ordered segmented
  dispatch does not yet have an exact lowering: `auto` falls back to its
  globally ordered masked route for that operation, while a forced
  `exact_scheduler` request fails closed.

`ti.graph.bounded_dispatch_capabilities()` reports the selected route before a
Graph is built. The returned handle exposes immutable capabilities and stable
workspace accounting. `handle.snapshot(extent)` is an explicit synchronization
and reports useful, executed, skipped, encoded, and overflow counts; the
host-known handle reports the same data without synchronization. On Vulkan,
`forge_producer_fusion_supported` reports support for provider-qualified
publication specialization; each handle's `preparation_dispatches` reports
whether that particular producer/consumer placement actually used it.

On CUDA 12.4+ adaptive graphs, `TI_GRAPH_CUDA_BOUNDED_UPDATE_POLICY` accepts
`auto`, `grouped_stateful`, or `per_node`. `auto` selects the internal
grouped/stateful policy: two or more consecutive payloads with the same
extent, capacity, and block dimension share one updater, and unchanged
grid/enabled state returns before traversing the node array or issuing
persistent node-update calls. A singleton retains the
per-node updater. Any different or intervening dispatch terminates the group.
`per_node` remains the conservative A/B route. Per-segment execution reports
expose actual updater groups, grouped payloads, control bytes, and the last
driver error. Explicit submission telemetry can collect the stateful replay
counters `bounded_update_replays`,
`bounded_update_state_changes`, `bounded_update_cache_hits`, and
`bounded_node_api_calls`. `bounded_max_group_size` is static metadata. Public
`Graph.execution_stats()` is side-effect free and never enables this path;
ordinary replay performs no telemetry readback. Rebinding starts a new control
epoch, so measured counters do not combine different extent allocations. This
changes no public resource ownership.

The CUDA 12.4+ qualification probe is a setup-only safety gate. It permits at
most two bounded retries when a freshly uploaded Graph returns a transient
device-node status without a driver error, restoring the probe counter before
each attempt. `probe_transient_retries` exposes that event. Persistent status
or driver failures still reject the adaptive route; ordinary replay does not
inherit probe retries, clock reads, or host synchronization.

`ti.graph.dynamic_work_capabilities()` returns a schema-v5 report that keeps
the count owner, bounded launch, structured iteration termination, worklist,
and ticket observation as separate axes. The worklist section reports append
ordering, single-writer ownership, stable/deterministic transforms, replay
allocation/readback policy, counters, and the active physical launch route. In
particular, CUDA conditional termination is not reported as exact indirect
grid launch. The bounded section also reports the backend publication/reuse
contract, static route admission and its reason, and whether physical
blocks/threads are available at an explicit observation boundary.

`GraphBuilder.dispatch_ordered_segments()` consumes an i32 offsets ndarray and
the same `DeviceExtent`. It appends one reusable payload specialization per
segment position, with an explicit global order between segments; it does not
clone a kernel specialization per color. The builder injects an internal
five-i32 state as the payload's final argument. Read it in Taichi scope with
`ti.graph.segmented_dispatch_begin/end/index/count()` and mask local indices
against the segment count. Offsets are clamped for safe execution; an explicit
snapshot reports invalid topology through `overflow` and per-segment
`invalid_offsets`. The segment count is fixed in `[1, 4096]`.

Legacy `Module.add_graph` cannot reconstruct bounded bindings. Use
`Module.add_execution_plan` for host counts and supported device extent
recipes. Unsupported launch and storage combinations fail at export. Consecutive
standalone Vulkan consumers with the same extent, capacity, and block
dimension share one 12-byte Graph-instance packet and one preparation
dispatch; an intervening action conservatively starts a new packet. An
automatically specialized worklist publication instead owns one shared
16-byte packet. The guarded case retains one fallback preparation. Vulkan ordered dispatch uses
32 bytes. CPU/CUDA bounded dispatch uses no Python-owned workspace and ordered
dispatch uses 20 bytes. The default CUDA exact route adds a private 16-byte
argument prefix per payload. The 12.4+ adaptive per-node route uses 32
persistent control bytes per payload; a grouped route uses one 80-byte control
plus one eight-byte node handle per grouped payload. An explicit producer-owned
Vulkan launch state remains an external 16-byte compatibility state and reports
zero internal packet bytes. Exact physical work reduction is not a universal
speedup: a light standalone Vulkan payload can cost more than a fixed Graph
because packet preparation and ordering add a dispatch/dependency. Measure the
complete workload against both fixed Graph and direct execution.

### `GraphBuilder.dispatch_indirect(kernel, *args, dispatch_packet, template_args=None, label=None)`

`Sequential.dispatch_indirect()` provides the same API. `dispatch_packet` is
a one-dimensional scalar `u32` Graph ndarray argument. Its first three values
are the device-written `{group_x, group_y, group_z}` command for the target
kernel. The target must compile to exactly one offloaded task.

The current native path is Vulkan Graph replay. It records
`vkCmdDispatchIndirect` without host readback, supports zero-group skipping,
and re-records safely when the packet allocation changes. The packet must be
an owning Taichi ndarray with at least three values; Field, external-storage,
and AOT Graph packets fail explicitly. CPU and CUDA also fail closed instead
of substituting a fixed dispatch. Query
`structured_control_capabilities()["device_control"]["parallel_indirect_dispatch"]`
before selecting this path.

### Structured control

| API | Contract |
| --- | --- |
| `GraphBuilder.while_loop(condition, body, *, predicate, max_iterations, control_inputs=(), carried_state=(), counter=None, status=None, chunk_size=None, vulkan_first_chunk_strategy="auto", masked_execution=False, lowering_mode="auto", name="while")` | Append a fixed-schema bounded loop. `condition` and `body` are nonempty `Sequential` values. `predicate`, optional `counter`, and optional distinct `status` are one-element device ndarrays. |
| `GraphBuilder.if_then_else(condition, then_region, *, predicate, control_inputs=(), else_region=None, lowering_mode="auto", name="if")` | Append a fixed two-way branch. Only the selected branch executes. |
| `GraphBuilder.switch(condition, branches, *, selector, control_inputs=(), default_region=None, lowering_mode="auto", name="switch")` | Append a zero-based fixed branch table with an optional default. |
| `Sequential.while_loop(...)`, `.if_then_else(...)`, `.switch(...)` | Append one structured child to a condition, body, or branch `Sequential`. Definitions form a single-owner tree. The public structured-control depth limit is two; deeper definitions, cycles, or reuse at multiple call sites fail before execution during region construction or Graph compilation. |
| `Graph.control_flow_stats()` | Return immutable `GraphWhileReport` / `GraphBranchReport` values for the latest run. Repeated nested calls retain only the latest invocation of each static definition. Reports include `region_path`, `structured_depth`, and encoded/masked work counts; a qualified Vulkan nested-while outer report additionally exposes `nested_region_path`, `nested_logical_iterations`, and `nested_encoded_iterations`. Native CUDA branch reports are materialized lazily, so requesting them is an explicit synchronization point. |
| `ti.graph.structured_control_capabilities()` | Return the schema-v8 portable and device-control contract for the active backend. It reports depth-two portable and native-leaf/nested qualification separately from structured submit, bounded chunk/replay, terminal observation, queue-submit coalescing, and exact dynamic termination. Explicit CUDA nested expansion uses int64 budgets and actual resource/representation checks, with `None` for the fixed action cap; flat masked control also reports `max_encoded_dispatches=None`. Default cost preferences are separate from qualification. |

Condition regions combine multiple device values in ordinary Taichi kernels;
structured control does not invoke Python callbacks. Graph treats `status` as
a user-defined integer and reports it independently from the continue
predicate. `max_iterations` is mandatory even when the condition also checks
an iteration budget.

CPU uses exact host control over cached dispatch plans. Eligible CUDA
`while`/`if`/`switch` regions select one device-control route when they are
compiled. Driver API 12.8 or newer uses native conditional Graph nodes. Older
drivers with ordinary CUDA Graph capture use Forge's bounded masked Graph:
the selector is latched on device, all work is submitted once, and a private
entry gate prevents inactive Taichi tasks from reaching payload side effects.
This route performs no per-iteration host readback and preserves exact logical
results, but it still issues the encoded task nodes through the CUDA Graph and
therefore does not claim exact dynamic command termination. There is no fixed
dispatch-count cap, but counts must remain representable, pass overflow checks,
and fit available resources. Large budgets increase materialization and replay
cost. The capability report distinguishes
`cuda_conditional_graph` from `cuda_masked_bounded_graph` and reports whether
command issue actually stops after exit.

The same `while`/`if`/`switch` APIs are available on `Sequential`, allowing any
of those region kinds to contain one more structured level. Depth-two
semantics are exact. CPU executes the complete tree with exact host control.
At depth two, the parent normally uses exact portable control and a qualified
`auto` leaf may retain its flat native route: CUDA `while`/`if`/`switch`, or
Vulkan `while`. CUDA and Vulkan additionally qualify the ordered
`while -> while[1..8]` single-ticket shape described below. Other depth-two
shapes use portable parent control and reject asynchronous `submit()`.

Vulkan provides two distinct `while` routes. `portable` retains exact
host-observed replay. A qualified `native_required` region uses bounded
device-controlled masking with at most eight replay chunks and a maximum budget
of 512 iterations per region. An explicit positive `chunk_size` is honored per
region and capped at 64; omitting it selects 64 for the compound route. A
combination that needs more than eight chunks fails during Graph construction.
The automatic first-chunk strategy uses compact per-iteration masking. A region
may explicitly request `compact` or `coarse_conditional` through
`vulkan_first_chunk_strategy`; the latter fails closed unless
`VK_EXT_conditional_rendering` is qualified. Under `auto`, each later chunk
uses one conditional command when the extension is qualified. A loop that
terminates inside an active chunk still masks its remaining iterations; a later
inactive chunk skips its shader dispatches at the conditional-command level.
This preserves exact logical results but does not provide exact dynamic command
termination: commands for the active chunk are already encoded.

For the shared ordered depth-two shape described below, Vulkan can run one
bounded replay during ordinary `Graph.run()` or `Graph.submit()` when tracing
is disabled and the outer mode is `auto` or `native_required`. The outer
condition, body gaps, and every inner condition/body may contain only ordinary
dispatches or qualified recordable actions. Every loop requires a counter;
all predicate, counter, and optional status controls must be mutually distinct
one-element `i32` device ndarrays owned by the same Program.
`VK_EXT_conditional_rendering`, nested runtime binding, and ordinary Vulkan
replay mode must be qualified; the kernel profiler and Vulkan dispatch cache
must be disabled. Every loop budget must be from 1 through 64, each inner chunk
size must be positive and no larger than 64 or its budget, and the additive
complete encoded program must contain at most 4096 actions. Shapes outside
this qualification use exact portable-parent control; an eligible leaf
`while` may still use the flat Vulkan route described above. This optimization
still does not make Vulkan `if`/`switch` native and does not provide exact
dynamic command-stream termination.

One Vulkan `Graph.submit()` may contain multiple qualified
`native_required` `while` regions. Forge enqueues them in program order inside
one runtime transaction, batches their Vulkan queue submissions, and publishes
one final `SubmissionTicket` observation boundary. The fixed eight-slot replay
ring remains the inter-invocation backpressure boundary. First-use resource
materialization may flush a preceding command list before the compound batch;
steady execution uses one transaction batch plus the completion-fence
submission. Vulkan `if` and `switch` remain portable-only.

A qualified depth-two outer `while` may also contain from one through eight
ordered leaf inner `while` regions, with ordinary dispatch gaps between them.
CUDA records one bounded conditional or compatibility-masked Graph launch;
Vulkan records one bounded conditional/compact replay. Each inner region keeps
its own predicate, counter, optional status, iteration budget, and (on Vulkan)
chunk size. All controls must be mutually disjoint, every inner region must be
a leaf, and the additive encoded program remains capped at 4096 actions. This
is the portable single-ticket shape for an outer nonlinear iteration followed
by multiple sequential inner solves or searches; it is not parallel branch
execution.

Qualified Vulkan compound replay prepares bindings, dependencies, retained
resources, and submission guards once per region. Its structured command
buffers use allocation-level effects to place RAW/WAR/WAW barriers and retain
conservative controller/global boundaries. The capability keys
`compound_single_preparation` and `structured_barrier_policy` describe these
active policies.

`portable` forces the portable route; `native_required` fails closed when the
selected backend cannot honor its native contract. Portable structured-control
Graphs use `run()` and reject `submit()`. Eligible CUDA and Vulkan
while/if/switch regions support `submit()`. In JIT, flat branches made of
ordinary kernels can qualify under `auto` or `native_required`. See the
[backend restrictions](graph_runtime_optimization.en.md). An ordered device setter
or Vulkan predicate gate consumes control state without a per-region host
readback. A ticket can expose explicit terminal `GraphBuilder.observe()`
snapshots; synchronous `control_flow_stats()` are unavailable for that
asynchronous submission. Qualified depth-two `while` sequences use the native
single-ticket path above; other depth-two shapes still reject asynchronous
submission.

`GraphBuilder.observe()` takes symbolic scalar `NDARRAY` arguments (`ndim=0`).
Bind an ndarray, a canonical dense scalar field, or its program-owned view.
Fixed bindings validate storage at bind/update; dynamic frames validate before
payload submission. Snapshot packing preserves each scalar's dtype and batches
up to four values per task; it does not convert integer IDs through floats.
Independently materialized recipes own independent packing execution caches.
General affine, sparse, and higher-rank storage are not scalar observations.

Terminal observations are attached to the submission completion by default.
CPU and Vulkan use host-visible snapshot slots; CUDA keeps snapshots in
device-local memory and appends an asynchronous copy into a persistent pinned
host slot before recording the ticket completion. Calling
`ticket.observations()` therefore waits only for that completion and then reads
host memory; it does not enqueue a second device readback. Observation slots
are bounded by `TI_GRAPH_OBSERVATION_SLOTS` (default 4). For diagnosis,
`TI_GRAPH_COMPLETION_ATTACHED_OBSERVATION=0` restores deferred readback.
`Graph.execution_stats().memory.observation_readback_mode` reports the active
route.

Choose who owns the observation at submission. Default `observations=True`
preserves a separate result for each retained ticket. A full arena may
wait and materialize an unread result on the host to free its slot. Keeping
every ticket can grow host memory. `observations=False` skips packing
without changing the input schema or payload.

For a display or monitor that can miss intermediate samples, use
`graph.submit(args, observations="latest")`. The Graph owns these samples.
`graph.poll_observations()` returns the newest complete retained
`GraphObservationSnapshot` once, or `None` if none is ready. Its `values`
have the same shape as `ticket.observations()`. Its one-based `index`
counts successful latest and requested submissions, including idle and
capacity-skipped steps.
`sequence` and `workspace_lane` identify the backend submission and lane.
Include a step ID among the observed scalars when mixing policies.

For a display that may stop reading for a long time, submit with
`observations="requested"` throughout. The consumer calls
`graph.request_observation()` when it needs another sample. This arms a
single request and returns `True`, or `False` if already armed. A full
arena or a rejected binding leaves demand pending. The next successful
capture in requested or latest mode satisfies it. Exact tickets and
disabled observations leave it pending. Poll the same Graph to collect
the newest completed sample. An earlier capture may still be visible
while a new one is in flight. Use an exact ticket to guarantee a particular
step, including the final one.

```python
# Display event
graph.request_observation()

# Simulation loop, independent of display cadence
ticket = graph.submit(binding, observations="requested")

# On a later display event
sample = graph.poll_observations()
if sample is not None:
    display(sample.values)
```

With no request, submission skips the slot, packing and readback.
Flat CUDA and Vulkan Graphs with regular scalar and ndarray dispatches can record
the payload and ordered snapshots together. The runtime selects a
payload-only replay when skipping capture. To bound cache cost, each
workspace lane lazily creates a capture cache per used slot only for
rings of up to four slots. Larger rings normally retain separate packing.
If a private producer can be omitted and an exclusive storage lease already
orders captures, the lane can instead rebind one capture cache to successive
slots. The slots still own separate results. Structured control, native
providers and specialized recipes retain segmented execution.

On this combined replay path, a skipped capture can omit a chain of
computations on Graph-private scalars created with `private_ndarray`.
For example, a grid reduction produces mass and vertical momentum,
then a separate kernel calculates mean vertical velocity. When only a
later snapshot needs those values, a step without capture can omit both
kernels. Grid clearing still runs. Reading the current mass in the solver
keeps the reduction. Reading the mean keeps both kernels.

The runtime checks consumers in reverse order. It can remove a producer
only after accounting for every use of every output. Each output needs
an unconditional initialization before it is read or control flow begins.
A derived value can read other scalar inputs before that store. A prior
observation of the output, an accumulator, a second writer, a public
output or an unknown effect prevents removal. Public inputs must still
be validated on a retained command. If this keeps a computation live,
its private inputs must also be produced.

Ordinary `submit()` on flat native CUDA and Vulkan control graphs applies
the same checks to individual dispatches outside control. A required
history write, a private display reduction and an in-place clear can
share one segment. On a step without capture, only the reduction can
disappear. The write and clear run in source order. With capture, the
reduction still reads the values before the clear. A reference to its
result in any condition, loop body or branch keeps it live even when
the step bypasses that branch. Native actions, specialized recipes,
synchronous `run()` and telemetry submissions retain their original work.

A mixed segment can retain a second recording and its argument storage.
On CUDA, a joined conditional region keeps separate caches for the two
command sequences so that requesting a snapshot does not split the
original region. In `execution_stats().segments`, a fully omitted
segment reports `snapshot_skipped` and zero compiled tasks. A partial
segment keeps its logical dispatch count and reports the active path.
Individual task counts can be unavailable when a single recording
covers several segments.

If the remaining commands use no private workspace, the default single
automatic lane can skip acquisition on that step. The next capture still
respects the previous owner's completion. Explicit lane selection,
`workspace_saturation="raise"`, telemetry and other live workspace users
retain their admission checks.

Both Graph-owned modes require completion-attached readback. They may reclaim
a completed Graph-owned sample. With no reusable slot they skip capture
and still run the payload. They never take an exact ticket’s result.
`graph.latest_observation_stats()` reports `submitted`, `skipped`,
`superseded`, `pending`, `delivered`, `idle` and `request_pending`.
`idle` counts submissions without demand separately from capacity skips.
Both Graph-owned modes and disabled capture leave
`ticket.observations()` empty. Workspaces and submission pacers can still
apply backpressure. Keep current-step decisions in the computation or
read the corresponding exact ticket.

Opt-in `submit(telemetry="summary")` records each while region's entry
counter/status and terminal counter/predicate/status on device.
For bounded dispatches it also appends one two-word tail snapshot for each
distinct device extent and correlates the result with the compiled task
manifest, dispatch label, launch geometry, and useful/capacity accounting.
Host-known counts are captured from the immutable submission arguments and do
not allocate device snapshot storage. Ordered segmented dispatch reports the
aggregate extent only; per-segment useful work remains unavailable unless the
offsets are explicitly observed.
`ticket.telemetry()` reads
the packed snapshots only after completion and reports the actual stop
iteration, encoded/masked work, active/skipped chunks, host enqueue time, and
queue-counter window. Device-wide queue deltas are marked non-exact because
external graphics/interop producers can submit in the same window. GPU
durations are explicitly `disabled_by_mode` in summary mode. Use
`telemetry="timestamps"` to add backend whole-ticket and region timestamps;
`telemetry=True` is a compatibility alias. Timestamp mode is marked
measurement-path changed and must not be presented as normal execution wall
time.
For nested sequences, every inner definition has its own stop snapshot;
`logical_invocations` reports how many outer iterations invoked it, while
`logical_iterations` remains the final invocation's stop position.

### `GraphBuilder.compile()`, `Graph.bind(arguments)`, `Graph.run(args, *, trace=False)`, and `Graph.submit(args)`

`compile()` freezes the dispatch/sequential definition at the call and returns
a runtime-bound `Graph`. On CUDA, JIT compilation registers kernels for the
selected graph, including subgraphs retained by built-in operators.
Enumeration and `freeze()` do not trigger registration. Statically excluded
candidates and zero-budget loop bodies can be skipped. A runtime selector
requires all reachable arms, including the default. A graph that can use
both ordinary and masked entry points prepares both. Registration reuses
kernel handles without executing user work or reading device predicates.
This moves work into compilation and can increase memory use. Address-dependent
CUDA Graph capture, workspace leases and optional diagnostics can still incur
costs at binding or first use. Include construction, compilation, binding,
submission, waits and teardown in end-to-end comparisons.

`run(args)` submits one complete graph invocation and
keeps the established fire-and-continue return contract. `submit(args)` uses
the same execution path and returns a completion ticket. Both `run()` and
`submit()` accept either an exact argument dictionary or a `GraphBindingSet`
published by the same Graph's `bind()` method.

| API | Contract |
| --- | --- |
| `GraphBuilder.compile(*, workspace_lanes=1, workspace_saturation='wait')` | Later builder/`Sequential` changes do not modify the compiled graph. JIT Graphs lazily materialize additional lanes for eligible exclusive Graph-owned storage, such as a recorded SolvePlan; provider-fixed worklists require one lane. Loaded package CUDA flat kernel Graphs without initialization can prepare all requested live scalar argument frames on first use, sharing compatible specialized code. These frames do not lease shared outputs or create independent streams; other bindings retain immutable snapshots. `workspace_saturation='raise'` fails instead of waiting when all eligible lanes are busy. See [AOT submission](aot_sdk.en.md) for the package scope. |
| `Graph.bind(arguments)` | Publish a `GraphBindingSet` from a dictionary whose keys exactly match the declarations. Publication snapshots Python scalar/matrix values and qualifies the current device-resource identities; failure publishes no visible version. Construct BindingSets through this factory rather than by calling their constructor directly. |
| `Graph.run(args, *, trace=False)` | `args` must be a dictionary with exactly the declared keys or a `GraphBindingSet` owned by this Graph; missing or extra keys and cross-Graph BindingSets raise `TaichiRuntimeError`. The default returns `None` and does not allocate a dynamic control-flow trace. Qualified depth-two CUDA/Vulkan structured Graphs use the same native single-submission path as `submit()` and wait once at terminal completion; they do not retain synchronous control-flow reports. |
| `Graph.run(args, *, trace=True)` | Run synchronously and return an immutable `GraphControlFlowTrace`. Its ordered invocations contain a `sequence`, static `definition_path`, dynamic `invocation_path`, optional `parent_iteration`, and the invocation's while/branch report. Unlike `control_flow_stats()`, it preserves every repeated nested invocation. Tracing bypasses strict Vulkan nested replay and uses exact portable-parent execution so each invocation is observable. |
| `Graph.submit(args, *, pacer=None, lane=None, on_saturation='wait', telemetry=False, workspace_lane=None, wait_mode='default', observations=True)` | Uses the same exact argument, lifecycle, concurrency, and AD contract as `run()`, returns one `SubmissionTicket`, and can opt into shared admission pacing. `lane` remains the pacer lane; `workspace_lane` optionally pins a Graph-owned execution/workspace lane. `telemetry="summary"` adds per-while and bounded-extent snapshots, queue/submission accounting, and the lazy post-optimization pipeline definition without backend timestamp markers. `telemetry="timestamps"` adds whole-ticket/region GPU timestamps; `True` is its compatibility alias. The default adds no telemetry buffers or report. Structured submission accepts qualified CUDA and Vulkan while/if/switch regions, including multiple ordered regions and qualified depth-two multi-inner sequences. Portable control and unsupported native combinations fail explicitly. |
| `Graph.prepare_telemetry(mode, *, slots=1)` | Explicitly allocate one to the configured maximum bounded telemetry slots and compile required packed snapshot kernels without executing the Graph or reading user resources. `mode="timestamps"` additionally performs one empty instrumented transaction to move backend event/query initialization outside the first measured submission. Preparation covers currently materialized workspace lanes; later lanes reuse compiled kernels but materialize their own bounded storage. `False` is a no-op. |
| `SubmissionTicket.telemetry()` | Wait if needed and return an immutable schema-v5 `GraphSubmissionTelemetry` when telemetry was requested; otherwise return `None`. Region reports include terminal counters, stop positions, nested invocation counts, and `pipeline` is the ticket-owned `GraphPipelineReport`. Nullable GPU duration fields are never inferred from host wall time. |
| `SubmissionTicket.pipeline_report()` | Return the same immutable pipeline object as `ticket.telemetry().pipeline`, waiting if needed. Returns `None` when telemetry was not requested. |

#### `GraphBindingSet`

Location: `taichi_forge.graph`. This is a stable public API constructed by
`Graph.bind()`. It publishes successfully qualified runtime arguments as an
immutable version for production paths that replay one binding set repeatedly:

```python
bindings_a = graph.bind({"source": source_a, "output": output_a})
bindings_b = graph.bind({"source": source_b, "output": output_b})

graph.run(bindings_a)
graph.run(bindings_b)
graph.run(bindings_a)
```

The A-to-B-to-A sequence above does not reconstruct Python storage descriptors,
owners, layouts, or alias proofs on every replay. The native CGraph still does
a generation-qualified resource-identity lookup and reacquires asynchronous
owners/leases for every submission. `fast_path_qualified` is therefore a
performance diagnostic, not a promise that all native safety boundaries have
been removed. Prepublish one BindingSet per set for a bounded collection of
recurring resources as above; `update()` is an explicit publication boundary
and does not promise replay-level cost.

| API | Contract |
| --- | --- |
| `bindings.revision` | Monotonic revision of the currently published version. A failed update does not change it. |
| `bindings.fast_path_qualified` | Diagnostic indicating whether the current version can reuse a preflattened frame. `False` remains correct and uses the conservative slow path for dynamic providers, temporaries, or other per-submission state. |
| `bindings.snapshot()` | Return an immutable mapping of the current public arguments. Python scalars/matrices are snapshotted by value. Device resources such as ndarrays/textures retain object identity, so their device contents may still change between invocations. |
| `bindings.update(values=None, /, **changes)` | Atomically publish a partial copy-on-write update. The candidate is fully qualified before publication; a dtype/layout/alias/owner failure leaves the old version usable. |
| `bindings.replace(arguments)` | Atomically replace the current version from one complete exact mapping, using the same publication checks as `Graph.bind()`. |
| `bindings.statistics()` | Return current qualification and lifetime diagnostics. Fields may be added; applications must not select correctness routes from blocker strings. |

One BindingSet may be read and updated concurrently; an invocation observes
exactly one complete version. A paced `Graph.submit()` takes its version only
after admission waiting, so an update published during that wait may supply the
submitted version. An older version and its resources remain retained while an
asynchronous submission is in flight and are reclaimed after completion.
`ti.reset()` or runtime reinitialization invalidates both the old Graph and all
of its BindingSets.

Concurrent host calls on one graph queue at the complete-invocation boundary;
independent graphs do not share that lock. This guard does not wait for GPU
completion or imply `ti.sync()`. A single workspace lane preserves the old
completion-fence reuse rule. Multiple lanes remove that device-completion wait
for independent submissions, but do not make one workspace reentrant and do
not promise simultaneous execution on separate backend streams. Recompile
graphs after `ti.reset()`.
Destroying any referenced SNodeTree also makes the Graph stale; rebuild it
after constructing the replacement Field layout.

`Graph.run()` and `Graph.submit()` are primal-only. They raise
`TaichiRuntimeError` inside an active
`ti.ad.Tape()` or `ti.ad.FwdMode()` because a backend Graph invocation is
opaque to automatic AD and would otherwise silently omit gradients or dual
propagation. A user may build an explicit `kernel.grad` Graph and run it
manually outside those contexts; Forge does not claim automatic primal/adjoint
Graph pairing.
The same rule is enforced across threads: automatic AD cannot enter during a
Graph host submission, Graph cannot start during AD setup, and overlapping
runtime-global AD contexts are rejected. These checks do not wait for device
completion.

Runtime keys come from the compiled graph definition. Forge still recovers the
actual `ti.graph.Arg` names when a legacy engine adapter writes directly to the
durable AOT plan, but new code should use the public `template_args=` entry
point above. This compatibility path does not relax the contract, and
undeclared extra keys still raise. Direct access to underscored AOT/native
builder objects is not a public user API.

### `SubmissionTicket`

Location: `taichi_forge.graph`; returned by `Graph.submit(args)`.

```python
ticket = graph.submit(args)
if not ticket.done():
    do_independent_host_work()
ticket.wait()
```

| API | Contract |
| --- | --- |
| `ticket.done()` | Poll this invocation without a device-wide synchronization. Returns `True` after successful completion; repeated calls are safe. A deferred backend error is raised when observed. |
| `ticket.wait()` | Wait only for work ordered through this invocation. It does not imply a global `ti.sync()`; repeated calls are safe and return `None`. |
| `ticket.telemetry()` | Return opt-in immutable submission telemetry after completion, or `None` for a default submission. |
| `ticket.pipeline_report()` | Return the opt-in immutable `GraphPipelineReport`, or `None` for a default submission. |
| `ticket.backend` | Read-only backend name for diagnostics. |
| `ticket.sequence` | Read-only, Program-local monotonically increasing completion sequence for diagnostics; it is not a portable persistence or cross-runtime ordering key. |
| `ticket.workspace_lane` | Read-only Graph-owned workspace lane selected for this invocation. It is independent of the optional SubmissionPacer lane. |

CPU tickets are complete when returned. CUDA and Vulkan tickets may be pending,
although very short work can finish before `submit()` returns. Runtime argument
allocations and Forge native-node owners remain valid until backend completion,
even if application code drops the ticket. `ti.sync()` and `ti.reset()` also
retire pending tickets safely. A ticket is a completion handle, not an
`asyncio` future, callback scheduler, cross-Graph dependency object, or
cross-Program synchronization primitive.

### `SubmissionPacer`

Location: `taichi_forge.graph`. A pacer provides bounded, cooperative
asynchronous admission for `Graph.submit()` and CUDA/Vulkan
`BatchedSolvePlan.submit()` calls that share it:

~~~python
pacer = ti.graph.SubmissionPacer(
    2,
    max_in_flight_per_lane=1,
    max_queued=8,
)
physics = solve_plan.submit(
    rhs, out=x, pacer=pacer, lane='physics'
)
render = render_graph.submit(
    render_args, pacer=pacer, lane='render'
)
physics.wait()
render.wait()
~~~

| API / parameter | Contract |
| --- | --- |
| `SubmissionPacer(max_in_flight, *, max_in_flight_per_lane=None, max_queued=64)` | `max_in_flight` bounds incomplete invocations admitted to the backend. The optional per-lane limit prevents one producer from occupying every slot. `max_queued` bounds calls waiting for admission. |
| `lane` | A non-empty string. Equal names on different objects join one scheduling lane. Without a name, each Graph has a distinct default lane, while workspace clones from one batch plan share its default lane. |
| `on_saturation='wait'` | Wait for capacity. Complete host launch turns are granted by work-conserving round robin across lanes and FIFO within a lane. |
| `on_saturation='raise'` | If a launch turn is not immediately available, raise `TaichiRuntimeError` before submitting backend work. |
| `pacer.statistics()` | Return a schema-v2 snapshot with current and peak in-flight/queued counts, grant/rejection/completion/failure counters, admission wait time, per-lane telemetry, and `contract`. The snapshot first polls ready tickets without blocking. |

The host launch turn for one invocation does not interleave with another paced
invocation. After launch, up to `max_in_flight` invocations may continue
asynchronously on the backend. When admission must wait, one blocked caller
acts as a cooperative progress steward and polls all in-flight completions with
bounded adaptive backoff. A completion from the constrained lane is checked
first when a per-lane cap applies, but a later fast completion can release
global capacity before an older slow invocation finishes. Polling is active
only while callers are waiting; the pacer creates no background worker thread.

The pacer measures capacity in complete invocation counts, not memory bytes,
kernel counts, or estimated GPU time. `max_in_flight > 1` only permits multiple
tickets to remain incomplete at once; the API does not create or guarantee
independent CUDA streams, Vulkan queues, concurrent kernel execution, or device
preemption. Each invocation may retain argument allocations, Graph replay
state, operator numeric generations, and caller resources. Persistent solver
workspaces and submissions that do not share the pacer remain outside its
budget. `statistics()["contract"]` reports these limits in machine-readable
form.

For a large solve or Graph on one GPU, start with `max_in_flight=1`. Increase
it to 2 only when a trace demonstrates useful host overlap, improved device
utilization, and acceptable memory and tail latency. Real-time loops should use
a small `max_queued` and prefer `on_saturation='raise'` when they must degrade
or skip work before enqueue. Coarsen many small tasks into a Graph or batch
instead of using ticket count as a substitute for batching.

This is an explicit cooperative boundary. Submissions that do not use the same
pacer remain outside its control, and it cannot reorder commands already in a
CUDA stream or Vulkan queue. It is not a priority scheduler, dependency graph,
or `asyncio` executor. A pacer belongs to the first runtime generation it binds;
create a new one after `ti.reset()`. A backend completion error makes the pacer
fail closed: later admission is rejected while the first completion failure is
preserved.

### Fatal backend errors and runtime reset

Forge keeps the first context- or device-fatal backend error for the current
Program. Examples include `VK_ERROR_DEVICE_LOST` and CUDA execution failures
such as illegal address, device assertion, or launch failure. The error can
first surface from a kernel or Graph call, `SubmissionTicket.done()` /
`wait()`, `ti.sync()`, or GGUI submission because GPU execution is
asynchronous.

After the first fatal error, later kernel, Graph, completion-recording,
synchronization, and Vulkan display submissions fail fast and refer back to
that first error. Forge does not retry the failed invocation or replace the
root cause with teardown errors. Swapchain out-of-date/suboptimal results,
not-ready polling, invalid arguments, unsupported capabilities, and stale
handles remain operation-local and do not by themselves poison the Program.

Treat outputs from the failed or still-in-flight work as undefined. Stop
application producer threads before cleanup, discard those outputs, and call
`ti.reset()` to retire the old Program. Fault-aware teardown skips unsafe
queue, event, fence, or device waits while still releasing host-owned state
and safely destructible backend handles. This is not in-place recovery:
after a real CUDA context loss or Vulkan device loss, creating usable backend
work in the same process is not guaranteed and a process restart may be
required. Graphs and tickets from the old Program never become valid again.

### `Graph.execution_stats()`

Returns a frozen `GraphExecutionReport` snapshot with schema version 7. The
report is a stable public diagnostic API; do not consume `_graph_stats`
directly in application code.

The top-level report includes:

- architecture and lifecycle state;
- node, CGraph, native-node, dispatch, and compiled-task counts;
- runtime-argument and generation-qualified static-dependency counts;
- a pointer-free static layout fingerprint;
- the last aggregate execution path and fallback reason;
- backend-graph, backend-replay, and ordinary-fallback segment counts;
- temporary, observation, telemetry, internal-storage, workspace-lane, and
  retained provider-generation memory/ownership counters; and
- immutable per-segment reports and counter-completeness state.

Per-segment data distinguishes CPU `ordinary`, CUDA capture/exact
replay/patched replay/recapture, Vulkan record/replay, native dispatch, and
ordinary fallback. It also reports bounded persistent argument bytes, replay
eligibility, fallback classification, retry state, and detailed counters.
CUDA conditional replay additionally reports asynchronous control uploads,
waits caused by the two-batch deferred-resource bound, and the peak number of
deferred batches.

Schema v7 retains the v6 `segment.replay_attribution` shape and adds a
deduplicated `provider_memory` tuple. `memory.provider_generation_*` aggregates
only provider generations retained by the Graph. These requested-byte values
are reported separately from Graph-owned `persistent_bytes`; `None`, a false
completeness bit, and `opaque_component_count` preserve vendor-library and
driver allocations that cannot be measured through the loaded ABI. Runtime
allocator statistics remain the source for raw, committed, and cached device
memory.

Production
CGraph replay leaves it disabled and performs no clock reads or cumulative
counter updates. `execution_stats()` is a side-effect-free snapshot: repeated
calls cannot change replay qualification, enable backend instrumentation, or
add a later readback. Uncollected detailed counters remain zero and explicitly
report `counters_complete=False`. Use `Graph.submit(..., telemetry="summary")`
or `"timestamps"` when a particular execution must be measured; ordinary
Graph replay performs no telemetry readback.

### Hardware provider memory reports

Reusable hardware resources such as `ti.hardware.ray.TriangleBLAS` /
`InstanceTLAS`, `ti.hardware.fft.CufftPlan1D`,
`ti.hardware.linalg.CudssPlan`, `ti.hardware.raster.RasterPass`, and stored
cuSPARSE recordings expose `memory_report()`. The frozen
`HardwareMemoryReport` uses schema version 1 and separates known requested
bytes from opaque driver/provider components. It never treats an unavailable
byte count as zero. Closing a provider changes resident requested bytes to
zero while retaining its known capacity for planning; a prior runtime
generation reports `runtime_invalid`.

### `GraphBuilder.append_native(node, *, prewarm=False, admission="explicit")`

Available on `ti.graph.GraphBuilder`.

Append a Forge DSL-defined native node to a graph.

```python
builder = ti.graph.GraphBuilder()

seq = ti.algorithms.primitive_sequence()
seq.max_abs_delta(values, reference)
builder.append_native(seq, prewarm=True, admission="auto")

graph = builder.compile()
graph.run({})
```

Parameters:

| Parameter | Meaning |
| --- | --- |
| `node` | A Forge-defined native node, such as a `PrimitiveSequence`, `DeviceCheckResult`, or `DeviceMetricResult`. |
| `prewarm` | Compile/warm the native node before storing it in the graph. |
| `admission` | `"auto"` accepts only a backend-integrated action; `"explicit"` also permits a diagnostic segmented provider. |

Recordable native nodes can participate in mixed dispatch regions and
structured control. A provider can declare private workspace requirements;
Graph assigns bounded per-invocation arena storage and keeps those bindings out
of the public runtime argument dictionary. Concurrent tickets use independent
arena slots. Providers that cannot record their action, cannot bind the active
slot, or do not qualify the current backend fail before submission.
Consecutive ordinary CGraph and compatible recordable-provider segments are
compiled as one backend region; conflicting fixed or private bindings fail
before backend work is submitted.

`BackendCommandRecording` actions are the explicit exception: each append
flushes an ordinary CGraph segment and remains a separate native-command node.
The root Graph preserves ordering and lifetime across those nodes, but does not
claim CUDA-Graph/Vulkan-command-buffer fusion. CUDA cuBLAS/cuSPARSE composition
and Vulkan AS-refit/query composition are correctness-qualified in this
segmented form. Backend commands remain unsupported inside a structured
`Sequential`.

The default `admission="explicit"` preserves backward compatibility for
provider-local native nodes. It does not make a segmented provider part of one
backend Graph. Use `admission="auto"` for production selection: a fragmented
plan fails at materialization with its stable reason code. The immutable
manifest and `Graph.physical_plan()` distinguish recordable actions, backend
Graph launches, physical queue submissions, and loose helpers.

When submission telemetry is requested, every compiled native action also has
an immutable `NativeActionManifest`. It contains symbolic public runtime
bindings, provider-derived private runtime bindings, resource effects,
temporary requirements, fixed/private binding names,
lifetime-lease count, recordability, qualified backends, update policy, and
synchronization domain. It never contains provider-owned storage objects,
allocation handles, or host/device addresses. An opaque action remains
distinct from a recordable action that was coalesced into a CGraph stage.

`GraphPipelineReport` describes post-optimization execution-root stages, so its
stage boundaries can differ from source append boundaries. `dispatch_count`
and `physical_dispatch_count` are static compiled-definition counts, not the
dynamic iteration count of one invocation. `declared_temporary_bytes` is the
sum of provider declarations and is not a measured peak allocation. Existing
structured-region timestamps are mapped to their matching stage; an ordinary
CGraph/native stage reports `gpu_duration_ns=None` rather than attributing the
whole-ticket duration to that stage. Whole-ticket GPU timing remains available
on the pipeline report when the backend can provide it.

Pipeline schema v2 also exposes immutable `tasks` and `bounded_dispatches` per
stage, together with `task_mapping_status` and `bounded_mapping_status`.
Ordinary compiled CGraph stages report `available`; a task is the same
`GraphTaskManifest` identity used by profiler/NVTX labels and carries requested,
selected, and invocation-resolved geometry when the backend can prove it. A
bounded report carries logical and, when
unambiguous, physical dispatch indices; label; count source/name; capacity;
block size; selected route and physical launch kind; source/useful/executed/
skipped/encoded counts; overflow; and snapshot status. `None` is intentional:
for example, ordered segments do not claim per-segment useful counts from one
aggregate extent. Device snapshots belong to the ticket slot, so reusing or
mutating a `DeviceExtent` after submission cannot change an earlier report.
Structured while/if/switch stages report `structured_runtime_dependent` and
leave both tuples empty: their selected branch, iteration count, and physical
lowering vary at runtime, so Forge does not concatenate internal CGraph-local
indices into a fictitious physical sequence. Structured region timing remains
available through the existing stage fields.

This observability is opt-in and intended for sampling. The default path does
not query task manifests, materialize the telemetry arena, append a snapshot
kernel, or perform a readback. When enabled, one distinct device extent costs
8 bytes per live telemetry slot plus one small tail snapshot dispatch; complete
report materialization waits for the ticket and reads that slot.

Limits:

- Only Forge-defined DSL native nodes are supported. Arbitrary user native
  callback capture is intentionally not public API.
- Native graph replay is JIT/runtime-oriented. AOT native-node serialization is
  not a current public capability.
- Cross-backend graph execution is not implied. The node must match the runtime
  and resources it was compiled for.

See also [Dense Field Graph](dense_field_graph.en.md) and
[Graph compatibility and migration guide](graph_migration_guide.en.md).

## `taichi_forge.ui`

### `ti.ui.DisplayFrame`

Location: `taichi_forge.ui.display_frame`; exported as `ti.ui.DisplayFrame`.

A display-ready frame object for the GGUI `set_image` submission path. Use it
when the caller already owns a displayable representation and wants to skip
generic input detection and repacking. For ordinary images, `canvas.set_image`
remains the preferred API and selects qualified CUDA-Vulkan shared storage
or optimized device-side staging for Taichi field and ndarray inputs.

Constructors:

| API | Input | Parameters / limits |
| --- | --- | --- |
| `DisplayFrame.from_numpy_rgba8(image, *, copy=False, transpose=True)` | Host RGBA image | `uint8`, default shape `(W, H, 4)`; use `transpose=False` for `(H, W, 4)`. C-contiguous unless `copy=True`; vertical origin is not flipped. |
| `DisplayFrame.from_texture(texture, *, transpose=False)` | `ti.Texture` | Texture must belong to a compatible graphics backend. |
| `DisplayFrame.from_packed_u32_ndarray(image, *, transpose=True)` | 2D `ti.ndarray(ti.u32)` | Each element is packed RGBA8. The constructor caches field metadata for repeated submission. |

### `Canvas.acquire_frame(width, height)` / `Canvas.repeat_frame()`

`acquire_frame` borrows a Canvas-owned `WritableDisplayFrame` for same-GPU
CUDA-Vulkan sharing or a cold-prepared pool on a selected Vulkan domain.
Vulkan accepts only that domain's prepared Graph/AOT writers and requires the
written frame's exact `source_completion`; see the
[execution-domain display contract](cuda_execution_domains.en.md#vulkan-prepared-writable-display-slots).
Write packed RGBA8 into `frame.pixels`, then submit or
cancel; a context-manager exit cancels unsubmitted writes. Unsupported sharing
raises; visible-window backpressure returns `None`. This is not an arbitrary
external-image import API.

`repeat_frame` queues the last actually submitted borrowed image and returns a
`DisplayCompletion`, or `None` for backpressure/no cached image. It does not
reuse a writable view or cache GUI/geometry commands.

See [Display frame submission](display_frame.en.md) for layout, resizing,
ownership, and source-versus-display completion examples.

### `Canvas.submit_frame(frame, *, track_source=False, track_completion=False)`

Location: `taichi_forge.ui.canvas.Canvas`.

Submit a `DisplayFrame` or seal a `WritableDisplayFrame` borrowed from this
Canvas. `track_source=True` is only valid for the latter and provides
`frame.source_completion.done()/wait()` for preceding CUDA producer work.
`frame.completion.done()/wait()` instead covers the GGUI GPU reader after
render submission, not on-screen presentation. `track_completion=True` also
exposes this consumer completion for ordinary DisplayFrames; otherwise ordinary
submissions do not create completion objects.

```python
frame = ti.ui.DisplayFrame.from_packed_u32_ndarray(color_buffer)
canvas.submit_frame(frame)
```

Returns: by default `True` if accepted, `False` if dropped. With
`track_completion=True`, returns `DisplayCompletion` or `None` respectively.
An accepted frame replaced/dropped before graphics submission has a cancelled
completion. Call `Window.show()` to submit; poll/wait before reusing its input
storage. See [display lifetime guidance](display_frame.en.md).

Notes:

- `canvas.set_image(frame)` forwards to `canvas.submit_frame(frame)`.
- Ordinary `canvas.set_image(...)` inputs remain supported. CUDA Taichi field
  and ndarray images are packed directly into a Vulkan-exportable shared buffer
  when device identity and external memory/semaphore capabilities qualify.
  Other CUDA/Vulkan inputs retain the established device staging path; neither
  path requires a per-frame device-to-host round trip.
- Contiguous host `uint8` RGBA NumPy inputs are submitted directly through the
  host RGBA8 path. Use `DisplayFrame.from_packed_u32_ndarray(...)` only when
  the producer already writes packed RGBA8 into a 2D `ti.u32` ndarray.
- CUDA-Vulkan sharing is automatic and fail-closed. If qualification fails,
  `set_image()` preserves the same result contract through the established
  staging path. `window.get_display_stats()` reports the path that submitted.

### Display Statistics

Location: `taichi_forge.ui.window.Window`.

| API | Purpose |
| --- | --- |
| `window.is_headless_display()` | Return whether the window uses the offscreen display sink. |
| `window.get_display_stats()` | Return display submission statistics for `set_image` / `show`. |
| `window.reset_display_stats()` | Reset display submission statistics. |

Use these APIs to measure accepted, submitted, dropped, and reused frames, plus
`zero_copy_render_submissions` and `last_render_zero_copy`, in an engine loop.

See also [Display frame submission](display_frame.en.md).

### Window Edge Layout

Location: `taichi_forge.ui.window.Window`.

`window.configure_layout()` reserves any combination of top, bottom, left, and
right logical-pixel regions around one central render viewport:

```python
layout = window.configure_layout(
    top=ti.ui.EdgeRegion(size=44, resizable=False),
    bottom=ti.ui.EdgeRegion(size=28, minimum_size=20),
    left=ti.ui.EdgeRegion(size=260, minimum_size=160),
    right=ti.ui.EdgeRegion(size=320, minimum_size=180),
    minimum_render_size=(320, 240),
)

with layout.region("top") as bar:
    bar.text("Simulation")
with layout.region("left") as panel:
    panel.text("Scene")
with layout.region("right") as panel:
    panel.text("Solver")
```

`None` disables an edge. Each enabled edge is independently resizable and
collapsible: drag its inner boundary, double-click it to collapse, or click
the small edge handle to restore it. `layout.set_collapsed()`, `toggle()`, and
`disable()` modify one edge, while `layout.state` reports logical and
framebuffer rectangles.

The central rectangle drives the Vulkan/Metal viewport and scissor, camera
aspect, scene/circle/line dimensions, and fullscreen images. The swapchain,
clear, screenshot, and depth-buffer shape stay full-window, so no intermediate
render target or pixel copy is added. Viewport-local interaction uses
`window.get_render_cursor_pos()`, `is_cursor_in_render_viewport()`, and
`is_render_input_available()`; existing `get_cursor_pos()` remains
full-window for compatibility.

### Responsive GGUI Panels and Fonts

Location: `taichi_forge.ui.imgui.Gui`, returned by `window.get_gui()`.

| API | Purpose |
| --- | --- |
| `gui.set_font_scale(scale)` | Use a fixed positive font scale and disable automatic height tracking. |
| `gui.set_font_scale_from_window_height(reference_height, reference_scale=1.0)` | Continuously derive the font scale from the window's logical height. |
| `gui.get_font_scale()` | Return the effective font scale prepared for the current frame. |
| `gui.set_font_size(size)` | Use a fixed font size measured in logical pixels. |
| `gui.set_font_size_from_window_height(reference_height, reference_size=16, minimum_size=12, maximum_size=24)` | Continuously derive a bounded, readable logical-pixel font size. |
| `gui.get_font_size()` | Return the effective logical-pixel font size. |
| `gui.set_font_zoom(zoom)` / `gui.get_font_zoom()` | Set or inspect user zoom layered over fixed or responsive sizing. |
| `gui.adjust_font_zoom(delta)` / `gui.reset_font_zoom()` | Change user zoom or restore it to 1 without discarding the base policy. |
| `gui.enable_font_shortcuts(enabled=True)` | Enable or disable edge-region font shortcuts. |
| `gui.sub_window(name, x, y, width, height=None)` | Create a fixed-width panel whose height follows its visible contents. A numeric height preserves fixed-size behavior. |
| `gui.collapsible_section(name, default_open=True)` | Create an independently expandable section inside the current panel. |

Height tracking applies
`reference_scale * logical_height / reference_height` at each GGUI frame
boundary. It uses the logical display height reported by ImGui, not the
framebuffer pixel height, so HiDPI pixel density does not multiply the scale a
second time. A minimized zero-height window keeps the last valid scale.
The logical-size variant applies the same linear policy and clamps it to
`[minimum_size, maximum_size]`. Its defaults produce 16-pixel text at the
reference height while retaining a readable 12-to-24-pixel range. It derives
the scale from the actual default font size rather than assuming a particular
font atlas. User zoom multiplies either base policy. While the pointer is over
an edge region, `Ctrl+wheel` and `Ctrl++/-` adjust it in 0.1 steps, and
`Ctrl+0` resets it; render-viewport wheel input remains available to camera
controls. Shortcut adjustment is clamped to 0.5--3.0.

```python
window = ti.ui.Window("simulation", (1280, 720))
gui = window.get_gui()
gui.set_font_size_from_window_height(
    reference_height=720,
    reference_size=16,
)

with gui.sub_window("Controls", 0.02, 0.02, 0.3) as panel:
    with panel.collapsible_section("Solver") as section:
        if section:
            section.text("PCG")
            iterations = section.slider_int(
                "Iterations", iterations, 1, 100
            )
    with panel.collapsible_section(
        "Rendering", default_open=False
    ) as section:
        if section:
            section.checkbox("Enabled", True)
```

All size and scale arguments must be finite and greater than zero, and
`minimum_size <= reference_size <= maximum_size`. An auto-height panel uses
Dear ImGui's content measurement every frame, so expanding or collapsing any
number of sections grows or shrinks the panel at the next UI frame boundary
without application-side height calculations. Each open section also gets an
independent widget-ID scope. Font policy changes rendering only; it does not
rebuild the font atlas.
Vulkan and Metal share the calculation and panel behavior, with no GPU readback
or extra GPU submission.

## `taichi_forge.linalg` Sparse Linear Algebra

The module provides fixed CSR/BSR patterns, value-only updates, scale-aware
iterative convergence, provider-neutral MINRES, BiCGSTAB, restarted GMRES,
variable-linear FGMRES, and validated symbolic factorization reuse. The complete usage and
backend matrix is in
[Sparse runtime and linear algebra](sparse_runtime_and_linear_algebra.en.md).
The runtime-bound operator API is documented separately in
[LinearOperator and SolvePlan](linear_operator.en.md).

| API | Purpose | Supported boundary |
| --- | --- | --- |
| `ti.linalg.SparsePattern.csr(rows, cols, row_offsets, column_indices)` | Create an immutable scalar CSR pattern from current-runtime `i32` ndarrays. | CPU `f32/f64` values; CUDA/Vulkan `f32` values. Indices are sorted, unique, and in range per row. |
| `ti.linalg.SparsePattern.bsr(block_rows, block_cols, block_size, row_offsets, column_indices)` | Create an immutable BSR pattern. | Block size 2 through 12. Solver support is narrower than SpMV support. |
| `pattern.matrix(values)` / `SparseMatrix.from_pattern(pattern, values)` | Bind independent numeric values to shared immutable indices. | `values` is a one-dimensional scalar Taichi ndarray on the current runtime. |
| `matrix.update_values(values)` | Replace compressed values without rebuilding indices. | Stored scalar count and compressed order must remain unchanged. |
| `ti.linalg.SparseCG(A, b, ..., atol, preconditioner, rtol)` | Solve an SPD system and return `(x, converged)`. | CPU mutable/fixed CSR/BSR; CUDA scalar CSR/fixed BSR; no Vulkan stored CG. |
| `ti.linalg.SparseMINRES(A, b, ..., atol, rtol)` | Solve an explicitly stored symmetric-indefinite system. | CPU mutable/fixed CSR/BSR, `f32/f64`; identity preconditioner. |
| `ti.linalg.SparseBiCGSTAB(A, b, ..., atol, rtol)` | Solve an explicitly stored nonsymmetric system. | CPU mutable/fixed CSR/BSR, `f32/f64`. |
| `ti.linalg.SparseSolver` | Direct LLT/LDLT/LU factorization and solve. | CPU mutable Eigen providers and documented CUDA scalar-CSR route; no Vulkan. |
| `ti.linalg.OperatorTraits(...)` / `.spd()` | Declare mathematical properties without sampling or inference. | CG/PCG require trusted self-adjoint and positive-definite traits; MINRES requires trusted self-adjointness and rejects a declared-singular operator. |
| `ti.linalg.LinearOperator.from_sparse_matrix(A, traits=...)` | Bind fixed CSR/BSR as a runtime-owned linear map. | CPU `f32/f64`; CUDA/Vulkan `f32`; no copy or fallback. |
| `LinearOperator.from_kernel(..., adjoint=...)` / `.from_graph(..., adjoint=..., state=...)` | Bind an exact f32 ndarray kernel ABI or role-qualified compiled Graph; an integer size is square shorthand and a tuple is `(range, domain)`. | CPU, CUDA, Vulkan; explicit adjoint; operator-owned topology/numeric/workspace snapshots. For each distinct dependent pure-dense SNodeTree, `state` supplies at least one representative root-dense scalar/Vector/Matrix Field and retains that tree zero-copy. Missing/extra trees, any sparse/dynamic node in a dependent tree, destroyed storage, or cross-runtime state fails closed. Keys are diagnostic labels; matching is tree-granular. |
| `operator.graph_action(input_arg, output_arg, *, adjoint=False)` | Record one compiled-kernel or direct-dispatch compiled-Graph operator apply into a Graph root or structured `Sequential` body. | CPU/CUDA/Vulkan f32. Generic and legacy compiled Graphs preserve ordered multi-dispatch forward actions; the generic form records an explicitly registered adjoint. Compatible values-only generations rebind at launch and are pinned per submission without an outer-Graph rebuild. Topology/schema/SNode/runtime changes fail closed. A single recorded action does not guarantee a speedup; the intended benefit is multi-action composition. |
| `operator.prepare_apply(input, out, *, adjoint=False)` | Return `PreparedOperatorPlan` with fixed dense bindings and a pinned recordable generation (0.6.3). | f32 qualified actions; no math at preparation or field staging. Numeric/coefficient publication requires reprepare; input/live field contents remain live. `record()` is root-only and separately retains the snapshot. See [prepared apply](linear_operator.en.md#prepared-apply-063). |
| `ti.linalg.FieldLinearOperator(matvec_kernel)` | Wrap the callback-only `(x, y)` field ABI used by `MatrixFreeCG` and `MatrixFreeBICGSTAB`. | Field-shaped legacy contract; no provider capability, resource-generation, storage-view, composition, or SolvePlan adaptation. |
| `ti.linalg.prepare_matrix_free_cg(A, b, x, ...)`, `prepare_matrix_free_bicgstab(...)` | Bind a field operator, rhs, initial guess and solver controls for repeated Python-driven solves. Update the field values and call `plan.solve()` for each rhs. | The callback overwrites its output. CG owns four scratch fields and BiCGSTAB owns nine. Use a context manager or `close()` to release them. |
| `ti.linalg.vector_view(field, *, indices=None, offset=None, length=None, stride=1)` | Declare a canonical root-dense scalar/Vector/Matrix field as a runtime-bound scalar-flat vector, optionally with an indexed subset/permutation or immutable range. | 1D/2D/3D, `f32/f64`, subject to operator/provider/backend dtype support. `indices` are nonempty, in-range, unique `i32` values frozen at construction. A range is host-known, positive-stride, bounds-checked, and mutually exclusive with indices. Compact `stride=1` ranges retain qualified direct storage; strided/indexed views use device staging. Sparse SNodes and noncanonical layouts fail explicitly. |
| `ti.linalg.vector_io_capabilities()` / storage-view metadata | Inspect the versioned storage, layout, execution mode, zero-copy eligibility, and indexed-topology contract. | Compiled kernels directly bind compact and rank-one scalar affine runtime storage on CPU/CUDA/Vulkan. Compiled Graphs directly bind compact storage and preserve zero-copy affine execution through backend-qualified dispatch. Native CSR/BSR accepts compact direct storage on CPU/CUDA; Vulkan dense fields and solve boundaries use reusable device staging. |
| `operator.apply(x, out=None, *, alpha=1, beta=0, addend=None)` / `operator @ x` | Synchronously compute `out = alpha * A(x) + beta * addend`. | Scalar one-dimensional ndarray, scalar-linearizable dense field/view, or qualified `DenseNdarrayView`; general coefficients on CPU and for CUDA/Vulkan f32 ndarrays; `beta=0` does not read addend; input/output may not alias. GPU addend/output alias uses one persistent scratch. |
| `operator.parameterized_affine(other=None, *, alpha, beta, alpha_range, beta_range)` / `.update_parameters(...)` | Build `alpha*A + beta*B`, or an identity shift when `other` is omitted, and atomically publish coefficient generations. | CPU `f32/f64`; Program-bound CUDA/Vulkan `f32`. Closed ranges are mandatory and bound trait proofs. Updates require the exact current version; cached Graph actions rebind without rebuild and pin in-flight generations. |
| `operator.scaled(...)`, `.shifted(...)`, `operator + other`, `.compose(...)`, `.adjoint()`, `block_diagonal(...)`, `identity(...)` | Construct minimal linear-operator algebra. | CPU `f32/f64`; Program-bound f32 scale/shift/sum/compose on CUDA/Vulkan. GPU fixed-layout block diagonal requires direct-affine f32 leaves and uses consecutive zero-staging subviews. With recordable leaves, the container is itself a Graph/SolvePlan action with private derived subviews and no block-sized temporary. A recordable shift adds one in-place `axpby`, with no identity-sized temporary. Explicit adjoint capability is required. |
| `ti.linalg.inverse_block_diagonal(inverse_blocks, block_size, *, assume_spd=False, assume_nonsingular=False)` | Build a recordable fixed-linear scalar or small-block inverse preconditioner from caller-supplied row-major f32 inverse blocks. | CPU/CUDA/Vulkan, sizes 1–12. Assert SPD for PCG or nonsingularity for a fixed right GMRES preconditioner. Use `update_numeric()` when coefficients change. |
| `ti.linalg.SmallBlockInverseBuilder(block_size, block_count, regularization=0, pivot_tolerance=...)` | Build row-major f32 inverse blocks on device through `build()` or one-dispatch `graph_action()`. | CPU/CUDA/Vulkan, sizes 1–12. Pivot tolerance is relative to the largest absolute regularized block coefficient; f32-unrepresentable controls fail. Per-block device status is 0 success, 1 non-finite, or 2 singular/ill-conditioned; failed output is zero. No implicit status readback or SPD inference. |
| `ti.linalg.qualify_operator(operator, reference=..., ...)` | Generate versioned, JSON-serializable provider-neutral protocol evidence. | Records oracle/adjoint/generalized apply, synchronous timing, resource stamps, and native counters; unsupported paths do not fall back. |
| `summarize_operator_qualifications(reports)` | Build a deterministic backend/provider support matrix from detached reports. | Schema-v1 JSON dictionary preserving passed/failed/unsupported status for every check. |
| `ti.linalg.qualify_solve_plan(plan_or_factory, rhs, reference=..., ...)` | Generate versioned correctness, lifecycle, and execution evidence for one single or independent-batch plan. | Separates build/first/warm wall time and qualified async submit; records true residual, A/M identity, iteration/work/resource/pacer telemetry; device time is never inferred. |
| `summarize_solve_qualifications(reports)` | Build a deterministic solver/backend/provider/policy matrix from detached reports. | Schema-v1 JSON dictionary retaining checks, timing availability, normalized work metrics, and original telemetry. |
| `ti.linalg.PreconditionerPlan(target, action, method=..., behavior=..., selection=...).setup()` | Establish provenance and compatibility for a fixed-linear approximate inverse or a bounded variable-linear action table. | `action` is one operator for `fixed_linear` or a 1-32 operator sequence for `variable_linear`; the latter uses `selection="cyclic"` for FGMRES. CPU/CUDA/Vulkan; target updates are stale by default. A recordable fixed-linear action can be consumed by Graph PCG while each ticket pins its exact approved target/action pair. A variable table validates every action before publishing any generation. |
| `preconditioner.pin()` / `.apply(r, out=None, iteration=0)` / `.metadata` / `.statistics()` | Pin exact target/action generations and apply a native action. | No Python hot-path callback; `iteration` selects a variable-linear action. Reports build/accepted stamps, schedule update counters, generation publish/retire/release telemetry, and refresh operation/transfer/resource counters. Solver telemetry separately reports action selections and wraps. |
| `ti.linalg.SolvePlan(operator, method=..., preconditioner=..., execution_policy=..., check_interval=..., restart=..., submission_workspace_lanes=1, submission_workspace_saturation="wait")` | Build a persistent CG, PCG, MINRES, BiCGSTAB, restarted GMRES, or FGMRES plan. | CPU GMRES/FGMRES support compatible `f32/f64` host actions. CUDA/Vulkan `f32` support fixed stored or compiled providers; FGMRES consumes a finite variable-linear action table, stores `restart` preconditioned basis vectors, and uses direct native submission. Submission workspace options apply only to the cached f32 CG/PCG `submit()` Graph. Restart accepts integers from 1 to 32. See the detailed guide for the complete provider and policy matrix. |
| `plan.graph_action(rhs_arg, output_arg, initial_guess=..., name=...)` | Inline a complete f32 CG/PCG solve as a structured Graph action and expose device terminal resources. | Requires recordable A and optional fixed-linear M. `action.allocate_terminal()` supplies the explicit runtime packet; one compiled Graph instance owns one completion-fenced workspace lane. |
| `action.statistics()` / `plan.graph_action_statistics()` | Attribute enclosing Graph submissions, observed ticket completions, and explicit terminal snapshots to one action or all actions created by a plan. | Adds no device dispatch or implicit terminal readback. Iterations advance only when `terminal.snapshot()` materializes the packet; a nested packet describes its last action invocation. |
| `plan.submit(rhs, initial_guess=None, out=None, pacer=None, lane=None, on_saturation="wait", telemetry=False, workspace_lane=None)` | Submit one complete solve and return `SolvePlanSubmission`. GPU submissions accept the same `False`/`"summary"`/`"timestamps"` modes as `Graph.submit()`; `True` aliases timestamps. | CUDA/Vulkan require a recordable f32 CG/PCG device-convergent plan, reuse one cached Graph/ticket, and materialize terminal state only in `result()`. CPU executes exact native `solve()` synchronously and returns a completed lane-0 submission without Graph telemetry. |
| `plan.prepare_telemetry(mode, with_initial_guess=False)` | Build and prepare the selected cached GPU submission variant without submitting a solve or allocating caller output/terminal state. | CUDA/Vulkan device-convergent plans only; no-initial and explicit-initial variants are independent. |
| `plan.submission_statistics()` | Inspect cached submission variants, lanes, bytes, calls, failures, telemetry requests, and terminal materializations. | No-initial and explicit-initial variants are independent Graphs and therefore own independent lane pools. |
| `plan.solve(rhs, initial_guess=None, out=None)` | Return an immutable `SolveResult` with solution, true-residual terminal state, and structured `breakdown_reason`. | Scalar one-dimensional ndarray or supported dense field/view. Qualified recordable Graph Krylov binds compact/contiguous Field operands in its preamble/epilogue without separate pack/unpack submissions; other Field layouts use reusable device pack/gather and unpack/scatter. No conversion occurs inside an iteration. RHS/output aliasing is prohibited. |
| `plan.execution_capabilities()` | Return the backend/provider policy matrix, selected default, automatic replay primitive, and structured unsupported reason. | CUDA stored f32 CSR/BSR CG/PCG defaults to auto-upgrading `bounded_convergent`. CUDA compiled-kernel f32 CG/PCG and compiled-Graph CG report `device_convergent` as `explicit_only`; recordable compiled-Graph PCG selects it automatically. Vulkan recordable compiled-kernel CG/PCG and compiled-Graph PCG select it automatically, while compiled-Graph CG remains explicit-only. Direct requests fail without fallback when unavailable. |
| `ti.linalg.BatchedSolvePlan(operator, batch_size, independent_systems=True, ..., active_system_compaction=False)` | Build homogeneous independent f32 CG/PCG over contiguous flat partitions. | CPU/CUDA/Vulkan; per-system tolerance, status, and iteration count. Recordable A/M may explicitly select `device_convergent`; the default remains host-check execution. Active compaction is an explicit CUDA device-convergent recurrence-only capability; it does not compact A/M provider applies. |
| `batch_plan.solve(rhs_flat, initial_guess=None, out=None)` | Return a flat solution and immutable per-system `BatchedSolveResult` tuples. | Independent direct-sum systems only; not multi-RHS or block Krylov. |
| `batch_plan.submit(rhs_flat, initial_guess=None, out=None, pacer=None, lane=None, on_saturation='wait', telemetry=False)` | Submit a solve and return `SolveSubmission`; GPU device-convergent submissions accept `False`, `"summary"`, `"timestamps"`, or compatibility `True`. | CUDA/Vulkan with `fixed_budget_masked` or qualified recordable-A/M `device_convergent`; one plan-owned slot; optional shared `SubmissionPacer`; exact generations and arrays are retained through completion. Device-convergent execution uses one Graph ticket and exposes its exact stop counter at terminal materialization. |
| `batch_plan.prepare_telemetry(mode)` | Materialize and prepare telemetry for the cached batched Graph replay without solving. | CUDA/Vulkan `execution_policy="device_convergent"` only; fixed-budget host-orchestrated submission has no Graph telemetry arena. |
| `SolveSubmission.done()` / `.wait()` / `.result()` / `.telemetry()` / `.workspace_lane` | Observe completion, materialize one packed terminal state, and return result or opt-in telemetry. | `done()` does not release the slot; `wait()`/`result()` surface backend faults and release it. `telemetry()` returns `None` unless requested and never invents unavailable device counters. |
| `batch_plan.clone_workspace()` | Create an equivalent plan with independent Krylov state. | Required for concurrent submissions; each clone owns another full workspace. Inspect `clone_workspace_payload_bytes` before constructing a pool. |
| `batch_plan.workspace_pool(lanes, workspace_saturation='wait')` | Create lazy, round-robin independent workspace/Graph lanes. | Every materialized lane owns a full payload and Graph instance. Submit may pin `workspace_lane`; saturation waits or raises explicitly. Pool statistics report materialized/capacity bytes and do not promise physical GPU overlap. |
| `operator.statistics()` / `plan.statistics()` | Return provider/plan execution and workspace diagnostics. | Single-system GPU plans report exact A/M, dot-product, multi-dot, and vector-update work where available, logical/executed/masked iterations, workspace bytes, action counters, preconditioning side, and chunk activity. Recordable Graph Krylov additionally reports its two-stage reduction strategy, block size, items per thread, partial count, fixed scratch bytes, and encoded window sizes. Batched schema v5 separates host-check recurrence replay from whole-solve `device_convergent_replay`, reports terminal-packet and compaction resources, and includes the exact logical stop counter; unavailable backend encoded/masked counts are not inferred. A diagnostic snapshot is not part of the numerical result. |

Iterative convergence uses
`||b - A x||_2 <= max(atol, rtol * ||b||_2)`. Taichi does not infer
symmetry or positive definiteness. Unsupported format/backend operations fail
without a host fallback.

For batch size `B`, per-system size `N`, and f32 storage, one host-check CG
plan has a logical ndarray workspace payload of
`12 * B * N + 92 * B + 24` bytes. PCG uses
`16 * B * N + 92 * B + 24` bytes. Device-convergent execution adds 12 bytes;
CUDA active-system compaction adds another `4 * B + 8`. Every clone or
materialized pool lane adds the corresponding payload. These values include
the packed terminal packet but exclude allocator rounding and reservation,
backend driver objects, RHS/output/initial-guess vectors, and operator/preconditioner
resources; `statistics()["resources"]` also reports the exclusion list.

`SparseSolver.analyze_pattern(A)` may be reused across
`factorize(B)` calls only when the complete compressed index pattern
is identical. A value update after factorization makes the factorization stale
until `factorize()` runs again. All patterns, matrices, ndarrays, and
solvers are Program-generation objects and become invalid after
`ti.reset()`.

### Block sparse products with mutable topology

On CPU, CUDA and Vulkan, `ti.linalg.device_bsr_matvec` and `device_bsr_transpose_matvec`
compute Ax and Aᵀx from the same block rows, column indices and matrices.
The corresponding `GraphBuilder` methods take the same arguments.
Compute AᵀAx with the arrays from the [2×3 example](../../python/taichi_forge/examples/graph/device_bsr_matvec.py).

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_matvec import buffers, load_frame

ti.init(arch=ti.cpu, enable_fallback=False)
a, extent = buffers()
load_frame(a, "base")
extent.set(5)
matrix = (a["rows"], a["cols"], a["blocks"])
ti.linalg.device_bsr_matvec(*matrix, a["x"], a["y"], a["forward"], extent=extent)
ti.linalg.device_bsr_transpose_matvec(
    *matrix, a["y"], a["z"], a["normal"], extent=extent, upstream_status=a["forward"]
)
ti.sync()
assert a["normal"][0] == 0
print(a["z"].to_numpy())
```

* Forward multiplication accepts `alpha` and `beta` as keywords and computes
  `out = alpha * (A x) + beta * out`. The defaults are 1 and 0. Coefficients must be zero or round
  to finite normal values in the matrix dtype. Zero beta ignores the old output. Zero alpha still
  checks the product inputs and intermediate values.
* `ti.linalg.device_bsr_residual(*matrix, x, rhs, out, status, extent=extent)` writes `rhs - A x`
  directly. Supply a separate read-only `rhs` matching `out`. An empty row contributes a zero
  product and retains its right-hand side in the residual. Both forward operations can be recorded
  and exported via the matching `GraphBuilder` methods. Graphs fix the coefficients while the
  array contents and active block count can change.
* Each p×q block occupies one matrix record in `values`. For M block rows and N block columns,
  the forward operation maps N q-vectors to M p-vectors. The transpose reverses those roles.
  All three arrays share f32 or f64 precision. Vulkan f64 requires shaderFloat64 and shaderInt64.
* Supply M+1 nondecreasing i32 offsets from zero to the active block count and zero-based i32 columns.
  Empty rows, unordered columns and duplicates are valid. Both `column_indices` and `values` have
  the positive capacity of `extent`. Publish the count in blocks. Each product starts from zero and
  adds block contributions in storage order. Within a block, finish each dot product in increasing
  input component order. Inactive blocks and unreferenced vectors do not participate.
* Read the single i32 in `status`. Zero means success. A nonzero `upstream_status` takes priority (5).
  Subsequent checks cover count or overflow flag (1), offsets (2), columns (3), then nonfinite
  operands, products or sums (4). Failure clears the entire output. Zero blocks with all offsets
  zero succeed. Correct the data and resubmit the same binding to recover.
* Use disjoint compact one-dimensional program-owned arrays within each operation.
  Each buffer including component storage must fit in the signed 32-bit byte range.
  Keep inputs and bindings valid until completion and rebind after reset. Automatic
  differentiation is unsupported. Fixed `SparsePattern.bsr` usage stays unchanged.

Run `python -m taichi_forge.examples.graph.device_bsr_matvec --arch cuda --archive blocks.tcm`.
The graph publishes counts on device and reuses bindings across changes to connectivity.
Run the [standalone probe](../../tests/python/aot/solvers/aot_device_bsr_matvec_probe.py)
with `cuda blocks.tcm` in an environment with only the matching Runtime installed.
Export separately for cpu or vulkan. Name every retained array and extent state in `source_bindings`.

### Value transforms and residuals on mutable CSR rows

The following extensions apply to ordinary calls. Forward `device_csr_matvec`
accepts `alpha=1.0, beta=0.0` for `out = alpha * (J @ x) + beta * out`.
Use zero or coefficients that round to finite normal values in the input dtype.
Zero beta ignores old output. Zero alpha still checks the product.
`device_csr_residual(*csr, x, rhs, out, status, extent=nnz)` writes `rhs - J @ x`
directly, preserving the separate RHS without allocating a product array.

Pass offsets, columns and values as `csr`. Use disjoint outputs. The following
calls accept optional `upstream_status` and use the product status codes below.
Failures clear all output. Updated values reuse the structure and have zero padding.

- `device_csr_diagonal(*csr, out, status, extent=nnz)` extracts a square diagonal,
  summing duplicates in storage order and writing zero for missing entries.
- `device_csr_add_diagonal(*csr, delta, out, status, extent=nnz)` adds each increment to
  the first stored diagonal of its row. Missing slots for nonzero increments give status 6.
- `device_csr_scale(*csr, out, status, extent=nnz, row_scale=u, column_scale=v)` applies row
  then column factors. Provide at least one. The column count defaults to the column scale
  length or the row count. Pass `cols` for row-only scaling of a rectangular matrix.

These three transforms read dimensions at call time. For the same dtype,
option combination and execution mode, the compiled kernel can be reused
across row counts, column counts and storage capacities.

### Products with mutable CSR rows

Use `ti.linalg.device_csr_matvec` for Jv and
`ti.linalg.device_csr_transpose_matvec` for Jᵀλ on CPU, CUDA and Vulkan.
The basic products are also available as methods of `ti.graph.GraphBuilder`.
They read the device arrays on every call or replay. Use the existing
`SparsePattern.csr` path for fixed, sorted, unique patterns.

The forward product chooses a schedule from the backend, row count and
capacity without reading the live count on the host. Larger matrices can
check row offsets and active columns in parallel. Only after all checks pass
does each row accumulate in storage order. Parallel kernels can be reused
across sizes within a schedule. Switching schedules may incur a new compilation.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
def put(data, dtype):
    buf = ti.ndarray(dtype, len(data))
    buf.from_numpy(np.array(data, np.int32 if dtype == ti.i32 else np.float32))
    return buf

offsets = put([0, 2, 2, 5], ti.i32)
columns = put([2, 0, 3, 1, 2], ti.i32)
values = put([1, -1, 1, 1, -2], ti.f32)
v = put([1, 2, 4, 8], ti.f32)
nnz = ti.DeviceExtent(5).set(5)
y, z = ti.ndarray(ti.f32, 3), ti.ndarray(ti.f32, 4)
sy, sz = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.linalg.device_csr_matvec(offsets, columns, values, v, y, sy, extent=nnz)
ti.linalg.device_csr_transpose_matvec(
    offsets, columns, values, y, z, sz, extent=nnz, upstream_status=sy,
)
ti.sync()
assert sz[0] == 0
print(y.to_numpy(), z.to_numpy())
```

The example gives y = [3, 0, 2] and z = [−3, 2, −1, 2]. The transpose
also accepts any independent row vector λ. Omit `upstream_status` for an
independent product. To use mutable contributions, pass the output offsets,
unique IDs, sums and output extent from `device_segmented_coalesce` directly
as offsets, columns, values and nnz. IDs must be valid column numbers.

* Use disjoint one-dimensional scalar ndarrays including the extent state.
  The row vector length R, column vector length C and entry capacity N
  are fixed and positive. Forward reads C and writes R, transpose reads R
  and writes C. Vectors and coefficients share one dtype (f32 or f64).
  Both the coefficient and i32 column arrays have length N. Only the active prefix participates.
* Supply R+1 nondecreasing i32 offsets from zero through the device count.
  Equal offsets describe an empty row. Every active column must be in
  [0, C), including entries whose coefficient is zero. Columns may be
  unsorted. Each entry contributes separately, including repeated columns
  within and across rows. All output positions are overwritten.
* One device writer accumulates in row and entry order in that dtype. Pre-summing
  duplicates can change rounding. Allow for device arithmetic, contraction
  and subnormal handling. The small f32 tests use absolute tolerance
  1e-6 and relative tolerance 1e-5. Choose tolerances for your input scale.
  The work is linear in dimensions and active entries. No dense matrix,
  stored transpose or extra workspace is needed. Prefer small systems.
* Check the length-one i32 status. Zero means success, including a valid
  empty matrix. Errors clear the entire output. Code 1 indicates an invalid
  count or upstream extent overflow, 2 malformed offsets, 3 a bad column
  and 4 a nonfinite active coefficient, referenced vector element, product
  or partial sum. A nonzero optional input status takes priority and gives 5.
  Pass the prior status when chaining products. Gate user updates on success.
* Name all retained arrays and extent states in AOT `source_bindings`.
  Keep buffers alive until completion and wait before host access or reuse.
  Runtime reset invalidates the bindings. Automatic differentiation is
  unsupported.

Run `python -m taichi_forge.examples.graph.device_csr_matvec --arch cpu --archive products.tcm`
to see coalescing, both products, inner products and guarded updates over
seven frames. Choose `cuda` or `vulkan` for a GPU. Replace the archive
option with `--eager` for ordinary calls.

### Physical gradients on sparse grids

Pass `gradient_spacing` to `ti.geometry.device_grid_interpolation` or its
GraphBuilder method to request both values and spatial derivatives. Omit
it for the value-only layout below. The
[example](../../python/taichi_forge/examples/graph/sparse_grid_gradient.py)
runs with `python -m taichi_forge.examples.graph.sparse_grid_gradient --arch cpu`.
Use `--eager` for direct calls or `--archive grid.tcm` for the linear plan.

```python
builder.device_grid_interpolation(
    cells, fractions, nodes, offsets, columns, weights, status, workspace,
    point_extent=points, node_extent=active_nodes, extent=edges,
    gradient_spacing=spacing, basis="linear", upstream_status=prior,
)
```

Supply a disjoint f32 array of shape (D,) containing positive normal
grid steps in spatial column order. The array can change between
submissions. For point capacity N, use R = N(D+1) rows and R+1 offsets.
Block i starts at row i(D+1) with the value J. Its next D rows contain
G in x, y, then z order, in inverse physical length units. Each row
stores its own nonzero coefficients in stencil order. Distinct nodes
are shared across rows by the complete key. For width S = 2 or 3,
at most NSᴰ nodes and RSᴰ entries suffice. Capacities may be smaller
when support overlaps or coefficients vanish.

For derivative d, differentiate only that axis factor and divide by
spacing[d]. Linear uses −1 and +1, including the forward cell at an
integer knot. The quadratic derivatives from left to right are
t−0.5, −2t and t+0.5 with the center convention below. Omit exact
zeros independently per row. Supply a field at **every** published
node, including nodes only used by derivatives. The result describes
the field at fixed node values and does not differentiate the topology.

Use `device_csr_matmul` on a (V,K) field for (R,K) samples. For Gᵀb,
set each value row of the (R,K) load to zero, put b in the derivative
rows and use `transpose=True` on the same table. The example chooses
b = −volume × flux for the interior weak divergence term. Its nodal
fields are affine near the origin, constant, and a last-axis plane
indicator. The operator adds no signs, volume factors or boundary terms.

The checks below also apply to signed derivatives. Invalid spacing
(including subnormal steps) gives 6, even for an empty valid prefix.
Power-of-two scaling protects intermediate derivative products. A
required coefficient outside normal f32 range or a required node
outside signed i32 fails the whole table with 2. Allow f32 rounding,
including cancellation with large field offsets. Keep independent
ports disjoint across nodes as well as within each operation.

### Sparse grid interpolation

Use `ti.geometry.device_grid_interpolation` or the matching GraphBuilder
method. The [example](../../python/taichi_forge/examples/graph/sparse_grid_transfer.py)
uses the same table J for Jᵀ times point mass and momentum, then J times
node velocity and an independent field. Run
`python -m taichi_forge.examples.graph.sparse_grid_transfer --arch cpu`.
Use `--eager` for direct calls or `--archive grid.tcm` to export the
linear plan. Change inputs and the device point count between submissions.

```python
builder.device_grid_interpolation(
    cells, fractions, nodes, offsets, columns, weights, status, workspace,
    point_extent=points, node_extent=active_nodes, extent=edges,
    basis="quadratic", upstream_status=prior,
)
```

| Binding | Compact scalar ndarrays and device counts |
| --- | --- |
| cells, fractions | i32 (N,D+1) group and lower cell, f32 (N,D) local fractions. D = 2 or 3 |
| point_extent, node_extent, extent | DeviceExtent capacities N, V, C. Read points, publish distinct nodes and entries |
| nodes | i32 (V,D+1) group and integer coordinates |
| offsets, columns, weights | i32 (N+1,), i32 (C,), f32 (C,). Row i uses [offsets[i], offsets[i+1]) |
| workspace | i32 (3V,) for the directory |
| status, optional upstream_status | Separate i32 (1,) arrays |

Use positive capacities, at most 2³¹−1 bytes per array, and disjoint
storage for independent bindings across the whole submission. Keep them
alive without external writes until completion. Use f32 and disable fast
math for the tested CPU, CUDA and Vulkan path. No 64-bit coordinate
conversion or world-space quantization is needed.

For each fraction f in [0,1), `linear` (default) assigns 1−f and f to
offsets 0 and 1. For `quadratic`, let h be 0 below 0.5 and 1 otherwise,
and t = f−h. The centered B-spline weights at h−1, h, h+1 are
(0.5−t)²/2, 0.75−t² and (0.5+t)²/2. Take tensor products with the first
axis varying fastest. Omit exact zeros. Visit points in order, assigning
zero-based node IDs at first use of each complete key. Compare by key
after reordering. A row has at most 2ᴰ or 3ᴰ entries. No truncation or
renormalization is applied. Unit sums and first moments hold up to f32
rounding. Measure moments relative to the lower cell. Downstream products
and sums must also fit their own arithmetic range.

Status 0 includes empty success. Invalid fractions including subnormals
give 1. A required node outside signed i32 or a positive weight rounded
to zero, subnormal or nonfinite gives 2. Insufficient node or entry space
gives 3, invalid point count or flag 4, and nonzero upstream status takes
precedence with 5. Failure publishes [0,1] for both outputs. Inactive rows
are empty. All unused keys and weights are zero and unused columns are −1.
Chain status through both matrix products. Only divide momentum by positive
mass. Conservation of totals does not imply point velocities round-trip.

### Integer offset lookup on sparse grids

Call `ti.geometry.device_grid_lookup` directly or use the matching
GraphBuilder method. The [transfer example](../../python/taichi_forge/examples/graph/grid_lookup.py)
takes the unique rows and group count of `device_group_rows` as sources.
Update the two input tables and their active prefixes independently.

```python
builder.device_grid_lookup(
    sources, queries, shifts, offsets, columns, slots, status, workspace,
    source_extent=occupied, query_extent=active_queries, extent=edges,
    upstream_status=prior,
)
```

For each active query i, visit shifts k in input order. Add the shift
only to the spatial coordinates and keep the group unchanged. On a
complete key match, emit the current source row and k, both zero-based.
Repeated queries and repeated shifts retain their own hits. A zero
shift tests the original cell. A sum outside signed i32 or an absent key
is a miss. Empty and inactive rows have equal start and end offsets.

| Binding | Compact i32 scalar ndarray or DeviceExtent |
| --- | --- |
| sources, queries | (N,D+1), (M,D+1). Group followed by D = 2 or 3 coordinates. Active source keys must be unique |
| shifts | (K,D). All K rows participate |
| source_extent, query_extent, extent | Capacities N, M, C. Read the first two and publish the hit count in the third |
| offsets, columns, slots | (M+1,), (C,), (C,). Row i occupies [offsets[i], offsets[i+1]) |
| status, optional upstream_status | Separate (1,) arrays for lookup and upstream status |
| workspace | (3N,) for the source directory |

Use fixed positive capacities N, M, K and C. Each array is limited to
2³¹−1 bytes. Allocate independent bindings separately and keep buffers
alive and free of external writes until completion. Lookup on CPU, CUDA
and Vulkan uses only 32-bit integers. The full signed range is valid.
Compare every column after hashing. No position quantization is needed.

Status 0 publishes [hits,0]. Duplicate sources give 1, short output 3,
invalid counts or overflow flags 4, and upstream failure 5. Failure
publishes [0,1] with zero offsets. Unused columns and slots are −1.
Correct the input and replay. Assign `factors[slots[e]]` only for valid
entries. Pass the same CSR matrix and edge extent to both JX and Jᵀy
with independent query loads y. Chain statuses between operations.
Change weights without reading the count or rebuilding the graph.
See [cost and limits](../../benchmarks/geometry_radius.md#integer-offset-lookup).

### Rebinding vector and matrix arrays in a Graph

Program-owned, packed contiguous ndarrays can retain their vector and matrix element types.
In this example v, mid and dst are one-dimensional vec2 ports, C holds mat2 elements and d is a
concrete array of two offsets. Both kernels process two particles. The frame counter is omitted here.

```python
builder.dispatch(affine, v, C, d, mid)
builder.dispatch(consume, mid, dst)
for arg in (v, C, mid, dst):
    builder.require_shape(arg, minimum=(2,))
builder.require_disjoint(v, mid).require_disjoint(mid, dst).require_disjoint(d, mid)
graph = builder.compile()
module.add_execution_plan("particles", graph, source_bindings={"offsets": d})
```

`exact` and `minimum` constrain the outer axes only. Scalar type, vector length and matrix
dimensions in order must agree with the recording. Use
`runtime.ndarray("f32", 5, element_shape=(2, 2))` for five matrices in the standalone Runtime.
A vec4 with the same byte count cannot replace a mat2. A packed three-component i32 element
has a 12-byte stride and 4-byte scalar alignment. Supply exactly two entries under the exported
name `offsets` and keep their storage separate from mid. The final output can reuse v after its
last read. Use `bound.update(args)` for JIT. Prepare the same Runtime plan with new arrays and
keep the original prepared call for reuse.

Run `python -m taichi_forge.examples.graph.tensor_arrays --arch cuda --archive tensors.tcm`.
The second graph reads the upper left 2×3 tile of vectors. With four columns the second row starts
at the fifth element.

### Declaring array shapes in a Graph

Call `require_shape` on the top-level `GraphBuilder` before freezing it. Use either `exact` or
`minimum` per declaration. Here x, y and state are one-dimensional scalar ndarray Args used
by ordinary dispatches in the graph.

```python
builder.require_shape(x, minimum=(65,))
builder.require_shape(y, minimum=(65,))
builder.require_shape(state, exact=(4,))
graph = builder.compile()
```

An x of length 65 and a y of length 80 work together. State must have exactly four entries.
A two-dimensional `minimum=(2, 3)` accepts (2, 4) and rejects both (3, 2) and (1, 6).
Each logical index axis is checked separately. Rank and scalar type must match the Arg.
Pass a nonempty tuple or list of nonnegative i32 integers with a representable byte span.
Repeated lower bounds combine by axis-wise maximum. An exact shape must satisfy every rule.
Unresolved ports, incompatible requirements and unsupported declarations fail explicitly.

Use program-owned packed contiguous ndarrays. Direct execution, binding, updating and standalone Runtime
preparation reject invalid sizes before the first write. A failed update leaves the previous
binding usable. Capacity does not set the work count or restrict kernel writes. Even for zero
active entries, this batch requires full capacity and its clear dispatch writes the entire y.
Declare storage separation separately with `require_disjoint`. Operator and named array
requirements still apply. Graphs without new declarations retain their original behavior.

Re-export once per backend using `Module.add_execution_plan`. Prepare multiple qualifying sets
of buffers with that plan and the matching Runtime. Legacy `add_graph` cannot carry these rules.
Run `python -m taichi_forge.examples.graph.array_shape --arch cuda --archive shapes.tcm`.
The reaction kernel writes only the first 18 entries, preserving the final five in a buffer of length 23.

### Requiring disjoint array storage in a Graph

Call `require_disjoint(left, right)` on the top-level `GraphBuilder` before freezing it. Each port can
be an ndarray Arg used by an ordinary dispatch, or a concrete scalar, vector or matrix ndarray used by a dispatch or
retained kernel operator. The ports may occur in different nodes. For example, after recording the
solver and a kernel summing its reactions into a separate array, declare the pair before compiling.

```python
builder.require_disjoint(reaction, injections)
graph = builder.compile()
```

Unknown, unsupported and self-paired ports fail. Reversed and repeated pairs are equivalent. Declaring
A/B and B/C still allows A and C to share storage when A is read before C is written and no other
constraint applies. The caller is responsible for ordering. Operator requirements remain in force.
Graphs without declarations keep their existing behavior.

Use packed contiguous ndarrays. JIT also accepts compact slices of program-owned scalar ndarrays.
Binding, updating or running a raw mapping fails before execution if the storage ranges cannot be
proved disjoint. Replacement plans must preserve the declarations. Export with
`Module.add_execution_plan` and name concrete arrays via `source_bindings={public_name: array}`.
Runtime checks the exported names at `plan.prepare` without requiring new rules from the consumer.
Re-export per backend and use the matching Runtime. Legacy `add_graph` cannot encode this requirement.
Arbitrary external views, textures and cross-device storage are outside this contract.

Run `python -m taichi_forge.examples.graph.array_disjoint --arch cuda --archive pairs.tcm`.
The `rotate` plan shows a permutation with safe reuse. The `reactions` plan exposes reactions as
`support` and writes the sums into `injections`. The first and third slots sum to about −5 and −1
while the original reactions remain available.

### Independent batches of device graph Laplacians

Use `ti.linalg` or a GraphBuilder instance as `op`. Each independent graph has one scalar RHS.
The next two sections define the boundary, floating gauge, tolerance and stored-solution checks.
Apply them per positive-weight component within each slot. The batch policy `project=True` subtracts
a mean only in floating components. Never pool scales, convergence or cleanup across slots.

```python
op.device_laplacian_batch_solve(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    counts=counts, upstream_status=prior, project=False, flux=flux, balance=balance,
    boundary=(fixed, prescribed, conductance, external, exchange, reaction),
)
```

Use disjoint live flat scalar ndarrays. S = len(limit), N = len(b)/S and M = len(weights)/S
must be positive integers. Pack each array slot by slot with these lengths per slot.

| Arrays | Length each | Contents |
| --- | ---: | --- |
| counts | 2 | i32 active vertices n and active edges m. Only prefixes are read |
| src, dst, weights, optional flux | M | Local i32 endpoints in [0,n), floating weights and oriented flux |
| b, x, removed, residual, optional balance | N | Floating load, potential, correction, residual and net outward edge flux |
| labels, forest | N | i32 minimum local vertex and scratch |
| Optional boundary tuple | N | i32 fixed mask and five floating arrays as below |
| limit, status, optional upstream_status | 1 | i32 step budget, result and producer status |
| info | 2 | i32 steps attempted and first incompatible local label or −1 |

Provide workspace as ten consecutive floating vectors of S×N entries each. Scratch contents are unspecified.
Use a common f32 or native f64 on CPU, CUDA or Vulkan with device fallback disabled.
Vulkan doubles require shaderFloat64 and shaderInt64. Each full allocation including workspace must
fit in 2³¹−1 bytes. Check layout, lifetime and aliasing before dispatch. Keep bindings and inputs stable
through completion and give overlapping executions independent scratch.

(0,0) disables a slot with status 7. Otherwise nonzero upstream status gives 5, then counts outside
1≤n≤N or 0≤m≤M give 4. Positive n with zero edges solves isolated vertices. Negative budgets and
invalid active inputs give 2, numerical failure 3, incompatibility 6 and exhausted budget 1.
Consume only status 0. Failed and disabled slots and all unused tails have zero floating results and
labels −1. Group by (slot,label), e.g. index s×N+label after checking validity. Parallel edges contribute
separately. Zero weights and loops carry no flux. Change counts, topology, boundaries and budgets in place.
Single graphs keep DeviceExtent and CSR batches retain disabled code 6.

One parallel loop assigns one serial solve per slot. Request flux and balance together for one additional dispatch.
With union by size and k attempted iterations, work per valid slot is bounded by
O((n+m)log(n+1)+(k+1)(n+m)+N), plus O(N+M) for optional flux. No dense expansion.
Slow slots can delay completion. See `python -m taichi_forge.examples.graph.device_laplacian_batch --arch cuda`
for device counts and downstream per-slot reactions. Use `--project` for direct counts and explicit projection,
`--eager` for ordinary execution or `--archive batch.tcm` to export the selected plan for the current backend.
Re-export new plans with this version and use the matching Runtime.

### Mixed boundaries for device graph Laplacians

`ti.linalg.device_laplacian_solve` and its GraphBuilder counterpart accept an optional
`boundary` keyword. Omit it to retain the unanchored interface below. Components
are rebuilt from positive weights on each frame. Zero weights and loops carry no flux.

```python
op.device_laplacian_solve(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    extent=edges, upstream_status=produced, project=False, flux=flux, balance=balance,
    boundary=(fixed, prescribed, conductance, external, exchange, reaction),
)
```

The tuple contains six independent length-N vectors. The first four are inputs.
Use i32 zeros and ones for fixed and the same f32 or native f64 as b elsewhere.
Supply finite values even in inactive slots. Prescribed vertices take x=g exactly.
Nonnegative conductance d to external potential u gives outward exchange e=d(x−u).
A zero coefficient closes the port. No threshold drops small positive coefficients
or weights. Return exchange and reaction on every frame. The latter is extra
injection r=Lx+e−b at prescribed vertices, zero elsewhere. It includes the
vertex's own load and exchange. Flux and balance still describe edges only.
Use device_scatter_sum on reaction with labels to obtain totals by component.

Any prescribed vertex or positive d anchors its component. Such components retain
their loads and absolute potentials even with project=True. Initialize free vertices
to zero and prescribed vertices to g. Update only free vertices with L+diag(d),
holding search directions at zero on prescribed vertices. An isolated free exchange
vertex solves x=u+b/d. An entirely prescribed group needs no iterations.
Only floating components use the compatibility check, optional projection and
zero-mean gauge below. The numerical reference remains a free row. The same binding
can change edges, masks, given potentials and exchange parameters between frames.

Let t=b−removed. Check prescribed values and every free equation using stored x.
Return residual=t−Lx−e on free rows and zero on prescribed rows. In anchored groups
the scale is the maximum of |t| and the initial absolute residual over free rows.
Floating groups retain max|t|. Independently check |Σ(t+r)−Σe| in each group
using max(max|t|, max|r|, max|e|, |Σe|). Each bound is atol + rtol times its scale.
Sum in vertex order in storage precision. Invalid masks, negative conductances
and nonfinite inputs give status 2. Arithmetic or final conservation failure gives
3. Only consume a successful frame. Failure also clears exchange and reaction.

Keep arrays disjoint, each within 2³¹−1 bytes. Preserve types, shapes and disjointness
on rebind. Keep storage alive and inputs stable through completion. Scratch size and
dispatch count are unchanged. Extra work is O(N) per step and final accounting reuses
CG storage. The backend requirements below apply, including shaderFloat64 and
shaderInt64 for Vulkan f64.

Run `python -m taichi_forge.examples.graph.device_laplacian_boundary --arch cuda`
for device gather, solve, edge flux and reaction sums. Use `--project` for direct
input with projection, `--eager` for ordinary calls or `--archive boundary.tcm`
for a standalone plan. Replay with `tests/python/aot/solvers/aot_device_laplacian_boundary_probe.py`.

### Unanchored weighted graph Laplacian

Use `ti.linalg.device_laplacian_solve` or the same GraphBuilder method.
Each active (src, dst, w) adds q = w*(x[src]−x[dst]) at src and −q at dst.
Reverse and duplicate records contribute independently. Loops and zero weights
carry no flux. Only positive weights join components, unlike structural CSR.
N vertices and M slots are fixed and positive. Zero active edges are valid.

```python
op.device_laplacian_solve(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    extent=edges, project=False, upstream_status=produced, atol=0.0, rtol=1e-5,
    flux=flux, balance=balance,
)
```

Use disjoint 1D scalar ndarrays. Supply i32 src[M], dst[M], limit[1] (nonnegative),
optional upstream_status[1], labels[N], forest[N] scratch, status[1], info[2]
and DeviceExtent(M) with its own i32 state. All remaining arrays share f32 or
native f64. Supply weights[M], b[N], x[N], removed[N], residual[N] and workspace[10N].
Optional flux[M] and balance[N] go together. A second dispatch consumes a successful
potential to produce oriented edge flux and net outward vertex flux, clearing the tail.
Each array including scratch must fit within 2³¹−1 bytes. Keep all buffers alive and
inputs stable through completion. Preserve layouts and disjoint storage on rebind
and give concurrent executions independent writes. CPU, CUDA and Vulkan stay on
device. Vulkan f64 needs shaderFloat64 and shaderInt64. No autodiff.

The default requires abs(sum(b)) ≤ atol + rtol*max(abs(b)) in each component.
Only project=True subtracts its mean, recorded per vertex in removed (otherwise zero).
The input b stays intact. Solve for t = b−removed. An isolated vertex has zero
potential and follows the same load policy. Use independent matrix-free CG on
each SPD principal minor obtained by grounding the smallest vertex numerically,
then subtract each group's potential mean. No physical support or regularization.
At initialization and every step, evaluate residual = t−Lx from stored x on
all original rows, including the omitted ones. Require max(abs(residual)) ≤
atol + rtol*max(abs(t)) and abs(mean(x)) ≤ 32*eps*max(abs(x)) per group.
Add removed to residual to recover b−Lx up to roundoff. Arithmetic and ordered
sums use storage precision. Cancellation can mask small imbalances within a
group. Use zero or positive finite normal tolerances. Prefer fast_math=False.
Subnormal operands, detected overflow or underflow, invalid division and
nonpositive curvature can fail numerically.

Only status 0 permits consumption. Code 1 means step limit, 2 invalid endpoint,
negative weight, nonfinite input or negative limit, 3 numerical or gauge failure,
4 invalid edge extent, 5 upstream error, 6 incompatible load. info holds attempted
steps and the first incompatible minimum vertex (otherwise −1). Failure sets labels
to −1 and clears x, removed, residual and optional flux outputs. Repair the inputs
and reuse the same bindings. Scratch has no output contract.

A single worker performs union by size and at most K steps for m active edges in
O((N+m) log(N+1) + (K+1)(N+m)) work, plus O(M+N) for optional flux.
No per-step host synchronization. Intended for small graphs.
See `python -m taichi_forge.examples.graph.device_laplacian_solve --arch vulkan`
for gather, solve and flux. Use `--project` for direct input with projection,
`--eager` for ordinary calls or `--archive laplacian.tcm` for a standalone plan.
Replay with `tests/python/aot/solvers/aot_device_laplacian_solve_probe.py`.

### Undirected components of device CSR

Use `ti.algorithms.device_csr_components` or the same method on GraphBuilder.
Each entry of a square CSR prefix connects its two endpoints in both directions.
Reversing or repeating an edge and adding a self-loop leave the partition unchanged.
An explicit zero is an edge, even if duplicate contributions cancelled. Isolates form singletons.

Here op is ti.algorithms or a GraphBuilder. Pass the output offsets, columns, extent and status of
device_coo_to_csr directly as rows, cols, edges and assembled.

```python
op.device_csr_components(
    rows, cols, labels, ids, leaders, status, extent=edges,
    component_extent=groups, vertex_extent=vertices, upstream_status=assembled,
)
op.device_scatter_sum(
    (ones, loads), ids, (sizes, sums), totals, reduced,
    contribution_extent=vertices, target_extent=groups,
)
op.device_gather(
    (sizes, sums), ids, (counts, samples), result, gathered,
    source_extent=totals, index_extent=vertices,
)
```

* Use disjoint flat i32 arrays and separate DeviceExtents. N=vertices.capacity fixes a positive
  number of vertices numbered from 0 through N−1. The N+1 offsets start at 0, never decrease,
  and end at the current edge count M. Supply edges.capacity column indices. Only the first M
  participate. Use positive edge and group capacities. Zero edges are valid.
  Keep each allocation within 2³¹−1 bytes.
* Both labels and ids have length N. Each vertex receives its component minimum in labels and
  a dense ID in ids. groups publishes the component count. leaders has groups.capacity entries,
  with component minima in increasing order and −1 padding. On success labels[i] = leaders[ids[i]]
  and vertices publishes N. Each submission starts over. Dense IDs may change across frames.
* Inputs are read only. Outputs are labels, ids, leaders, groups, vertices and one status.
  Keep bindings live and free of external writes until completion. Status 0 means success,
  1 invalid edge count or overflow, 2 invalid offsets, 3 invalid endpoint, 4 insufficient group
  capacity and 5 nonzero optional upstream status. Failure sets all three output arrays to −1
  and both output states to [0,1]. Both downstream operations report failure and zero outputs.
  Repair the input and resubmit on the same bindings.
* Use N i32 ones and N f32 or native f64 loads. Give sizes, sums and totals the group capacity,
  counts, samples and result the vertex capacity. Add in vertex order in each column's type.
  Counts are exact. Keep partial sums representable and allow for floating-point rounding.
  This f32 path requires no 64-bit Vulkan capabilities. The f64 path requires shaderFloat64
  and shaderInt64. Check any additional producer's requirements separately.
* A single device worker performs union by size with outputs doubling as the forest and ID map.
  Work is bounded by O((N+M) log(N+1)+G) for group capacity G. No auxiliary arrays or host
  convergence checks are needed. The [example](../../python/taichi_forge/examples/graph/device_csr_components.py)
  divides the gathered sums by the counts at each vertex on device. Export with
  `python -m taichi_forge.examples.graph.device_csr_components --arch cpu --archive components.tcm`.
  Pass `cpu components.tcm` to the [Runtime probe](../../tests/python/aot/algorithms/aot_device_csr_components_probe.py).

### Stable grouping of integer rows on device

Use `ti.algorithms.device_group_rows` or its GraphBuilder counterpart.
The [voxel pooling example](../../python/taichi_forge/examples/graph/voxel_pool.py)
publishes a point count, builds keys, sums two features per group and
broadcasts group means with the transpose of the same CSR matrix.
For existing integer records, start with the second call and omit
`upstream_status` if there is no preceding stage.

```python
builder.device_voxel_keys(
    positions, groups, sources, keys, encoded, workspace, extent=rows, radius=0.75,
)
builder.device_group_rows(
    keys, unique, offsets, members, inverse, grouped,
    extent=rows, group_extent=occupied, member_extent=entries, upstream_status=encoded,
)
```

Use separate DeviceExtent objects for input rows, output groups and
output members with positive capacities N, G and C. The input extent is
read-only. Vary its count and input data without rebuilding the graph.

| Binding | Compact scalar ndarray |
| --- | --- |
| keys, unique | i32 (N,W), (G,W). W is 3 or 4. Compare every signed column and number distinct keys from zero in first occurrence order |
| offsets, members | i32 (G+1,), (C,). Group j has increasing original row indices in [offsets[j], offsets[j+1]) |
| inverse | i32 (N,), group index per active input row |
| encoded, grouped, optional upstream_status | Separate i32 (1,) status arrays |
| positions, groups, sources, workspace | Voxel encoding only. f32 (N,D), i32 (N,), i32 (N,), i32 (3N,) for D = 2 or 3 |

`ti.geometry.device_voxel_keys` and the equivalent GraphBuilder method
write (group, cell...) rows with W=D+1. Store the radius in [2⁻³⁰,2³⁰]
as f32, round up to a power of two for cell width, then divide in f64
and floor. Each cell coordinate must have magnitude below 2²⁹. Active
coordinates must be normal finite f32 values or zero. Source IDs must
be unique within each active group. CPU, CUDA and Vulkan grouping use
32-bit integers only. Voxel encoding needs f64 arithmetic. Declare
`spirv_has_float64` for Vulkan AOT with voxel encoding.

Status 0 publishes the group and member counts separately. Inactive
inputs are ignored. Unused unique rows are zero, trailing offsets repeat
the member count, and unused members and inverse entries are −1. Empty
success publishes [0,0] twice. Invalid coordinates or duplicate identities
give encoding status 1 and clear all keys. Short group or member storage
gives status 3. Bad counts or overflow flags give 4. An upstream failure
gives 5. Chain the encoder status into grouping. Failed grouping clears
the result and publishes [0,1] twice. Correct the input and replay.
Pass the member extent and grouping status to CSR multiplication.

Each buffer is limited to 2³¹−1 bytes. Allocate independent ports
separately, including status and scratch across stages. Each operator
enforces disjointness within its own bindings. Keep buffers alive and
free of external writes until completion. Grouping reuses output
storage for the directory. See [cost and limits](../../benchmarks/geometry_radius.md#stable-integer-rows).

### Grouped k nearest neighbors on device

Use `ti.geometry.device_knn` or record the same call on a GraphBuilder.
The [example](../../python/taichi_forge/examples/graph/device_knn.py)
publishes the current counts on device, queries two independent point
sets, computes 1/(1+d²) for each selected edge, and uses the same CSR
for JX and Jᵀ(JX). Wait for the final consumer before inspecting results.

```python
builder.device_knn(
    positions, groups, sources, offsets, neighbors, squared_distances, status, workspace,
    extent=edges, k=2, source_extent=active_sources,
    query=(points, labels, ids), query_extent=active_queries, upstream_status=prior,
)
```

Only `extent` and `k` are required keywords. Use positive physical
capacities N for sources, M for queries and C for output edges. Fix
1 ≤ k < 2³⁰. Without `query`, M=N and the same source prefix supplies
both sides. Each row excludes itself but keeps coincident other rows.
For independent sets, equal IDs and coordinates across sets are eligible.
Only active members of the same group participate. Every replay uses
current positions, labels, IDs and counts.

| Binding | Compact scalar ndarray or extent |
| --- | --- |
| positions, groups, sources | f32 (N,D), signed i32 (N,) groups and i32 (N,) IDs |
| query | Optional tuple of the same three arrays with M rows |
| source_extent, query_extent | Optional read-only DeviceExtent(N) and DeviceExtent(M). Each omitted extent selects all rows of its set. Pass query_extent only with query |
| offsets, neighbors, squared_distances | i32 (M+1,), i32 (C,), f64 (C,) |
| extent, status, upstream_status | Output DeviceExtent(C), i32 (1,) output and optional i32 (1,) input |
| workspace | i32 of length `ti.geometry.device_knn_workspace_size(N, D, query_capacity=M)` = 3×max(N,M). Omit query_capacity for one set |

D is 2 or 3. Require finite normal or zero f32 coordinates and unique
signed IDs per active group within each set. Use distinct storage with
each buffer at most 2³¹−1 bytes. Keep resources live and externally
unchanged while in flight. CPU, CUDA and Vulkan require f64 and i64.
Declare both `spirv_has_float64` and `spirv_has_int64` for Vulkan AOT.

Row i occupies [offsets[i], offsets[i+1]). Each entry pairs the original
source row with its squared distance. Exhaust the group without a radius
cutoff, ordered by computed f64 distance then ascending signed source ID,
including ties at k. Use `fast_math=False` for cross-backend comparisons.
Short rows contain only available members. Inactive rows are empty. Slots
past the edge count hold −1 and +∞. Never use these slots to index or weight.

Success gives status 0 and [count, 0], including a valid empty table.
Invalid input (1), insufficient total edge capacity (3), invalid point
count or overflow flag (4), or failed upstream (5) gives [0, 1], zero
offsets and entirely padded output. Correct inputs and reuse the binding.
See [cost and precision](../../benchmarks/geometry_radius.md#moving-point-prefixes)
for the dense-group worst case.

### Grouped radius neighbors on device

`ti.geometry.device_radius` and `GraphBuilder.device_radius` accept an optional disjoint f64 vector
`squared_distances` of neighbor capacity. Each edge receives its squared center
distance in CSR order. Unused slots and failed frames receive positive infinity.
For suitable capacities, counting can temporarily stage neighbor IDs in this
output to avoid a second search. Longer rows repeat the search in full. Read
the distances only after completion. Membership and ordering are unchanged.
Both the ordinary call and
`GraphBuilder.device_radius` accept
`(positions, groups, sources, offsets, neighbors, status, workspace, *, extent, radius, radii=None, closed=True, unordered=False, squared_distances=None)`.
Bind the output when exporting a plan. Consumers may reuse the rows and distances until inputs change.
Each call rebuilds the nonperiodic CSR. Keep disjoint compact scalar ndarrays
alive and unchanged while in flight. The plan fixes N > 0, D = 2 or 3, positive
edge capacity C, cutoff and selection options.

| Binding | Layout and meaning |
| --- | --- |
| positions | f32 (N,D), finite normal coordinates or zero |
| groups, sources | i32 (N,) each, signed source IDs unique within each group |
| radii | Optional f32 (N,), normal or zero in [0, radius/2] |
| workspace | i32 of length `ti.geometry.device_radius_workspace_size(N, D)` = (3+D)N |
| offsets, neighbors | i32 (N+1,) and (C,), original row indices |
| extent, status | `ti.DeviceExtent(C)` and i32 (1,) |

The f32 cutoff lies in [2⁻³⁰, 2³⁰]. Round it up to a power of two W for
cell width. Require |floor(x/W)| < 2²⁹ on every axis. Each buffer fits
signed 32-bit byte indexing. Test same-group distinct rows against the
cutoff or current sum of radii. Coincident points remain distinct. Use
`closed=False` for strict comparison or `unordered=True` to keep only
the smaller signed ID's outgoing edge. Within a row, visit neighboring
cells from −1 to +1 with x fastest, then increasing original row within
a cell. Use only `neighbors[offsets[i]:offsets[i+1]]` for row i.

CPU, CUDA and Vulkan require f64 and i64. Within 10⁻¹³ relative to the
squared threshold, use integer squares on the W/2²⁹ lattice. Off-lattice
differing coordinates, an off-lattice limit or an inexact radius sum
in this band fail the entire call. Success gives status 0 and extent
[count, 0], including [0, 0]. Invalid input (1), unresolved comparison
(2) or insufficient capacity (3) gives [0, 1] and zero offsets. Unused
neighbor entries are −1. Repair inputs and replay on the same binding.

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_radius import buffers, build_graph

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, extent = buffers()
a["weights"].fill(1)
graph = build_graph(a, extent)
bound = graph.bind({})
```

Upload positions, groups, sources, radii and two feature columns before
each `graph.submit(bound).wait()`. The [example](../../python/taichi_forge/examples/graph/device_radius.py)
passes the same extent and `upstream_status` to `device_csr_matmul`.
Inspect `a["consumer"][0]` before reading `a["sums"]`. Upstream failure
gives 5 and zero sums. Close the graph after the final wait. For AOT pass
`source_bindings=a` including `extent.state` as `state` and declare both
`spirv_has_float64` and `spirv_has_int64` on Vulkan. See [directory costs](../../benchmarks/geometry_radius.md#rebuild-and-consume-on-device)
for the serial build and prefix and the quadratic worst case.

#### Active prefixes and rectangular neighbor transfers

The additional keyword arguments `source_extent`, `query`, `query_extent`,
`query_radii` and `upstream_status` all default to `None`. For a single
set of capacity N, supply only `source_extent=ti.DeviceExtent(N)` to limit
both sides to the same active prefix. The existing shapes, self exclusion
and optional unique-pair rule still apply.

For independent query rows of capacity M > 0, pass a tuple of f32 (M,D)
positions, i32 (M,) groups and i32 (M,) source IDs. N is the source
capacity. Each active group in **each set** must have unique IDs. Equal
IDs or coincident points across sets are valid. Every qualifying source
in the same group contributes to its query row. Cross-set queries reject
`unordered=True`. Supply both `radii` (N,) and `query_radii` (M,) for
sphere sums. The cutoff, endpoint, lattice and row ordering rules above apply.

```python
builder.device_radius(
    positions, groups, sources, offsets, columns, status, workspace,
    extent=edges, radius=0.5, source_extent=active_sources,
    query=(points, labels, ids), query_extent=active_queries, upstream_status=prior,
)
csr = offsets, columns, weights
builder.device_csr_matmul(*csr, x, y, forward, extent=edges, upstream_status=status)
builder.device_csr_matmul(*csr, y, z, adjoint, extent=edges, transpose=True, upstream_status=forward)
```

Use separate input extents of capacities N and M, each optional and read-only.
Omitting one activates that entire set. Publish their counts before the search.
Either count can be zero. Values outside the active prefixes are ignored.
Use `device_radius_workspace_size(N, D, query_capacity=M)` i32 elements,
equal to 3×max(N,M) + D×(N+M). The output has M+1 offsets, with empty
inactive rows and original active source indices. Use a distinct edge
extent of capacity C, C unit weights, x and z of shape (N,2), y of shape
(M,2) and separate i32 (1,) statuses. Unused output rows are zero.

An out-of-range count or nonzero overflow flag gives search status 4.
Nonzero `upstream_status[0]` takes precedence and gives 5. Both fail
before point lookup and clear the table as above. The two chained
products then report 5 and clear their outputs. Keep every buffer
distinct and check the final status after completion. The [runnable
example](../../python/taichi_forge/examples/graph/device_radius_transfer.py)
publishes two counts on device, reuses one CSR for JX and Jᵀ(JX) and
exports the graph with all three extent states bound as arrays.

### Dynamic CSR linear combinations and prescribed values

Both operations are available through `ti.linalg` and GraphBuilder and can be used independently.
Each matrix is a triple of row offsets, column indices and values with its own DeviceExtent.

```python
builder.device_csr_combine(
    A, B, coefficients, C, combined, left_extent=sa, right_extent=sb,
    extent=sc, cols=n, left_status=prior_a, right_status=prior_b,
)
builder.device_csr_eliminate(
    C, rhs, fixed, prescribed, E, corrected, eliminated,
    source_extent=sc, extent=se, upstream_status=combined,
)
```

For equal rectangular shapes with n columns, the two device coefficients give C = αA + βB.
Each row processes scaled entries in storage order, first A then B. Size the output for the union
of coordinates. Unsorted and duplicate columns, explicit zeros, empty rows and empty tables are
valid. A zero coefficient or cancellation preserves structural entries. Both coefficients and all
active entries must be valid even when a coefficient is zero.

Elimination accepts a square matrix of order len(offsets) − 1. The mask `fixed` uses 1 for fixed
and 0 for free components. The mask, prescribed values and both RHS vectors have one entry per row.
Let P project onto free components and let g contain prescribed values at fixed components and
zero elsewhere. The outputs are E = PCP + (I − P) and P(rhs − Cg) + g. Allow one unit diagonal
per fixed row, even for missing diagonals, plus the distinct free-free coordinates. Subtract fixed
column contributions in storage order. No constraints leave the coalesced matrix and RHS unchanged.
Fixing all components gives the identity and prescribed values. All active matrix entries are checked.
The original RHS at fixed rows and prescribed values at free rows are ignored. The inputs remain
available to evaluate Cx − rhs. Free rows measure solution error while fixed rows give reactions.
Elimination preserves symmetry. Callers must ensure positive definiteness when required.

Both operations emit strictly increasing columns within each row and keep structural zeros.
Reordering may affect rounding. Follow the storage, upstream status, separate binding and lifetime
rules of the sparse product below. Use one precision, f32 or f64. Vulkan f64 requires Float64 and
Int64. Indices, masks and statuses use i32. Each array is limited to 2³¹−1 bytes. Unused tails are
ignored. Status 0 means success. Codes 1 through 6 indicate count, offset, column, arithmetic,
upstream or capacity failure respectively. Code 7 indicates an invalid mask. Nonfinite or subnormal
values and nonzero results lost to zero are arithmetic failures. Failure clears offsets, values and
the corrected RHS, sets columns to −1 and publishes [0,1]. Successful empty output publishes [0,0].
Pass both extent and status downstream.

Both operations insert into the output row without extra workspace. Reverse order may require
quadratic movement in a long row. The [example](../../python/taichi_forge/examples/graph/sparse_system.py)
runs weighted assembly, combination, elimination and CG in one submission.
Run `python -m taichi_forge.examples.graph.sparse_system --arch cpu` with optional
`--eager` for direct calls or `--archive system.tcm` for export.

### Sparse products of two mutable CSR matrices

Use `ti.linalg.device_csr_product` or the matching GraphBuilder method.
Each triple contains row offsets, column indices and values. Pass the
column counts of the **stored** inputs. Rows are the offset length minus
one. Set `transpose_left=True` for AᵀB or `transpose_right=True` for ABᵀ.
The inner dimensions after transposition must agree.

```python
builder.device_csr_product(
    (ar, aj, av), (br, bj, bv), (cr, cj, cv), status,
    left_extent=sa, right_extent=sb, extent=sc, left_cols=k, right_cols=n,
    left_status=prior_a, right_status=prior_b,
)
```

Use `device_csr_gram((ar, aj, av), diagonal, (cr, cj, cv), status,
source_extent=sa, extent=sc, cols=k, upstream_status=prior_a)` to form
Aᵀ diag(diagonal) A from a single source binding. Supply one weight per
stored row. Empty rows do not use their weight. General products require
two disjoint inputs. Keep independent arrays, states and statuses disjoint
across the submission and alive without external writes until completion.

Use compact rank-one scalar arrays. Indices and one-element statuses are
i32. Use the same f32 or f64 for all values and weights. Vulkan f64 needs
both Float64 and Int64 support. The f32 path uses only 32-bit arithmetic.
All matrix dimensions and DeviceExtent capacities are positive and fixed.
Each array is limited to 2³¹−1 bytes. For each matrix, allocate rows+1
offsets, with columns and values sized to its capacity. Update contents
and input extent states between submissions. Each extent state holds
the active entry count and overflow flag. Both input statuses are optional.

Rows may be empty, unsorted or contain duplicates and explicit zeros.
The result has strictly increasing columns within each row. Each distinct
structural position consumes one slot even when all contributions cancel
or a diagonal weight is zero. In each output row, visit left entries in
storage order and matching right entries in storage order. Accumulate
in the selected precision. Gram multiplies the entry pair before the
weight, skipping arithmetic on zero paths. Reordering can change rounding.

| Status | Meaning |
| --- | --- |
| 0 | Valid result, including zero entries |
| 1 / 2 / 3 | Invalid extent / offsets / column index |
| 4 | Nonfinite or subnormal active operand or intermediate, or loss of a nonzero product or sum to zero |
| 5 | Nonzero upstream status, checked first |
| 6 | Output capacity exhausted |

Failure clears offsets, sets columns to −1 and values to zero, and publishes
[0,1]. Success clears unused column and value tails the same way. Pass
both the output extent and status to the next operation. One writer uses
the result as its sorted accumulator. No separate workspace or path list
is needed. Transposes rescan input prefixes and insertions can shift a
whole row. Use this path for bounded problems where explicit assembly is
useful. Fill and conditioning can worsen with normal equations.

Run the [example](../../python/taichi_forge/examples/graph/sparse_product.py)
with `python -m taichi_forge.examples.graph.sparse_product --arch cpu`.
Add `--eager` for ordinary calls or `--archive product.tcm` to export.
It applies both weighted matrices and only requests CG for the anchored
positive definite system. The caller is responsible for this condition.

### Multi-column products with mutable CSR rows

`ti.linalg.device_csr_matmul` computes Y = JX. Set `transpose=True` for JᵀX.
For J of size M by N, use row-major (N,K) input and (M,K) output and swap these
shapes for transpose. Keep K=1 for one column. Use disjoint compact scalar ndarrays.
All columns share one CSR structure. Each submission reads current device values,
column indices, row offsets, loads and active counts.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)

def put(data, dtype):
    host = np.array(data, np.int32 if dtype == ti.i32 else np.float64)
    buf = ti.ndarray(dtype, host.shape)
    buf.from_numpy(host)
    return buf

csr = (put([0, 2, 2, 4, 4], ti.i32), put([0, 2, 1, 2], ti.i32),
       put([2, -1, 3, 1], ti.f64))
nnz = ti.DeviceExtent(4)
nnz.set(4)
x = put([[1, 2], [-2, 1], [3, -1]], ti.f64)
y, z = ti.ndarray(ti.f64, (4, 2)), ti.ndarray(ti.f64, (3, 2))
sy, sz = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.linalg.device_csr_matmul(*csr, x, y, sy, extent=nnz)
ti.linalg.device_csr_matmul(*csr, y, z, sz, extent=nnz, transpose=True, upstream_status=sy)
ti.sync()
assert sz[0] == 0
np.testing.assert_array_equal(z.to_numpy(), [[-2, 10], [-9, 6], [-2, -3]])
```

Single matrices use the checks of `device_csr_matvec`. Supply M+1 i32 offsets, equal-capacity
i32 column indices and real values, a one-element i32 status and a matching `DeviceExtent`.
Only the active prefix and participating loads are read. Status 0 means success, 1 indicates
a bad count or overflow flag, 2 invalid offsets, 3 a column out of range, 4 a nonfinite
operand, product or sum, and 5 a nonzero upstream status.

`ti.linalg.device_csr_batch_matmul(*csr, x, out, status, shapes=shapes, states=states,
transpose=False, upstream_status=None)` uses the slot layout of `device_csr_batch_matvec`.
Each of P slots owns M+1 local offsets and equal capacity for columns and values in flat buffers.
Dense bounds are (P,N,K) and (P,M,K), swapped for transpose. Supply interleaved i32 pairs
for active (rows, cols) and (count, overflow) per slot. For square bounds you can replace
`shapes` with `orders`, one active order per slot. Status and optional upstream status
each contain P i32 entries.

- Shape (0,0) or order 0 disables a slot with code 6. Active slots first reject nonzero
  upstream status with 5. Invalid count or overflow gives 4. Invalid dimensions, offsets,
  columns or nonfinite active inputs give 2. Batch mode checks the entire active load block,
  even coordinates without entries. Subnormal inputs or arithmetic failure give 3.
- Both operations validate indices before indirect access. Offsets start at zero and increase
  monotonically, allowing ties, to the active count. Columns are zero-based. Each stored entry
  contributes once, including repeats and explicit zeros. Transpose accumulates contributions
  to a common column in CSR row and storage order. The active count may be zero.
  Empty rows, empty transpose destinations and output tails are zeroed. Input tails are ignored.
  Failure clears all output columns of that system. Repair inputs and submit the same binding.
- Use matching methods on `GraphBuilder` and pass `upstream_status` between assembly, forward
  and transpose products. Name the arrays used by each plan in `source_bindings`, including
  `extent.state` for single matrices. Keep arrays alive until completion and sequence updates.

CPU, CUDA and Vulkan use a common f32 or f64 for data and arithmetic. Vulkan f64 requires
`shaderFloat64` and `shaderInt64`. Each array must fit in 2³¹−1 bytes and within device limits.
Use positive dimension bounds, column count and slot capacity. Each product uses one dispatch,
one worker per slot and no extra external workspace. Per-slot work is bounded by O((M+N+nnz)K).
Use small bounded systems. Automatic differentiation is unsupported.
Run `python -m taichi_forge.examples.graph.device_csr_matmul --arch cpu --archive observe.tcm`
to export COO assembly, dense projection and both products. Export separately for each backend.
Use `--eager` in place of the archive option for direct calls.

### Assemble shared BSR and loads from element connectivity

Both `ti.linalg` and `GraphBuilder` provide `device_bsr_element_pattern` and `device_bsr_batch_assemble`. Build once for edges (2,0) and (0,1). The example's solve stage assembles, solves with component-wise prescribed values and multiplies by the original matrix. The two slots share one pattern. The second frame changes coefficients, loads and supports.

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_elements as ex

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, extents = ex.buffers(*ex.CASES[0])
ex.coordinates(a)
ex.record(a, extents, "build")
assert a["built"][0] == 0
for second in (False, True):
    ex.coefficients(a, second)
    ex.record(a, extents, "solve")
    assert a["checked"].to_numpy().tolist() == [0, 0]
    print(a["rhs"].to_numpy()[:3], a["x"].to_numpy()[:3], a["reaction"].to_numpy()[:3])
```

The first slot starts with seven blocks and RHS (9,3,−6,4,11,−4). Prescribing components 0 and 5 gives a solution near (1,0,−1,1,2,−1) and reactions near (2,0,0,0,0,−3). To use your own arrays, pass them in this order.

```python
table = connectivity, row_offsets, columns, targets, pattern_status
ops.device_bsr_element_pattern(*table, extent=source, pattern_extent=unique)
ops.device_bsr_batch_assemble(
    *table, local_blocks, local_loads, diagonal, loads, values, rhs, status,
    extent=source, pattern_extent=unique, active=active, upstream_status=prior,
)
```

- Set `ops` to ti.linalg or a graph builder. R = len(row_offsets)−1 counts nodes. DeviceExtent capacities E and U bound the element and output block counts. S = len(active) counts slots. Use positive dimensions and 1D contiguous arrays with i32 metadata. Total bytes per array including record width must fit signed i32. Keep arrays and extent states disjoint and alive until completion. Keep inputs read-only in flight.
- Supply E i32 vectors of width m (2 or 4) in `connectivity`. Only the active prefix matters. Local order is arbitrary. Use distinct zero-based node IDs within each element. The shared offsets, columns, targets and pattern_status have R+1, U, R+E×m² and 1 entries respectively. Build publishes sorted unique columns per row and the live block count. The first R targets identify node diagonals, followed by all directed positions in local row order per element. Unused columns and targets are −1. Empty prefixes and isolated nodes keep their diagonals. Rebuild for changes in connectivity, order or count. Reuse bindings for numerical data, activity and support changes.
- Store each slot at full capacity in f32 or supported f64. Per slot, supply E×m(m+1)/2 blocks of size d×d (d = 2 or 3) in `local_blocks`. Store the upper block triangle i≤j of each element in local row order. Off-diagonal blocks can be nonsymmetric. Their transposes fill the reverse positions. All diagonal blocks must be fully stored and exactly symmetric. Supply E×m vectors of width d in `local_loads`. Each call starts from R nodal blocks `diagonal` and R nodal vectors `loads`, then accumulates in element order, adding each local load once. The U output blocks `values` retain structural zeros. The output `rhs` has R vectors. Build uses the column buffer as scratch. Assembly checks coverage in its own output. Neither needs separate workspace.
- Codes are 0 success, 1 insufficient pattern capacity, 2 invalid connectivity, table, map or activity, 3 numerical fault (including asymmetric diagonals, nonfinite values, subnormals and overflow), 4 bad extent, 5 upstream error and 6 disabled. Optional upstream_status has length 1 during build and S during assembly, where active and status also have length S. Failed builds clear the table, flag the output extent and block active slots. Failed or disabled slots clear both outputs. Chain status to the solver below and solver status to the product. Ensure positive definiteness after constraints.

Run `python -m taichi_forge.examples.graph.device_bsr_elements --arch cuda --archive elements.tcm` to export the edge and four-node examples. Run `python tests/python/aot/solvers/aot_device_bsr_elements_probe.py cuda elements.tcm` with the matching Runtime. Both commands also accept cpu or vulkan. Export separately for each backend. The example uses f32. Vulkan f64 needs Float64 and Int64.

### Component-wise Dirichlet conditions on shared BSR

`ti.linalg.device_bsr_batch_dirichlet` and its `GraphBuilder` counterpart extend the batch solve below with three required keyword arrays. Each component of the i32 vector mask `fixed` selects either `prescribed` (1) or the free seed `initial` (0, zero seed if omitted). `reaction` receives the support forces. All three are 1D arrays of S×R vectors of width d in the order of `x`. Use the matrix precision for prescribed values and reactions. The example allocates three slots and builds one pattern. The second frame changes the support directions, displacement, stiffness and load of the first slot and releases the last slot.

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_dirichlet as ex

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (src, nnzb) = ex.buffers(2, 3)
ex.coordinates(a)
ex.record(a, (src, nnzb), "build")
matrix = a["offsets"], a["columns"], a["blocks"]
for second in (False, True):
    ex.coefficients(a, second)
    ti.linalg.device_bsr_batch_update(
        a["values"], a["offsets"], a["columns"], a["targets"], a["built"],
        a["blocks"], a["updated"], extent=src, pattern_extent=nnzb, ncols=2,
        active=a["active"], upstream_status=a["prior"],
    )
    ti.linalg.device_bsr_batch_dirichlet(
        *matrix, a["rhs"], a["x"], a["residual"], a["work"], a["limit"],
        a["status"], a["iterations"], extent=nnzb, active=a["active"],
        initial=a["initial"], fixed=a["fixed"], prescribed=a["prescribed"], reaction=a["reaction"],
        upstream_status=a["updated"], preconditioner="block_jacobi",
    )
    ti.linalg.device_bsr_batch_matvec(
        *matrix, a["x"], a["ax"], a["checked"], extent=nnzb,
        active=a["active"], upstream_status=a["status"],
    )
    assert a["checked"].to_numpy().tolist() == [0, 0, 0]
    print(a["x"].to_numpy()[:2], a["reaction"].to_numpy()[:2])
```

In frame one the first matrix has translation modes. Fixing components 0 and 3 gives `x ≈ (1,2,-1,-1)` and reactions near `(11,0,0,-14)`. Let C and F denote the fixed and free components. Supply full symmetric storage including diagonal blocks and guarantee that A_FF is positive definite. CG operates on F. Block Jacobi PCG factors the current free principal submatrix of each diagonal block by Cholesky on every call. Fixed components take the current values g. From the stored x, the solver computes `residual` as b−Ax on F and `reaction` as Ax−b on C, zero elsewhere. Thus `Ax ≈ b - residual + reaction` in the original equations. With h = b_F − A_FC g, the seed and each iterate must satisfy `||residual||₂ ≤ max(atol, rtol·||h||₂)` to report convergence.

A valid fully fixed slot returns its reactions in zero steps. The unconstrained solver below remains available. Status 1 preserves the feasible candidate, free residual and reaction at the iteration limit and blocks a chained product. The step count records completed updates. Codes 2–6 clear all three vector outputs, including invalid flags (2), arithmetic failure (3), length or capacity errors (4), upstream failure (5) and disabled slots (6). Scratch size is unchanged and contents are unspecified. Keep all contiguous, disjoint arrays alive until completion. Treat the pattern, matrix, load, seed and boundary arrays as read-only in flight. Change data between completed runs and rebuild the pattern if connectivity changes.

Run `python -m taichi_forge.examples.graph.device_bsr_dirichlet --arch cuda --archive support.tcm` for bound replay and 2×2 and 3×3 plan export. Run `python tests/python/aot/solvers/aot_device_bsr_dirichlet_probe.py cuda support.tcm` with the matching Runtime and backend. Both commands also accept cpu or vulkan. The example uses f32. For f64, the device and export target must support double precision, including Int64 and Float64 capabilities on Vulkan.

### Batch BSR solves with a shared pattern

Reuse one `device_coo_pattern` result for small systems with the same block
coordinates, contribution order and active counts. Each slot may have its
own coefficients, right-hand side, seed and iteration budget. Here three
slots share two refills. Only the assertions read back results. On CPU,
CUDA and Vulkan the matching `GraphBuilder` methods each dispatch once
for the entire batch.

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_batch as ex

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (src, nnzb) = ex.buffers(2, 3)
ex.coordinates(a)
ex.record(a, (src, nnzb), "build")
matrix = a["offsets"], a["columns"], a["blocks"]
for second in (False, True):
    ex.coefficients(a, second)
    ti.linalg.device_bsr_batch_update(
        a["values"], a["offsets"], a["columns"], a["targets"], a["built"],
        a["blocks"], a["updated"], extent=src, pattern_extent=nnzb, ncols=2,
        active=a["active"], upstream_status=a["prior"],
    )
    ti.linalg.device_bsr_batch_solve(
        *matrix, a["rhs"], a["x"], a["residual"], a["work"], a["limit"],
        a["status"], a["iterations"], extent=nnzb, active=a["active"],
        upstream_status=a["updated"], preconditioner="block_jacobi",
    )
    ti.linalg.device_bsr_batch_matvec(
        *matrix, a["x"], a["ax"], a["checked"], extent=nnzb,
        active=a["active"], upstream_status=a["status"],
    )
    assert a["checked"].to_numpy().tolist() == [0, 0, 0]
    assert a["iterations"].to_numpy().tolist() == [1, 1, 1]
```

Use S slots, R block rows, block width d of 2 or 3, contribution capacity
C and compressed block capacity U. All dimensions must be positive. Bind
disjoint compact one-dimensional record arrays. Each array must fit the
signed i32 byte range including all slots and components. Use one precision,
f32 or supported f64. Vulkan f64 needs shaderFloat64 and shaderInt64.
Each slot starts at its index times the corresponding stride.

| Storage | Length or per-slot stride |
|---|---|
| One shared i32 pattern | R+1 row offsets, U columns, C targets, four integers for two DeviceExtents and one build status |
| Contributions and compressed blocks | C and U matrices of shape d×d per slot |
| RHS, optional seed, solution, residual and product | R vectors of width d per slot for each array |
| Solver scratch | 2Rd scalars per slot plus R·d(d+1)/2 for block Jacobi |
| Mask, upstream status, budget, operation statuses and completed steps | One i32 per slot for each array |

- Store the full square matrix with ncols=R and strictly increasing block
  columns per row. Only active numerical prefixes contribute. Each refill
  sums components in source order and retains cancelled entries. Preserve
  the end marker in the mapping (−1 at the first unused position if any).
  Rebuild on any coordinate, contribution order or count change. Keep all
  bindings alive, inputs fixed and writable storage exclusive until completion.
- The caller guarantees global SPD. CG and optional `block_jacobi` PCG use
  independent directions and step lengths without copying indices or expanding
  scalar CSR. PCG factors the current full diagonal blocks in each slot on
  every solve. The default seed is zero. Clear or remap any separate `initial`
  when changing a slot's identity or ordering. Convergence requires the stored
  iterate's true residual norm to meet max(atol, rtol·‖b‖₂), with defaults 1e-5 and 0.
- Set `active[s]` to 0 to disable a slot (status 6 takes precedence) and 1
  to enable it again. A zero budget still tests the seed. A zero RHS still
  requires a valid preconditioner. Status 0 succeeds and 1 retains the
  solution, true residual and completed steps at the limit. Codes 2 (input
  or structure), 3 (numerical failure), 4 (extent or overflow flag), 5
  (upstream) and 6 clear the affected slot's outputs. Scratch is unspecified.
  Invalid shared structure blocks all dependent active slots. Forward solver
  status to prevent multiplication of unsuccessful slots.

Run `python -m taichi_forge.examples.graph.device_bsr_batch --arch cuda --archive batch.tcm`.
Use the [standalone probe](../../tests/python/aot/solvers/aot_device_bsr_batch_probe.py)
with only the matching Runtime via `python aot_device_bsr_batch_probe.py cuda batch.tcm`.
Export per backend. Submit `batch{d}_{S}_build` once and reuse its pattern
for `batch{d}_{S}_solve`. Both 2×2 cases add a plain CG solve and product
for comparison. Shared small systems only, without automatic differentiation.

### Solve BSR systems on device

On CPU, CUDA and Vulkan, `ti.linalg.device_bsr_solve` and the matching
`GraphBuilder` method read a fully stored real SPD block matrix directly.
The default is CG from zero. Here a single COO pattern serves two refills
at the same addresses. Each solve factors the current full diagonal blocks
by Cholesky and holds that block Jacobi preconditioner fixed throughout PCG.
Only the demonstration assertion needs a host read.

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_solve as ex

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
a, (src, nnzb) = ex.buffers(2)
ex.coordinates(a)
ex.record(a, (src, nnzb), "build")
matrix = a["offsets"], a["columns"], a["blocks"]
for second in (False, True):
    ex.coefficients(a, second)
    ti.linalg.device_coo_update(
        a["values"], a["offsets"], a["columns"], a["targets"], a["built"],
        a["blocks"], a["updated"], extent=src, pattern_extent=nnzb, ncols=2,
    )
    ti.linalg.device_bsr_solve(
        *matrix, a["rhs"], a["x"], a["residual"], a["work"], a["limit"],
        a["status"], a["iterations"], extent=nnzb, upstream_status=a["updated"],
        preconditioner="block_jacobi",
    )
    ti.linalg.device_bsr_matvec(
        *matrix, a["x"], a["ax"], a["checked"], extent=nnzb, upstream_status=a["status"],
    )
    assert a["checked"][0] == 0 and a["iterations"][0] == 1
```

- Use R positive block rows, square blocks of width d (2 or 3) and a positive
  block capacity U. Pass a DeviceExtent of capacity U as `extent`. The R+1 i32
  row offsets start at zero and increase monotonically to the active block
  count, allowing equal offsets. Only the active prefix of the U i32 columns
  and U d×d matrix records is read. Each row needs strictly increasing
  zero-based columns below R and a diagonal block. Combine duplicates during
  assembly. An empty prefix is valid for assembly but cannot solve an SPD
  system of positive order.
- b, x, residual and the optional separate `initial` each contain R vectors
  of width d. Use the same f32 or f64 for blocks, vectors and scalar workspace.
  Vulkan f64 needs shaderFloat64 and shaderInt64. CG uses 2Rd scratch scalars.
  Block Jacobi adds R·d(d+1)/2 scalars for packed lower triangles. No scalar
  CSR or full operator copy is needed. Bind disjoint compact one-dimensional
  arrays, each within the signed i32 byte limit. Keep bindings alive, inputs
  fixed and writable storage exclusive until completion.
- limit, status, iterations and optional upstream_status are i32[1]. The
  device takes at most limit[0] steps and visits the active blocks each step.
  It recomputes r=b−Ax from the stored x, including the seed. Status 0 requires
  ‖r‖₂ ≤ max(atol, rtol·‖b‖₂), with defaults 1e-5 and 0. Status 1 retains x
  and the true residual at the limit. Codes 2 (invalid input, structure or
  diagonal), 3 (breakdown including subnormals, overflow, nonpositive curvature
  or stagnation), 4 (bad count or overflow flag) and 5 (upstream error) clear
  x and residual. iterations counts completed steps. Forward status to block
  downstream use of any nonzero result.
- The caller guarantees global SPD. Block Jacobi checks finite, exactly
  symmetric diagonal blocks and positive pivots even for an exact seed.
  There is no regularization or fallback to CG. Single system only, without AD.

Run `python -m taichi_forge.examples.graph.device_bsr_solve --arch cuda --archive bsr.tcm`.
Use the [standalone probe](../../tests/python/aot/solvers/aot_device_bsr_solve_probe.py)
with only the matching Runtime via `python aot_device_bsr_solve_probe.py cuda bsr.tcm`.
Export separately for each backend. For each d submit `bsr{d}_build` once
and reuse its structure across `bsr{d}_solve` submissions. The 2×2 example
also runs one step of plain CG. The 3×3 example uses a nonzero seed.

### Refill a fixed COO pattern on device

On CPU, CUDA and Vulkan, build a pattern with `ti.linalg.device_coo_pattern` and refill
it with `device_coo_update` in the original contribution order. Both are also methods of
`ti.graph.GraphBuilder`. Scalars produce CSR and p×q matrix records produce BSR. For a
single assembly or frequently changing connectivity use `device_coo_to_csr` or `device_coo_to_bsr`.

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_coo_pattern import buffers, coefficients, coordinates, publish

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (source, unique) = buffers("block")
coordinates(a, "block")
publish(a["request"], a["source"])
pattern = a["offsets"], a["columns"], a["targets"], a["built"]
ti.linalg.device_coo_pattern(
    a["rows"], a["cols"], *pattern, extent=source, output_extent=unique, ncols=3,
)
for second in (False, True):
    coefficients(a, "block", second)
    ti.linalg.device_coo_update(
        a["values"], *pattern, a["compressed"], a["updated"],
        extent=source, pattern_extent=unique, ncols=3,
    )
    ti.linalg.device_bsr_matvec(
        a["offsets"], a["columns"], a["compressed"], a["x"], a["y"], a["checked"],
        extent=unique, upstream_status=a["updated"],
    )
    assert a["checked"][0] == 0
    assert a["y"].to_numpy().ravel().tolist() == ([3, 5, 0, 0, 5, 8] if second else [5, 7, 0, 0, 5, 8])
```

- Build reads only active zero-based coordinates. R is `len(row_offsets)-1`. Supply the
  column count as `ncols`. Both count blocks for BSR. Rows have sorted unique columns,
  empty rows repeat offsets, and duplicates still merge at capacity. The two extents count
  contributions and unique positions with independent positive capacities C and U.
  Store R+1 offsets, U columns, C i32 `targets` mapping contributions to compressed positions,
  both extent states and a build status. The builder reuses the output buffers to group
  contributions by row in input order. Increasing columns append directly. Out-of-order
  insertions move entries only within the current row. For a long row in reverse order,
  moves can still grow quadratically in its unique column count. Refills validate and
  accumulate in linear passes without coordinate searches.
- Reuse the input `extent`, pass the build output extent as `pattern_extent`, and always
  supply `pattern_status`. Both stages accept an optional `upstream_status`. A refill
  overwrites output, adding duplicates componentwise in order and retaining zero sums.
  Pass the unique extent and **update** status downstream. Separate compressed values,
  statuses and consumer outputs keep two independent results. Refill again after rebuilding.
- Keep offsets, columns, targets, both extent states and build status intact. Refills check
  offsets, strictly increasing in-range columns, target bounds, coverage and count boundaries.
  Callers own value order. Refills cannot see omitted coordinate changes or a modified map
  that is still valid. Explicitly rebuild after any change of coordinates, order or count,
  even if addresses and shapes match.
- Status 0 includes a valid empty extent `[0,0]`. Codes 1–5 indicate capacity, structure or
  mapping, numerical error (nonfinite, nonzero subnormal or unrepresentable sum), invalid
  count or overflow, and upstream failure, respectively. A failed build clears offsets,
  sets columns and targets to −1 and publishes `[0,1]`. A failed refill zeros only its
  output and sets its own status. A valid pattern remains reusable. Unused columns and
  targets are −1 and unused values are zero.
- Use disjoint compact 1D arrays from one program per call. Indices and statuses are i32.
  Match f32 or f64 values. Vulkan f64 requires shaderFloat64 and shaderInt64. Each array
  including all components must fit the signed i32 byte range. Keep bindings alive through
  completion, recreate them after reset and name all retained arrays and extent states per
  exported plan. No autodiff.

Run `python -m taichi_forge.examples.graph.device_coo_pattern --arch cuda --archive pattern.tcm`.
Run the [standalone probe](../../tests/python/aot/solvers/aot_device_coo_pattern_probe.py)
with `cuda pattern.tcm` using only the matching Runtime. Export separately for cpu and vulkan.
Share structure buffers between plans on the same device instance and rebuild in a new process.

### Assemble sparse blocks and expand to scalar CSR

On CPU, CUDA and Vulkan, `ti.linalg.device_coo_to_bsr` takes zero-based block coordinates and
p×q matrix records. Feed sorted block rows directly to either block product. Call
`device_bsr_to_csr` only when a scalar consumer needs it. Both operations have matching
`GraphBuilder` methods. The [example](../../python/taichi_forge/examples/graph/device_bsr_assembly.py)
publishes the input count on device and also feeds a separate system of 2×2 blocks to CG.

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_assembly import buffers, load_frame

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (src, unique, scalar) = buffers()
load_frame(a, "base")
src.set(5)
bsr = a["offsets"], a["columns"], a["blocks"]
csr = a["ptr"], a["indices"], a["entries"]
ti.linalg.device_coo_to_bsr(
    a["rows"], a["cols"], a["values"], *bsr, a["assembly"],
    extent=src, output_extent=unique, ncols=3,
)
ti.linalg.device_bsr_matvec(*bsr, a["x"], a["y"], a["forward"], extent=unique, upstream_status=a["assembly"])
ti.linalg.device_bsr_to_csr(
    *bsr, *csr, a["expansion"], extent=unique, output_extent=scalar, ncols=3, upstream_status=a["assembly"],
)
ti.linalg.device_csr_matvec(
    *csr, a["flat_x"], a["flat_y"], a["checked"], extent=scalar, upstream_status=a["expansion"],
)
ti.sync()
assert a["forward"][0] == a["checked"][0] == 0
assert a["flat_y"].to_numpy().tolist() == [5, 7, 0, 0, 5, 8]
```

* Block rows number one less than the block offset length. Supply `ncols` in blocks.
  Three independent positive-capacity `DeviceExtent` objects count contributions, unique blocks
  and scalar entries respectively. Each capacity matches its own buffers. Add duplicates
  componentwise in input order, including at capacity. Exact cancellation retains a position.
* Expansion also accepts unmerged rows. Entry (a,b) of block (i,j) maps to (p·i+a,q·j+b).
  Each scalar row visits blocks in storage order and components by increasing column, preserving
  explicit zeros, duplicates and unsorted columns. Each active block produces p·q entries.
  Offsets start at zero, never decrease and end at the active count. Merging coefficients before
  multiplication, accumulating block dot products and summing individual scalar products can round differently.
* Each status is one i32. Zero means success including empty input. Errors are insufficient
  output space (1), invalid coordinates or offsets (2), numerical failure (3), invalid count
  or overflow flag (4), and upstream failure (5). Only the active prefix participates. Nonfinite
  values, nonzero subnormals and unrepresentable partial sums are rejected. Failure publishes [0,1]
  and clears all output offsets and values, filling columns with −1. Unused entries also get −1
  and zero on success. Pass status as `upstream_status` to each consumer. Expansion failure
  leaves the independent block product intact.
* Use disjoint, compact, program-owned 1D arrays within each call. Use i32 indices and statuses
  and matching f32 or f64 values. Vulkan f64 needs shaderFloat64 and shaderInt64. Every buffer,
  including components, must fit in the signed 32-bit byte range. Name all retained arrays and
  extent states for export. Keep them alive until completion and rebind after reset. No autodiff.

Run `python -m taichi_forge.examples.graph.device_bsr_assembly --arch cuda --archive assembly.tcm`.
Run the [probe](../../tests/python/aot/solvers/aot_device_bsr_assembly_probe.py) with
`cuda assembly.tcm` in an environment with only the matching Runtime. Export separately for cpu or vulkan.

### Assemble unordered COO contributions into mutable CSR

On CPU, CUDA and Vulkan, supply device arrays of row indices, column indices
and contributions in any order. No input row boundaries are required. Direct
calls and GraphBuilder methods take the same arguments. Keep the bindings
alive through completion. Feed batches of small square systems directly into
the solve, product and conditional save operations in the next section.

```python
# Each tuple holds three flat buffers.
raw = row_indices, column_indices, values
csr = row_offsets, csr_columns, csr_values
ti.linalg.device_coo_batch_to_csr(
    *raw, *csr, assembly, orders=orders, states=source, output_states=matrix,
    upstream_status=prior,
)
ti.linalg.device_csr_batch_solve(
    *csr, b, x, residual, work, limit, status, steps, orders=orders, states=matrix,
    upstream_status=assembly, preconditioner="jacobi", initial=saved,
)
```

For a single rectangular matrix, use two separate DeviceExtent objects. The
fixed row count is the output offset length minus one. Pass a positive i32
`ncols` for the column count. This example uses four columns and omits vector
allocation.

```python
source, matrix = ti.DeviceExtent(len_in), ti.DeviceExtent(len_out)
# The producer writes source.state and the active prefix of raw.
ti.linalg.device_coo_to_csr(*raw, *csr, assembly, extent=source, output_extent=matrix, ncols=4)
ti.linalg.device_csr_matvec(*csr, v, jv, forward, extent=matrix, upstream_status=assembly)
ti.linalg.device_csr_transpose_matvec(*csr, jv, normal, transpose, extent=matrix, upstream_status=forward)
```

* Supply disjoint flat scalar ndarrays of at most 2³¹−1 bytes each. Both
  coefficient arrays share f32 or f64. All other assembly buffers use i32.
  Each slot has K entries per input array, M output columns and coefficients,
  R+1 offsets, one assembly status and an optional upstream status. K, M and R
  are independent positive bounds.
* The batch operation divides each array into `len(orders)` contiguous slots
  of equal length. Each order n can vary from 1 to R. Both coordinates must
  be in [0,n). Input states and output_states store one (count, overflow)
  pair per slot. For rectangular input, each pair is the state of its
  DeviceExtent with matching capacity K or M. Only the active input prefix
  is read. Even zero contributions must have valid coordinates.
* Columns strictly increase within each row. Duplicate coordinates accumulate
  sequentially in input order at the chosen precision. Changing order may
  change rounding. Cancellation to zero preserves the structural entry.
  Duplicates can still merge at capacity. Nonfinite or subnormal inputs and
  intermediate sums, and detected flushing of nonzero sums to zero, fail the
  slot. Preserve the input bits or scale before upload. Information lost
  before the kernel sees the input cannot be detected.
* Success publishes (unique count, 0). Equal neighboring offsets denote empty
  rows. Unused offsets repeat the terminal count. Unused columns are −1 and
  values are zero. Failure or disable clears the entire slot, zeros offsets
  and publishes (0, 1). Even an extent-only consumer can distinguish failure
  from a valid empty input (0, 0).

| Assembly status | Meaning |
| --- | --- |
| 0 | Success, including empty input |
| 1 | More unique positions than output capacity |
| 2 | Invalid order or coordinate |
| 3 | Invalid coefficient or intermediate sum |
| 4 | Invalid input count or overflow |
| 5 | Nonzero upstream status |
| 6 | Order zero disables a batch slot and takes precedence |

One device dispatch assembles all slots, which can run in parallel. The output
column buffer temporarily stores validated source positions for binary search
and ordered insertion. Finalization builds offsets and replaces positions with
local column numbers. With k active inputs and u inserted unique positions,
worst-case work per slot is O(k log(u+2) + u² + R + M) with O(1) extra scalar
space. Use this for small bounded workloads. No floating atomics or dense
matrix are required. No autodiff. Invalid shapes, overlaps, unsupported
precision or missing capabilities reject the binding before use. Vulkan f64
requires shaderFloat64 and shaderInt64.

Run `python -m taichi_forge.examples.graph.device_coo_to_csr --arch vulkan --archive coo.tcm`.
The archive contains the `batch` and `rectangular` plans. Try `--dtype f32`
or replace the archive option with `--eager` for direct calls. For AOT, name
all arrays in `source_bindings`, prepare once and update their contents.

### Batch mutable CSR systems of different orders

On CPU, CUDA and Vulkan, submit independent small square systems together. The
three slots in this example start at orders 3, 1 and 2. A submission dispatches
solve, product and conditional save once each, regardless of the number of slots.
Each slot runs its own device loop with independent coefficients, norms and
termination. Slots can run in parallel.

```python
from taichi_forge.examples.graph.device_csr_batch import buffers, build_graph, frames, upload

# After ti.init(..., enable_fallback=False)
a = buffers(ti.f64)
graph = build_graph(a, method="pcg")
try:
    bound = graph.bind({})
    for frame in frames("pcg"):
        upload(a, frame)
        graph.submit(bound).wait()
        print(a["status"].to_numpy(), a["saved"].to_numpy())
finally:
    graph.close()
```

Direct calls and GraphBuilder methods take the same arguments. Here are the
first two operations.

```python
csr = rows, columns, values
ti.linalg.device_csr_batch_solve(
    *csr, b, x, residual, work, limit, status, steps, orders=orders, states=states,
    method="cg", preconditioner="jacobi", initial=saved, upstream_status=upstream,
)
ti.linalg.device_csr_batch_matvec(
    *csr, x, product, verified, orders=orders, states=states, upstream_status=status,
)
```

* Use disjoint flat scalar ndarrays, each at most 2³¹−1 bytes. Fix the number of
  slots S = len(orders), maximum order N = len(x)/S and entry capacity
  M = len(values)/S to positive integers. Multiply the lengths below by S.
  Each slot occupies a contiguous slice.
* Each submission reads order n, count k and overflow from the device. An
  order of zero disables the slot (status 6). Active slots require 1 ≤ n ≤ N,
  0 ≤ k ≤ M and zero overflow. The first n+1 local offsets must increase
  monotonically (ties allowed) from 0 to k. The first k columns must be in
  [0,n). Store the full matrix. Unsorted and duplicate columns are allowed.
  Input tails are ignored. Workspace is scratch. Output vectors have zero tails.

| Type | Arguments | Elements per slot |
| --- | --- | --- |
| i32 | orders, limit, status, iterations, optional upstream_status, product status | 1 each |
| i32 | states | 2, count followed by overflow |
| i32 | row_offsets, column_indices | N+1, M |
| Common f32 or f64 | values, workspace | M, 4N (see below for GMRES and block MINRES) |
| Common f32 or f64 | b, x, residual, optional initial, product | N each |

A plan fixes method, precision, layout, optional ports and tolerances. The single
system rules below apply independently, including step counts and true residual
checks. Use CG or Jacobi PCG for SPD operators. Jacobi sums the diagonal every
frame. Use unpreconditioned BiCGSTAB for general operators or unpreconditioned
MINRES for real symmetric nonsingular systems. Each slot uses its
own right hand side and stored iterate for the norm test, even at zero budget and
on the last step. Status 0 (converged) and 1 (budget exhausted) retain x and
residual. Codes 2 (invalid input), 3 (breakdown), 4 (count or overflow),
5 (upstream failure), 6 (disabled) and 7 (MINRES or GMRES cannot continue, single-system
code 6) clear both. Disable takes precedence,
followed by upstream failure. Products validate each slot independently and
clear failed output. Passing the solver status downstream gives product status
5 for active slots that did not converge. Invalid shapes, types, overlaps or
capabilities reject the whole binding before use.

Start at zero or supply a separate seed. The example initializes history to
zero and saves a full slot, including zeros beyond n, only on product success.
After a successful shrink, new components start at zero on regrowth. Failed
and disabled slots retain the entire last accepted history. Reset or remap
seeds before changing identities, reordering components or invalidating history.
Keep bindings alive and inputs unchanged through completion. No automatic
compaction or autodiff.

Run `python -m taichi_forge.examples.graph.device_csr_batch --arch vulkan --archive batch.tcm`
to export f64 Jacobi PCG. Vulkan requires shaderFloat64 and shaderInt64 for
f64. Neither is required for f32. Try `--method cg`, `--method bicgstab` or
`--dtype f32`. Replace the archive option with `--eager` for direct calls.
For AOT, name every array via `source_bindings`, prepare once in Runtime and
update the same bindings.

**Rounding and iteration counts.** For f32 CG from zero, use 257 scalar
identity systems with right hand sides 1 through 257 and `atol=1e-5, rtol=0`.
In one CUDA and Vulkan comparison, 17 slots on each backend missed tolerance
after one step. All converged with a budget of three. Toggling `fast_math`
did not change this sample. Counts may vary. The result is consistent with
rounding, though the responsible instruction was not isolated. The stored
residual check already distinguishes these cases. Recheck with
`test_one_dispatch_per_operation` when changing division or norms.

### Multiple right-hand sides on dynamic CSR

Place loads in columns. The example uses CG with `ti.linalg` or a GraphBuilder as op.
Assembly status selects matrices. Solve status selects individual columns.
Run `python -m taichi_forge.examples.graph.device_csr_multi_solve --arch cpu` for a complete example.

```python
active = dict(orders=orders, states=states)
op.device_csr_multi_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    **active, initial=seed, upstream_status=assembled, atol=0, rtol=1e-5,
)
op.device_csr_batch_matmul(
    rows, cols, values, x, product, verified, **active,
    column_status=True, upstream_status=status,
)
```

* For one fixed order N use `extent=extent` in place of orders and states, S=1 and
  `device_csr_matmul`. For S slots use S orders n bounded by N and S (count, overflow)
  state pairs. Store one full square CSR per slot with N+1 local row offsets,
  C local column indices and C values. Unsorted duplicates accumulate in storage order.
  The optional assembly status has length S.
* Fix K≥1 at plan creation. Use compact scalar arrays of shape (N,K) or (S,N,K)
  for b, optional seed, x, residual and product. Use S·K entries indexed by s·K+j
  for each of limit, status, steps and verified. Each column starts at zero or its seed,
  checked even at zero budget. Only the first n rows participate.
* CG assumes a real SPD matrix. Use `method="gmres"` for general nonsingular matrices,
  with restart from 1 to 32 (default 16). To solve the transpose set `transpose=True`
  on both solve and multiply. Each cycle uses up to min(n,restart) Arnoldi steps.
  Counts and limits span cycles. Both methods run independent unpreconditioned iterations
  in one solve dispatch without replicating CSR or forming a transpose.
* Allocate S·K·W flat workspace entries. CG needs W=4N. GMRES needs W=(r+2)N+r²+4r+1
  for r=min(N,restart). Use i32 for indices, metadata, limits and counts, one of f32
  or native f64 throughout the other arrays, and at most 2³¹−1 bytes per array.
  Vulkan f64 requires shaderFloat64 and shaderInt64. Keep bindings disjoint, live
  and free of external writes through completion. Solve writes x, residual, scratch
  (contents unspecified), status and steps. Multiply writes product and verified.
  Change coefficients, prefixes, loads, seeds and limits between submissions.
  Reset seeds when identities change.
* Status 0 requires ‖residual‖₂ ≤ max(atol,rtol·‖b‖₂) per column with residual=b−op(A)x
  recomputed from stored x. Status 1 preserves the last candidate and true residual.
  Codes 2 through 5 indicate invalid input, numerical failure, invalid extent or overflow,
  and upstream rejection respectively. GMRES breakdown is 6 for one matrix or 7 in
  a batch. Batch code 6 disables a zero-order slot. Codes ≥2 clear that column's x
  and residual. Steps count completed updates. Output tails are zero. With
  `column_status=True` an active column with nonzero upstream status returns product
  code 5 and zero output. Disabled slots return 6. Whole-block gating remains the default.

### Box-constrained SPD quadratics on dynamic CSR

Use `device_csr_box_qp` to minimize ½xᵀHx − bᵀx subject to lower ≤ x ≤ upper.
Supply the full real symmetric positive definite H directly. Callers guarantee
symmetry, definiteness and resolvable scales. Here op is `ti.linalg` or a
GraphBuilder and assembled holds the device assembly status.

```python
active = dict(orders=orders, states=states)
op.device_csr_box_qp(
    rows, cols, values, b, lower, upper, x, gradient, limit, status, steps, error,
    **active, initial=seed, upstream_status=assembled, atol=1e-5,
)
op.device_csr_batch_matvec(
    rows, cols, values, x, product, verified, **active, upstream_status=status,
)
```

* For one system use `extent=extent` and `device_csr_matvec`. For a batch use
  orders and states. Use the square solver layout with S slots of maximum
  order N and capacity C. One system has S=1 and n=N. Pack N+1 row offsets,
  C column indices and C values per slot. Indices are local. Only the active
  prefix of n rows is read. Entries may be unsorted and duplicates add.
  Supply one order n (zero disables) and a count/overflow pair per batch slot.
* Pack N entries each for b, lower, upper, x, gradient and optional initial
  per slot. Use −∞ for no lower bound, +∞ for no upper, both for free, and
  equal finite bounds for locks. Supply one limit, status, steps, error and
  optional upstream_status per slot. Indices, counts and statuses use i32.
  All other buffers including error share one dtype (f32 or f64). Bind
  disjoint rank-one scalar arrays of at most 2³¹−1 bytes each. No additional
  workspace. Vulkan f64 requires shaderFloat64 and shaderInt64. No new
  64-bit requirements for f32.
* Project initial or zero, check optimality, then check the budget. One worker
  per slot sweeps rows in order. Minimize in each coordinate with the newest
  other components and project the result. Every sweep allows release from a
  bound. Count completed sweeps in steps, each taking O(n+nnz) work.
  Only positivity of the summed diagonal is checked for definiteness.
* Recompute gradient=Hx−b from the stored x including locks. Use |gᵢ| in
  the interior, max(−gᵢ,0) at a lower bound, max(gᵢ,0) at an upper bound,
  and zero at a lock. Store the largest violation in error. Only a feasible
  candidate with error ≤ atol gets 0. Use zero or a finite positive normal
  atol (default 1e−5). Budget exhaustion (1) retains the feasible candidate,
  gradient and error. Gate downstream use on success and check verified.
* Input errors (2) include inverted bounds, wrong-signed infinities and
  nonpositive diagonal sums. Detected subnormals, arithmetic failure and
  stagnation above tolerance give 3. Bad counts give 4, upstream failure 5,
  disabled slots 6. Codes 2 through 6 clear x and gradient and set error to
  −1. Output vector tails are always zero. Keep bindings alive and inputs
  fixed through completion. Update entries, prefixes, bounds, seeds and
  budgets between submissions. Copy only successful seeds and clear or remap
  them on reassignment. Replan for capacity, dtype, port or tolerance changes.
* Export with `python -m taichi_forge.examples.graph.device_csr_box_qp --arch cuda --archive qp.tcm`.
  Run `python tests/python/aot/solvers/aot_device_csr_box_qp_probe.py cuda qp.tcm`
  with the matching Runtime.

### Block Cholesky preconditioning for dynamic CSR

Pass `block_cholesky=(factor, factor_status)` to `device_csr_solve` or
`device_csr_batch_solve`. Here op is `ti.linalg` or a GraphBuilder.
Assembly supplies the CSR and assembled status.

```python
op.device_cholesky_factor(blocks, factor, factor_status)
active = dict(orders=orders, states=states)
op.device_csr_batch_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    **active, method="minres", block_cholesky=(factor, factor_status),
    initial=seed, upstream_status=assembled,
)
op.device_csr_batch_matvec(
    rows, cols, values, x, product, verified, **active, upstream_status=status,
)
```

* Supply real SPD blocks in unknown order. For S slots of maximum order N,
  choose a positive block width d dividing N. For one system pass `extent`
  and use S=1 and active order n=N. Use disjoint scalar arrays at the vector
  precision (f32 or f64). Both blocks and factor have shape `(S*(N//d), d, d)`.
  Use `i32[S*(N//d)]` for factor_status. Block k of slot s has index
  `s*(N//d)+k` and covers d components starting at kd in that slot. The solver
  reads only the first n/d statuses and lower triangles. Failed tail blocks
  and disabled slots are ignored. Initialize all blocks for the factorization.
* Keep bindings alive through completion and each buffer within 2³¹−1 bytes.
  Fix the pair for the whole solve. Factor once outside the graph to reuse it
  for other RHS. Refresh both outputs together on a block change. Callers own
  consistency and must clear or remap seeds when reassigning slots. Update
  values and active lengths between frames. Replan for layout, width, dtype
  or method changes. Use one preconditioner at a time. Omitting this option
  preserves existing behavior including Jacobi and `inverse_diagonal`.
* Let L be the direct sum of the factors. Apply P=L⁻ᵀL⁻¹ by forward and back
  substitution. CG applies P to the residual of a fully stored SPD system.
  For fully stored real symmetric nonsingular K, MINRES solves
  (L⁻¹ K L⁻ᵀ)y=L⁻¹(b−Kx₀) and returns x₀+L⁻ᵀy. For nonsingular GMRES use
  AP or AᵀP in Arnoldi, apply P to each cycle increment and count steps across
  restarts. Check the product in the same direction. Per-slot workspace in
  that order is 4N, 5N and `(r+2)*N + r*r + 4*r + 1` elements, r=min(restart,N).
* Validate even with an exact seed or zero budget. Partial active blocks,
  nonfinite or subnormal lower entries and nonpositive diagonals give 2.
  Upstream or active factor failure gives 5. Detected arithmetic failure
  including substitution overflow gives 3. Errors clear solution and residual.
  Correct the inputs and replay. Only status 0 may feed the next operation.
  It requires ‖b−op(A)x‖₂ ≤ max(atol,rtol‖b‖₂) for the stored x. Budget
  exhaustion (1) retains the approximation and true residual. Vulkan f64
  requires shaderFloat64 and shaderInt64. No new 64-bit requirements for f32.
* Export with `python -m taichi_forge.examples.graph.device_csr_block_cholesky --arch cuda --archive blocks.tcm`.
  Run `python tests/python/aot/solvers/aot_device_csr_block_cholesky_probe.py cuda blocks.tcm`
  with the matching Runtime.

### Positive diagonal preconditioning for dynamic CSR

For MINRES or GMRES, pass `inverse_diagonal=p` to `device_csr_solve` or
`device_csr_batch_solve`. Here `op` is `ti.linalg` or a GraphBuilder.

```python
active = dict(orders=orders, states=states)
op.device_csr_batch_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    **active, method="gmres", restart=2, transpose=True,
    inverse_diagonal=p, initial=seed, upstream_status=assembled,
)
op.device_csr_batch_matvec(
    rows, cols, values, x, product, verified, **active, transpose=True, upstream_status=status,
)
```

* Store the positive diagonal of the approximate inverse P directly. Its units
  are solution units divided by corresponding RHS units. The matrix diagonal
  itself may contain zeros. Pack N entries per slot at the vector precision
  (f32 or f64). Only the active prefix of length n is read. For one system,
  use `extent` and n=N. Bind a disjoint rank-one scalar array and keep bindings
  alive through completion. An earlier device operation may produce p. Fix it
  during the solve and update it between frames. Clear or remap seeds on slot
  reassignment. Omitting p keeps existing behavior, including CG's separate
  `preconditioner="jacobi"` option.
* For fully stored real symmetric nonsingular K, set S=√P. MINRES solves
  (S K S)y=S(b−Kx₀) and returns x=x₀+Sy. GMRES applies AP or AᵀP in Arnoldi,
  then multiplies the cycle correction by P before adding it to the cycle
  seed. The budget spans restarts. Test ‖b−op(A)x‖₂ ≤ max(atol,rtol‖b‖₂)
  at the initial guess, every stored iterate and each restart.
* The plan has a distinct identity with p enabled. Scratch per slot stays at
  4N elements for MINRES or `(r+2)*N + r*r + 4*r + 1` for GMRES with
  r=min(restart,N). Each array is limited to 2³¹−1 bytes. Active scales must
  be positive finite normal numbers, even for exact seeds or zero budgets.
  Invalid entries return 2. Detected arithmetic failure including overflow or
  underflow returns 3. Both clear x and residual. Budget exhaustion (1)
  preserves the last iterate and true residual. Consume products only where
  verified is zero.
* Run `python -m taichi_forge.examples.graph.device_csr_diagonal --arch cuda --archive diagonal.tcm`.
  With only the matching Runtime installed, run
  `python tests/python/aot/solvers/aot_device_csr_diagonal_probe.py cuda diagonal.tcm`.

### Restarted GMRES on dynamic CSR

Use GMRES for real nonsingular square systems. The default is unpreconditioned. Here `op` is
`ti.linalg` or a GraphBuilder. For a batch, call `device_csr_batch_solve`
with `orders=orders, states=states` in place of `extent=extent`.

```python
op.device_csr_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    extent=extent, method="gmres", restart=2, transpose=True,
    initial=seed, upstream_status=assembled,
)
op.device_csr_transpose_matvec(
    rows, cols, values, x, product, verified, extent=extent, upstream_status=status,
)
```

* The default solves Ax=b. Set `transpose=True` to solve Aᵀx=b by accumulating
  into destination columns directly from CSR rows. Pass the same direction to
  `device_csr_batch_matvec` for a batch. Consume the product only where verified
  is zero. Clear or remap the separate seed on slot reassignment. Keep bindings
  alive through completion.
* Plans fix direction and requested restart, an integer from 1 to 32 (default 16).
  For order or slot bound N and r=min(restart,N), pack exactly
  `(r+2)*N + r*r + 4*r + 1` floating elements per slot in workspace.
  Each array is limited to 2³¹−1 bytes. Active order n caps cycles at min(r,n).
  One device worker per slot performs two modified Gram-Schmidt passes, Givens
  rotations, a triangular solve and two sparse actions per step. Step j (from 1)
  costs O(nnz + n·j + j²).
* The Arnoldi step budget spans all cycles. Check ‖b−op(A)x‖₂ ≤ max(atol, rtol ‖b‖₂)
  at the seed and every stored iterate, including restarts and partial cycles.
  A zero update can be valid. Status 1 retains the last solution and true residual.
  If unconverged with budget left, an exhausted recurrence or unchanged full cycle
  clears both and returns 6 (single) or 7 (batch). Arithmetic failure returns 3.
  Restarting can stagnate. Convergence is not guaranteed.
* Run `python -m taichi_forge.examples.graph.device_csr_gmres --arch cuda --archive gmres.tcm`.
  With only the matching Runtime installed, run
  `python tests/python/aot/solvers/aot_device_csr_gmres_probe.py cuda gmres.tcm`
  for assembly, solve and product in both directions. Match precision on both sides.

### Variable-size symmetric block batches and MINRES

Use `ti.linalg` or a GraphBuilder as op. With an existing fully stored symmetric CSR
batch, start at the solve and omit the optional upstream status if unnecessary.

```python
op.device_csr_batch_symmetric_block(
    A, J, H, K, assembled, shapes=shapes, a_states=sa, j_states=sj, h_states=sh,
    states=states, orders=orders, a_status=prior_a, j_status=prior_j, h_status=prior_h,
)
op.device_csr_batch_solve(
    *K, rhs, x, residual, work, limit, solved, steps, orders=orders, states=states,
    method="minres", initial=seed, upstream_status=assembled, atol=2e-5,
)
op.device_csr_batch_matvec(*K, x, action, applied, orders=orders, states=states, upstream_status=solved)
```

Each slot holds local CSR triples A, J, H and K with positive row bounds N, M, M
and N+M. Concatenate each flat buffer by slot. Keep buffers disjoint. Each triple
has one more offset than its row bound and equal positive column and value
capacities. Each states array stores two i32 entries (count, overflow) per slot.
Each status and orders array stores one i32 per slot. The two i32 entries in
shapes give the active primal and constraint dimensions (n,m).

* For 1 ≤ n ≤ N and 0 ≤ m ≤ M, assemble K = [[A, Jᵀ], [J, H]] of order n+m.
  Supply full symmetric A and H and guarantee symmetry and nonsingularity of K.
  H may be empty. With m=0 only A and its status are consumed. Pack multipliers
  immediately after the n active primal components in the RHS, seed and solution.
  Reset or remap seeds on slot reassignment, constraint changes or reordering.
* Columns are sorted. Duplicate positions sum in storage order. Allow at least
  z(A)+2z(J)+z(H) output entries for distinct positions, including cancellations.
  Offset tails repeat the count. Assembly returns 0 on success, 1 for output
  overflow, 2 for bad dimensions or indices, 3 for numerical errors, 4 for bad
  counts or input overflow, 5 for upstream errors and 6 for disabled (0,0).
  Failures and disabled slots clear the structure and publish (0,1). The order
  is zero for disabled slots and −1 for invalid shapes.
* The batch rules above apply. MINRES tests ‖b−Kx‖₂ ≤ max(atol, rtol ‖b‖₂) on
  stored x, allowing a zero first update. Status 1 retains x and the true
  residual. Consume the product only when applied is zero. Change constraints,
  prefixes and RHS between submissions. Keep bindings alive and externally
  unmodified until completion.
* One device worker per slot. Assembly needs no extra arrays. Scanning J and
  locating rows take O(n(nnz(J)+m)) at most, plus sorted insertion and tail
  clearing. Solve workspace holds 4(N+M) scalars per slot and each step costs
  O(n+m+nnz(K)). Use matching f32 or f64. Vulkan f64 needs Float64 and Int64.

Run [the example](../../python/taichi_forge/examples/graph/device_csr_batch_block.py) with
`python -m taichi_forge.examples.graph.device_csr_batch_block --arch cuda --archive block.tcm`
or replace the archive option with `--eager` for ordinary calls.

### Symmetric block assembly with dynamic CSR

Use `ti.linalg.device_csr_symmetric_block` or the matching GraphBuilder method
to form S = [[A, Jᵀ], [J, H]] from independent n×n A, m×n J and m×m H.
Each matrix is a triple of row offsets, column indices and values with its own DeviceExtent.
Supply full symmetric A and H. For hard constraints use a positive capacity and an empty H prefix.
Assembly and solve can be used independently or chained with a downstream product.

```python
builder.device_csr_symmetric_block(
    A, J, H, S, assembled, a_extent=sa, j_extent=sj, h_extent=sh, extent=ss,
    a_status=prior_a, j_status=prior_j, h_status=prior_h,
)
builder.device_csr_solve(
    *S, rhs, x, residual, work, limit, solved, steps, extent=ss,
    method="minres", initial=seed, upstream_status=assembled, atol=2e-5,
)
builder.device_csr_matvec(*S, x, action, applied, extent=ss, upstream_status=solved)
```

Positive orders are inferred from the offset lengths minus one. Column indices and values
have the corresponding positive capacity. Only active entries are read. Output columns
increase strictly per row. Duplicates sum in storage order, identical for J and Jᵀ.
Allow z(A)+2z(J)+z(H) entries where z counts distinct structural positions, including
explicit zeros and cancellations. Indices and statuses use i32. Use f32 or f64 throughout.
Vulkan f64 needs Float64 and Int64. Each array, including the n+m+1 output offsets,
is limited to 2³¹−1 bytes. Keep independent buffers, counts and statuses disjoint,
alive and unmodified until completion.

The three single-element upstream statuses are optional. Assembly returns 0 on success.
Codes 1 through 6 indicate count, offset, column, arithmetic, upstream and capacity errors.
Failure clears offsets and values, sets columns to −1 and publishes [0,1]. A valid empty
result publishes [0,0]. Prefixes, structure and values can change between submissions.
A single writer inserts directly into sorted output rows without extra assembly workspace.
The transpose rescans J per upper row. Movement can be quadratic for a long row.
The [example](../../python/taichi_forge/examples/graph/sparse_block.py) also forms A inside the graph.
Run `python -m taichi_forge.examples.graph.sparse_block --arch cpu` with optional
`--eager` for direct calls or `--archive block.tcm` for export.

### Solve mutable CSR equations across frames

Use `ti.linalg.device_csr_solve` or the GraphBuilder method with the same arguments
on CPU, CUDA or Vulkan. Solve small square systems Ax = b with fixed order n
and entry capacity. Each submission reads the active device prefix, offsets,
columns, coefficients, right hand side, optional seed and step budget. Supply
coalesced rows or unsorted CSR with repeated columns. Store the full matrix.
Each entry contributes in storage order.

```python
# Allocate once. Use separate buffers for the seed, solution and workspace.
x, residual, work = (ti.ndarray(ti.f64, m) for m in (n, n, 4 * n))
status, steps = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.linalg.device_csr_solve(
    rows, columns, values, b, x, residual, work, limit, status, steps,
    extent=matrix, method="cg", preconditioner="jacobi", initial=saved,
    upstream_status=assembly, atol=1e-13, rtol=0.0,
)
ti.linalg.device_csr_matvec(rows, columns, values, x, product, verified,
                            extent=matrix, upstream_status=status)
```

* The default is `method="cg"`, `preconditioner=None`. For CG and Jacobi PCG
  the caller guarantees a symmetric positive definite operator. Jacobi sums
  every diagonal contribution on each replay and requires a positive sum per
  row. Positive diagonals alone cannot establish definiteness. Nonpositive
  curvature stops the solve. For nonsymmetric operators use unpreconditioned
  `method="bicgstab"`, which permits zero diagonals. All methods solve the original equation.
* The single-system API also accepts `method="minres"`, unpreconditioned by default.
  Supply a real symmetric nonsingular matrix. Indefinite matrices and zero diagonals
  are allowed. Lanczos recurrences and orthogonal transformations use 4n workspace
  entries (5n for block MINRES). A transient zero update counts as a step and triggers a true residual check.
  If unconverged with budget remaining, a zero rotation denominator or exhausted
  recurrence returns 6 and clears the solution and residual. Arithmetic failure
  returns 3. Minimum-norm solutions of singular systems are outside this contract.
* Bind disjoint scalar ndarrays of rank one except for block factors. Row offsets have length n+1. Column
  indices and values match the positive capacity. Use i32 for indices, extent
  state and the one-element limit, status, iterations and optional upstream_status.
  Each array is limited to 2³¹−1 bytes. Use one floating dtype (f32 or f64),
  n entries per vector and 4n scratch entries (see GMRES and block MINRES above). Omit initial
  for a zero start. The step budget must be nonnegative.
* Recompute `residual = b - op(A)x` from the stored iterate. Success requires the
  Euclidean norm `||residual|| ≤ max(atol, rtol * ||b||)`. Defaults are 1e−5
  and 0 respectively. Each tolerance must be zero or round to a finite positive
  normal value in the selected dtype. Check the initial guess, the last allowed
  update and the intermediate BiCGSTAB solution. Count one step per finished
  update, including an accepted intermediate and a completed but stagnant
  update. An unfinished failed update does not count.
* Codes 0 (converged) and 1 (budget exhausted) preserve x and its true residual.
  Codes 2 (invalid structure, budget or data), 3 (invalid diagonal or curvature,
  breakdown, stagnation or arithmetic failure), 4 (invalid or overflowing extent)
  and 5 (nonzero explicit upstream status, checked first) clear both. Pass status
  as `upstream_status` to a subsequent product. Save the next seed only when
  that product succeeds.
* The Euclidean norm uses scaling. Subnormal inputs or intermediates, detected
  underflow of nonzero products or quotients and nonfinite arithmetic can
  conservatively fail a solve. Extreme problems may require rescaling. Rounding
  and fused operations can change the step count. Except for GMRES above, one device writer does work
  proportional to n plus the active entries per step. No automatic differentiation.
* For AOT name all arrays and extent states in `source_bindings`. Prepare once,
  update contents and submit. Keep bindings alive until completion and wait
  before host access or reuse. Vulkan f64 requires `spirv_has_float64` and
  `spirv_has_int64`. The f32 path requires neither.

Run `python -m taichi_forge.examples.graph.device_csr_solve --arch vulkan --archive solve.tcm`
for f64 Jacobi PCG. Try `--method cg`, `--method bicgstab` or `--dtype f32`.
Replace the archive option with `--eager` for ordinary calls.

### Batched sparse least squares with per-column bounds

Apply lower ≤ x ≤ upper to the variable rectangular batch objective below. Change the bounds, local CSR and budgets independently each frame. Supply CSR directly or use `states` and the status from `device_coo_batch_to_csr`. Omit `upstream_status` for independent input.

```python
op = ti.linalg  # or a GraphBuilder
op.device_csr_batch_box_least_squares(
    offsets, columns, values, b, weights, lower, upper, x, gradient, scale,
    limit, status, iterations, error, shapes=shapes, states=states,
    mu=1.0, atol=1e-5, initial=saved, upstream_status=assembled,
)
op.device_csr_batch_matvec(
    offsets, columns, values, x, fit, verified,
    shapes=shapes, states=states, upstream_status=status,
)
```

Use the capacities, local indices and precision below. With S slots and column capacity C, allocate S×C entries each for `lower, upper, x, gradient, scale` and optional `initial`, plus S entries for `error`, all matching the f32 or f64 coefficients. Use disjoint flat scalar ndarrays of at most 2³¹−1 bytes each. Only active prefixes participate. Zero-weight rows still need valid data. Bounds and seeds must be finite. Reversed bounds are invalid. Equal bounds lock a column. Project the initial value (default zero) onto the current box. An empty CSR always projects zero. A nonempty CSR with all zero weights still starts at the projected seed.

`gradient` returns g = JᵀW(Jx−b)+μx at the stored x. Use gⱼ in the interior, min(gⱼ,0) at a lower bound, max(gⱼ,0) at an upper bound and zero for locked columns. `error` is the maximum absolute value of these components. Check feasibility and error ≤ atol on every candidate, including the projected seed and the last allowed update. In the first example slot, clipping to (1/2,11/8) leaves a violation of 3/8. The optimum (1/2,3/2) has raw gradient (−1,0) and zero violation.

- Status 0 (success) and 1 (budget exhausted) retain x, g and error. Replace the full slice of `saved` only if the product status `verified` is zero. This clears the tail after shrinkage and preserves history on failure. Reset or remap history when slot identities change.
- Codes 2 (invalid input), 3 (numerical failure or stagnation), 4 (count or overflow), 5 (upstream failure) and 6 (disabled) clear x and g and set error to −1. Tails of x and g are always zero. `iterations` counts attempted updates.

Use small, bounded, well-scaled problems. One dispatch covers the batch with independent workers. Each slot uses C scratch entries in `scale` for a diagonal upper bound. Projected gradient steps cost O(m+n+active entries) each without forming the normal matrix. Use fixed positive damping, positive absolute tolerance and finite intervals. Numerical guards, rebinding and backend requirements follow the section below.

Run `python -m taichi_forge.examples.graph.device_csr_batch_box_least_squares --arch vulkan --archive box_fit.tcm` to export plan `box_fit`, apply bounds, lock a column and release it.

### Undamped minimum-norm fits with dynamic CSR

Minimize ‖√W (Jx−b)‖₂ for real rectangular J and nonnegative row weights.
Call the same methods on GraphBuilder. Use one slot for a single system.

```python
ti.linalg.device_csr_min_norm(
    offsets, columns, values, b, weights, x, scratch, metrics, limit, status, iterations,
    shapes=shapes, states=states, upstream_status=assembled,
)
ti.linalg.device_csr_batch_matvec(
    offsets, columns, values, x, fit, verified,
    shapes=shapes, states=states, upstream_status=status,
)
```

Give each slot positive capacities R rows, C columns and E entries. Concatenate
slots in disjoint flat compact scalar ndarrays, at most 2³¹−1 bytes each.
Keep bindings alive without concurrent writes until completion.

| Per-slot arrays | Type | Length and meaning per slot |
|---|---|---|
| shapes, states | i32 | Two each, (m,n) and (active count, overflow flag) |
| offsets, columns, values | i32, i32, float | R+1, E, E, local zero-based CSR with unsorted and repeated columns allowed |
| b, weights | float | R each, zero weight excludes a row from the fit |
| x, scratch, metrics | float | C, 3C, 2, solution, temporary storage and diagnostics |
| limit, status, iterations, optional upstream_status | i32 | One each, nonnegative budget, result code, completed steps and upstream code |

Read only active prefixes. Dimensions are positive except (0,0) for disabled
slots. Solution tails are zero. Scratch contents are unspecified. Use one
precision (f32 or f64) on CPU, CUDA or Vulkan. Vulkan doubles need Float64
and Int64, including at export. No autodiff. Change active shapes, data or
budgets without rebuilding. The [example](../../python/taichi_forge/examples/graph/device_csr_min_norm.py)
assembles COO, solves and computes Jx in one graph. Consume only if verified is
zero. Run `python -m taichi_forge.examples.graph.device_csr_min_norm --arch cpu --archive fit.tcm`
or substitute `--eager` for the archive option.

One worker runs zero-start CGLS per slot. Each step costs O(m+n+active entries)
using sparse J and Jᵀ actions, with no dense or normal matrix. Independent
power-of-two scaling of J, b and W preserves the solution up to a scalar.
Recompute the weighted residual and gradient g = Jᵀ W (Jx−b) from the stored
x after every step. Metrics report the weighted residual norm and
‖g‖∞/‖g₀‖∞ (zero for a zero initial gradient). Stop when this ratio is at
most the fixed keyword `rtol`, default 1e−5 for f32 or 1e−12 for f64. Use zero
or a positive normal value rounding below one. Optimal residuals can be nonzero.

In exact arithmetic all directions lie in the effective row space, so a
stationary iterate is orthogonal to the null space and has minimum Euclidean
norm. Use for resolved problems. A small gradient alone cannot certify
numerical rank or accuracy on ill-conditioned inputs. Subnormals, extreme
relative scales, cancellation and drift may lose accuracy or fail.

Only code 0 publishes x. Code 1 exhausts the budget and retains the last
checked diagnostics but clears x. Codes 2 (invalid input), 3 (numerical
failure or stagnation), 4 (count or overflow), 5 (upstream failure) and
6 (disabled) clear both x and metrics. Positive damping and box constraints
remain separate APIs.

### Weighted damped least squares on variable rectangular CSR batches

Fit independent small systems in one batch. Fix the slot count and storage bounds. Change the dimensions, connectivity, contribution counts, weights and budgets on the device each frame. With existing CSR, skip assembly and call either product or the solver directly, omitting `upstream_status` for independent inputs. The square API still takes `orders`. Choose exactly one of `orders` and `shapes` for assembly and products.

```python
op = ti.linalg  # or a GraphBuilder
csr = offsets, columns, values
op.device_coo_batch_to_csr(
    raw_rows, raw_cols, contributions, *csr, assembled,
    shapes=shapes, ncols=C, states=source, output_states=states,
)
active = dict(shapes=shapes, states=states, upstream_status=assembled)
op.device_csr_batch_matvec(*csr, v, jv, forward, **active)
op.device_csr_batch_matvec(*csr, u, jtu, adjoint, transpose=True, **active)
op.device_csr_batch_least_squares(
    *csr, b, weights, x, gradient, direction, limit, status, iterations,
    mu=1.0, atol=1e-5, **active,
)
op.device_csr_batch_matvec(
    *csr, x, fit, verified, shapes=shapes, states=states, upstream_status=status,
)
```

Use disjoint flat scalar ndarrays. For S slots each length is S times the stride below, with at most 2³¹−1 bytes per array. Use i32 for indices, counts, shapes, limits, statuses and iteration counts. Use one common floating type, f32 or f64.

| Slot stride | Arrays and active range |
| --- | --- |
| 2 | `shapes` holds (m,n), 1 ≤ m ≤ R and 1 ≤ n ≤ C. Only (0,0) disables a slot. `source` and `states` hold (count, overflow) for COO and CSR respectively |
| K or M | K input triples, M output columns and values. Coordinates are local and zero-based. Duplicates sum in input order, retaining a position even for a zero sum |
| R+1 | Local row offsets. The first m+1 entries increase monotonically from zero to the CSR count, allowing equal neighbors. Assembly repeats the last offset in the tail |
| R | `b, weights, u, jv, fit` each use the first m entries |
| C | `v, jtu, x, gradient, direction` each use the first n entries. The only extra solver scratch is `direction`. Discard its contents |
| 1 | Each status array, the nonnegative `limit` and the completed step count `iterations` |

Minimize Σᵢ wᵢ((Jx)ᵢ−bᵢ)² + μ‖x‖² from zero per slot. Weights must be nonnegative. Even zero-weight rows require valid active inputs. Fixed `mu` and `atol` (default 1e-5) must round to positive finite normal values in the working type. Recompute `gradient` g = JᵀW(Jx−b)+μx from the stored x at every candidate, including step zero and the final allowed step. Only ‖g‖∞ ≤ atol yields status 0. Empty input or all zero weights can succeed at step zero. The data residual may be nonzero.

Solver status 1 retains x and g for diagnosis after exhausting the budget. Codes 2 (invalid input), 3 (numerical failure or stagnation), 4 (count or overflow), 5 (upstream failure) and 6 (disabled) clear both. Products clear their output on any failure. Vector output tails are zero and input tails are ignored. Assembly keeps its own status codes and writes (0,1) on failure. Propagate its status. Save the entire column slice only when `verified` is zero, including the cleared tail after shrinkage. Remap or reset history when slot identities change.

Each operator dispatches once for the batch, with serial work within each independent slot. Conjugate gradients apply the factors in O(m+n+active entries) per step without forming the normal matrix. Use bounded budgets for small, well-scaled problems. Subnormals, nonfinite arithmetic and product underflow can trigger numerical guards. CPU, CUDA and capable Vulkan devices are supported. Declare `spirv_has_float64` and `spirv_has_int64` for Vulkan f64 archives. Rebind with matching layout, precision and disjoint storage. Rebuild the plan for new constants. Automatic differentiation is unsupported.

Run `python -m taichi_forge.examples.graph.device_csr_batch_least_squares --arch vulkan --archive fit.tcm` to export and execute plan `fit`. Replace the archive option with `--eager` for direct calls.

### Weighted damped least squares on mutable CSR rows

Use `ti.linalg.device_csr_least_squares` or the same arguments on
`ti.graph.GraphBuilder` to minimize
`sum_i weights[i] * ((J x)[i] - b[i])**2 + mu * dot(x, x)`.
Pass the regularization coefficient itself as `mu`. CPU, CUDA and Vulkan
read the current device data on every invocation.

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)


def put(data, dtype):
    buf = ti.ndarray(dtype, len(data))
    buf.from_numpy(np.array(data, np.int32 if dtype == ti.i32 else np.float32))
    return buf


offsets = put([0, 2, 2, 5], ti.i32)
columns = put([2, 0, 3, 1, 2], ti.i32)
values = put([1, -1, 1, 1, -2], ti.f32)
b = put([3, 5.25, 3], ti.f32)
weights = put([2, 1, 1], ti.f32)
nnz = ti.DeviceExtent(5).set(5)
limit = put([16], ti.i32)
x, g, p = (ti.ndarray(ti.f32, 4) for _ in range(3))
status, steps = (ti.ndarray(ti.i32, 1) for _ in range(2))
ti.linalg.device_csr_least_squares(
    offsets, columns, values, b, weights, x, g, p, limit, status, steps,
    extent=nnz, mu=1.0, atol=1e-5,
)
ti.sync()
assert status[0] == 0
print(x.to_numpy(), steps[0], g.to_numpy())
```

The result is [−2, 1, 0, 1]. The second row is empty and its data residual
is −5.25. Check optimality using `g = J^T W (J x - b) + mu x`, where W is
the diagonal matrix of weights. Here g is zero.

* Use the mutable CSR contract above. Rows, columns and entry capacity are
  positive and fixed. Entries in the active prefix add in storage order,
  including duplicates. You can instead pass the output offsets, unique
  columns, sums and extent of `device_segmented_coalesce`. Every active index
  and coefficient is checked, including entries in zero-weight rows.
* Provide disjoint rank-one scalar ndarrays. Offsets, columns, limit, status,
  iterations and extent state are i32. Other arrays share a dtype (f32 or f64).
  The target b
  and nonnegative weights have one entry per row. They and the active
  coefficients must be finite. The candidate x, recomputed gradient g and
  direction scratch p each need one entry per column. Scratch contents after
  a call are unspecified.
* The one-element device array limit holds a nonnegative iteration budget.
  The solver starts at zero and recomputes g from x at the start and after
  each update, including the last allowed one. The absolute test is
  `max(abs(g)) <= atol`. Fixed controls mu and atol (default 1e-5 for atol)
  must round to positive finite values in that dtype. The output iterations counts
  updates. Check the one-element status before accepting x.

| Status | Meaning | x and g |
| --- | --- | --- |
| 0 | Converged, including a valid empty matrix or all rows disabled | Accepted candidate and gradient |
| 1 | Iteration limit reached before convergence | Last candidate and gradient for inspection |
| 2 | Invalid boundaries, columns, coefficients, target, weights or budget | Cleared |
| 3 | Numerical failure, such as nonfinite arithmetic or loss of positive curvature | Cleared |
| 4 | Invalid active count or upstream extent overflow | Cleared |

Pass status as `upstream_status` to a subsequent CSR product and gate writes
on success. Keep inputs stable throughout a solve. Wait before host access,
reuse or release. For AOT, include all buffers and extent states in
`source_bindings`. Reset invalidates the bindings.

A single device writer runs unpreconditioned conjugate gradients on the
normal equations. It evaluates the curvature as the weighted squared norm
of Jp plus mu times the squared norm of p. Each step is linear in dimensions
and active entries. No dense matrix, explicit normal matrix or transpose
is stored. Prefer small, well-scaled problems. Ill-conditioning, rounding
or underflow can limit accuracy. Choose the absolute tolerance in gradient
units. The solver does not adjust damping or weights. Zero damping and
automatic differentiation are unsupported.

Run `python -m taichi_forge.examples.graph.device_csr_least_squares --arch cpu --archive corrections.tcm`
to exercise changes in row structure, disabled rows, guarded updates and
recovery. Select `cuda` or `vulkan` for a GPU, or replace the archive option
with `--eager` for ordinary calls.

### Per-channel bounds and locks for device CSR least squares

Use `ti.linalg.device_csr_box_least_squares` or the identically named
`ti.graph.GraphBuilder` method on CPU, CUDA or Vulkan to minimize the weighted
damped objective above subject to `lower <= x <= upper`. With one row [1, 1],
target 3 and unit weight and damping, both channels initially supply 1.
Capping the first at 0.5 lets the second increase to 1.25. This gives an
objective of 3.375 versus 3.5 for clipping the old solution to [0.5, 1].

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)


def put(data, dtype):
    buf = ti.ndarray(dtype, len(data))
    buf.from_numpy(np.array(data, np.int32 if dtype == ti.i32 else np.float32))
    return buf


offsets = put([0, 2], ti.i32)
columns = put([0, 1], ti.i32)
values = put([1, 1], ti.f32)
b, weights = put([3], ti.f32), put([1], ti.f32)
lower, upper = put([0, 0], ti.f32), put([0.5, 2], ti.f32)
nnz = ti.DeviceExtent(2).set(2)
limit = put([32], ti.i32)
x, g, scale = (ti.ndarray(ti.f32, 2) for _ in range(3))
status, steps = (ti.ndarray(ti.i32, 1) for _ in range(2))
error = ti.ndarray(ti.f32, 1)
ti.linalg.device_csr_box_least_squares(
    offsets, columns, values, b, weights, lower, upper, x, g, scale,
    limit, status, steps, error, extent=nnz, mu=1.0, atol=1e-6,
)
ti.sync()
assert status[0] == 0
print(x.to_numpy(), g.to_numpy(), steps[0], error[0])
```

* Follow the CSR, dtype and lifetime rules above. Use disjoint one-dimensional
  arrays of column length for finite bounds, optional finite `initial`, x,
  gradient and `scale` scratch. Supply one more element in `error`.
  All these arrays have the same dtype as the coefficients.
  Equal bounds lock that channel at the specified value, including nonzero
  values. Change data, bounds and budget in place between completed solves.
* Each call projects the seed (zero by default) onto the current box. An empty
  prefix uses the projection of zero directly. A zero budget tests this first
  candidate. Copy x into a separate seed buffer only on status 0. Pass status as
  `upstream_status` for the next CSR multiply and gate writeback on success.
* The solver recomputes `g = JᵀW(Jx − b) + mu x` at the stored x. The error is
  the largest absolute violation in these gradient units. Use g in the
  interior, min(g, 0) at a lower bound, max(g, 0) at an upper bound and zero
  on a lock. Success requires feasibility and `error[0] <= atol` (default 1e-5).
  The raw g can be nonzero at a solution, e.g. [−0.75, 0] here.
* Status 1 retains the checked candidate, g and error at exhaustion. Invalid
  data including reversed bounds (2), numerical failure including a rounded
  step that stalls above tolerance (3), and invalid or overflowing extent (4)
  clear x and g and set error to −1. Never accept these frames.
* A single device writer takes projected gradient steps. The diagonal scale
  for a column starts at mu. Each stored entry adds its absolute value times
  the row's weight and sum of absolute entry values. This bounds the quadratic
  curvature even for repeated columns. Work per step is linear in rows, columns
  and active entries. No normal matrix is formed. Use small, moderately scaled
  systems. Poor conditioning can slow convergence, and rounding or
  underflow can limit accuracy. Choose an absolute tolerance in gradient units.

Run `python -m taichi_forge.examples.graph.device_csr_box_least_squares --arch cpu --archive channels.tcm`
to replay tightening, locking, release and failure recovery. Use `cuda` or
`vulkan` for another backend, or replace the archive option with `--eager`.

### Double precision sparse assembly and constrained solves

Use `ti.f64` for every floating input, output and scratch array from segmented
coalescing through both CSR products and both solvers. Upload double precision
data. Explicit precision is independent of `default_fp`. Each array must fit in
the signed 32-bit byte range. Plans fix the dtype, dimensions, capacities and
solver scalars. Vulkan requires shaderFloat64 and shaderInt64. Declare both
at export. Double precision atomic addition is unnecessary.

Run `python -m taichi_forge.examples.graph.device_csr_f64 --arch cpu --archive constraints.tcm`,
or export separately for `cuda` and `vulkan`. The example uses `fast_math=False`,
μ = 1 and atol = 1e−13. The first two rows (1, 1) and (1, −1) have unit weight.
In the third row, 1, δ and −1 sum to δ = 2⁻³³ in order. This row participates
in the products with zero weight in the solves. Switching the first target
from 1 + 3δ to 1 − 3δ changes the second unconstrained component from +δ to −δ.
The nonnegative solution lands on zero with gradient +3δ, then leaves the
bound when the target switches back. The forward product checks solver
status and only a successful fit updates the next seed on device.

## Sparse Layout APIs

For workload-level layout selection and feature status, see
[Choosing a sparse layout](sparse_layout_selection.en.md).
For physics operator and solver selection, see
[Choosing sparse operators and solvers](physics_sparse_solver_selection.en.md).
For construction, solve, lifecycle, and backend tables, see
[Sparse runtime and linear algebra](sparse_runtime_and_linear_algebra.en.md).

### `SNode.hash(...)` and `FieldsBuilder.hash(...)`

Location: SNode and FieldsBuilder APIs.

Fixed-capacity hash SNode layout.

```python
x = ti.field(dtype=ti.f32)
root = ti.root.hash(ti.i, dimensions=1024, expected_active=128)
root.place(x)
```

Signature:

```text
hash(axes, dimensions, *, max_active=None, expected_active=None,
     capacity=None, hash_load_factor=None)
```

Parameters:

| Parameter | Meaning |
| --- | --- |
| `axes` | Axis or axes covered by this SNode. |
| `dimensions` | Logical dimensions. |
| `expected_active` | Expected number of active entries; capacity is derived from the load factor. |
| `max_active` | Compatibility alias for `expected_active`; it is a sizing input, not a hard active-entry limit. |
| `capacity` | Explicit physical capacity. |
| `hash_load_factor` | Per-node load factor override. |

Limits:

- Exactly one of `expected_active`, `max_active`, or `capacity` must be given.
- `expected_active` and `max_active` derive table slots; only the resulting
  physical table capacity is a hard bound.
- Supported public backends are CPU, CUDA, and Vulkan.
- Capacity is fixed before JIT; there is no automatic grow/rehash path.
- `hash` is not supported under quantized layouts such as `quant_array` or
  `bit_struct`.
- Sparse or complex child layouts should be validated under the target backend
  before production use.

See also [Hash SNode](hash_snode.en.md).

## CLI

### `ti cache warmup script.py [-- script-args...]`

Location: Forge CLI.

Runs a Python script once with offline cache warmup enabled, so later runs on
the same arch, driver, compile options, and source hash can reuse compiled
artifacts.

Limits:

- Warmup does not make backend artifacts cross-arch compatible.
- Only safely reusable frontend/source cache state is shared; backend artifacts
  remain separated by backend and compile configuration.

See also [Compile and cache guide](cache_compile.en.md).
