# Python ndarray compatibility and lifetime diagnostics

[中文](python_array_migration.zh.md) · [Documentation](index.en.md)

These changes ship in Taichi Forge 0.7.2. Taichi 1.7.4's public ndarray programming model
is the reference.

## What changes

- `ti.types.ndarray(float/int)` follows the active `default_fp/default_ip`,
  including annotations declared before `ti.init()` and reused after reset.
  Forge previously cached the defaults at declaration time. Explicit `ti.f32`,
  `ti.f64`, etc. remain fixed types.
- NumPy and PyTorch CPU kernel arguments now accept these Python dtype aliases. A wrong dtype
  reports the argument and expected/actual types instead of an internal
  `AttributeError`.
- An explicit `ndim` is checked even when `dtype` is omitted. For vector/matrix
  annotations, both the scalar dtype and each specified element extent are
  checked. Unspecified extents and dtypes remain polymorphic.

The first item repairs a Forge regression. The external-array validation gaps
also exist in upstream 1.7.4; rejecting mismatches follows its
[documented contract](https://github.com/taichi-dev/taichi/blob/v1.7.4/docs/lang/articles/basic/ndarray.md#using-taichi-ndarrays-in-tikernel),
rather than preserving accidental acceptance of invalid inputs.

Host data operations on an ndarray retained across `ti.reset()` now report that
its runtime has been reset, before dereferencing retired storage. This includes
scalar/vector/matrix transfers, fills, `copy_from()`, `copy.deepcopy()`, host element access and
StructNdarray/member transfers. Previously these paths exposed `NoneType`
attribute errors or a native null-pointer error. This diagnostic improvement
does not extend the allocation's lifetime.

## Usage and migration

```python
import numpy as np
import taichi_forge as ti

@ti.kernel
def increment(values: ti.types.ndarray(float, ndim=1)):
    for i in values:
        values[i] += 1

ti.init(arch=ti.cpu, default_fp=ti.f64)
values = np.array([1, 2, 3], dtype=np.float64)
increment(values)
np.testing.assert_array_equal(values, [2, 3, 4])
ti.reset()
```

For `ti.types.ndarray(ti.types.vector(3, ti.f32), ndim=1)`, supply an array of
shape `(N, 3)` and dtype `np.float32`. `ndim` counts array axes, excluding the
trailing vector/matrix axes. If the old code relied on a mismatched dtype,
convert it explicitly (`values.astype(np.float32)`) or omit the constraint you
intend to leave generic. If dimensionality is intentionally generic, omit
`ndim`. Converting an array may allocate; kernel writes affect the passed array.

`ti.types.ndarray()` stays generic. Historical `element_dim`/`element_shape`
entries remain available; `field_dim` remains deprecated and rejected.
`field.from_numpy()` and `ndarray.from_numpy()` still perform dtype conversion.
Ordinary CPU kernels now bind C/Fortran-contiguous NumPy storage directly.
Fortran reshapes, contiguous column slices, and flat/vector/matrix arguments over
the same storage observe each other's updates during the call. Dynamic components,
whole-element assignments, ArgPacks and real_func have CPU execution coverage.
The `full` compilation tier also preserves reloads after potentially aliased writes.
On CUDA and Vulkan, passing the same device ndarray twice preserves writes
through either argument. For NumPy inputs, the runtime stages matching C-order
byte spans or identical Fortran-order layouts once per call. A writable view
that partially overlaps another argument or needs a different packed layout is
rejected before launch. Use matching views for shared updates or pass disjoint
arrays for independent updates.

Staging remains when both `real_matrix_scalarize` and `force_scalarize_matrix` are
explicitly disabled, or a call contains a read-only Fortran argument with incomplete
resource effects. In the latter case all Fortran arguments keep shared staging to
preserve existing same-layout aliases. Different-layout sharing is not guaranteed
on these two paths. For these configurations, use one shared C-contiguous array and
express views through explicit indexing inside the kernel.

When native IR resource effects are complete, valid reads from read-only Fortran
inputs no longer fail during unconditional copy-back. CPU checks cover separate
outputs, reductions to fields and read-only NumPy mmap inputs. Read-only views and
writable aliases retain shared updates regardless of argument order. Known writes to a
read-only argument raise `TaichiRuntimeTypeError` before launching; corrected
writable arguments can use the same kernel afterward. Writability is checked on
each call. Returns and debug assertions now pass public regressions using this
branch's matching CPU native build. Traceable nonrecursive CPU `real_func` calls
also support valid read-only inputs,
including nested calls, record arguments, matrix returns, ArgPacks, mmap and writes
to captured dense fields. Each call site maps its inputs and outputs separately.
Known write failures preserve existing fields and arrays; writable arguments can
then use the same kernel. Nonrecursive CPU scalar `ti.ref` arguments now retain
their actual array, dense-field or local origin, including shared C/F contiguous
views with different shapes. Dense-field elements can be passed directly by reference.
CPU reverse-mode `.grad()` analyzes the differentiated memory accesses, including
local AD stacks, so valid read-only NumPy inputs no longer fail during copyback.
These paths add no input copies and do not change the default compilation tier.
Older JIT kernel entries rebuild on first use. Re-export backend-specific AOT
kernels that relied on aliasing between array parameters. Their precompiled
code may already contain the stale read.
Recursive calls and unknown effects still have gaps,
tracked under H-06.

`ti.ad.FwdMode` now accepts NumPy/`ti.ndarray` scalar, vector and matrix elements
as fixed coefficient inputs while propagating the JVP of the parameter field.
Read-only here means the kernel does not write the real-valued array; NumPy's
`writeable` flag need not be False. Each call reads the current argument values.
An array's existing `.grad` remains reverse-mode storage: it is neither a forward
seed nor a dual, and this path does not modify it. Integer external indices and
outputs remain nondifferentiable. Forward AD through real-valued external writes
is still unsupported and reports missing dual storage before execution; use a
field with `needs_dual=True` for differentiable intermediates.
The fix uses the common CPU/CUDA/Vulkan AD transform. CPU execution is verified;
GPU hardware validation is pending.

Invalid `ti.init(default_fp=..., default_ip=...)` choices now raise `ValueError`
listing the allowed types, including under `python -O`. The accepted sets remain
`ti.f16/f32/f64` and `ti.i32/i64`; backend dtype capabilities are unchanged.
Python configuration preparation now precedes runtime replacement. If option names,
dtypes, environment parsing, logging level or backend selection fail, catching the
error leaves the existing fields, ndarrays, kernels, Tape and Graph usable. Successful
preparation still performs the original reset/init sequence. Rollback of native
Program or driver creation failures is not covered; explicit reset/destroy still
invalidates old resources.

For scalar kernel parameters annotated with `float` or `int`, invalid values now
raise `TaichiRuntimeTypeError` with the currently expected dtype instead of an
internal `AttributeError` while formatting the error. Valid scalar conversions
are unchanged.

Reusing an annotation after reset is different from reusing an allocation:
create new arrays after the next `ti.init()`. To retain data, call `to_numpy()`
before reset and load that host copy into the newly allocated ndarray. Saved
vector element accessors and StructNdarray member views belong to the old
allocation as well; reacquire them from the new array.

Fields also belong to their creating runtime. Recreate scalar/vector/matrix/struct
fields and their gradient fields after reset. Old Fields, retained element accessors
and recompiled kernels accessing them now report a lifetime error instead of the
observed process crash. After `SNodeTree.destroy()`, saved element accessors report
that the tree was destroyed; reusing its tree id does not revive those elements.
A separately retained `node = field.snode` also belongs to the old runtime;
after reset its shape, parent and node operations reject access. Reacquire it
from the replacement field.
Destroying an individual tree also invalidates retained SNodes, including nodes
obtained from a FieldsBuilder before finalization. Do not read node metadata or call
`deactivate_all()` after destruction; save diagnostic IDs beforehand if needed.
Recreate FieldsBuilders after reset. Finalization, placement and layout construction
on old builders now fail explicitly without incorrectly marking them finalized.

`ti.types.struct(...)` / `@ti.dataclass` constructors now reject unknown keywords,
duplicate bindings and excess positional arguments with `TaichiSyntaxError` in
both Python and kernels. A misspelled `Particle(mas=1)` no longer silently leaves
`mass` at zero. Filter unrelated configuration keys before expanding a dictionary
into constructor arguments. Omitted members still default to zero; valid mixed
positional/keyword calls, nested construction and implicit numeric conversions remain
supported. This tightens diagnostics for behavior also silently accepted by 1.7.4.

For direct PyTorch tensor autodiff, an ordinary Forge primal call does not
allocate `.grad` just because `requires_grad=True`. Before manually calling
`kernel.grad()`, set the output seed explicitly, for example
`output.grad = torch.ones_like(output)`. `ti.ad.Tape(loss)` seeds the loss.
Do not rely on upstream 1.7.4's incidental creation of zero gradients during
primal calls. The `float` annotation fix is also checked through both gradient paths.

## Intentional differences and remaining scope

Forge uses `import taichi_forge as ti` and independent package versions. Its
StructNdarray, storage views, managed DLPack interop and Graph extensions are
intentional additions, with their own shape, device and lifetime requirements;
they are not upstream 1.7.4 features. See [StructNdarray (Chinese)](struct_ndarray_api.zh.md),
[interop](zero_copy_interop.en.md) and [Graph migration](graph_migration_guide.en.md).

`ti.init(require_version=...)` checks Forge's own version; an upstream version
such as `1.7.4` is not a Forge version requirement. Development source deliberately
defaults to `compile_tier="fast"`, with different compilation options from upstream;
see [compilation tradeoffs](compilation_tradeoffs.en.md). This task preserves those
choices. Existing CPU tests cover initialization options, environment settings and
explicit overrides.

Reinitialization prepares Python configuration before replacing the runtime.
Configuration parsing, dtype, logging, debugger-flag conversion or backend-selection
failures leave existing fields, ndarrays and compiled calls usable. Successful reinitialization still resets
the session; native Program/device creation failures are not covered by this guarantee.

Field factories now prepare the full layout and built-in member types before
registration or tree mutation. Invalid offset/order, shape, member dtype or AD
type selections no longer leave abandoned declarations that block existing kernels.
Scalar/matrix factories register members after successful construction; matrix
compute-type rules still come from the native expression constructor. Existing data
and pending declarations survive, and valid explicit placement, quantized storage
and AD remain supported. This does not provide rollback for arbitrary manual SNode
changes or native allocation failures.

These changes repair configuration and field-registration failure boundaries without changing
compilation defaults, JIT/AOT mechanisms or native storage. CPU evidence,
upstream/example references, and the source/released-runtime pairing limitation
are recorded in the [validation note](python_array_validation.md).
Further findings, individual status and the unresolved read-only NumPy input issue
are tracked in the [public API issue inventory (Chinese)](python_api_issue_inventory.md).
