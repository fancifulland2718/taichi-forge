# Standalone AOT SDK

Use the standalone SDK to load exported numerical modules from the Python runtime or C/C++. For normal imports of packaged Python definitions, use the execution session in the package guide. [中文](aot_sdk.zh.md) · [Package export](package_aot.en.md) · [Deployment profiles](aot_deployment_profiles.en.md)

<a id="component-pairing"></a>

## Component pairing and versions

Use a Forge frontend, Python bridge and native runtime with compatible ABIs. Distribute the module, execution plans and provider dependencies required by the target device. An independent runtime owns its resources. A runtime obtained with `borrow_runtime()` shares the lifetime of its Program.

For 0.7.3, re-export Vulkan AOT kernels if a thread writes and then reads the same field within a single invocation.
[0.7.3 compatibility](release_notes.en.md#073) · [Execution plan format](../../taichi/aot/execution_plan.h) · [API reference](forge_api_reference.en.md)

## SDK build and installation

The source build can install a separate C/C++ SDK. The producer uses
Forge Python to export modules; the consumer links `TaichiForge::c_api` and does
not import Python. CPU/CUDA still use the supplied LLVM runtime and compiler.
This is a full SDK, not a compiler-free runtime.

For bounded independent CUDA queues, exact device dependencies and explicit
initialization, see [CUDA execution domains](cuda_execution_domains.en.md).
The development interface binds saved plans at runtime without serializing
stream identities or changing their selected execution recipes.

A Vulkan-only SDK can also be built without LLVM, CUDA or Python. Configure a
separate build directory with the following options, then build `taichi_c_api`
and install the `TaichiSDK` component as below:

```sh
cmake -S . -B BUILD_VULKAN -DCMAKE_BUILD_TYPE=Release \
  -DTI_WITH_LLVM=OFF -DTI_WITH_CUDA=OFF -DTI_WITH_CUDA_TOOLKIT=OFF \
  -DTI_WITH_PYTHON=OFF -DTI_WITH_SPLIT_PYTHON_RUNTIME=OFF \
  -DTI_WITH_OPENGL=OFF -DTI_WITH_METAL=OFF -DTI_WITH_GGUI=OFF \
  -DTI_WITH_VULKAN=ON -DTI_WITH_C_API=ON \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=/absolute/path/BUILD_VULKAN/bin
```

Use an absolute output path belonging to that build to keep its binaries
separate from other configurations. The smaller SDK uses the same Vulkan AOT
artifacts and public C API. Windows x64 checks cover direct/ordinary Graph
forward and reverse execution, dense fields, fixed structure arrays, memory
ownership and module retirement. This build still contains parts of the Forge
compiler and needs Vulkan driver pipeline compilation. It provides no CPU/CUDA
runtime; it does not expand native Graph or sparse deployment support.

From an already configured matching Forge build:

```sh
cmake --build BUILD --target taichi_c_api
cmake --install BUILD --prefix SDK --component TaichiSDK
```

The explicit install component contains public C/C++ headers, the C API shared
library and import library where applicable, runtime bitcode, licenses, a CMake
package and `sdk_manifest.json`. It does not add another copy to normal wheel
installs. The manifest records enabled LLVM/CUDA/Vulkan features, LLVM version,
file sizes and SHA256 hashes. Its source revision is the revision at CMake
configuration time; hashes identify the actual installed bytes.

For an SDK that also hosts JIT, an opt-in build can expose the same C API from
the split `taichi_runtime` library. This avoids distributing a second complete
native core alongside the Python shim. In a matching Python-enabled build:

```sh
cmake -S . -B BUILD -DTI_WITH_PYTHON=ON \
  -DTI_WITH_SPLIT_PYTHON_RUNTIME=ON -DTI_WITH_RUNTIME_C_API=ON \
  -DTI_WITH_C_API=OFF
cmake --build BUILD --target taichi_runtime taichi_python
cmake --install BUILD --prefix SDK --component TaichiSDK
```

The consumer still links `TaichiForge::c_api`; the CMake package selects
`taichi_runtime` and the manifest records `native_library` and
`build_features.runtime_c_api`. Python is required to build the matching shim
and its private export contract, but the C/C++ consumer does not load Python.
`TI_WITH_RUNTIME_C_API` defaults to `OFF` for standalone CMake configuration;
the release runtime-wheel build enables it. Earlier wheels may lack the
C API. Keep the shim and native library paired.
When building only the shim with `TI_PREBUILT_PYTHON_RUNTIME_DIR`, also enable
`TI_WITH_RUNTIME_C_API=ON` for a compatible C API runtime. This includes the
`borrow_runtime()` bindings while leaving the core and SDK files in the runtime
distribution. The release shim configurations enable this option.
Sharing this binary does not automatically share mutable runtime instances or
make arrays interchangeable between independently created runtimes. The AOT
artifact and native recording/provider support boundaries below still apply.

CPU host allocations, runtime callbacks and result buffers belong to their
LLVM executor. An independent CPU `Runtime` survives `ti.reset()` of another
CPU/CUDA/Vulkan JIT owner. A `borrow_runtime()` consumer instead shares its JIT
executor and retires with that owner. Runtime host-memory statistics describe
the current executor, excluding independent AOT owners.

## Loading and calling

Select the backend with `taichi_forge_runtime.aot.Runtime` and load a TCM with `runtime.load_module(path)`. Submit an entry with `module.kernel(name)(*args)` or `module.graph(name)(args_by_name)`. Wait when results are needed and retain resources required by outstanding submissions. Use `runtime.ndarray(dtype, shape)` to allocate a device array. The `write` and `read_into` methods synchronously transfer contiguous host buffers. On CPU and CUDA, `Runtime(arch, debug=True)` enables checks of existing device assertions during development. [Execution domains and completion](cuda_execution_domains.en.md)

### Replacing prepared state and releasing results

Keep the object returned by `module.component(name)` and instantiate it for each
model. Instances own separate writable storage. A live dense group can share
compiled layout metadata with a matching schema and dimensions in the same
runtime. Replacing an address still requires preparing the affected bindings.
For cold inspection, `contract_sections("configuration", "host_resource_sets")`
copies the requested top-level keys that are present. Both inspected and loaded
components also expose `input_sources()` for input provenance.

When several helpers need different fields, pass them a single
`facts = component.contract_view()`. For example, `facts["target"]` and
`facts["compilation"]["input_sources"]` leave compiler entries undecoded.
Both inspected and loaded components and variant families support this
mapping. Top-level keys and keys under `compilation` are fixed. Iterating
those keys or testing membership does not decode values. Each view retains
the serialized snapshot and its own copies of the sections it reads.
Changes to those copies are visible within that view only. Use a separate
view for each independent reader and `component.contract` for a complete
mutable dictionary. A view can outlive the module and grants no access to
its device resources.

For repeated growth, keep one view per read-only consumer and per
artifact selection. Use separate views for inspection and for the loaded
component. For example, if the component publishes input sources and a
named checkpoint set, resolve their declarations once.

```python
facts = component.contract_view()
sources = facts["compilation"]["input_sources"]
names = tuple(facts["host_resource_sets"]["snapshot"])
```

Pass these facts to the helpers that bind each new model. Read current
values and extents from that model and validate its configuration each
time. Select fresh facts when the selected component changes. The view
keeps every section it decodes, so release it after extracting a small
selection if that is all you need. Repeated calls to `input_sources()`
give independent copies. Use that method when artifact order matters
during inspection, since inspection views sort keys.

For a synchronous Host checkpoint, use the published selection directly.

```python
names = component.contract_view()["host_resource_sets"]["snapshot"]
saved = current.read_resources(names)
# Later, after retiring the destination's prepared bindings:
same_layout.initialize(saved)
```

The example assumes a declared `snapshot` set and identical application
layouts. Each initialized, owned dense array may appear once, including
aliases. The result maps the supplied names to independent packed bytes in
selection order. It can outlive the instance. The application must ensure
compatible shapes and types before restoring bytes, and order writers
around the download. For growth, use the checked device copy below.

On standalone CUDA runtimes, eligible multi-array reads and initialization
uploads share a single wait for prior work. Small batches can combine
adjacent ranges of one allocation with at most 1 MiB of Host staging.
Older runtimes and strided members keep the individual transfers.
A failed upload can leave partial writes. Discard a failed candidate
before publishing it.

To grow state, initialize a candidate instance first. Choose the values to keep
according to the application’s rollback rules. In this example both instances
use the same loaded component and the ordinary ordered queue.

```python
from contextlib import closing

with candidate.prepare_copy_from(current, ["position", "velocity"]) as transfer:
    transfer.initialize()
    ticket = transfer.submit()
    if ticket is None:
        raise RuntimeError("State transfer was not submitted")
    with closing(ticket):
        ticket.wait()
```

Submit after the last source update. Publish the candidate after the copy
succeeds, then retire the old instance. If submission or completion fails,
keep the old owner and close the candidate. A device failure can still fault
the runtime. The transfer writes live data and provides no rollback. Closing
either owner retires the transfer. Existing prepared calls on the other
instance remain bound. With an independent execution domain, pass the same
`execution_domain` to both instances’ calls and the transfer.

After publication, a failure in `old.close()` is a cleanup failure. The old
instance can already have lost some of its storage. Stop further replacements,
keep the new owner and retain the old instance itself for cleanup. If the
runtime remains usable and the error is recoverable, retry `old.close()`.
Only clear the pending owner after success. An outer wrapper that marks
itself closed before cleanup may skip the unfinished work on a second call.
Do not reuse old aliases, resubmit a retired call or repeat the migration.
A completed transfer ticket alone does not prove successful retirement.

An ordinary close can wait for unrelated work even after a successful copy.
Separate runtime objects can narrow the scope of host transfers but do not
guarantee independent device teardown. If testing separate processes, give
each its own runtime and storage. Measure startup, memory, communication and
completion of both workloads, including cleanup.

For repeated snapshots, keep one prepared copy for each source and
destination pair while the selected fields and bindings stay fixed. Submit
each copy again after updating the source. On the ordinary queue, submit
the consumer before the next overwrite of its destination.
Wait for the ticket when you need to check completion. Keeping a ticket alone
does not preserve the bytes of a previous snapshot.

```python
from contextlib import ExitStack, closing

with ExitStack() as scope:
    copies = []
    for dst in (left, right):
        copy = scope.enter_context(dst.prepare_copy_from(current, ["position"]))
        copy.initialize()
        copies.append(copy)
    for _ in range(frame_count):
        advance.run()
        for copy, draw in zip(copies, (draw_left, draw_right)):
            with closing(copy.submit()) as ticket:
                ticket.wait()
            draw.run()
```

Here the two destinations have independent storage. All calls use the same
ordinary queue. Closing a copy after each frame can also wait for unrelated
domains. Scope the copies to the lifetime of the pair instead. Replacing one
destination requires rebinding only its copy and its own consumers. Replacing
the source requires two new copies. Closing the old source retires both old
copies. Check the new extents before rebinding. Each live copy retains both
owners and its recording. Host readback and owner retirement may still wait
more broadly.

If readers join or leave, the [SnapshotCopies example](../../examples/aot_sdk/snapshot_copies.py)
can manage the prepared calls for you. Put the example directory on the
consumer’s import path. The helper uses the existing runtime API and runs
in one host submission loop. In this example each frame supplies the updated
source and a mapping from live destinations to their prepared consumers.

```python
from snapshot_copies import SnapshotCopies

with SnapshotCopies(["position"]) as copies:
    for source, readers in frames:
        copies.bind(source, readers)
        for dst, draw in readers.items():
            with copies.submit(dst) as ticket:
                ticket.wait()
            draw.run()
```

Pass the complete set of current destinations on each update. Reordering it
keeps the same calls. New copies are prepared before old ones close, so allow
space for both during a change. If preparation fails and cleanup succeeds,
the previous set remains usable while its owners are valid. A cleanup failure
blocks further submissions. Retry `copies.close()` before dropping the helper.

The helper never closes your instances. Before explicitly retiring bindings
on an instance that you plan to reuse, remove it from the set or call
`copies.bind(source, ())` to clear the set. Rebind after reinitialization.
Closing an owner revokes its calls as usual. Use separate scopes for different
field selections. Copy only the fields a reader needs, and keep the full
publication for consumers that need rollback state. Preparing the set does
not submit any transfers or make several destination writes atomic.

For delayed reads, reserve a fixed set of independent destinations with
`SnapshotFrames` from the same example. Here both sources fit either
destination. Each draw reads its destination and writes separate output.
The second frame is consumed first.

```python
from snapshot_copies import SnapshotFrames

with SnapshotFrames(["position"], [left, right]) as frames:
    with frames.capture(source) as first:
        first.wait()
        delayed = first.share()
    with delayed, frames.capture(updated) as second:
        second.wait()
        draw[second.destination].run()
        draw[delayed.destination].run()
```

Each capture and each `share()` reserves a read of the same selected bytes
until that reader closes. Close every reader explicitly, including on discard.
Waiting checks the copy and leaves the reservation intact. Submit the last
read on the same ordinary queue before closing. This orders the next write
behind that read, even when the read is still running. Keep a reader until
the end of any host access. Raw aliases do not reserve storage. Do not write
through them, retire destinations or use another queue.

When the set is full, `capture` checks at most the oldest released copy and
returns `None` if no destination is ready. Check for this before entering a
context when availability is uncertain. `wait=True` can wait for a released
copy, never for another reader to give up a frame. Source changes can still
prepare and close calls with the usual costs. Only the copied prefix belongs
to the new frame. A larger tail may still contain older data. On submission
or completion failure stop publishing, release readers and close the scope.
Keep the instances alive for cleanup and discard suspect data. The example
does not roll back writes or choose which results to drop.

For a large state set, the application can check its publication once per
loaded component and use the published names directly. Suppose the set
contains the state to preserve and one demand counter that must keep its
fresh value. Resolve only that counter by its declared attribute path
(a sequence of path segments).

```python
def state_names(component, set_name, demand_path):
    names = list(component.contract_view()["host_resource_sets"][set_name])
    names.remove(component.resource_name(demand_path))
    return tuple(names)
```

Pass the result as the second argument to `candidate.prepare_copy_from`.
A missing counter must fail selection before submission. Reuse the selection
only for the same loaded component, source path and migration policy. Check
the publication again when any of them changes. Matching names alone cannot
establish compatibility across variants.

Select each initialized, owned, packed array only once, including aliases.
The dtype, element shape, rank and trailing extents must match. Only the first
extent can grow. The initialized tail and unselected arrays remain unchanged.
Use a stride-aware operation for interleaved members. Borrowed inputs belong
to their original owners and cannot be migrated through this copy.

Separate CUDA domains can read the same borrowed component Field when
the compiler proves read-only access and the plans have no explicit array
or acceleration structure arguments. Order writes with every live reader.
Closing a call retires its use. Host-only release keeps it until domain
retirement. Raw aliases remain the caller's responsibility. Host transfers
still wait for earlier work on the runtime.

On a standalone CUDA runtime with debugging off and independent domains
in use, a fresh instance can satisfy its first explicit
`candidate.initialize(zero=[...])` from the allocation's zero fill.
This requires untouched private, packed Dense members with a verified
flat layout. Only the named members count as initialized. A later reset
or a request that also supplies data still writes the requested values.

Close prepared calls to retire their uses. Closing a private Dense instance
can then wait for ordinary work and its own remaining users without waiting
for unrelated domains. Exposing storage through `resource()` or `borrow()`,
or leaving a use pending after `release()`, keeps the wider wait. Order raw
aliases yourself. Overlap depends on the workload and the device.

Pass `execution_domain=domain` to `module.prepare_workspace_pool` to put
all slots on one existing ordered domain. Reserve one execution instance per
slot and call `pool.initialize()` before leasing. If the domain declines a
submission, `lease.submit()` raises `WorkspaceBusyError`. Retry the same
lease or return it. Close the pool before closing its domain. Separate pools
may use different domains. Order any shared writable arguments explicitly.

For `module.prepare_workspace_pool(...)`, completion alone leaves a result
leased. Use `release()` after consumption or `discard()` to give up the result
without waiting. An available slot needs no ticket query. With no free slot,
`acquire()` checks at most one unclaimed discarded submission in queue order,
even after reverse discard. It raises `WorkspaceBusyError` if none is ready.
`acquire(wait=True)` can wait for discarded work. A result still held by a
consumer is never reassigned.

### Classic graphs and reverse mode in unified bitcode

Use `add_graph()` on a `Module(artifact_format="unified-bitcode-library")`.
`module.graph(name)` resolves each dispatch in the current module and supports
named bindings and prepared calls. Bind gradients for arrays in a nested pack
with `graph.argpack(..., gradients=...)`. Supply other gradients to
`graph.run(..., gradients=...)` or `graph.prepare(..., gradients=...)`.
Reverse kernels use explicit ndarray gradients and follow the JIT differentiation
rules. Unified storage layouts do not encode field adjoint mappings. Use a
supported native target format for reverse kernels that reference fields.

Re-export legacy unified entries with `needs_grad=True`, including primal-only
entries. The old signature omitted the mode, which cannot be inferred from a
user alias. New reverse entries require a matching Runtime. Older readers reject
them when resolving the kernel. Ordinary kernels without gradients retain their format.

### Binding values and images to a classic compute graph

A graph exported by `Module.add_graph()` accepts named matrix and vector values
in `graph.run()` and `graph.bind()`. For example, call
`graph.run({"r": ((0., -1.), (1., 0.)), "d": (2., 3.), "dst": dst})`.
Nested tuples and lists must match the exported shape. Use
`graph.value("r", rotation)` to encode a matrix ahead of time. Binding takes a
snapshot of the values. Bind again to change a transform.

Use a sampled image from the same runtime, such as an `image/sampled`
resource. A borrowed runtime can also bind an existing JIT texture through
`runtime.import_texture(texture)`. Updating pixels in place preserves the
binding. Keep the resources alive and order uploads before sampling on
the owning executor.

On CUDA, `Module.add_execution_plan()` accepts a fixed 2D `TextureCollection` in
`source_bindings`. Supply each distinct member's seed inputs in `resource_bindings`.
For mip chains use `pixels_0`, `pixels_1` and so on. The Runtime initializes
all levels and reconstructs the device table from ordered image references.
Repeated slots can share one image. Borrowed CUDA members also need every
level initialized before the collection is prepared.

On Vulkan, export a four-member 2D `TextureCollection` with
`caps=["spirv_has_sampled_image_array_non_uniform_indexing", "max_sampled_texture_collection_size=4"]`.
The graph records the rank and capacity. Port names `image_0` through
`image_3` specify the member order. Bind a new collection to change it.

```python
# images holds four sampled image resources from the same Vulkan runtime.
table = runtime.native_resource(
    "image", "collection",
    parameters={"dimensions": 2, "image_count": 4},
    bindings={f"image_{i}": image for i, image in enumerate(images)},
)
graph = module.graph("draw")
with graph.bind({"t": table, "dst": dst}).prepare() as draw:
    draw.run()
    runtime.wait()
```

### Vulkan buffer command sequences

`Module.add_execution_plan()` reconstructs `ti.graph.VulkanBufferCommandRecording`
as `vulkan_rhi/buffer_commands@1`. Discover its factory with
`runtime.native_operation_capabilities("vulkan_buffer_commands")`, which returns
`vulkan_inline` on supported Vulkan runtimes and no mode on CPU/CUDA.

The parameters contain `buffer_count` and a nonempty `commands` list. Bindings
are `buffer_0` through `buffer_{buffer_count-1}`. Commands preserve their original
order and use buffer indices:

- `fill_u32`: `destination`, `bytes`, `value` (a uint32 bit pattern), optional
  `destination_offset` in bytes.
- `copy`: `destination`, `source`, `bytes`, optional `destination_offset` and
  `source_offset` in bytes.
- `buffer_barrier`: `destination`, covering that buffer.
- `memory_barrier`: no operands. A sequence containing only memory barriers
  has zero buffer bindings.

Transfers require nonempty four-byte-aligned ranges within packed binding
windows. Preparation checks device identity, actual transfer usage and physical
copy overlap, including imported aliases. Different commands may intentionally
reuse storage; explicit barriers retain their sequence semantics. There is no
arbitrary command-count limit and no per-replay storage resolution or host
readback. Native command storage is host memory; `workspace_bytes == 0` reports
no private device scratch, not zero total runtime memory.

### cuSOLVERDn retained Cholesky recordings

The CUDA registry provides `cusolverdn/cholesky_plan` v1 resources and
`cusolverdn/cholesky` v1 operations. Configure the optional common adapter through
`runtime.configure_provider("cusolverdn", adapter_path=adapter, library_path=vendor)`.
Probe `cusolverdn_cholesky` before preparation; its composition capability is
`cuda_ordered`. CPU and Vulkan have no factory for this operation.

[External hardware providers](external_hardware_providers.en.md)
