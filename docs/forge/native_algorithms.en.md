# Native Algorithms

This document describes Forge public algorithm entry points that may use native
CPU, CUDA, or Vulkan implementations when the input contract is supported.
Unsupported `method="auto"` cases must fall back to a correct generic path;
unsupported explicit native methods should reject clearly.

For a module-oriented list of all Forge-only API symbols, see
[Forge API reference](forge_api_reference.en.md).

The core native algorithm family first shipped in Forge 0.4.0, with Graph
native replay and device-side checks following in 0.4.1 and 0.4.23. This page
covers the current source; check [version guidance](index.en.md#versions-and-installation)
before using it with an installed release. See the
[release notes](release_notes.en.md) for the introduction version of each
capability.

## Public Entry Points

| Entry point | Purpose |
| --- | --- |
| `ti.algorithms.sort(keys, values=None, ...)` | Stable Forge sort dispatcher. |
| `ti.algorithms.sort_by_key(keys, values, ...)` | Sort keys and permute payload values. |
| `ti.algorithms.prepare_sort(keys, values=None, ...)` | Prepare fixed dense bindings for repeated native stable sort (0.6.3). |
| `ti.algorithms.prepare_compact(values, flags, output, count)` | Prepare fixed-binding stable compaction with a device count (0.6.3). |
| `ti.algorithms.prepare_compact_columns(columns, flags, count)` | Compact `(values, output)` column pairs with one shared flag scan and device count (0.7.0). |
| `ti.algorithms.prepare_unique(values, output, count, ...)` / `prepare_unique_by_key(...)` | Prepare consecutive unique, sharing one prefix across key/payload outputs (0.6.3). |
| `ti.algorithms.parallel_sort(keys, values=None)` | Vanilla-compatible legacy sorter. |
| `ti.algorithms.PrefixSumExecutor(n).run(values)` | Prefix sum / scan. |
| `ti.algorithms.device_prefix(values, extent, ...)` | Compose fixed-capacity primitive inputs through a device-resident valid count. |
| `ti.algorithms.DevicePrefixSequence(capacity)` | Record a fixed-topology valid-prefix pipeline as one logical Graph native node. |
| `ti.algorithms.DevicePrefixWorkspace(max_items)` | Reuse staging and child primitive workspaces across a valid-prefix pipeline. |
| `ti.algorithms.DeviceWorklist(capacity, dtype, telemetry=..., transition_mode=..., unique_key_capacity=...)` | Own reusable front/back storage and staged, direct, or dense-key unique incremental transitions. |
| `ti.algorithms.device_worklist_append(...)` | Atomically append from Taichi scope without a host count readback. |
| `ti.algorithms.device_worklist_append_direct(...)` | Atomically append while publishing the bounded extent directly. |
| `ti.algorithms.device_worklist_append_unique_direct(...)` | Append once per dense integer key in the current transition without clearing the tag table. |
| `ti.algorithms.DeviceWorklistSequence(args)` | Record one worklist transition as a Graph native action. |
| `ti.algorithms.DeterministicScatterReducePlan(indices, num_groups)` | Reuse a fixed scatter topology with stable source-order floating-point reduction. |
| `ti.algorithms.experimental_compact(values, flags, output, count, ...)` | Filter values by flags and write compacted output. |
| `ti.algorithms.experimental_run_length_encode(keys, unique_keys, run_lengths, run_count, ...)` | Encode consecutive integer-key runs entirely on device. |
| `ti.algorithms.experimental_unique(values, output, count, ...)` | Select the first item from every consecutive equal run. |
| `ti.algorithms.experimental_unique_by_key(keys, values, unique_keys, unique_values, count, ...)` | Select the first payload from every consecutive key run. |
| `ti.algorithms.experimental_segmented_reduce(values, layout, output, ...)` | Reduce each reusable dense segment without a host round trip. |
| `ti.algorithms.experimental_segmented_scan(values, layout, output, ...)` | Inclusive/exclusive scan inside each reusable dense segment. |
| `ti.algorithms.experimental_reduce(values, output, op="sum", ...)` | Reduce values into `output[0]`. |
| `ti.algorithms.experimental_histogram(values, bins, ...)` | Histogram integer values into bins. |
| `ti.algorithms.experimental_transform(src, dst, scale=..., bias=..., ...)` | Elementwise affine transform and copy. |
| `ti.algorithms.experimental_gather(src, indices, dst, ...)` | Indexed read. |
| `ti.algorithms.experimental_scatter(src, indices, dst, ...)` | Indexed write. |
| `ti.algorithms.experimental_scatter_add(src, indices, dst, ...)` | Indexed add with backend atomics or staged reduction where supported. |
| `ti.algorithms.experimental_bucket_builder(keys, values, offsets, output, ...)` | Build grouped/bucketed value output. |
| `ti.algorithms.experimental_grouped_reduce(keys, values, output, ...)` | Reduce values by integer group key. |
| `ti.algorithms.count_if(flags, ...)` / `any_if()` / `all_if()` | Launch device-side numeric predicate checks from Python scope. |
| `ti.algorithms.nan_count(values, ...)` / `inf_count()` / `all_finite()` | Count NaN/Inf/non-finite values on the device. |
| `ti.algorithms.index_bounds_check(indices, lower=..., upper=...)` | Count out-of-range indices on the device. |
| `ti.algorithms.max_abs(values, ...)` / `max_abs_delta(values, reference, ...)` | Compute convergence/error metrics as device-side max-abs reductions. |

The `experimental_` prefix means the entry point is Forge public API but may
evolve more conservatively than long-standing vanilla APIs.

For CUDA ndarray/member grouped sum, `cuda_segmented`, `cuda_two_level`,
`segmented` and `two_level` currently select the same zero-plus-atomic
implementation as `cuda_device`. They do not provide deterministic bucket-order
summation. Forge binds that implementation directly without allocating unused
bucket offsets, reordered values or cursors. Vulkan's segmented strategy remains
a separate bucket-based implementation; strategy names do not imply identical
algorithms across backends.

## Prepared sort (0.6.3)

```python
plan = ti.algorithms.prepare_sort(keys, values)
plan.run()  # Sort current contents; update the same storage in place and repeat.
builder = ti.graph.GraphBuilder()
builder.append_native(plan.record())
graph = builder.compile()
graph.run({})
graph.close()
plan.close()
```

`PreparedSortPlan` supports CPU/CUDA/Vulkan compact, naturally aligned 1D scalar
ndarrays and qualified dense fields/views, with i32/u32/f32/i64/u64/f64 keys and
optional equally sized scalar/vector/matrix payloads. Key/payload ranges must not overlap.
Sorting is stable and ascending. All three backends accept `nan_policy="last"`;
CUDA additionally accepts the existing `"bitwise"` sortable-key order.

Preparation does not execute the sort, submit GPU work, synchronize, or allocate
scratch. It freezes storage descriptors and resource generations without copying
fields into ndarrays. GPU pipelines/workspace remain lazy and shared by the
Program. CPU reuses the AOT stable-sort core with lazy plan-owned scratch, retained
across runs and released on close. Floating-point key/payload sorting caches one
ordering key per record, included in the reported workspace. Reported bytes exclude
the transient merge buffer that `std::stable_sort` may allocate. Warm execution before timing;
GPU workspace growth may synchronize.
Mixed-width Vulkan field layouts can place u64 at a merely 4-byte-aligned offset;
such ranges are rejected, not silently copied. Use naturally aligned storage.

`record()` exposes a root-Graph native action, **not a capture-safe CUDA sort**.
The action reports runtime-ordered execution and may segment an enclosing Graph.
`report()` gives the stable physical plan identity and last native workspace size;
it is not a dedicated per-plan VRAM allocation or a performance claim. No new raw
sort/provider axis is exposed to CompileIQ.

Changing contents is allowed; replacing storage or changing structure requires
preparation again. Runtime reset or source retirement invalidates the plan.
`close()` is idempotent and invalidates its recordings without clearing shared
scratch or waiting for GPU completion. Pending native work retains storage through
the existing runtime completion mechanism. Do not close a plan before its Graph's
last submission; close the Graph first when retiring both objects.

For full-range GPU Sort and Compact, `record(persistent=True)` instead creates
an immutable recording snapshot with a private workspace, using the same native
operation implementation as AOT. CUDA embeds it in capture; Vulkan retains native
commands and can co-record them with neighboring kernels. Warm replay does not
rebuild the provider command or grow the Program arena. Preparation can allocate
scratch and create backend pipelines, so measure it separately from replay.
CPU and CUDA `nan_policy="bitwise"` are not admitted by this explicit option;
their existing ordinary execution remains available.
Debug execution and Vulkan kernel profiling require the ordinary route as well.
`plan.report()["persistent_recording_available"]` reports cold admission for the
option; `recording.workspace_bytes` reports its retained native scratch, not total
Graph memory. Scratch is retained while a Graph or caller owns the snapshot, or
until runtime retirement.

The snapshot retains its fixed ndarray/Field bindings, including view offsets.
Closing the source plan does not invalidate it. Keep storage contents mutable in
place; replacing storage requires a new snapshot. A Field tree's destruction or
runtime reset invalidates recorded execution. Several Graphs may retain one
snapshot on the existing ordered queue; closing one does not retire another's
workspace. This is not permission to use the same mutable workspace concurrently
on unrelated queues. AOT export consumes the same frozen definition and rebuilds
instance-owned workspace. Neither option adds an automatic derivative.

Prepared full-range/prefix sorting and compaction reject execution inside
`ti.ad.Tape()` or `ti.ad.FwdMode()` before writing outputs, matching their ordinary
primitive policy. Run these discrete operations before entering automatic AD;
downstream kernels can still use their normal gradients. Unique recordings retain
the enclosing Graph's existing primal-only checks.

### Device-count prefix sort

`prepare_sort(keys, values, count=count)` returns a `PreparedPrefixSortPlan`.
`count` is a scalar i32 ndarray of shape `(1,)`, or a `DeviceExtent` with capacity
equal to the key range. The same six scalar key/payload types and dense storage
layouts are supported. Only `[0, count)` is sorted, stably and ascending with
NaNs last; equal keys, both signed zeros, and NaNs retain their input order.
The entire tail and all key/payload bits are preserved. Prefix sort currently
accepts `nan_policy="last"` only.

Preparation allocates index and gather scratch and compiles kernels without
submitting the sort or reading count. The implementation performs parallel merge
passes over the device prefix; the number of recorded dispatches is bounded by
capacity. This avoids sorting a sentinel-filled capacity, but is not a claim of
lower end-to-end latency. Pipeline creation and Graph capture still need normal
warm-up before timing; workspace does not grow with count changes.

`builder.append_native(plan.record(), admission="auto")` integrates its dispatches
with neighboring kernels in the enclosing CUDA/Vulkan Graph. There is no nested
Graph submission, host count observation, or separate native-sort segment.
The JIT Graph tests qualify one backend submission for producer/sort/consumer.

Negative count, count above capacity, or a DeviceExtent overflow flag rejects all
key/payload writes. After execution `plan.status` is device i32 `[accepted_count,
error_flag]`; consumers may gate on it without readback. `plan.check_status()` is
an **explicit synchronizing observation** that raises on error. Counts never
silently clamp into a partial sort. Count storage must be disjoint from data.

Closing a prefix plan prevents new calls/recordings; existing Graph recordings
retain an immutable workspace generation until their own retirement. This differs
from the legacy full-range native plan described above. Retiring source storage or
resetting the runtime invalidates execution. Use independent plans for concurrent
workspaces. This extension does not qualify AOT export or automatic tuning.

## Prepared compact and consecutive unique (0.6.3)

These plans have the same `run()`, `record()`, `report()` and `close()` lifecycle
as prepared sort. CUDA/Vulkan bindings are compact, naturally aligned 1D dense
ndarrays or qualified fields/views. Compact accepts scalar/vector/matrix records
with i32/u32/f32/i64/u64/f64 lanes and matching input/output element types. Flags
are scalar i32; nonzero selects a record. Capacity is positive and at most INT_MAX.
Output capacity covers the input. Writable ranges cannot overlap any other bound
range; read-only inputs may overlap each other.

`count` is a nonempty i32 ndarray or scalar i32 field: the result remains on device
in `count[0]` or `count[None]`. Only `output[:count]` is defined. There is no implicit
host count readback. Inputs and flags may change in place between runs.

```python
plan = ti.algorithms.prepare_unique_by_key(
    keys, values, unique_keys, unique_values, count, size=None,
)
plan.run()
builder.append_native(plan.record())
```

Unique retains the first record of each **consecutive** equal-key run; it does not
sort. Keys must be scalar i32/u32/i64/u64. `size` is fixed at preparation, between
zero and capacity; `None` uses capacity. Payloads follow compact's record types.
Preparation compiles the head kernel and owns 4 bytes/item of private flags,
without executing mathematics or submitting/waiting for GPU work. The head kernel
initializes the entire scratch range before use. Key/payload compaction shares one
native prefix calculation; backend workspace remains lazy and Program-owned.

Unique expands into head dispatch + native compaction at **root Graph build time**.
This is not a nested Graph call or permission to put native compaction inside
structured while/if blocks. The head can use existing replay, while native compact
remains runtime-ordered: neither plan promises whole-operation CUDA capture.
Reports distinguish private flags from last-observed shared native workspace;
those bytes are not a per-plan exclusive VRAM measurement. These fixed algorithms
do not add raw provider/primitive axes to CompileIQ.

## Backend Selection

Most APIs accept `method="auto"`. The auto method chooses a native backend only
when the dtype, shape, layout, and backend capability are known to be supported.
Otherwise it preserves correctness through a generic or host fallback.

Common explicit method families include:

- `cpu_native`
- CUDA driver-only native methods
- deprecated CUDA CUB reference methods in reference-enabled developer builds
- Vulkan native methods where available
- `host_stable` or legacy fallback methods for sort-like operations

Explicit native methods are useful for testing or controlled deployments. They
should not be used as portability promises across all backends.

## CompileIQ boundary

Use the public whole-Graph workflow:
`definition = builder.freeze()`, then `definition.search_recipes(...)`.
It requires the maintained CompileIQ fork and evaluates complete recipes.
See [recipe integration](graph_recipe_integration.en.md) for installation,
evaluation, reports and restoration.

Ordinary primitives retain their `method="auto"` and explicit-method behavior.
There is no algorithm-level CompileIQ API or raw block/provider/segment-offset
search. A primitive can contribute to a complete recipe only when its Graph
provider supports the full semantic and resource contract.

## Machine-readable capability contract

Every current primitive family has an immutable descriptor. Forge 0.7.0 uses
schema v3 and adds `aot_routes`, separated by export entry point:

```python
contract = ti.algorithms.primitive_capability("experimental_reduce")
for operand in contract.operands:
    print(operand.name, operand.dtypes, operand.ranks, operand.layouts)
for route in contract.aot_routes:
    print(route.entry_point, route.forms, route.backends, route.constraints)

ti.init(arch=ti.vulkan)
active = ti.algorithms.resolve_primitive_capability("reduce")
for method in active.methods:
    print(method.method, method.program_available)
```

`primitive_capability(name)` and `primitive_capabilities()` are static and may
be called before `ti.init()`. They report role-specific operand dtype, rank,
layout, and storage constraints; backend methods; stability, determinism, and
atomic-order behavior; primal/forward/reverse/explicit-adjoint support; Graph,
AOT, workspace, and fallback contracts. Entry-point names such as
`experimental_reduce` are accepted as aliases for their family.

`aot_routes` distinguishes dedicated `Module.add_primitive`, `PrimitiveSequence`,
prepared-recording and materialized-Graph export paths.
`aot="selected_execution_plan_routes"` means the listed paths exist; it does not
qualify every method, backend or layout in that family. For example, unique
sequences cover CPU/CUDA/Vulkan while prepared recordings cover CUDA/Vulkan.
Single-key `PrimitiveSequence.sort()` / `sort_by_key()` also export scalar
ndarray keys with packed vector/matrix ndarray payloads. The raw-record sort
preserves payload bits and adds no helper kernel; full-range `prepare_sort()`
also exports scalar/vector/matrix payloads on all three backends.
Ordinary single-key sorting now uses the same prepared native record algorithm
for scalar Field keys with packed vector/matrix Field payloads. `auto` and the
matching explicit native method avoid host sorting, and cold/warm sequence
export reconstructs the same operation with module-root snapshots. Workspace
bindings are reused, replaced on rebinding and released on clear. Equal-key
order, NaN payloads and signed zeros are preserved. No new shader, runtime ABI
or component-count limit is introduced; descending, explicit host and strided
fallbacks keep their separate contracts.
Multi-key `PrimitiveSequence.sort_by_key()` has a separate route for disjoint,
equally sized packed scalar ndarrays and an optional scalar/tensor ndarray payload on all three
backends. CPU requires explicit `cpu_native`; GPU `auto` preserves the native
sort/gather/affine strategy. Fields, Struct payloads and strided layouts
are outside this route. See [AOT storage and export contracts](aot_sdk.en.md).
`PrimitiveSequence.scan()` exports in-place inclusive sums on one-dimensional
packed scalar storage on CPU/CUDA/Vulkan. It supports i32/u32/f32/i64/u64/f64,
subject to device dtype capabilities. Its `builtin/scan` recording owns reusable
scratch and uses the same algorithms as JIT; export and preparation do not run
the scan. The explicit description also accepts a fixed prefix and preserves
the tail. The separate CUDA `cuda_driver/retained_scan` route retains its
i32/u32 and caller-owned scratch contract. AOT scan does not synthesize an
adjoint; an application may export its explicit adjoint separately.
`PrimitiveSequence.reduce()` and explicit `builtin/reduce` descriptions cover
nonempty packed scalar sum/min/max on the same three backends and six types.
Input and output ranges must be disjoint; only the first output element is
written. Sequence export freezes the CPU partition strategy, and preparation
borrows the owner's existing thread pool and retains partial storage. Fewer
consumer workers do not change the frozen partition and merge order. CUDA and
Vulkan reuse their JIT algorithms and prepare scratch/bindings before replay;
floating results retain each backend's existing ordering contract, not a
cross-backend bitwise guarantee. Explicit descriptions may select a fixed input
prefix; their optional positive `cpu_max_threads` parameter freezes the CPU
strategy, otherwise it uses the consumer configuration. AOT does not generate
an adjoint. This extension requires matching
frontend/runtime private ABI 106 components.

Reduction export also accepts one-dimensional scalar `StructNdarray` members,
including `field(path, component=...)`, and flat dense scalar Fields with positive
uniform record strides on CPU/CUDA/Vulkan. Member arrays use a named or captured
typed parent; Fields use module-root snapshots and a scalar Field output.
Explicit `builtin/reduce` parameters select `strategy="strided_scalar"` for
member storage or `"scalar_field"` for the existing Field algorithm selection;
the omitted strategy retains packed arrays. Read/write separation is checked
for the accessed prefix, so distinct scalar members of the same parent can be
used as input/output. Only the first output is written; siblings and tails remain
unchanged. CPU shares the JIT strided core and frozen partition order; CUDA/Vulkan
reuse their native kernels and prepared scratch. Vulkan may retain its existing
aligned scalar-output staging. There is no full-array packing helper or extra
application shader in the TCM. This route requires paired private ABI123
components; it adds no automatic reduction adjoint.

Normally installed standalone and borrowed runtimes pass this scalar-member
route on Windows CPU/CUDA/Vulkan, including cold/warm export, prefixes, parent
Graphs, private snapshots, unchanged siblings, rejected aliases and in-flight
retirement. An explicit downstream energy-kernel backward pass and Vulkan
synchronization validation also pass.

Whole packed vector/matrix Fields also export nonempty, one-dimensional
sum/min/max into a matching tensor Field with scalar index shape. The explicit
`builtin/reduce` description uses `strategy="packed_field"` and the exact
`element_shape`; it can select a fixed input prefix and writes only the first
output record. CPU/CUDA/Vulkan preserve the existing per-component algorithm
and reuse one workspace across components. Vulkan retains distinct prepared
bindings and orders reuse of its shared parameters, partials and aligned output.
Component count has no artificial ceiling; shape arithmetic and actual device
address limits are checked. No packing kernel or application shader is added.
This route requires paired private ABI124 components. Module-root ownership,
parent Graphs and explicit downstream kernel gradients retain their contracts;
the native reduction gains no automatic adjoint. Vulkan f64 observation or
gradient kernels require their declared AOT target capabilities, including
`spirv_has_float64` and, where the generated storage code uses it,
`spirv_has_int64`.

Normally installed Windows CPU/CUDA/Vulkan runtimes pass standalone and borrowed
tensor consumers, including 2x3 f32 matrices, f64 vectors and 8x8 i32 matrices,
prefixes, parent Graphs, independent module states and in-flight retirement.
Explicit downstream gradients and Vulkan synchronization validation pass.
A 4099-record, 2x3 f32 case retains 0/20/32 bytes of CPU/CUDA/Vulkan workspace
across all six components and adds no application code payload. Module Field
storage, descriptor bindings and driver allocations are separate from workspace.

`PrimitiveSequence.transform()` and explicit `builtin/transform` v1 descriptions
cover nonempty, one-dimensional packed scalar affine transforms on CPU/CUDA/Vulkan
for i32/u32/i64/u64/f32/f64. Accessed ranges must be exactly identical or physically
disjoint; partial overlap is rejected during preparation. Explicit descriptions
may select a fixed prefix and preserve the output tail. CPU borrows the owner's
thread pool, and GPUs reuse the existing native code. No scratch or application
kernel payload is added to the TCM. Vulkan scalar slices need not start at a
descriptor-aligned offset: aligned enclosing views and shader offsets avoid copies.
Coefficients are immutable after preparation. Explicit `scale_bits` and `bias_bits`
use 16 hexadecimal digits encoding f64, as returned by
`taichi_forge_runtime.aot.Scalar("f64", value).resource(name)["bits"]`.
Floating negative zero and NaN/Inf are preserved; integer coefficients must be
integral and representable in the selected type. The consumer runtime must provide
`builtin/transform` v1. Strided/tensor/indexed-fused sequences remain outside this
route. AOT does not synthesize this native operation's adjoint; applications can
export an explicit adjoint.

`PrimitiveSequence.gather()` / `scatter()` and explicit `builtin/indexed_copy`
v1 descriptions support CPU/CUDA/Vulkan with one-dimensional packed scalar or
tensor payloads of i32/u32/f32/i64/u64/f64 and scalar i32 indices. Explicit
parameters are `size`, `src_items`, `dst_items`, `dtype`, `element_shape` (empty
for scalars), and `op="gather"` or `"scatter"`; all extents are nonempty.
`size` selects an index prefix, bounded by the sequential input/output side.
Bindings are `src`, `indices`, `dst`. Output accesses must be physically disjoint
from both reads; in-place and partial overlap are rejected during preparation.
Indices may change between replays. Gather supports repeated indices and zeros
invalid positions; scatter ignores invalid positions and preserves untouched
targets. Valid scatter targets must be unique. CPU checks uniqueness before each
write using owner-retained storage; GPU paths preserve the caller's unique-target
contract without host readback. `workspace_bytes` reports retained CPU validation
storage; gather and GPU copies need no scratch. Raw payload bits, including NaNs
and signed zero, are copied without arithmetic. Vulkan uses aligned enclosing
views for source, destination and index offsets. Pure native plans carry no
application kernel code. The consumer must provide `builtin/indexed_copy` v1.
Strided member sequences and fused strategies are not covered by this route;
automatic adjoint generation is not added. Explicit adjoints can be composed
with exported kernels.

**Explicit input-order f64 accumulation**

Select `method="ordered"` on CPU, CUDA or Vulkan. The first two lines show
ordinary calls. The sequence can run directly with `seq.run()` or enter a graph
as shown below. Each invocation reads the current keys and values.

```python
ti.algorithms.experimental_scatter_add(values, keys, dst, method="ordered")
ti.algorithms.experimental_grouped_reduce(keys, values, sums, method="ordered")

seq = ti.algorithms.primitive_sequence()
seq.scatter_add(values, keys, dst, method="ordered")
seq.grouped_reduce(keys, values, sums, method="ordered")
builder = ti.graph.GraphBuilder()
builder.append_native(seq)
```

Use contiguous 1D scalar ndarrays with equally long i32 keys and f64 values.
Each f64 output must be physically disjoint from its inputs. Target and input
counts may differ. Both operations skip negative keys and keys outside their
own target range. Scatter adds each contribution to the current destination
and leaves untouched targets unchanged. Grouped reduction supports sum only
and clears all groups on every invocation. Both retain duplicate contributions.
Use positive ndarray dimensions. Each full shape fixes the active range.
A deployed plan accepts exact shapes, including matching views into larger
buffers. Values outside a view are preserved. The native grouped plan keeps
its existing empty-input behavior.

One device thread performs the f64 additions in input order without atomics
or partial storage. Each addition can round. This route suits small batches
where order matters or floating atomic addition is unavailable. Large-batch
throughput is unmeasured. Fields, other value types, automatic differentiation
and variable prefixes are unsupported here. Existing auto, atomic and bucket
strategies and previously exported plans are unchanged.

The [example](../../python/taichi_forge/examples/graph/ordered_sum.py) names
arrays with `source_bindings` and consumes both results on device. For Vulkan
use `ti.aot.Module(caps=["spirv_has_int64", "spirv_has_float64"])` and a consumer
with both capabilities. Run
`python -m taichi_forge.examples.graph.ordered_sum --arch vulkan --archive ordered.tcm`
then pass `vulkan ordered.tcm` to the [standalone script](../../tests/python/aot/algorithms/aot_ordered_sum_probe.py).
Export separate archives for CPU and CUDA.

**Native scatter accumulation**

`PrimitiveSequence.scatter_add()` and explicit `builtin/scatter_add` v1
descriptions support CPU/CUDA/Vulkan packed scalar i32/u32/f32/i64/u64/f64
arrays and scalar i32 indices. Vulkan scatter-add and grouped sum use native
f32 atomic add when available and otherwise use 32-bit integer compare-and-swap
on the storage buffer. The 64-bit types still require matching atomic support.
Parameters are nonempty `size`, `dst_items`, `dtype`, and
optional positive `cpu_max_threads`; bindings are `src`, `indices`, `dst`.
The input/index prefix and destination prefix may be shorter than their arrays.
Duplicate targets accumulate into the existing destination; negative/out-of-range
indices are ignored and untouched tails are preserved. Output accesses must be
physically disjoint from both reads. Indices may change between replays.
Sequence export freezes the producer CPU thread configuration; explicit plans
without `cpu_max_threads` use the consumer's configuration. Prepared CPU operations
retain private partial storage, cleared once per replay, and reuse the runtime
thread pool. The optional parallel-workspace budget selects a serial path for
larger destinations rather than limiting input capacity. `workspace_bytes`
reports retained partials; CUDA/Vulkan require no scratch. Integer addition wraps
at the selected bit width; floating-point order depends on backend/partitioning
and GPU duplicate-target ordering is not deterministic. Preparation neither runs
the operation nor mutates the destination. Pure native plans contain no
application kernel code and require `builtin/scatter_add` v1 in the consumer.
Strided/fused/two-level sequences are not covered by this route. AOT does not
synthesize its adjoint; exported kernels can provide an explicit adjoint.

Packed vector/matrix Fields also export with matching element shapes and
contiguous scalar i32 Field or ndarray indices. The explicit description uses
`strategy="packed_field"` and `element_shape`, with the same prefix, existing-value
accumulation, mutable-index and disjoint-access rules. Field storage belongs to
the module; public ndarray indices remain bound inputs. CPU shares the JIT packed
core, freezes record partitions and retains its partials; CUDA preserves
per-component launches and Vulkan its single packed dispatch. No packing helper
or application shader is added, and component count has no artificial limit.
Shape overflow and actual device/ABI limits are checked. This route requires
paired private ABI125 components and adds no automatic native adjoint.

Windows CPU/CUDA/Vulkan standalone and borrowed consumers pass after normal
installation, covering 2×3 f32 matrices, f64 vectors, 8×8 i32 matrices, changed
indices, repeated accumulation, prefixes, parent Graphs and module retirement.
Explicit downstream gradients and Vulkan synchronization validation also pass.
A 4099-record, 2×3 f32 case adds no application code payload or native workspace;
its 120,940-byte module-root snapshot and driver allocations are separate costs.

Use `Module.add_execution_plan()` with source bindings to export fixed
`GraphBuilder.segmented_reduce()`, `segmented_scan()` and `keyed_reduce()`
actions for the target backend. The plan retains immutable segment offsets.
Key values remain runtime data. CUDA segmented i32/u32 sums can also retain
selected warp, block or partial/finalize kernels. The last route owns tile
and final offsets and private partials. Export requires no device topology
readback. These actions do not support automatic differentiation.

`PrimitiveSequence.segmented_reduce()` exports CPU/CUDA/Vulkan scalar
i32/u32/f32/i64/u64/f64 operations with host-published immutable layouts.
Plain ndarray `auto`/`grouped` preserves native grouped execution and its full
capacity, including ignored padding, to retain CPU partition order. Its immutable
ID table is reconstructed once and shared where identical; it adds no helper
kernel code. Explicit `serial` and dense Field `auto` export their actual serial
helper and only the offsets table, preserving Field index offsets and empty
segments. Field export requires `snapshot_state=True`. Vulkan serial helpers
using 64-bit types require the corresponding `Module(caps=[...])` declarations
(`spirv_has_int64` or `spirv_has_float64`); grouped atomics require the consumer's
type capability. Preparation does not execute the operation. Device-published
layouts are not reconstructed by this route. Exported kernels can provide
explicit adjoints; AOT does not generate automatic adjoints or add forward AD.

The native `PrimitiveSequence.grouped_reduce()` route and explicit `builtin/grouped_reduce` v1
descriptions support packed scalar sums on CPU/CUDA/Vulkan: i32 keys and
i32/u32/f32/i64/u64/f64 values/outputs. Parameters are `size`, nonzero
`num_groups`, `dtype`, and optional positive `cpu_max_threads`; bindings are
`keys`, `values`, and `output`. Each replay overwrites the output groups, including
zeroing them for empty input. Negative/out-of-range keys are ignored, tails outside
the declared prefixes are preserved, and keys may change between replays. Both
read ranges must be physically disjoint from the output. Preparation does not run
the sum. CPU preserves producer partition settings, borrows the executor pool and
retains partial storage. GPU uses atomic sums with the same Vulkan capabilities
as scatter-add. Integer addition wraps at the type width;
GPU floating-point ordering is not deterministic. CUDA ndarray segmented/two-level
aliases retain their actual atomic implementation. Vulkan bucket strategies, CUDA
segmented dense-field fallbacks, and tensor/strided/fused sequences are outside
this export route; export does not silently substitute another strategy. Pure
native packages need no application shader code and require `builtin/grouped_reduce`
v1 in the consumer. Exported kernels can provide an explicit adjoint; AOT does not
synthesize it automatically.

Packed vector/matrix Field values and outputs have a separate
`PrimitiveSequence.grouped_reduce()` route for `sum`, `auto` or the matching
`cpu_native`/`cuda_device`/`vulkan_native` method, and contiguous scalar i32 Field
or ndarray keys. It preserves the selected zero-fill followed by packed
scatter-add, using existing `fill32` and `builtin/scatter_add` operations.
Each replay clears all output groups, including empty groups and the all-invalid
key case. Both tensor shapes must match; storage must be one-dimensional,
nonempty and packed. Cold export does not execute the stages; warm export
validates both cached stages. Module roots, parent Graphs and completion lifetime
use the existing owner. No helper kernel, separate executor, format revision or
artificial component limit is added. Consumers use the paired ABI125 components
required by tensor scatter-add. The explicit `builtin/grouped_reduce` description
retains its scalar contract; this sequence route adds no automatic native adjoint.

Windows CPU/CUDA/Vulkan normal installations pass standalone and borrowed
consumption for 2×3 f32, vector f64 and 8×8 i32 Fields. Checks include repeated
overwrite, all-invalid keys followed by valid keys, unchanged inputs, parent
Graphs, explicit downstream gradients and retirement. Vulkan synchronization
validation passes. This frontend extension reuses the existing ABI125 runtime
wheel; it adds no native library or application shader.

Explicit `builtin/bucket_builder` v1 descriptions support one-dimensional packed
scalar or tensor payloads on CPU/CUDA/Vulkan: i32/u32/f32/i64/u64/f64. Parameters
are `size`, nonzero `num_bins`, `dtype`, `element_shape` (`[]` for scalars), and
optional `cpu_max_threads` and `vulkan_policy`. Bindings are `keys`, `values`,
`offsets`, and `output`; keys and offsets use i32. Replay ignores invalid keys,
overwrites `num_bins + 1` offsets and only the valid output prefix, preserving
the tail and payload bits. CPU preserves input order within buckets; GPU bucket
order is unspecified. Empty input only clears offsets. Actual read/write ranges
and the two write ranges must be disjoint. Offset packed views are supported.

Prepared owners retain the count/cursor/scan/partial storage their backend uses;
CPU shares the runtime thread pool. Preparation leaves arrays unchanged and
`workspace_bytes` reports scratch. Vulkan preferences `private_enabled`,
`private_min_items`, `private_max_bins`, and `private_max_bytes` default to true,
65536, 1024, and 4194304. Preparation freezes them; consumer environment variables
do not change the description. Exceeding private scratch preferences or device/
shared-array capacity can select direct counting. These are algorithm choices,
not input limits; i32 item counts, backend parameter widths and address ranges
still apply. Pure-native archives contain no application shaders and require the
v1 operation in the runtime.

`PrimitiveSequence.bucket_builder()` exports the same operation through
`Module.add_execution_plan()` for packed scalar/tensor ndarrays and packed scalar
dense Fields, using named source bindings or a module snapshot. Cold export does
not execute the sequence or allocate its JIT cursor. Already-run sequences must
retain a matching native strategy; `auto` and native/two-level aliases select the
current backend. CPU thread count and Vulkan preferences are frozen at export.
Strided/Struct member compositions, tensor Fields, fused sequences and automatic
bucket adjoints remain outside this route. Downstream differentiable kernels and
their exported adjoints can consume bucket output normally.

`PrimitiveSequence.histogram()` and explicit `builtin/histogram` v1 descriptions
support CPU/CUDA/Vulkan packed scalar i32/u32 IDs and i32/i64 counters. Parameters
are `size`, nonzero `num_bins`, `value_dtype`, `counter_dtype`, and optional
`cpu_max_threads` and `vulkan_policy`; bindings are `values` and `bins`. The fixed
prefix may be shorter than its array. Each replay overwrites the selected bins,
ignores negative/out-of-range IDs and preserves the output tail. Empty input
clears the bin prefix. Read/write access ranges must be physically disjoint;
an empty read permits aliasing. Counts wrap at the counter type's bit width.
Vulkan i64 counters require enabled int64 and int64 atomic capabilities. GPU
counts use their uint32 ABI; CPU does not inherit that backend limit.

Sequence export records the producer CPU thread configuration and, on Vulkan,
the export-time `TI_VULKAN_HISTOGRAM_PRIVATE_MIN_N`,
`TI_VULKAN_HISTOGRAM_PRIVATE_MAX_BINS`, and
`TI_VULKAN_HISTOGRAM_SINGLE_SHARED_MAX_N` preferences. AOT reconstructs the
semantic operation; it does not serialize previously materialized JIT commands.
Explicit `vulkan_policy` uses fields `private_min_n`, `private_max_bins`, and
`single_shared_max_n`, defaulting to 65536, 512, and 4096. Zero removes the
corresponding private-selection threshold or disables the single-shared strategy;
these preferences are not input-capacity limits. Preparation fixes the strategy;
consumer environment changes and replay do not reselect it. Oversized private
scratch may select the direct algorithm where its device address/descriptor
contract fits. CPU owners retain partials and share the runtime thread pool;
Vulkan owners retain any selected partials, while CUDA requires no scratch.
`workspace_bytes` reports this storage. Preparation leaves input/output unchanged.
Pure-native archives contain no application kernel code and require the matching
operation in the installed runtime. Strided/staged/fused and CUB histogram
sequences are outside this route. Discrete histogram IDs/counts have no automatic
derivative; surrounding differentiable operations retain their own contracts.

Device checks and metrics export through `PrimitiveSequence`, selected
`DeviceCheckResult` / `DeviceMetricResult` Graph nodes, or explicit
`builtin/check_count` / `builtin/metric_reduce` v1 descriptions. The three backends
accept packed scalar ndarrays and proven packed dense fields. Checks support
i32/u32/i64/u64/f32/f64. Metrics support f32/f64 on all three backends.
Vulkan f64 requires shaderFloat64.
`max_abs_delta` requires a matching rhs; NaN, including Inf-Inf, produces +Inf.
Explicit descriptions support fixed prefixes and empty input, write only the
first output scalar, and require disjoint read/output spans. Frontend sequences
retain their nonempty-input requirement. Strided/fused/CUB routes are not covered.

Check output remains an i32 **count**: `all_if` counts zeros and `all_finite`
counts nonfinite values. Export neither converts it to Boolean nor reads it on
the host. Negative results signal count overflow; exact host reads raise while
zero/nonzero truth remains valid. Bounds retain their signed i32 ABI. Workspace
scalars can be reconstructed privately or named through `source_bindings`;
subsequent native operations and kernels consume them directly on device. CPU
owners retain partials and share the runtime thread pool; GPU paths need no
scratch. Vulkan grouping preferences freeze at export. Preparation does not
execute diagnostics, and pure-native archives reuse runtime code. The installed
runtime must supply the matching v1 operations. Automatic AD support is unchanged.

`PrimitiveSequence.run_length_encode()` exports consecutive i32/u32/i64/u64
keys on CPU/CUDA/Vulkan. A fixed input prefix produces unique keys, i32 run
lengths and an i32 count; unused output tails are preserved. Export reuses the
existing head/start and length helpers, with one native prefix shared by both
compaction columns. Helper specializations are deduplicated across entries and
prefix sizes in one module. Empty prefixes only reset the first count element.
The integer count/position ABI still applies; discrete keys have no automatic
derivative. The ordinary JIT host path remains unchanged.
`aot="no_native_export_route"` and an empty
tuple indicate no listed dedicated native export path for that family. Ordinary
compiled DSL kernels follow the generic AOT contract, which does not establish
support for a host native method. Queries neither load vendor libraries nor
initialize devices. Export still checks strategy, storage, version and dependencies;
see the [AOT execution and resource contract](aot_sdk.en.md).

`resolve_primitive_capability(name)` requires an active Program. It filters
methods to the current CPU/CUDA/Vulkan backend and evaluates the same
side-effect-free provider probes used by dispatch. A true
`program_available` value means that the Program contains the provider. It is
not a promise that an arbitrary dtype/layout request is valid; method entries
remain `input_dependent=True`, and the public operation performs the final
request validation before writing.

The catalog is also the source of truth for public `method=` validation and
native AD policy. This prevents a documented method or adjoint capability from
drifting away from dispatch behavior.

### Automatic differentiation

- Under `ti.ad.Tape()`, `method="auto"` selects a native primal only when the
  concrete input also has a complete registered backward. Otherwise it uses
  the declared kernel fallback; an unsupported explicit native method rejects
  before writing.
- A successful `@ti.ad.grad_replaced` call records its custom backward once.
  Native operations inside it run their forward pass. The same applies inside
  `@ti.ad.no_grad`, which supplies an empty backward.
- Tape records each differentiable gather, scatter or scatter-add with its own
  device-side i32 index map (four bytes per index), including the f32 kernel
  fallback. You may refill the index buffer after the call. Ordinary calls and
  calls inside a custom derivative scope skip this copy. This exception covers
  the indices only. Use separate destinations for overlapping assignments in
  one Tape, or use scatter-add for accumulation.
- A native gather's backward selects scatter-add by the gradient dtype and the
  active backend. If native f32 scatter-add is unavailable, its device kernel
  still accumulates duplicate indices. An explicitly requested native
  scatter-add still requires the native provider.
- A native affine transform that overwrites its destination consumes the
  destination gradient in backward. An in-place transform scales that gradient.
- Under `ti.ad.FwdMode()`, transform, reduce-sum, gather, scatter, and
  scatter-add use their differentiable helper-kernel fallback. Their JVPs are
  regression-tested on CPU, CUDA, and Vulkan. Explicit native methods reject
  because native forward launchers are not implemented.
- Scan, grouped-reduce, segmented scan, and segmented reduce currently reject
  `FwdMode` before writing. Segmented-reduce reverse AD is limited to the
  grouped ndarray sum path; serial/dense-field mode rejects.
- Sort, compact, RLE/Unique, histogram, bucket-builder, device checks, and
  device metrics are declared non-differentiable and reject automatic AD
  contexts before writing. Run such preprocessing or diagnostics outside
  Tape/FwdMode.

These rules describe automatic AD only. AOT export does not synthesize derivatives
for native operations. Supported execution plans can compose explicit adjoints
and exported `kernel.grad` entries under their respective gradient contracts.

### CUDA runtime portability

The standard CUDA primitive providers in current source use the dynamically
loaded CUDA Driver API and Forge-owned kernels. Standard runtime wheels contain
no CUB or CUDART dependency, users do not install a local CUDA Toolkit, and the
project publishes one runtime wheel per operating system rather than one wheel
per CUDA version. `method="auto"` never selects a Toolkit-reference provider.

The explicit `cuda_cub` / `cuda_cub_*` methods are deprecated development
references. They are compiled only by the separate reference workflow, warn
when called, and are absent from standard runtime wheels. Runtime wheels already
published with 0.5.0's bundled-CUDART layout remain loadable for compatibility;
they are not evidence for the new driver-only dependency class.

Driver-only removes the CUDA Runtime library dependency but does not by itself
prove a lower minimum NVIDIA driver. PTX acceptance and every claimed driver
floor still require execution on the target driver. See
[Building wheels](build_wheels.en.md) for the current build boundary and
[Linux revalidation](linux_revalidation.en.md) for platform setup.

### Performance guidance

Measure a complete primitive pipeline with the actual capacity, active count,
key distribution and payload layout. Compare equivalent synchronization boundaries.
Warm up separately, reuse workspaces, and report host submission, device work and
retained memory. Native execution and Graph recording can have different fixed
costs; neither guarantees a speedup at every scale.

## Data Contracts

- Dense 1D `ti.ndarray` inputs are the primary native algorithm ABI.
- Dense field/SNode paths are supported only where the implementation can prove
  a compatible dense layout or provide a safe staging path.
- `StructNdarray` can be used as opaque payload for order/copy-style
  primitives. Scalar and packed tensor member views are supported by selected
  numeric primitives.
- Sparse, non-contiguous, or complex SNode topologies should not be assumed to
  use native paths.
- Plain `experimental_scatter()` requires unique in-range destination indices.
  CPU native scatter validates this before writing and rejects duplicates;
  use `experimental_scatter_add()` when duplicate targets are intended.
- Floating-point duplicate-target scatter-add can differ by backend atomic
  order. Use it only where that numerical contract is acceptable.

## Device-resident valid-prefix pipelines

`DevicePrefix` lets fixed-capacity primitives share one device-written
`DeviceExtent` without observing the count on the host:

```python
workspace = ti.algorithms.DevicePrefixWorkspace(capacity)
prefix = ti.algorithms.device_prefix(values, extent, workspace=workspace)
active = prefix.compact(flags, compacted, compacted_extent)
active.sort()
active.scan(scanned)
```

The wrapper currently composes stable compact, scan, reduce, stable sort,
consecutive unique/RLE, grouped sum, and bucket building. It supports scalar
1D `i32/u32/i64/u64/f32/f64` storage, subject to each primitive's narrower
contract. Result storage keeps its fixed physical capacity. Only the prefix
below the paired extent is defined; preparing a provider may overwrite the
inactive suffix with a neutral value or sentinel.

This is a composition layer, not a second algorithm provider. It reuses the
normal `method="auto"` selection and a `DevicePrefixWorkspace`, so no count
readback, per-count allocation, or Graph rebuild is needed between operations.
The underlying fixed-capacity provider may still process capacity-sized
scratch. A workspace may be reused serially but not by concurrent submissions.

For Graph execution, `DevicePrefixSequence` records the same prefix operations
over symbolic ndarray arguments and is appended through
`GraphBuilder.append_native()`. This gives one user ticket without host count
observation. Provider selection, workspace topology, and operation routing are
fixed at materialization; replay does not repeat the operation-kind branch.
The current core Prefix providers do not yet expose an enclosing-backend Graph
command recipe. They are therefore a segmented native diagnostic route:
`admission="auto"` rejects them, while explicit admission reports their loose
helper and queue topology instead of presenting the node as backend-recorded.
This does not fuse provider kernels. When a compact result
feeds Vulkan bounded dispatch, create `output_extent.dispatch_state(block_dim)`
and pass it to both compact and `dispatch_bounded()`: the compact scatter then
publishes the indirect packet with its count, removing one preparation
dispatch. CPU/CUDA do not consume this packet; CUDA independently uses its
exact logical range and may select 12.4+ adaptive physical control.

## Device-resident worklists

`DeviceWorklist` adds lifecycle and optional accounting to the valid-prefix
primitives. It owns two fixed-capacity scalar ndarrays, two `DeviceExtent`
objects, reusable primitive workspace, and either the full counter set or a
lean mandatory state. A custom producer appends into the back storage and
publishes it without observing the count on the host:

```python
worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)

@ti.kernel
def produce(values: ti.types.ndarray(dtype=ti.i32, ndim=1),
            extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
            generated: ti.types.ndarray(dtype=ti.i32, ndim=0),
            overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
            limit: ti.i32, requested: ti.i32):
    for i in range(requested):
        ti.algorithms.device_worklist_append(
            values, extent_state, generated, overflow, limit, i
        )

worklist.prepare_next()
produce(*worklist.append_arguments(), requested)
worklist.commit_next()
```

`telemetry=False` omits accepted/rejected/conflict/winner arrays, bindings, and
device writes. Staged transitions retain generated/overflow/generation in 12
bytes. `transition_mode="direct"` further reduces mandatory state to
overflow/generation (8 bytes) and uses `device_worklist_append_direct()` to
publish extent during slot reservation; it is restricted to atomic append,
requires `telemetry=False`, and must not be followed by `finalize_next()`.

For a bounded dense key domain, setting `unique_key_capacity` on a direct
worklist adds one persistent i32 generation tag per key and one scalar epoch.
The producer calls `device_worklist_append_unique_direct()` while visiting the
current active prefix. The tag elects one append for every emitted key without
clearing the tag table, so a producer can generate cells and overlapping halo
neighbors directly into the next frontier. Invalid keys, capacity overflow,
and epoch exhaustion set sticky overflow and make later stages fail closed.
The primitive never scans the dense domain: end-to-end work scales with the
active domain only when the application also removes full-domain copy/select
and initializes retired/default state in its producer or consumer.

When a workload already has a globally ordered boundary/record kernel, that
kernel may call `device_worklist_recycle_direct()` with
`worklist.recycle_arguments()`, then the host calls
`commit_recycled_next()`. This recycles the consumed front and advances the
generation without a separate next-level prepare dispatch. It must run exactly
once after the previous producer and old-front reads have completed; it is not
a substitute for a cross-block barrier inside a producer.
Unique worklists use the separate
`device_worklist_recycle_unique_direct()` / `unique_recycle_arguments()` pair.
That boundary advances both generation and the unique epoch; using the ordinary
recycle ABI is rejected because stale generation tags could otherwise suppress
valid appends. Generation or epoch exhaustion sets sticky overflow instead of
wrapping.

The overflow-free path performs one atomic slot reservation per item. Atomic
append order is unspecified. One producer owns a transition; independent
Graph submissions must be ordered before they write the same worklist. An
overflow clamps the published count to capacity and remains visible in both
the `DeviceExtent` and worklist counters. A forged or mismatched Graph capacity
binding fails closed before writing values. `select(flags)` preserves source
order. `resolve_conflicts(keys, priorities=...,
policy="min_priority", strategy="auto", key_capacity=...,
output_shape="compact_winner_list")` separates the
conflict algorithm from the sort provider. A compact bounded integer domain can
use deterministic `dense_atomic` arbitration; otherwise `radix_grouped` uses
the backend native stable-sort provider. Equal priority is resolved by ordinal
and then source index in both strategies. Dense arbitration rejects
out-of-domain keys with overflow, while radix winner reduction scans each
sorted key run. A distribution dominated by one or a few very long radix runs
has lower parallelism and should be benchmarked separately. Compare strategies with identical inputs and include workspace costs.
When only per-key ownership is consumed, request
`output_shape="dense_winner_table"` with `dense_atomic` and
`telemetry=False`. The result is a `key_capacity`-sized source-index table with
`0x7fffffff` for empty keys; no compact extent, winner list, scan, or compact
materialization is produced.

Fixed-domain producers can call `resolve_conflicts_from_mask()` with dense key
and active-flag arrays. It preserves original source indices while eliminating
stable candidate compaction and attribute gathering. If no explicit ordinal is
needed, source index is the deterministic tie break and the ordinal pass and
buffer are omitted. This telemetry-free winner-table route is explicit: users
should retain a fused direct-claim kernel when its workload-specific physical
plan is cheaper.

For priority/claim arbitration without custom ordinals, CPU and CUDA pack the
signed priority order and source-index tie break into one u64 atomic-min pass.
Vulkan retains the portable 32-bit multi-pass route. The returned
`arbitration_route` exposes that choice. Packing removes one dispatch but costs
four additional workspace bytes per key, so it does not change the guidance to
benchmark against a workload-specific fused claim.

For Graph replay, create symbolic arguments with `worklist.graph_args(name)`.
Append separate `DeviceWorklistSequence(args).prepare_next()` and
`.finalize_next()` nodes around a staged user producer. A direct transition
normally records only `prepare_next()` plus the direct producer. A host-driven
level loop may instead use the ordered boundary-kernel recycle contract above;
that low-level path is not a `DeviceWorklistSequence` action. A sequence can also
record `select()`, compact-list conflict resolution, or
`resolve_conflict_winner_table()`. Transition helpers are backend-recordable;
provider pipelines without an integrated action remain explicit segmented
routes. Graph-owned staging is allocated before submission;
steady-state replay neither allocates nor reads the count on the host. First
execution may still compile kernels and prepare native provider workspace.
The strategy, provider, and workspace topology are fixed at materialization.
An incremental multi-stage Graph can use `args.transition_arguments(step)` and
record `DeviceWorklistSequence(args).prepare(target="next"|"current")` before
each bounded producer. Consecutive steps alternate the two stable buffers; one
epoch table deduplicates each transition independently, and overflow propagates
to the following stage. After synchronous completion, or after waiting on an
asynchronous ticket, `commit_direct_transitions(steps)` updates only Python-side
front ownership. One worklist remains one completion-ordered workspace lane;
concurrent submissions require independent worklists.
When the worklist is permanently owned by one Graph, call
`worklist.fixed_graph_args(builder, name)` instead. It binds the front/back,
extent, counter, and unique-tag resources privately, so only unrelated user
resources remain in the public replay ABI. The binding is qualified by runtime
generation and the current front parity. Even-transition Graphs retain their
parity; an odd-transition pipeline needs the Graph compiled for the other
parity before its next replay. Wrong-parity replay fails before submission.
Provider-fixed worklists require `workspace_lanes=1`, and asynchronous reuse is
runtime-ordered (with a completion fence when the backend exposes pending work);
use an independent worklist and Graph for real concurrency.
This ownership form does not remove submission-time resource retention and is
not an automatic throughput promise.
On Vulkan, an adjacent recordable prepare and bounded consumer share one
backend Graph region: prepare resets the target and publishes the source
indirect packet in one dispatch. The pair therefore has two physical
dispatches and no loose packet helper.
With full telemetry, `args.observe()` adds all counters to completion-attached
ticket observation, while
`args.decode_observation()` materializes `DeviceWorklistStatistics` after
completion. Lean arguments reject this observation request instead of
materializing hidden telemetry. `execution_report()` is an explicit
synchronized boundary that can
join these counters with a `dispatch_bounded()` snapshot.

On Vulkan, an adjacent recorded `finalize_next()` and
`dispatch_bounded()` now automatically share a Graph-owned indirect packet.
The finalizer publishes count and grid in one dispatch, consecutive matching
consumers reuse the packet, and no public launch-state object or preparation
dispatch is required. With the default policy the JIT also checks ordinary
scalar/ndarray dispatches between the finalizer and the first consumer. It
can omit preparation when effects are known and all intervening writers
are proven disjoint from the count at invocation. Rebinding a writer to
the count or an overlapping view restores preparation. The guarded path
keeps a conservative recording for telemetry and uncertain bindings.
For eligible Vulkan graphs with Graph-owned indirect packets and up to
four observation slots, a guarded publication can replay in one recording
with its consumers. This includes an observation of the previous
generation before the first reset. Packing stays at the declared point.
An unsampled step keeps the device readers and omits the packs.

The original binding check selects between two recordings. Only the
preparations certified by that check can be omitted. If a writer aliases
either of two published counts, the complete recording keeps both
preparations. A different block size still needs its own grid. Each
route can retain one unsampled cache and one per used observation slot.
Explicit launch state, larger rings and unsupported provider commands
keep their previous paths.

In a local RTX 5090 comparison, an ordinary device reader logged each
published count before the first bounded consumer. A second consumer
saved the processed work items. Each eight-step batch requested a display,
retained two exact packets and ran five unsampled steps. With entry
and intermediate observations, mean time through completion and retrieval
fell from 394 to 286 µs per step. Explicit shared launch state took
383 µs and a hand-masked schedule took 380 µs. A combined recording
retaining preparation took 280 µs. The gain came primarily from combining
commands. Both paths submitted to the queue once per measured step.
The sampled command buffer count fell from six to one. Known persistent
storage for the segmented and automatic runs was 1,308 and 12,300 bytes
respectively, excluding driver and host metadata.

A display can derive a private scalar from the published work count,
for example a utilization reading. With one automatic workspace lane
and the default wait policy, a proven full overwrite used only for
observation can disappear on unsampled steps. Adding a current reader
keeps the calculation live on every step. A bounded consumer can use
the same fresh value if its access is proven read-only and the command
does not require synchronization. A zero-sized dispatch cannot prove
a full overwrite.

With two to four slots, a capture can use its own fresh scalar while
the original workspace is busy. A required calculation can also borrow
completed scratch without consuming the packed result. This requires
freshness for every exclusive scalar. With a mandatory reader, separate
state explicitly ordered on one queue can remain at its original address.
Indirect packets stay in place. Reading the previous exclusive value,
accumulating into it or writing it through an indirect dispatch keeps the
original lease. Explicit workspace lanes still wait for their own storage.
A full ring preserves exact results and can skip a display request.

In a separate three-slot RTX 5090 run, the second bounded consumer
added a step-tagged utilization value to every active item. Over 96
eight-step batches, time through completion and retrieval averaged
294 µs per step (P95 of batch averages 346 µs), versus 437.5 µs segmented,
332 µs with a single fixed private workspace and 254 µs with an array
managed by the caller. Known persistent storage grew from 1,452 to
8,692 bytes relative to segmented execution. Reversing case order
produced one internal storage wait instead of zero. Under repeated
rebinding over 8,192 steps, the three-slot observation arena remained
at 168 bytes in a diagnostic run. Known argument bytes still grew from
19,008 to 23,072 as the two unsampled caches used more backend slots.
Bounding the observation ring does not freeze total residency or
guarantee wait-free execution.

Passing `worklist.next_extent.dispatch_state(block_dim)` to
both sides remains a compatibility route for explicit packet publication.
CPU and CUDA keep the same source-level composition but do not consume that
packet. CPU uses exact scheduler chunks, while CUDA uses an exact logical
device range on every supported driver and may optionally trim its physical
grid with 12.4+ device updates. Query
`ti.graph.dynamic_work_capabilities()["worklist"]` instead of inferring exact
launch behavior from the common API.

## Deterministic fixed-topology scatter reduction

`DeterministicScatterReducePlan(indices, num_groups)` is an explicit
reproducible alternative to floating-point atomic scatter-add for immutable
connectivity. Construction validates the host-visible integer topology once,
stably groups valid source ordinals by destination, and uploads the permutation
and segment layout. A binding uses one indexed kernel to read changing
contributions in that fixed order and reduce every destination left-to-right on
CPU, CUDA, and Vulkan. Scalar and vector ndarray/root-dense Field bindings are
supported. Negative and out-of-range indices are ignored consistently.

This route is not selected automatically and does not change the atomic API.
It trades serial work within each destination for a stable accumulation order,
but no longer materializes an ordered-value buffer or a separate gather stage.
It is most appropriate for qualification baselines, reproducible fixed-topology
assembly, and modest per-destination valence. `binding.graph_action()` records
one reusable dispatch, and `report()` exposes topology, component shape, zero
ordered/workspace bytes, and the `fused_indexed_serial` route.
Stable order means repeatability under the same backend/build contract; it is
not a cross-backend bit-identity or improved-accuracy promise. Atomic assembly
therefore remains the default performance route, while stable serial is chosen
only when reproducibility is required.

## Consecutive RLE and Unique

Forge provides device-resident consecutive-run primitives:

```python
workspace = ti.algorithms.RunLengthWorkspace(max_items=capacity)
ti.algorithms.experimental_run_length_encode(
    keys,
    unique_keys,
    run_lengths,
    run_count,
    size=active_count,
    workspace=workspace,
)
```

`experimental_unique()` selects the first value from each consecutive equal
run. `experimental_unique_by_key()` also selects the first payload in each
key run. None of these APIs performs an implicit sort or hash-table build.
Sorted input produces global sorted unique output; arbitrary input preserves
consecutive run order. Global first-occurrence unique is not implemented by
the current contract. Unique-by-key accepts StructNdarray raw payloads; dense
MatrixField payloads currently require matching input/output shapes and
`ti.i32` elements.

The current RLE/Unique contract supports `i32/u32/i64/u64` keys. `size=None` consumes the
full fixed capacity; an integer `size` consumes only that active prefix, and
`size=0` is the supported logical-empty representation. Count and lengths
are i32, so capacity is limited to `2^31-1`. Input and output storage must not
alias, and only entries below the device-side count are defined.

This is a fixed-capacity tradeoff: `size` changes semantics, but flags, compact
dispatch, and scratch remain sized to physical capacity so Graph replay does
not rebuild. Capacity-bucket workloads when utilization is persistently low.

The implementation composes one boundary kernel with existing native compact
providers. RLE additionally compacts run starts and launches one length kernel.
It therefore adds no backend ABI or versioned CUDA-library dependency. Minimum
reusable scratch is 4 bytes/item for Unique and 12 bytes/item for RLE, plus the
compact provider's temporary storage. A `RunLengthWorkspace` is reusable but
not concurrently shareable; independent workspaces were stress-tested from two
Python submission threads on CPU, CUDA, and Vulkan.

## Reusable Segmented Reduce and Scan

Forge represents fixed-capacity dense topology with a reusable
`SegmentedLayout`:

```python
layout = ti.algorithms.SegmentedLayout.from_offsets(
    np.array([0, 256, 512, 512, 768], np.int32),
    capacity=1024,
)
workspace = ti.algorithms.SegmentedWorkspace(
    max_items=layout.capacity,
    max_segments=layout.num_segments,
)
ti.algorithms.experimental_segmented_reduce(
    values, layout, per_segment_sum, workspace=workspace
)
ti.algorithms.experimental_segmented_scan(
    values, layout, scanned, inclusive=True, workspace=workspace
)
```

Offsets start at zero and are nondecreasing; repeated offsets are empty
segments. Alternatively, `from_segment_ids()` accepts a nondecreasing active
prefix and permits missing IDs. The constructor validates topology on the host
and uploads both offsets and normalized IDs. Passing a Taichi source therefore
synchronizes once at construction. Reusing the layout in direct calls or
`PrimitiveSequence` Graph replay remains device-resident.

The current segmented contract supports scalar 1D plain ndarray and root-dense field
storage with `i32/u32/i64/u64/f32/f64`. Values have exactly layout capacity;
reduce output has exactly one value per segment, while scan output has layout
capacity and only its active prefix is defined. Empty segments reduce to zero.
Scan can be exactly in-place or disjoint. MatrixField, StructNdarray, and sparse
SNode forms remain outside this contract.

Segmented reduce currently implements sum. Ndarray `auto` composes the existing
grouped-reduce provider; dense field and explicit `serial` use left-to-right
segment-local accumulation. Integer sums are exact. Grouped floating sums are
method/order dependent, while serial floating sums preserve the documented
order. Only grouped ndarray sum has reverse AD; FwdMode and serial AD reject
before output changes.

Segmented scan implements inclusive/exclusive sum. Float scan always preserves
segment-local left-to-right order. Integer `auto` is intentionally coarse:
CPU/Vulkan and ordinary short CUDA segments use zero-scratch serial scan.
CUDA switches to `global_scan` only when there are at least 65,536 active
items and the longest segment contains at least 4,096 items. The latter runs a
global provider followed by race-free segment-base correction. Users can
inspect `workspace.last_scan_method` or explicitly choose `serial` /
`global_scan`. This is a stable policy boundary, not a promise that the
threshold is optimal for every device.

Topology memory is reported separately by `layout.topology_bytes`
(four bytes per capacity item plus four bytes per offset). Workspace current
and peak report only reusable execution scratch. Short serial scan needs zero
scratch; global scan can retain provider storage and one base value per
segment. Immutable layouts may be shared across Python submission threads, but
each producer/Graph needs an independent workspace.

### Replay segment and group operations

On CPU, CUDA and Vulkan, use fixed one-dimensional scalar ndarrays and keep
outputs separate from inputs. Values and outputs share one dtype from
`i32`, `u32`, `f32`, `i64`, `u64` and `f64`. Vulkan requires shaderInt64 for
64-bit integers, shaderFloat64 for doubles and both for double extrema.
With Taichi initialized and NumPy imported as `np`, try two replays.

```python
layout = ti.algorithms.SegmentedLayout.from_offsets(np.array([0, 0, 2, 5], np.int32), capacity=7)
values, prefix = (ti.ndarray(ti.f32, shape=7) for _ in range(2))
totals, groups = (ti.ndarray(ti.f32, shape=3) for _ in range(2))
keys = ti.ndarray(ti.i32, shape=7)
builder = ti.graph.GraphBuilder()
builder.segmented_reduce(values, layout, totals)
builder.segmented_scan(values, layout, prefix, inclusive=False, op="max")
builder.keyed_reduce(keys, values, groups)
graph = builder.compile()
for step in range(2):
    values.from_numpy(np.arange(7, dtype=np.float32) + step)
    keys.from_numpy(np.array([step, 2, -1, 2, 2, -1, -1], np.int32))
    graph.run({})
```

Immutable host offsets delimit three segments including one empty segment.
Reduction writes one result per segment. Scan restarts at each boundary,
includes the current item by default and preserves the two unused output slots.
Keyed reduction reads the full array of unsorted i32 keys every run. It skips
negative keys and keys outside the output range. Group 0 becomes empty on
the second run and is reset to zero. A later dispatch can read these arrays
directly in the same graph.

All three actions accept `sum` (default), `min` and `max`. Empty segments,
empty groups and empty exclusive prefixes use zero for sums, the type maximum
for integer minimum and the type minimum for integer maximum. Floating extrema
ignore NaNs, return NaN for empty or all-NaN inputs and order −0 below +0.
Integer sums wrap at the dtype width. Floating sums use input order within
each segment or group, with no cross-device bitwise guarantee. The portable
segmented kernels assign one worker per segment. Keyed reduction uses atomics
for 32-bit integers and a single device worker for floating and 64-bit values.
The ordered route prioritizes reproducibility over throughput.

For CUDA i32/u32 segmented scan **sums** only, the default
recipe providers retain serial, shared-memory chunk carry, global correction,
and (for mixed segment lengths) bucketed strategies, alongside register-shuffle
and hierarchical-warp carry. The new strategies perform exact modulo-2^32
inclusive/exclusive sums without global scratch; hierarchical carry uses 16
bytes of shared memory per block and two block barriers per chunk. Warp-only
carry needs neither shared memory nor block barriers. These are physical
implementations of the complete operation, not public block-size search axes.

The global-correction strategy uses a retained CUDA Graph with private,
Graph-bound scan scratch; ordinary Program arena growth/clear does not affect
it. Only `num_items` are processed, preserving unused capacity. This changes host
submission and scratch lifetime, not the mathematical sum or the ordinary
primitive's `method="auto"`. See [Graph runtime optimization](#reusable-segmented-reduce-and-scan)
for recording, memory and first-use compilation trade-offs.

Search them through `builder.freeze().search_recipes(...)` and compare actual
workload metrics. Ordinary `method="auto"` is unchanged. This does **not** fuse
arbitrary neighboring producer/consumer kernels: value semantics, visible
intermediate stores and cross-language lowering still need a separate contract.

### Complete Graph segmented reduction

The segment-local baseline covers all three backends. The additional
strategies below apply to CUDA i32/u32 sums. Ordinary primitive and
`PrimitiveSequence` dispatch remain unchanged.

The default complete-recipe providers discover serial, warp-owned and
block-owned segments, plus chunk-partial/finalize when a segment spans multiple
internal chunks. These are full strategies, not exposed block parameters.
The two-stage route owns frozen tile offsets, segment-to-partial offsets and
partial results. Their exact requested bytes appear in the physical/resource
report; they are not driver VRAM peak. Already-owned input layout storage is
shared, not reallocated per candidate. Kernels and bindings are prepared before
steady replay, which launches the retained nested CUDA Graph without reading
device results back to Python. Disposal uses the existing Graph allocation
lifetime; the operation uses one workspace lane.

Use `builder.freeze().search_recipes(...)` and the existing selection/resolve
workflow. Short segments can favor serial execution; long segments can favor
the extra parallelism of partial/finalize at the cost of scratch and setup.
There is no universal speedup or implicit ordinary-auto change. The operation
itself does not fuse arbitrary neighbors; default search can additionally discover
[certified pointwise value recipes](#pointwise-fusion-around-segmented-reduction)
for bounded i32/u32 producers/consumers, preserving all visible stores.

### Pointwise fusion around segmented reduction

Default CUDA complete-recipe providers can fuse a supported pointwise producer
or consumer around a `GraphBuilder.segmented_reduce()` sum. The current domain is
compact 1D scalar i32/u32 arrays with exact zero-based ranges: addition,
subtraction, multiplication, casts, negation, bitwise operations and constant
shifts from 0 to 31. Floating point, random/atomic operations, conditional
bodies, multiple stores, sparse/Field/view storage, arbitrary calls and
debug/bounds-instrumented kernels are outside this fusion contract.

The producer output must be the reduction values array; the consumer input
must be its output array. Published bindings establish identity, range and
disjoint-write requirements. Adjacent labels alone do not establish dataflow.
Observable intermediate stores and unused capacity are preserved; fusion does
not imply removing an application-visible temporary.

The provider can combine value forwarding with supported serial, cooperative
or partial/finalize reduction strategies. One ordered workspace lane is supported.
Measure the complete pipeline: fused work can lose parallelism on long segments,
while partial/finalize uses more scratch to expose more parallel work.
Search retains legal alternatives without changing ordinary primitive defaults.

## Device-side Numeric Checks

These APIs are Forge additions. They are not vanilla Taichi 1.7.4/1.8.0 APIs.
They must be called from Python scope and cannot be called inside `@ti.kernel`
or `@ti.func`. The API call submits a native backend primitive and writes one
device-side scalar. The scalar is copied back to Python only when callers use
`to_int()`, `to_bool()`, `ok()`, or `to_float()`.

Check results use an i32 device scalar. A negative value signals that the exact
count exceeds this representation: `to_int()` raises `OverflowError`, while
`to_bool()` and `ok()` retain their zero/nonzero interpretation. CPU counting
and partial merges use a wide count and encode overflow without wrapping to
zero. This is a result-width boundary, not a limit on total input size; large
inputs with representable counts remain valid. Device consumers that need the
count itself must handle the negative marker rather than use it as a count.
CPU packed and strided checks/metrics share a core with caller-owned partials
and the existing scheduler; each task overwrites its partial on every execution.

`check_count`-style APIs support scalar 1D `ti.ndarray`, `StructNdarray` scalar
member views, and root-dense-place dense fields with
`i32/u32/i64/u64/f32/f64`. `metric_reduce`-style APIs support the same input
forms for `f32/f64`. On Vulkan devices with shaderFloat64, both `auto` and
`vulkan_native` reduce f64 maxima in 32-thread workgroups without shared atomics
or host readback. Multiple workgroups use a second dispatch and 8 KiB of scratch
allocated on demand per cache. The result stays in f64 on device until read
with `to_float()`.
For `max_abs_delta`, dense fields can be compared directly with same-shaped
plain ndarrays or `StructNdarray` scalar member views; this uses the backend
native mixed-storage path and does not stage through host memory.

```python
workspace = ti.algorithms.CheckWorkspace(max_items=n)
bad = ti.algorithms.index_bounds_check(indices, lower=0, upper=n, workspace=workspace)

# Python branching synchronizes by reading one scalar.
if not bad.ok():
    raise RuntimeError("indices out of bounds")
```

For hot loops, explicitly reuse `CheckWorkspace` / `MetricWorkspace` to keep
the result scalar, scratch buffers, and backend replay plans alive.

## Workspaces

Most native algorithms accept a `workspace=` object or return a reusable
workspace. Reusing workspaces keeps backend scratch buffers and native plans
alive across frames or repeated calls. This is the preferred pattern for hot
loops. Concurrent calls must use independent workspaces unless the individual
workspace explicitly documents synchronization.

Ordinary primitive GPU scratch is owned by the active Program's arena and is reclaimed
by the existing workspace clear/reset APIs; cached resources are not kept in
process-global owner maps. CPU primitive scratch retains at most 8 MiB per
family and worker thread, uses transient allocations from 8 through 64 MiB, and
keeps the established serial fallback above 64 MiB. These are bounded retention
policies, not promises that every operation's peak temporary storage is 8 MiB.

For public calls with `workspace=None`, cacheable algorithms isolate implicit
workspaces by active Program and Python submission thread. Each thread context
holds at most 64 entries by default, and the process holds at most 16 contexts.
Set `TAICHI_FORGE_DEFAULT_WORKSPACE_CACHE_LIMIT` and
`TAICHI_FORGE_DEFAULT_WORKSPACE_CONTEXT_LIMIT` before startup to lower or
disable those bounds. A new thread beyond the context limit uses an uncached
workspace; it never evicts or clears a foreign thread's resource that may still
be referenced by asynchronous work.

Call `clear_default_workspaces()` only after primitive submissions are
quiescent. It atomically detaches cache metadata and clears resources outside
the metadata lock; concurrently clearing an explicitly or implicitly in-use
workspace is outside the supported contract. `ti.reset()` establishes the same
kind of quiescent boundary and clears these caches.

```python
workspace = None
for _ in range(num_steps):
    workspace = ti.algorithms.experimental_transform(
        src, dst, scale=2.0, bias=1.0, method="auto", workspace=workspace
    )
```

Observability is opt-in and metadata reads do not wait for the device:

```python
ti.algorithms.set_primitive_diagnostics_enabled(True, clear=True)
ti.algorithms.experimental_transform(src, dst, method="auto")
snapshot = ti.algorithms.get_primitive_runtime_diagnostics()
print(snapshot["providers"], snapshot["fallbacks"])
print(ti.algorithms.get_primitive_workspace_statistics())
```

Both snapshots use `schema_version=1`. Runtime diagnostics report providers,
their `dependency_class`, fallbacks, and raw counters. The workspace snapshot
keeps Program-owned provider bytes separate from logical current/peak bytes in
the Python default cache. The domains can refer to the same underlying
resource and must not be added. CUDA CUB reference names are reported as
aliases of canonical driver families to avoid double counting. Reading this
metadata does not call `ti.sync()`. To explain one automatic choice, clear the
interval, execute only that call, and then read the snapshot.

## Graph Interaction

Forge can replay DSL-defined native primitive sequences through graph execution
when the sequence is produced by Forge's own algorithm layer.
`PrimitiveSequence.run_length_encode()`, `unique()`, `unique_by_key()`,
`segmented_reduce()`, and `segmented_scan()` retain fixed arrays/layouts and
reusable workspaces; replay does not read their device state back to Python.
`DeviceCheckResult`, `DeviceMetricResult`, and `PrimitiveSequence` can be
appended as native graph nodes with `GraphBuilder.append_native(...)`. Graph
replay updates only the device-side scalar. It does not automatically copy the
result back to Python and does not turn the check result into host-side control
flow inside the graph.

```python
workspace = ti.algorithms.MetricWorkspace(max_items=n)
err = ti.algorithms.max_abs_delta(values, reference, workspace=workspace)

builder = ti.graph.GraphBuilder()
builder.append_native(err)
graph = builder.compile()

graph.run({})
print(err.to_float())  # Explicitly reads one device scalar.
```

This does not expose arbitrary native callbacks to users, and ordinary Python
algorithm calls do not require graph. Native graph nodes are JIT replay nodes;
`ti.aot.Module.add_graph()` currently exports ordinary kernel CGraphs only and
rejects graphs containing Forge native nodes.

## Relationship to Vanilla Taichi

Vanilla-compatible `parallel_sort()` remains available. The broader dispatcher
and `experimental_*` primitive APIs are Forge additions.
