# Zero-Copy Dense Storage and Interoperability

> Scope: current source documentation. Check [version and installation guidance](index.en.md#versions-and-installation) for your installed release.

Taichi Forge uses one runtime-storage protocol to describe existing dense memory without introducing another tensor type. The protocol separates five concerns:

1. **storage ownership**: Program-owned Ndarray or dense Field storage, or a managed external owner;
2. **layout**: scalar type, logical shape, element shape, byte offset, byte strides, and reachable byte range;
3. **consumer capability**: kernel, Graph, LinearOperator, native algorithm, or display path;
4. **execution mode**: compact direct binding, positive-affine direct binding, replay, or an explicit staging path; and
5. **lifetime and synchronization**: generation-qualified leases plus an optional synchronization domain.

A storage description does not promise that every consumer can execute every layout. Each consumer qualifies the description and unsupported combinations fail before backend submission. Strict zero-copy entry points never silently materialize a copy.

## Public entry points

| Entry point | Purpose | Copy policy |
| --- | --- | --- |
| `ti.ndarray_view(source, slices=..., access="readwrite")` | View qualified Forge Ndarray or root-dense Field storage through the ndarray kernel ABI. | Strict zero-copy; raises on unsupported layout. |
| `ti.interop.from_external(source, ...)` | Adapt a DLPack tensor on CPU or CUDA, or a Torch alias from an open shared session on Vulkan. | Strict zero-copy. |
| `ti.interop.from_dlpack(source, element_shape=(), access="readwrite", copy=False)` | Compatibility spelling for managed DLPack import. | Same strict contract as `from_external()`; `copy=True` and cross-device materialization are rejected. |
| `ti.interop.import_external_allocation("vulkan_cuda", memory_handle, ...)` | Import Vulkan-exported memory and binary semaphores into a CUDA runtime. | Strict zero-copy; no staging fallback. |
| `ti.interop.import_vulkan_cuda_allocation(...)` | Provider-specific compatibility spelling for the preceding entry point. | Same strict contract. |
| `ti.interop.import_external_allocation("vulkan", descriptor, ready_gate=gate)` | Import a Win32 Vulkan producer buffer for a fixed independent Vulkan execution domain. | Requires a native gate and two binary semaphores. No staging fallback. |
| `ti.interop.capabilities()` | Query both the legacy DLPack capability shape and provider-scoped capabilities. | Read-only capability query. |
| Historical NumPy, PyTorch, and Paddle kernel arguments | Preserve existing application source compatibility. | Uses a qualified direct path where available and preserves established copy fallback behavior otherwise. |
| `canvas.set_image(image)` | Submit ordinary image inputs. | Automatically uses CUDA-Vulkan shared storage for qualified CUDA images; otherwise uses the established device or host staging path. |
| `canvas.acquire_frame(width, height)` | Borrow Canvas-owned packed RGBA8 storage for a CUDA producer. | Explicit shared-storage path; no staging fallback. Submit/cancel ends the write lease. |
| `window.get_display_stats()` | Inspect display admission and the selected render path. | Reports `zero_copy_render_submissions` and `last_render_zero_copy`. |

The storage-view APIs return metadata objects, not new allocations. They do not change the source object's indexing API.
Display borrowing instead uses Canvas-owned reusable allocations. See
[Display frame submission](display_frame.en.md) for completion and cached
redisplay; source-consumption completion and display-reader completion differ.

## CUDA control at accepted step boundaries

Run `python -m taichi_forge.examples.graph.torch_control` for a complete example.
The application owns the physical update, constraints and reset. The policy fills
all command members on its current stream and raises on incomplete writes.

```python
with ti.interop.TorchCudaExchange(
    observations={"qpos": (qpos, nq), "qvel": (qvel, nv)},
    commands={"force": (applied, nv)},
    worlds=(4, 1), period=4, delay=2,
) as exchange:
    cycle = exchange.prepare_cycle(policy, torch.cuda.Stream(), step)
    while exchange.tick < 128:
        cycle()
```

Each pair declares a dense, zero-based 2D scalar f32 Field and its valid column
count. Members may come from SoA or AoS structs with one dense level.
Rows preserve the given order. The default three observation slots and two
command slots store just these prefixes. A device gather takes place before the
source changes. The policy borrows strided Torch views of that storage. A device
scatter applies the group. `strict_zero_copy=True` rejects the Field transfers.
For explicit tensor copies use `submit(frame, **values)` on the producing stream.

Tick zero samples the initial state. A command from tick k applies before step
k + delay. A missing command blocks advancement with `BlockingIOError`. A queued
command waits on the device. Between targets the previous input holds.
`step()` returns None or True to accept. Return False after restoring rejected
physics state. The next call retries without repeating the write. On local reset
call `invalidate(worlds)` to mask stale rows of queued commands. Finish retries
before reset. A partial reset temporarily masks stale rows of the existing
device index array, then restores it from the gather indices on the same
stream. Each run of equally spaced stale rows takes one fill. Restoration
copies four bytes per selected row on-device. This metadata traffic is
separate from the payload counters. A fully stale command skips the scatter.

For scheduled resets, pass both `reset_at=schedule.get` and
`reset=solver.reset` at construction. Map accepted tick numbers to unique
world IDs, including any unselected worlds that need a physical reset.
A missing entry or an empty sequence does nothing. Before sampling or
applying a due command, the exchange validates the group and calls the
application with a tuple of IDs on the Forge stream. Only selected rows
advance generation. A successful reset is never repeated on a policy,
reader or physics retry. If reset raises or returns False the application
must restore physical state before retrying. Do not also call `invalidate`
for the same reset.

For additional readers use `sample()` when `due` and keep its frame open.
Use `frame.read()` on each consuming Torch stream, or `frame.read_forge()` for a
packed ndarray in declaration order on the default stream. Use `write(frame)`
for a direct command or `cancel(frame)` to explicitly hold. Call `advance(step)`
once per attempt. Return every frame with `close()`. Exhaustion raises
`BufferError` without dropping observations. Never retain, resize or rebind views,
mutate observations, record gradients, or launch work on undeclared streams.

Use one host thread and one matching CUDA device. Close before runtime reset.
The default is a bound JIT Graph per transfer. `graph=False` uses ordinary
kernels. Both can drive [independent CUDA physics](#independent-cuda-physics),
including a prepared AOT plan on the same Program. Vulkan and external CUDA
Graph capture remain unsupported.

### Choosing a Vulkan handoff

`TorchCudaExchangeSpec` can be declared before initialization. Binding it
requires a CUDA Program and compatible Fields. A Vulkan Program rejects the
binding even on the same GPU. Use `enable_fallback=False` when selecting a
backend and inspect `ti.interop.capabilities()["providers"]` after initialization.

| Provider | Scope of the handoff | What the application still owns |
| --- | --- | --- |
| `torch_vulkan` | A Vulkan Program shares dedicated buffers with one eager Torch CUDA stream. A binary semaphore pair orders the group. Borrow prepared aliases for ordinary kernels or Graph replay on the Program queue inside `session.vulkan_access()`. | Check `candidate`, then open the buffers to qualify handles, device UUID and context. Join side streams before returning ownership. Independent Graph domains reject these aliases. |
| `vulkan_cuda` | A CUDA Program imports an external Vulkan producer's dedicated memory. Synchronized access uses one semaphore pair per imported allocation, shared by its typed views. | Supply matching producer handles and order each reuse. The CUDA adapter can be available even when Forge's own Vulkan backend is disabled. |
| `vulkan` | [Fixed independent Vulkan execution](vulkan_external_buffers.en.md) uses a Win32 descriptor, binary semaphore pair and a native readiness gate. | Enqueue the producer signal for each handshake ordinal and wait for the return signal before reuse. Ordinary launches and default-queue replay reject these views. |

These protocols order access to storage. The application still has to select
worlds, preserve observations through the last read and decide when commands
take effect and physics steps are accepted. A semaphore signal alone cannot
make those decisions. For a host snapshot on Vulkan, request `readback_batch`
explicitly. Canvas staging applies only to display.

### Measuring a control period

Run the same workload and delay for every path. This example compares Host,
resident serial, manual events and automatic exchange with three readers
and one summary per period. Repeat with `--reverse` to change path order.

```sh
python benchmarks/torch_cuda_exchange.py --aos --resets --periods 96 --windows 11 --map-size 768 --extra-reader --forge-reader --summary-every 1 --domain-capacity 32 --diagnose
```

Omit `--domain-capacity` for ordinary physics. A positive capacity requires
a matching split runtime. It applies to **all** compared paths. Queue
refusals retry the unfinished submission before the period is counted.
A retry count depends on polling speed and does not measure time spent waiting.

- `single` measures wall time from cycle entry through physics, readers,
  any due summary and a drain on every period. Use these samples for
  single-period P95 and P99. `single-drain` is the portion spent in the
  final drain. Submission and application calls can also block.
- `window-mean` divides each uninterrupted window, including its last
  drain, by its period count. Its quantiles describe window means.
  `window-final-drain` is the full terminal drain per window.
  Throughput divides total periods by total window time.
- `--diagnose` adds a separate pass before timing. For each period it
  records CUDA events on the owner and participating reader streams.
  The latest marker defines completion. Differences between consecutive
  completions show output spacing under load. Markers add work and are
  disabled during wall timing.

For applications that freeze Field storage, allocate a separate scalar
f32 statistics Field of shape `(len(worlds), 4)` **before** freezing and
keep it alive. Pass it to the benchmark with
`measure(..., forge_reader=True, stats_field=total)`. The benchmark clears
this output between runs. The standalone example creates its Field before preparing physics.
A successful numerical comparison cannot validate a changed storage layout.

Start with resident serial for a short policy. If independent readers already
exist, compare `exchange_local` against `events_local` and `serial`. Use the
early summary only when it depends on the observation and reader results
alone. For a result that includes the new physics state, keep the post-step
boundary. A shorter final drain can coincide with longer submission time.
Check both whole-period latency and sustained throughput at the required delay.

### Reuse one declaration after a rebuild

Run `python -m taichi_forge.examples.graph.torch_rebind` to compare an ordinary
SoA run with a larger AoS run after a runtime reset. The same declaration
describes the column counts, row order, timing and slot counts. It contains
no Fields, callbacks, bindings, streams or device buffers.

```python
spec = ti.interop.TorchCudaExchangeSpec(
    observations={"q": 2, "v": 2}, commands={"force": 2},
    worlds=(5, 1, 3), period=4, delay=2,
)
with spec.bind(
    observations={"v": state.velocity, "q": state.position},
    commands={"force": force}, graph=True,
) as exchange:
    cycle = exchange.prepare_cycle(policy, worker, step)
    cycle()
```

Supply the exact member names. Views follow declaration order regardless of
mapping order at binding. Each binding checks current Field types, extents,
layout, aliases, lifetimes and world range. A different capacity works if all
declared worlds still fit. For an actuator that owns the transaction, supply
`apply=apply_controls` in place of the command Fields.

| Change | Action |
| --- | --- |
| Application selects a different physics path over the same live storage | Keep the exchange and its pending commands. The application must preserve owner-stream order and physics acceptance. |
| Only a subset of worlds ends | Report a local reset. Other commands and the accepted tick stay live. |
| A Field tree retires | Stop advancing that binding. Return outstanding leases and close it. A retired reader output requires a new reader before the next sample. |
| New Program, layout or storage | Finish required work, close before teardown and bind fresh Fields. Recreate streams, policy or reader closures and physics callbacks that depend on old resources. |

Every binding starts at tick zero with zero generations and an empty queue.
It cannot continue an in-flight episode. `drain()` waits for submitted work
without applying queued commands. Closing discards pending commands. Active
bindings have independent queues but still require application ordering if
they access the same solver.

`graph=False` selects ordinary transfer kernels. `graph=True` selects
prebound JIT Graphs. `prepare_cycle` prepares the Python control loop.
Neither option creates an independent `Graph.prepare` execution domain or
loads an AOT module. Other mode values and non-CUDA runtimes are rejected.

When a Forge reader is rejected, the error includes its name and the
compiler's access analysis blocker when available. In the three-row example,
iterating over the output Field produces opaque effects. The example uses an
explicit range over the three live rows and two static columns. The same
read-only check runs before sampling on both paths.

### Independent CUDA physics

Run `python -m taichi_forge.examples.graph.torch_domain` with a matching
split build that includes the runtime C API. It runs the same control
declaration with a prepared JIT Graph and a saved AOT plan after a Program
reset. Both use live Fields. The AOT consumer imports dense views through
`ti.aot.borrow_runtime()`. A separate Runtime or an artifact with its own
private state cannot replace those loans.

Use this path **only if one admitted submission accepts one physics step**.
Keep an application callback for trial steps, rollback or post-step decisions.
Given the same `spec`, bindings, worker and policy as above, prepare a fixed
Graph over the same live storage.

```python
with ti.graph.execution_domain(capacity=16) as domain:
    with graph.prepare(arguments, execution_domain=domain) as execution:
        with spec.bind(observations=observations, commands=commands) as exchange:
            step = exchange.prepare_step(execution)
            cycle = exchange.prepare_cycle(policy, worker, step)
            completed = cycle()
```

For AOT pass the result of `module.prepare_execution(..., execution_domain=domain)`
from the borrowed runtime. The application is responsible for binding the
actual solver storage, including any additional Fields the plan needs.
`prepare_step` initializes the execution on the cold path. It rejects mutable
submission parameters and return values. Keep the execution, domain and
all storage live until the exchange closes. Serialize submission and teardown
on the exchange thread. Keep the domain stream outside capture and reserve it
for this execution during the loop.

Pass the bound step to `advance` for one step or `prepare_cycle` for a period.
Do not pass or wrap raw `submit` or `run` as an ordinary callback. The exchange
orders both directions between the Forge stream and the independent stream.
It shares events across consecutive steps up to the next sample or command.
Scheduled reset callbacks retain a boundary at every step. The exchange closes
each ticket after admission and joins the submitted prefix at `drain()`.

If admission is full, the call returns `False`. Retry the same call when
ready. Earlier steps stay accepted and applied commands stay applied.
Do not resample, reset or run a second physics path for the unfinished tick.
A submission error can leave uncertain device work. Retire the failed
exchange and recover from known application state instead of replaying it.
Recreate the domain and step after a rebuild.

### Application resets and actuator writes

Run `python -m taichi_forge.examples.graph.torch_episodes` for a timeout between
sampling and application. When the host already knows which worlds ended, call
`exchange.reset_worlds(done, solver.reset)` once at that accepted boundary.
Pass unique world IDs or a one-dimensional NumPy boolean mask covering **all**
physical worlds in index order. Device tensors are rejected. The same inputs
work for a scheduled reset. An empty group returns `()` without calling the
solver. Otherwise the solver receives the validated IDs on the Forge stream.
Only success updates selected generations and returns those IDs. Retry a failed
reset after restoring application state. Do not also schedule or invalidate
the same reset. Resolve pending retries and finish any command writer first.

For actuators that require a transaction, replace the command Field declarations
with positive widths and supply a single callback for the whole group.

```python
def apply(worlds, command):
    actuators.set_speeds(worlds, command.speed)

with ti.interop.TorchCudaExchange(
    observations={"q": (position, 1)}, commands={"speed": 1},
    worlds=(4, 1, 3), delay=2, apply=apply,
) as exchange:
    cycle = exchange.prepare_cycle(policy, worker, step)
    cycle()
```

At the target tick, before physics, `apply` borrows contiguous CUDA f32 tensors
on the Forge stream. Each member has shape `(len(worlds), width)`. Only live
rows arrive, in declaration order. An entirely stale command skips the callback.
A contiguous range uses views. Disjoint ranges use one reusable device buffer
per member, with the bytes copied on each attempt included in `copy_bytes`.
There is no Field scatter in this mode. Any actuator-side transfers, validation,
limits and physical side effects belong to the application.

Read only on this stream and never retain or mutate the command. Return None
or True to commit. False raises `RuntimeError`. A failure leaves the command
queued. Restore any partial actuator changes and retry the cycle or `advance`.
Once committed, a rejected physics step repeats only the step. No additional
host observation or synchronization is required by the callback interface.

### A second consumer on another CUDA stream

Pass `readers=((monitor, observe),)` to `prepare_cycle` or `controller`. Each
reader gets the same borrowed observation, its accepted tick and a tuple of
reset generations in selected row order. For example, accumulate squared
velocities without copying the observation or choosing a storage slot.

```python
monitor = torch.cuda.Stream()
energy = torch.zeros((len(exchange.worlds), nv), device="cuda")

def observe(state, tick, generation):
    energy.addcmul_(state.qvel, state.qvel)

cycle = exchange.prepare_cycle(policy, worker, step, readers=((monitor, observe),))
for _ in range(32):
    cycle()
exchange.drain()
```

Use one callback per reader stream and keep its outputs alive through completion.
The command becomes ready before the readers are submitted. An independent
reader only delays reuse of its slot or explicit completion. A reader's Python
exception leaves the submitted command in place. Remaining readers are still
called. Resume by calling the cycle again. A rejected step also resumes without
repeating the policy or readers. A policy exception aborts submission before
any reader is called. `drain()` requires returned leases and finishes queued
work without advancing physics or consuming pending commands. Closing also drains.

Run `python benchmarks/torch_cuda_exchange.py --map-size 768` to compare a
velocity map on a separate stream with full serialization and manual events.
The `_owner` cases run the policy on the Forge stream and keep the map independent.
Use `--reverse` to reverse the initial path order.

### Read accumulated results on another stream

To sample a running total while updates continue, use the following loop
in place of the previous loop. The context makes the summary stream current,
waits on the device for the outstanding readers, and orders the next cycle
after the summary read, even when its Python body raises.

```python
summary = torch.cuda.Stream()
history = torch.empty((4, *energy.shape), device=energy.device)
for i in range(4):
    for _ in range(8):
        cycle()  # assumes each step accepts
    with exchange.read_results(summary):
        history[i].copy_(energy)
exchange.drain()
```

First return all frame and command leases. Read only application-owned
results on the supplied stream. Keep the buffers alive until completion.
Do not reenter the exchange. Writes outside subsequent cycles need their
own ordering. For a one-way handoff to a consumer that owns the remaining
lifetime, `exchange.wait_on(stream)` inserts only the incoming waits.
It does not prevent subsequent writes or include the consumer in `drain()`.

Try `python benchmarks/torch_cuda_exchange.py --aos --resets --map-size 768 --extra-reader --forge-reader`
for a synthetic reset schedule, two Torch readers and a Forge kernel.
Add `--summary-every 8` to reduce both totals every eight periods.
Compare the `window-mean` numbers for `exchange_owner` (ordered on-device) and
`exchange_drain` (host wait at each summary) against `events_owner` and
`serial`. The `single` measurement drains every period on all paths.
Compare with resident serial on the actual workload. A host wait at every
sample can erase the benefit of asynchronous submission.

### Run a dependent reader while physics advances

For a result derived entirely from the accepted input sample, declare a
final reader with `after_readers=(stream, callback)`. It may borrow the
same observation and use the outputs of the other declared readers. The
exchange orders its work after those readers and the policy, and before the
next publication. An independent stream can overlap the physical steps.
Use `read_results` after the cycle for results that require those steps to
finish.

```python
def summarize(state, tick, generation):
    history[tick // 32].copy_(energy)

cycle = exchange.prepare_cycle(
    policy, worker, step, readers=((monitor, observe),),
    after_readers=(monitor, summarize), summary_every=8,
)
for _ in range(32):
    cycle()  # assumes each step accepts
exchange.drain()
```

With a four-step control period and cadence eight, the first two summaries
use samples at ticks 28 and 60. The cadence starts at tick zero, independent
of retries. The default is every sample. A failed reader suppresses that
sample's summary. If the summary itself raises, the submitted command and
its return dependencies survive. Resuming the cycle finishes physics without
repeating the callbacks. The application must recover any partial output.

The policy can use the previous summary for feedback. See
`python -m taichi_forge.examples.graph.torch_feedback` for a velocity
filter with row-wise generation checks. An empty `readers` list is valid.
The callback still follows the policy. Keep the result alive, use only the
declared streams, and never retain borrowed views. Do not touch mutable
solver state from the callback. Writes by independent producers, including
reset or step code, require their own ordering.

Run `python -m taichi_forge.examples.graph.torch_alternating_feedback` for
two workers taking turns. Each writes a separate velocity sample. Every second
sample, the summary stream averages both and replaces the feedback for the next
pair. A summary waits for the latest outstanding use on each participating
controller stream, including earlier policies still reading the old feedback.
It uses the recorded events even if a different controller runs this period.
Only the current observation is borrowed. Keep older results in application
storage and order any writes to the same location across workers. Manual
`frame.read()` leases keep their own reuse fences. After a rejected step,
retry the same cycle before changing workers.

For `--summary-every`, compare `exchange_sample` (separate summary stream)
and `exchange_local` (map stream) to their `events_` counterparts. Both
summarize exactly the same reader outputs as `exchange_owner`, which waits
for physics first. Include `serial` when deciding whether work warrants
another stream.

### Read the same frame in a Forge kernel

Add a kernel directly to `readers` on a CUDA exchange. The exchange matches
each parameter name to one observation member and prepares an ndarray view of
its valid columns for every slot. A kernel can select a subset in any order.
The same kernel works when the source changes from SoA to interleaved AoS.
For example, keep the Torch velocity monitor above and also sum positions
on the Forge default stream.

```python
position_sum = ti.field(ti.f32, (len(exchange.worlds), nq))
position_sum.fill(0)

@ti.kernel
def accumulate(qpos: ti.types.ndarray(ti.f32, 2)):
    for i, j in qpos:
        position_sum[i, j] += qpos[i, j]

cycle = exchange.prepare_cycle(policy, worker, step, readers=((monitor, observe), accumulate))
for _ in range(32):
    cycle()
exchange.drain()
```

Use a standalone `@ti.kernel` with 2D scalar f32 ndarray arguments, no return
value and no printing. Write results to separate Fields that stay live through
completion. Preparation rejects unknown names, possible writes to borrowed
arguments, direct access to exchange Fields and opaque effects. Torch callbacks
receive tick and generation metadata. Forge kernels see the selected rows in
`exchange.worlds` order. The application owns reset of its statistics.

The exchange reuses the views and JIT Graph bindings across cycles. With
`graph=False` it calls the kernel directly. The Forge reader follows command
publication and precedes the physics step on the same stream. Its work counts
towards the period. It adds no cross-stream fence or extra frame copy.

Run `python benchmarks/torch_cuda_exchange.py --aos --forge-reader` to compare
against a hand-bound Graph with fixed column offsets. Add `--map-size 768` for
a concurrent Torch monitor. Compare sustained periods and individually drained
periods separately. A short policy can be fastest with all work on one stream.

## DLPack import

```python
import taichi_forge as ti
import numpy as np

ti.init(arch=ti.cpu)
values = np.arange(4096, dtype=np.float32)

with ti.interop.from_dlpack(values) as view:
    update_kernel(view)
```

`ExternalDenseView` can be passed to a compatible `ti.types.ndarray(...)` kernel argument and to Graph or LinearOperator providers that publish the required runtime-storage capability. The view exposes `provider`, `device`, `allocation_bytes`, `closed`, and `close()`.

The supported device matrix is:

| Active Forge backend | Accepted DLPack device | Result |
| --- | --- | --- |
| CPU (`x64`/`arm64`) | CPU, CUDA host memory | Managed direct binding |
| CUDA | CUDA, CUDA managed memory | Managed direct binding |
| Vulkan | None | Rejected; a DLPack pointer does not carry the Vulkan allocation and semaphore contract |
| Any backend | A different compute device | Rejected; no implicit transfer |

Current DLPack execution requires writable compact AOS storage with a proven byte range. Negative strides, broadcast or overlapping mappings, noncompact external affine layouts, and gradient bindings are not accepted. `access="readwrite"` is the current executable mode.

For CUDA producers, Forge requests the capsule for its CUDA stream according to the DLPack protocol. The capsule deleter is retained by the managed owner until `view.close()`, runtime finalization, or safe deferred retirement after in-flight work. Closing a view after `ti.reset()` is safe. Applications must not concurrently mutate the same allocation through another framework unless that framework participates in a compatible stream or semaphore ownership protocol.

## Raw Vulkan-CUDA allocation import

An external Vulkan producer can export a dedicated buffer allocation and two
binary semaphores, then expose typed CUDA views without a copy:

```python
import taichi_forge as ti

ti.init(arch=ti.cuda)
allocation = ti.interop.import_external_allocation(
    "vulkan_cuda",
    memory_handle,
    allocation_bytes=buffer_bytes,
    device_uuid=ti.interop.current_cuda_device_uuid(),
    ready_for_cuda_handle=vulkan_to_cuda_handle,
    ready_for_vulkan_handle=cuda_to_vulkan_handle,
)
positions = allocation.view(
    dtype=ti.f32,
    shape=particle_count,
    element_shape=(3,),
    offset_bytes=positions_offset,
)
```

The producer signals `ready_for_cuda_handle` before CUDA access and waits on
`ready_for_vulkan_handle` before reusing the allocation. Windows accepts
`opaque_win32`; Linux accepts `opaque_fd`. The memory and semaphore handles
must be distinct. Preflight validation failures leave ownership with the
caller. Once native import begins, Forge consumes all supplied OS handles even
if CUDA import later fails; the external Vulkan allocation and semaphore
objects themselves remain producer-owned.

The current provider accepts dedicated buffer memory, compact AOS typed-offset
views, and read-write access. Multiple views of one allocation share one
synchronization-domain identity. Omitting the semaphore pair requires
`allow_unsynchronized=True`; this is an explicit unsafe-mode opt-in, and the
caller must guarantee exclusive access. `allocation.close()` retires its base
owner, while existing views keep the imported mapping alive until their
in-flight leases and view owners retire.

## Kernel and Graph execution

Ordinary kernel submission resolves the storage owner and byte range, acquires a generation-qualified lease, and binds the existing allocation. GPU work retains the lease until completion.

A Graph submission groups all managed external arguments by synchronization-domain identity. It acquires each domain once before the submission and releases domains in reverse order after enqueue or failure. This coarse access epoch avoids per-kernel semaphore traffic when several typed views share one producer allocation.

Compact Program-owned storage remains eligible for CUDA Graph capture. Managed external storage has a stable replay identity but is not captured into a CUDA Graph; CUDA uses the ordinary zero-copy fallback. CPU ordinary dispatch and Vulkan command replay retain the same storage and result contract. General external affine views remain unsupported.

## CUDA-Vulkan display sharing

When the Taichi compute backend is CUDA and GGUI renders through Vulkan, ordinary `canvas.set_image(field_or_ndarray)` automatically attempts the shared path:

1. Vulkan allocates an exportable packed-RGBA8 storage buffer.
2. CUDA imports the same allocation.
3. The image-pack kernel writes directly into that allocation.
4. CUDA and Vulkan exchange ownership with external semaphores.
5. Vulkan samples the storage buffer in the normal GGUI render submission.

After the initial handoff, one Vulkan render submission both consumes the completed CUDA frame and releases the allocation for the next CUDA write. No device-to-host round trip, same-frame CUDA-to-Vulkan buffer copy, or default `ti.sync()` is added. Shared allocations are reused through the bounded renderer in-flight slots.

The automatic path checks external-memory support, external-semaphore support, and CUDA/Vulkan physical-device identity. If qualification fails, `canvas.set_image()` preserves its existing API and uses the established staging path. Host NumPy images continue to use the host RGBA8 path; Vulkan-native textures and compatible packed buffers keep their native paths.

Use the display statistics to verify the selected path:

```python
window.reset_display_stats()
canvas.set_image(image)
window.show()
stats = window.get_display_stats()
print(stats["zero_copy_render_submissions"])
print(stats["last_render_zero_copy"])
```

`zero_copy_render_submissions` counts actual graphics submissions that consumed a CUDA-Vulkan shared allocation. It is separate from `submitted_frames`, which describes display-loop submissions.

## Compatibility behavior

The historical external-array APIs remain source compatible. Their implementation follows this policy:

- C-contiguous NumPy arrays on CPU keep the synchronous direct ABI, avoiding managed-owner registration on every small call.
- Existing noncompact or otherwise incompatible host arrays retain their established copy fallback.
- Qualified asynchronous device producers can be represented by a managed DLPack owner so launches retain the allocation and follow the runtime access epoch.
- `from_dlpack()` remains source compatible and now enters the same
  `from_external()` owner/view protocol. If a historical provider cannot
  satisfy that managed protocol, its established adapter behavior remains
  available. Explicit imports never fall back to a copy.

When eager CUDA kernels take temporary DLPack arguments, Forge records a
stream completion for a batch of imports. Subsequent batches release owners
whose GPU work has finished. Memory use follows the outstanding work and the
current batch. Use `ti.sync()` when the application needs to drain the final
batch. A CUDA DLPack producer must accept the consumer stream on export.

For eager Torch code on a non-default CUDA stream, order the output as well
as the input. In this example Torch has prepared both tensors on `caller`.
Forge submits to the legacy default stream. Both waits enqueue GPU events,
so Torch can consume the result without a host synchronization.

```python
caller = torch.cuda.current_stream(x.device)
default = torch.cuda.default_stream(x.device)
default.wait_stream(caller)
try:
    with torch.cuda.stream(default):
        my_kernel(x, out)
finally:
    caller.wait_stream(default)
result = out.sum()  # enqueued on caller
```

## Borrowing a batch of Torch CUDA tensors

For a manual forward or backward pass, supply pairs of free, void kernels and
positional arguments. Inputs must already be ready on the current Torch
stream. Forge checks the batch, records allocator use, orders its ordinary
default-stream launches and returns the dependency to that same caller stream.
A non-default caller pays one event wait in each direction per batch. There is
no extra host wait for the handoff. A submission error can leave a prefix of
the batch enqueued. The return dependency also covers that prefix.

```python
import torch
import taichi_forge as ti


@ti.kernel
def add(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1), b: ti.f32):
    for i in x:
        y[i] = x[i] + b

ti.init(arch=ti.cuda, enable_fallback=False)
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    tmp, out = torch.empty_like(x), torch.empty_like(x)
    ti.interop.launch_torch_batch([(add, (x, tmp, 1.0)), (add, (tmp, out, 2.0))])
    result = out.sum()
```

Use compact Torch-allocated CUDA tensors on the current device (matched by
UUID), dense Forge ndarrays without gradients and numeric scalars. A `ti.template()`
selector can be a built-in `bool`, `int`, `float` or `str`. Check
`string_templates` in Torch CUDA capabilities before using a string.
Each distinct selector can compile a specialization. Use a bounded set
of modes. Runtime scalar arguments still require numbers. Pointers, logical extents and scalar values are rebound on every
call. Specialization metadata can be reused after a storage replacement.
Default calls reject noncompact tensors, borrow directly and return
`None` on success. For externally
owned memory use its managed interop protocol. Torch's allocator cannot
protect an independent owner's lifetime.

The caller owns differentiation. Pass detached tensors or run under
`torch.no_grad()`, save required values with `ctx.save_for_backward` and
supply the backward computation. Ordinary pointer writes do not update
Torch version counters. Use fresh outputs and avoid overwriting saved values.
Forge AD, printing, returned scalars and CUDA Graph capture are excluded.
Inspect `ti.interop.capabilities()["providers"]["torch_cuda"]` for the
backend and native binding requirements. Runtime checks still apply.

The `cached_array_shapes` capability allows up to two shape layouts
per kernel for Torch-only arrays. With `cached_mixed_shapes`, an independent
cache holds up to eight layouts for batches containing Forge arrays,
including mixtures with Torch tensors. Pipeline calls and explicitly
packed inputs can use the compact layouts too. Reuse requires the same
compiled kernel and all logical shapes. Each call checks layouts and
protected ranges and creates a fresh launch context. Torch pointers and
byte counts, Forge allocation references and element counts, and scalars
are bound again. Without the corresponding native binder, the batch falls
back to binding each argument individually.

The Python layout also remembers the most recent native element type
and rank per slot. It holds no user buffers. The device index comes
from the UUID match. Every submission queries the current streams and
checks the actual arrays, including replacements with the same shape.

A later argument or a stream handoff can run Python after the first
kernel was bound. If it adds a reservation, Forge checks the original
slots again before running any command. For example, a new read of the
last output can block the batch before an earlier clear. Pending reads
remain available on rejection. Once execution starts, an error can
leave partial writes. Keep bindings stable throughout the batch and
order independent work through its last use.

A Torch hook may also save a value **after** the first clear or input
copy. With `batch_reentrant_reservations`, the batch checks new reservations
before later kernels and individual clears, including after input packing.
A read of an already completed output is allowed if no later write overlaps
it. A native target exported mid-batch can no longer be cleared through
an unversioned native write. These checks cover boundaries between operations.
Callers still own ordering inside a Torch operation and writes outside Forge.

Catch `ti.interop.TorchCudaReservedWriteError` (a `RuntimeError`) to identify
a possible write to a reserved range. A late failure leaves earlier work
submitted and consumes active deferred inputs. Finish the reader on its
collecting stream and recreate consumed inputs before any retry. Replay only
a known restartable operation or restore the affected state first. The
exception alone cannot tell you how far the batch ran.

Run `python benchmarks/torch_cuda_batch_reentry.py` to compare three ways
to observe a workspace before its next write. With a protected borrow, the
example consumes the saved value and resubmits just the blocked final kernel.
When the save can be redirected, `torch_cuda_saved_group(protect=True,
snapshot=(value,))` copies overlapping saves and reports `snapshot_bytes`.
An explicit clone also preserves the gradient. Both copy paths avoid
resubmission. A snapshot does not redirect a separate fixed workspace alias.

Run `python benchmarks/torch_cuda_mixed_batch.py` to time alternating
shapes with six native arrays, a Torch input and a Torch output. Compare
the same command on the default stream and on a separate caller stream.

### One stream handoff for a mixed batch

Use `ti.interop.torch_cuda_device()` after CUDA initialization to find the
Torch device by UUID. It does not select a device. Query again after
reset. A missing match raises even on a single GPU. Check `device_query`
and `submission` under `ti.interop.capabilities()["providers"]["torch_cuda"]`.

For a mixed Torch and Forge operation that returns fresh Torch results,
use `torch_cuda_call(operation, *inputs, device=None, reads=())` (capability
`submission_call`). Start on the matching device with inputs ready on
the current stream. The optional device argument checks that match.
The operation runs on the Forge default stream. The two streams exchange
dependencies once around the whole call. Nesting on the default stream
adds no edges. Forge registers every returned tensor with the caller
before handing the results back.

```python
@ti.kernel
def add_one(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        y[i] = x[i] + 1.0


def mixed_step(x):
    tmp = torch.empty_like(x)
    ti.interop.launch_torch_batch([(add_one, (x, tmp))])
    squared = tmp.square()
    result = torch.empty_like(squared)
    ti.interop.launch_torch_batch([(add_one, (squared, result))])
    return result, None, tmp[::2]


device = ti.interop.torch_cuda_device()
with torch.cuda.stream(torch.cuda.Stream(device=device)):
    x = torch.full((64,), 3.0, device=device, dtype=torch.float32)
    result, unused, diagnostic = ti.interop.torch_cuda_call(mixed_step, x, device=device)
    assert result.eq(17).all() and unused is None
    assert diagnostic.eq(4).all()
```

- Pass ready read-only Torch CUDA tensors positionally. The operation
  receives them unchanged. Return a tensor or a flat tuple containing at
  least one tensor. Inputs and tuple entries may include `None` for unused
  gradients. Use dense strided Torch-owned storage. Views of new results
  can share an allocation. Input aliases, foreign storage and nested
  results are rejected. Forge can check declared inputs but cannot detect
  every hidden alias. Keep private buffers private and return only fresh
  results. Kernel layout checks still apply. No implicit packing, device
  transfer or graph capture occurs.
- For an open-ended body, use
  `with ti.interop.torch_cuda_submission(device, inputs=(x,)) as caller:`.
  When `caller` is not `None`, call `result.record_stream(caller)` for
  every escaping Torch output before exit. This lower-level form does
  not inspect outputs. Both forms reserve declared inputs against checked
  writes until the return edge. Forge save hooks also check the versions
  of overlapping declared inputs, including saves through DLPack aliases.
  Use explicit snapshots for values that must survive overwrites.
- Registration covers allocator lifetime on the entering stream only.
  To hand a result to another stream, use `workers.apply` or order the
  work and register that stream too. Join side work inside the operation
  on all exits. Protect saved values and shared workspaces separately.
  For saves made inside the operation, create the group there. Use
  `consume()` on that default stream or request fresh gradients from the
  caller with `group.call_backward()`. In a pipeline, declare shared
  accesses on the enclosing stage and use `consume()` there.
- Exceptions after partial work still return a dependency. If a return
  fails, the handoff synchronizes the issuing stream before propagating
  the error. A worker group that cannot record an event drains that worker.
  If the final join fails, it waits for recorded prefixes for both native
  storage and caller work. These recovery waits require a working CUDA
  context and do not undo writes.

Run `python benchmarks/torch_cuda_submission.py` with `--depth 1` and
`--depth 6`, then repeat with `--reverse`. Use `--default` to measure the
case where both streams already coincide.

If the operation builds a workspace, use `--depth 12 --scratch` to compare
fresh and reused native arrays. Both run two Forge kernels per link.
The fresh path allocates an intermediate at every link. The reuse path
allocates once before timing. Each round swaps which path runs first.
The paired difference includes allocation, initialization, diagnostics
and retirement. Reuse works here because the second
kernel is the last reader and all native accesses share the Forge stream.
Torch peak memory excludes that intermediate. The default benchmark has
one Forge kernel per link.

On Python 3.11 and later, `torch_cuda_call` and `torch_cuda_submission`
can reuse the formatting of common stack frames while a submission builds
arrays. Each allocation still gets its current source and call stack.
This saves host work when allocations repeat within a submission. A
worker that invokes `torch_cuda_call` gets the same benefit inside that
call. A worker scope alone does not enable it. Keep capacity decisions,
saved values and outstanding readers in the workspace's lifetime plan.

### Declaring reads from a closure or workspace

If a mixed call reads camera fields, targets or an incoming gradient
through a closure, pass those tensors in `reads`. They are checked and
registered as part of the same handoff, without changing the operation's
arguments. The open-ended form also accepts
`torch_cuda_submission(device, inputs=(x,), reads=(label, weights))`.
Check `submission_reads` and, for native views, `submission_native_views`.

```python
def weighted_error(x, label, weights):
    def evaluate(value):
        return (value - label).square() * weights

    return ti.interop.torch_cuda_call(evaluate, x, reads=(label, weights))


storage = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 128))
label, weights = storage[::2], storage[1::2]
label.fill_(1)
weights.fill_(3)
caller = torch.cuda.Stream()
caller.wait_stream(torch.cuda.default_stream())
with torch.cuda.stream(caller):
    x = torch.full((64,), 3.0, device="cuda")
    result = weighted_error(x, label, weights)
    assert result.eq(12).all()
```

- Pass a tuple or list of ready, read-only CUDA tensors or `None`. Use
  Torch-owned storage or views sharing the original storage of a Forge
  CUDA ndarray exported by this runtime. Slices and detached aliases
  work even after dropping the original array. A separate DLPack wrapper
  or an export from an earlier runtime is rejected, even at the same
  address. Positional inputs still require Torch-owned storage.
- Additional views share allocator registration for the same Torch
  storage. Each declared span remains guarded separately through the
  return dependency. Strided spans include gaps. The native allocation
  lease covers uses ordered on the Forge default stream. There is no
  layout copy. Declare every actual read and keep bindings stable.
  Checked writes cannot overlap a reservation. `torch_cuda_call` rejects results
  sharing input storage, even outside the declared span. The lower-level
  `torch_cuda_submission` does not inspect results.
- The caller still orders earlier producers and later readers. Ordinary
  Torch writes bypass these checks. Use saved-value protection for
  backward and declare reads again in that submission. Do not use this
  to authorize hidden writes or launches on unjoined streams.

Run `python benchmarks/torch_cuda_submission_reads.py` with and without
`--native` and `--reverse` to compare manual registration, explicit copies
and a single declaration on the caller stream.

### Clearing mixed CUDA buffers between kernels

With `batch_zero`, use `ti.interop.torch_cuda_zero(*buffers)` for a
standalone clear. In a batch pass the function itself with a tuple or list
of buffers. For example, two views share scratch space and accumulate into
one output. Clearing both buffers again before the second view would lose
the first contribution.

```python
@ti.kernel
def visit(tmp: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in dst:
        tmp[i] += value
        dst[i] += tmp[i]


device = ti.interop.torch_cuda_device()
caller = torch.cuda.Stream(device=device)
scratch = ti.ndarray(ti.f32, 64)
zero = ti.interop.torch_cuda_zero
with torch.cuda.stream(caller):
    total = torch.empty(64, device=device, dtype=torch.float32)
    ti.interop.launch_torch_batch([
        (zero, (scratch, total)),
        (visit, (scratch, total, 2.0)),
        (zero, (scratch,)),
        (visit, (scratch, total, 3.0)),
    ])
    assert total.eq(5).all()
```

- All commands and clear destinations are prepared before submission.
  The batch executes in order with one stream handoff. A later packed
  input sees the clear. Clearing does not count as packing. A pipeline
  `pipe.launch_batch` tracks these writes in the same stage as the kernels.
- Use dense Forge CUDA arrays without gradients or detached Torch CUDA
  tensors with version counters. Torch destinations must use Torch-owned
  storage or a current canonical Forge export. Noncompact Torch views must
  have provably non-overlapping elements. Gaps are conservatively protected.
  No conversion, layout copy or implicit fallback. Keep bindings stable.
- Checked writes cannot clear active reservations or protected saves.
  Clearing an exported native array also updates the canonical Torch
  version. Independent foreign aliases and raw writes remain outside the
  checks. Use a protected save group when backward depends on earlier values.
- Repeating the same tensor object within a multi-command batch shares
  allocator registration. Every argument still gets its own access checks.
  A later batch registers again. If execution fails after submission begins,
  some buffers may already have changed. Reinitialize or retire that
  workspace before reuse.

Compare checked alias access, standalone clears and interleaved commands
with `python benchmarks/torch_cuda_batch_zero.py`. Add `--submission` when
an outer scope already orders the whole operation, and `--reverse` to
reverse the starting order.

### Packing noncompact read-only inputs on request

Calling `.contiguous()` before the batch can copy stale data if an earlier
kernel in that batch updates the source. Reuse the earlier `add` kernel and
buffers. Pass the strided view directly and let Forge copy it just before
the second kernel.

```python
with torch.cuda.stream(stream):
    selected = x[::2]
    short = torch.empty_like(selected)
    copied = ti.interop.launch_torch_batch(
        [(add, (x, tmp, 1.0)), (add, (tmp[::2], short, 2.0))],
        pack_inputs=True,
    )
    assert copied == selected.nbytes
    torch.testing.assert_close(short, selected + 3)
```

- Pass `pack_inputs=True` to `launch_torch_batch` or `pipe.launch_batch`
  only if the batch permits layout copies for all noncompact read-only
  inputs. Check the `input_packing` capability. Compact inputs still bind
  directly. There is no dtype conversion, device transfer or automatic detach.
- Forge checks the whole batch before submission. Only proven reads may
  be packed. Noncompact outputs, in-place operands and unknown effects
  fail, as do packed inputs overlapping a possible write in the same
  kernel. Spans include stride gaps. For noncompact outputs, provide a
  compact destination and explicitly order and protect the writeback.
- The pipeline tracks the original input spans. After prior writes and
  waits, Forge copies on the default stream before launching the consumer.
  Repeated uses of one tensor object in a command share a copy. Later
  commands can reuse scratch storage and always refill it. Success returns
  total logical bytes copied, including refills. Peak memory can differ.
  Scratch data only serves the kernel. Protect backward saves separately.
- For selective permission, keep strict mode and pack only the permitted
  inputs once ready. Do not substitute a temporary for the original output.
  Reserve delayed reads or otherwise protect the source until consumption.

Run `python benchmarks/torch_cuda_input_packing.py` to compare publication,
Torch pooling and Forge consumption. When layouts can change, try a
`planar` consumer or an `aligned` RGB producer. The latter adds a batch
axis to HWC data before moving the channel axis, then checks that the
pooled result actually yields a compact vector view. Checking only the
input channels-last flag is insufficient. With fixed layouts, compare
explicit packing in Torch against batch packing.

For a one-dimensional example, run `python benchmarks/torch_cuda_spectral_step.py`.
Forge forms the residual of a Torch FFT blur, then consumes its gradient.
Inspect the actual stride. If the real gradient occupies every second
element, strict binding rejects it. Allow packing for a read-only input
or write a kernel that takes a compact span and indexes only `i * stride`.
Use the latter only when you control the whole span, including gaps, and
the final index fits the kernel index type. The example also compares
manual events with `torch_cuda_access` as the worker changes each step.
Release completed graphs before switching workers to avoid keeping a
leaf accumulator from an earlier stream alive.

### When can I write to a view again?

Before submitting, identify the **bytes each kernel can write**, including
writes through other views and any prefix that could run before an error.
Stream order protects pending reads. Allocator tracking delays reuse after
release. Neither preserves the value for a future backward pass.

Treat every range needed by a live backward pass as read-only, even for
a constant with `requires_grad=False`. For compact tensors on the same
device, compare the half-open ranges `[data_ptr(), data_ptr() + nbytes)`.
Different start addresses can still overlap. Reading the saved range or
writing a disjoint output with Forge is safe when stream order is satisfied.
Using `add` and `stream` from above, multiplication saves the weights for
the derivative with respect to `u`.

```python
with torch.cuda.stream(stream):
    buf = torch.arange(16, device="cuda", dtype=torch.float32)
    weights = buf[:8]
    u = torch.ones_like(weights, requires_grad=True)
    loss = (u * weights).sum()
    ti.interop.launch_torch_batch([(add, (u.detach(), buf[8:], 1.0))])
    (du,) = torch.autograd.grad(loss, u)
    torch.testing.assert_close(du, torch.arange(8, device="cuda", dtype=u.dtype))
```

An output of `buf[4:12]` would overwrite four saved weights, even though
the kernel reads from a separate source. By default Forge cannot detect this dependency.
The loss can stay unchanged while gradients silently change. `detach()`,
`no_grad()` and `contiguous()` on an already compact view offer no isolation.
Torch in-place operations can instead invalidate a shared version counter
even for disjoint slices.

Reuse the bytes only after the final consumer has been ordered before
the write. Include repeated backward calls with `retain_graph=True` and
other live graphs. If uncertain, use independent output storage or defer
the write. If overwriting is essential, explicitly clone the value **before**
the operation that saves it and use that snapshot in the operation.

### Protecting values needed for backward

Wrap the forward operations that save shared inputs in
`ti.interop.torch_cuda_saved_values()`. The default borrows without copying.
Each actual CUDA save stays protected until autograd releases it, including
after scope exit, a completed event or a backward with `retain_graph=True`.
Submitting `write` before the first backward below would reject the entire
batch before launch. The second forward explicitly permits a snapshot.

```python
with torch.cuda.stream(stream):
    buf = torch.full((16,), 2.0, device="cuda")
    u = torch.ones_like(buf[:8], requires_grad=True)
    with ti.interop.torch_cuda_saved_values() as saves:
        loss = (u * buf[:8]).sum()
    assert saves.saved_count == 1 and saves.snapshot_bytes == 0
    write = [(add, (u.detach(), buf[4:12], 6.0))]
    with saves.consume():
        (du,) = torch.autograd.grad(loss, u)
    ti.interop.launch_torch_batch(write)
    torch.testing.assert_close(du, torch.full_like(u, 2.0))

    expected = torch.tensor([2.0] * 4 + [7.0] * 4, device="cuda")
    with ti.interop.torch_cuda_saved_values(snapshot=(buf[:8],)) as saves:
        loss = (u * buf[:8]).sum()
    assert saves.snapshot_count == 1 and saves.snapshot_bytes == 32
    ti.interop.launch_torch_batch([(add, (u.detach(), buf[:8], -1.0))])
    with saves.consume():
        (du,) = torch.autograd.grad(loss, u)
    torch.testing.assert_close(du, expected)
```

- Select compact tensors or eligible Forge arrays with `snapshot=(buffer,)`.
  Each overlapping save copies the **entire saved tensor**. Other saves
  remain borrowed. Strided saves conservatively include gaps in the address
  check. Keep bindings and sizes fixed inside the scope. The cumulative CUDA
  counters `saved_count`, `snapshot_count` and `snapshot_bytes` count saves,
  snapshots and logical bytes copied for snapshots. Operator workspaces are
  separate.
- A custom backward may read both `ctx.saved_tensors` and a detached
  input kept in a workspace. A hook snapshot redirects only the former.
  Overwriting the input can leave the loss unchanged and corrupt gradients.
  Keep the original storage read-only until the last workspace read is
  ordered before its reuse. With no snapshot, a matching live save blocks
  checked writes for its own lifetime. A workspace alone creates no guard.
  For early reuse, pass `op(x.clone())` with gradients enabled and use that
  clone for every workspace reference to the input. Count this allocation
  separately from `snapshot_bytes`. The operator still owns workspace
  lifetime and stream ordering.
- Saving does not order streams. Run forward on a stream with ready inputs.
  Wrap each backward on that same stream in `with saves.consume():` to hold
  pending storage through the return edge to the Forge default stream, even
  on exceptions. Submitted writes are never rolled back. For fresh outputs,
  use `with saves.consume(pipeline=pipe, reads=(late,)):` around
  `torch.autograd.grad` when the combined set of saves and additional inputs
  is nonempty, satisfies the pipeline layout rules and covers all shared
  reads. This registers one read
  stage. Declare existing gradient destinations in `writes`. Other hidden
  writes still require explicit ordering.
- Checks cover direct array arguments of ordinary CUDA kernels, strict
  batches, common mutations of exported arrays and declared
  `pipe.access(writes=...)` stages. Overlapping arguments require a read-only
  proof. Managed external writes with unknown addresses may also be refused.
  Torch version checks remain active for in-place mutations. Independent
  pointer aliases and third-party writers can
  bypass protection. Declare possible writes before submission or explicitly
  snapshot. A declaration alone cannot establish completion on another queue.
- Use one device and submission thread. This feature occupies Torch
  `saved_tensors_hooks` and requires dense strided tensors. Avoid combining
  it with other save hooks, checkpointing, capture or runtime reset. Narrow
  the scope to keep hook cost low. Run `python benchmarks/torch_cuda_saved.py`
  to compare explicit events, immediate and staged ordering, and copy costs
  for early overwrite.

### Retiring a replaced CUDA workspace

Look for `retirements` in the Torch CUDA capabilities. When a workspace
grows, a reader may still be using the previous allocation. If no future
submission will touch it, a bounded queue can hold the owner and run its
host cleanup after the last declared uses. Keep the existing synchronized
close path when those uses are unknown.

```python
class Scratch:
    def __init__(self, size):
        self.array = ti.ndarray(ti.i32, size)
        self.view = ti.interop.torch_cuda_view(self.array)

    def close(self):
        self.array = self.view = None


reader = torch.cuda.Stream()
with torch.cuda.stream(torch.cuda.default_stream()):
    with ti.interop.torch_cuda_retirements(limit=4) as queue:
        scratch = Scratch(1024)
        scratch.view.fill_(7)
        reader.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(reader):
                total = scratch.view.sum()
            queue.defer(scratch.close, streams=(reader,))
        except BaseException:
            reader.synchronize()
            raise
        del scratch
    assert total.item() == 7168
    assert queue.pending == 0
```

- Order each reader after its producer. After the final submissions, pass
  a bound method or a closure that holds the old owner. The queue records
  events on the Forge default stream, the current stream and any extra
  streams in `streams`, once per distinct stream. Later work is outside
  these events. The example waits locally on error while it still owns
  the input. If completion cannot be established, retain the affected
  resources and stop using them until recovery.
- `defer` transfers responsibility only on successful return. If it raises
  (including during an older cleanup), keep the new candidate under caller
  ownership. Do not close it early. Never retire a workspace that a saved
  graph or another module can submit again. A released lease alone does
  not establish GPU completion. `defer` does not check tensor aliases
  or repair a partially written workspace.
- Use independent callbacks on one submitting thread and device. A callback
  runs with the Forge default stream current and may run before earlier
  callbacks. It must not reenter the queue. The default limit is eight
  accepted callbacks, regardless of allocation size. At capacity the queue
  polls and, only if still full, waits for the oldest entry. `collect()`
  runs ready callbacks without waiting on events and returns their count.
  A callback can itself block. `drain()` waits for all entries and also
  runs on exit, including exceptions.
- An event failure leaves its callback pending. Keep the queue and retry
  `drain()` after recovery, before runtime reset. An invoked callback is
  never repeated, even on failure. Drain attempts the other entries
  before propagating the first failure. `pending` counts queued callbacks.
  `capacity_waits` and `drain_waits` count attempted event synchronizations,
  including failures, without additional probes. None measures elapsed
  time, allocator reuse or physical release.

#### Submitting the last reader with the cleanup

With `retirement_final_read`, the queue can take care of a single final
worker read. Using the same `Scratch` class, replace the manual wait, stream
switch and error drain above with the following code.

```python
reader = torch.cuda.Stream()
with ti.interop.torch_cuda_retirements(limit=4) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    with queue.final_read(reader, scratch.close, reads=(scratch.array,)) as (values,):
        total = values.sum()
    del scratch, values
assert total.item() == 7168
```

- Choose the worker and provide inputs ready on the current or Forge
  default stream. The worker waits for both producers as needed. Submit
  all last reads of the retiring owner on this worker. The queue keeps
  one completion event for this prefix and does not make either producer
  join the worker. The result above is used only after draining. Arrange
  a separate handoff for earlier use of results.
- Pass a nonempty tuple or list of dense Forge arrays or detached Torch
  CUDA tensors with version counters. Use Torch-owned storage or current
  canonical Forge exports. Strided views keep their layout. There is no
  packing. The declared spans include gaps. Existing saves, reservations
  and active writes on those spans prevent admission. The queue pins
  them and excludes checked writes until collection, then releases the
  guards before invoking cleanup on the default stream.
- Transfer only an independent owner with no other outstanding or future
  uses. These checks cannot find unrelated aliases, hidden graph uses,
  direct Torch writes or resources outside the declared ranges. Do not
  rebind, resize, save for backward or submit new accesses. Use `defer`
  for already submitted work with known last uses on several streams.
- The queue makes room before entering the body. Ownership transfers
  only on successful scope exit. On partial failure the queue attempts
  to synchronize the worker before propagating the error. If that wait
  also fails, the original error chains the wait failure. Keep the owner
  and queue and retry `drain()` before reuse. This pending entry holds
  the guards and owner but never invokes the rejected cleanup. In this
  recovery case the queue may wait for the entire worker stream.

At limit one, `final_read` waits for capacity before starting the next
reader. A manual `defer` can already have submitted another reader by
then. Use the benchmark’s `admitted` control for the same ordering.

Run `python benchmarks/torch_cuda_retirements.py` with `--limit 1` or
`--limit 4`, with and without `--cycles 0`. The comparison includes the
final drain and checks the readers' sums after the old buffers are cleared.

#### Using a fresh result before cleanup

With `retirement_final_call`, use `final_call` under the same last-reader
and admission rules. The queue and the result share one worker event.

```python
reader, consumer = torch.cuda.Stream(), torch.cuda.Stream()
with ti.interop.torch_cuda_retirements(limit=4) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    ticket = queue.final_call(reader, lambda x: (x.sum(), None, x.max()), scratch.array, cleanup=scratch.close)
    del scratch
    with torch.cuda.stream(consumer):
        total, _, peak = ticket.join()
        score = total + peak
    assert queue.pending == 1
    torch.cuda.current_stream().wait_stream(consumer)
assert score.item() == 7175
```

- Submit all reads on the selected worker. Return a detached, dense Torch
  CUDA tensor allocated there, or a flat tuple with at least one such
  tensor and optional `None` entries. Do not retain inputs or results.
  Input aliases, external allocations and gradients are rejected. The
  checks cannot prove where an unrelated tensor was allocated. Use
  `final_read` for a side effect without a fresh result.
- Call `join()` once on the consuming stream, on the submitting thread
  and runtime. It orders that stream after the worker prefix and registers
  the results with the Torch allocator. A failed wait or registration
  can be retried without rerunning the operation. The example explicitly
  orders a second consumer before reading the score. For independent
  read-only consumers of the same output, see `queue.adopt_result` below.
- Joining does not wait on the host or release the input. Only collection
  or drain (including capacity handling) can run cleanup. The ticket
  remains usable after cleanup. Bound the number of outstanding results
  separately. Dropping a ticket discards its result and leaves cleanup
  with the queue.

Run `python benchmarks/torch_cuda_final_call.py` to compare with an extra
manual event and allocator registration under the same input protection.

#### Returning input views to a consumer chosen later

With `retirement_final_borrow`, the worker can return views of its inputs.
The worker event makes them ready. Cleanup must also wait for the actual
last reader. The queue holds the input guards across both stages.

```python
device = ti.interop.torch_cuda_device()
if torch.cuda.current_device() != device.index:
    raise RuntimeError(f"Select the Forge CUDA device {device} first")
worker = torch.cuda.Stream(device=device)
with ti.interop.torch_cuda_retirements(limit=2) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    ticket = queue.final_borrow(worker, lambda x: (x[::2], x.max()), scratch.array, cleanup=scratch.close)
    del scratch
    consumer = torch.cuda.Stream(device=device)
    with torch.cuda.stream(consumer):
        with queue.consume(ticket) as ((part, peak),):
            score = part.sum() + peak
            del part, peak
    torch.cuda.current_stream().wait_stream(consumer)
assert score.item() == 3591
```

- Use the existing last-reader rules for input ownership and producer
  readiness. The queue checks the current Torch device against the Forge
  runtime UUID and checks the explicit worker device. `consume` selects
  the current stream **on entry**. Stream identity and device agreement
  cannot identify previous writes on other streams. Order those first.
  For external streams, wrap the actual handle on its known device and
  keep its owner alive through cleanup and any recovery. A wrapper does
  not establish the provenance of a raw handle.
- Return at least one nonempty, detached, same-dtype view covered by a
  declared read. The queue checks storage identity and element coverage,
  including holes in strided inputs. A flat tuple may also contain fresh
  detached Torch allocations made on the worker and `None`. No implicit
  copies or foreign alias rebinding. For an independent lifetime, clone
  the view explicitly and use `final_call`.
- `queue.consume(*tickets)` yields one result per ticket in order. Issue
  all final reads in this scope on its stream. Do not save, mutate, retain
  or forward the views beyond it. Any internal streams must return to the
  consumer before exit. Do not reenter the queue. The batch shares one
  consumer event. Collection releases the input guards only after it
  completes. A new result produced in the scope follows normal Torch
  stream and allocator rules.
- A failed entry can be retried or discarded. After entry the tickets
  are spent even on an exception. If recording fails, the queue tracks
  the entire consumer stream. Retain the queue and retry a failed drain.
- Open tickets count against capacity. `collect()` skips them. If all
  slots hold open tickets, admission fails before the next reader starts.
  Consume or `queue.discard(*tickets)` before calling `drain()`. Discard
  still waits for the worker at retirement. Queue exit automatically
  discards unused tickets, then drains. A dropped ticket alone does not
  free a slot.

Run `python benchmarks/torch_cuda_final_borrow.py` to compare a borrowed
slice with an explicit clone, including the cost of keeping the source
live for a late Forge batch.

#### Sharing a borrowed result across independent readers

With `retirement_fork`, call `queue.fork(*tickets)` before consuming those
tickets. It returns a tuple of additional single-use tickets in order.
The originals remain valid. All readers share the same result storage,
including any fresh worker outputs. The operation runs once. Forking
also reserves the fresh output spans against checked writes until
collection. Direct writes and undeclared aliases remain outside these
checks. A failed reservation publishes no additional tickets.

```python
device = ti.interop.torch_cuda_device()
worker, training, display = [torch.cuda.Stream(device=device) for _ in range(3)]
with ti.interop.torch_cuda_retirements(limit=1) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    first = queue.final_borrow(worker, lambda x: (x[::2], x.max()), scratch.array, cleanup=scratch.close)
    del scratch
    (second,) = queue.fork(first)
    with torch.cuda.stream(training), queue.consume(first) as ((part, peak),):
        loss = part.sum() + peak
        del part, peak
    assert queue.collect() == 0
    with torch.cuda.stream(display), queue.consume(second) as ((part, peak),):
        intensity = part.float().mean() / peak
        del part, peak
assert loss.item() == 3591 and intensity.item() == 1
```

Each reader chooses its stream when entering `consume` and waits for the
worker as needed. It need not wait for its siblings. To skip the display,
call `queue.discard(second)` instead of entering its scope. A failed
entry leaves its tickets available. A failure inside a consumer spends
only that batch. Do not use another ticket to retry a partially submitted
operation without accounting for its side effects.

One publication takes one capacity slot. Collection needs every ticket
consumed or discarded and every submitted reader finished. The queue
keeps the latest completion marker per consumer stream, even if another
reader is later discarded. With no submitted reader it waits for the
worker. A slow reader can therefore retain the entire input. Limit the
number of tickets separately. If a reader needs writable storage or an
independent lifetime, explicitly copy its slice inside its read scope.

Run `python benchmarks/torch_cuda_retirement_fork.py` with and without
`--cycles 0`. Compare independent Torch and Forge readers with a single
scope that manually orders the second reader through the first stream.
The hub control uses extra streams to manually join both readers without
routing the second through the first. The default workload includes an
existing backlog on the first stream.

### Choose additional readers during dispatch

Use `queue.readers(*tickets)` when one module needs to inspect a batch
before deciding how many other streams should read it. Check the Torch
CUDA capabilities `retirement_readers` and, for fresh output handoff,
`retirement_reader_call`. Keep `consume` for a single stream and `fork`
for separate modules whose read scopes can outlive this dispatch.

```python
device = ti.interop.torch_cuda_device()
worker, main, side = [torch.cuda.Stream(device=device) for _ in range(3)]
data = torch.arange(8, device=device, dtype=torch.int32)
with ti.interop.torch_cuda_retirements(limit=1) as queue:
    ticket = queue.final_borrow(worker, lambda x: (x[1::2], x.max()), data, cleanup=data.zero_)
    with queue.readers(ticket) as readers, readers.on(main) as ((part, peak),):
        if part.stride(0) > 1:
            pending = readers.call(side, lambda pair: pair[0].sum())
            first = peak * 2
            score = first + pending.join()
        else:
            score = peak * 2 + part.sum()
        del part, peak
assert score.item() == 30
```

- Entry spends the tickets and protects the input and fresh worker
  results. With no reads this acts like discarding those tickets. Other
  tickets from an earlier fork remain valid. Finish every nested scope
  before leaving `readers`. Do not reenter the queue during dispatch.
- Each `readers.on(stream)` yields the same read-only batch in ticket
  order. Omitting the stream selects the current stream at entry.
  The first visit on each stream waits for the original workers as
  needed. Nested readers are independent. They receive no ordering
  from a parent or sibling for any new data it produces. Declare every
  reader and keep external stream owners alive through cleanup and recovery.
  Use the submitting thread and the current Forge CUDA device. A raw
  handle cannot establish the device. Graph capture is unsupported.
- `readers.call(stream, operation)` passes one positional argument per
  ticket. Return a detached tensor allocated on this stream or a flat
  tuple of such tensors with optional `None` entries. Input aliases,
  including aliases of worker outputs, are rejected. Join once on the
  actual consumer stream, even after cleanup. This uses the same event
  as retirement. A subsequent read on the same stream cannot extend that
  join. Explicitly clone a value inside its scope to keep it independently.
- Never retain, modify or save borrowed results for backward. A version
  check cannot discover hidden work. Reader failure can leave work in
  flight. Collection still waits for the last recorded use on each stream.
  If recording fails, the queue tracks the whole affected stream. Retry
  a failed drain before reusing storage.

Run `python benchmarks/torch_cuda_retirement_readers.py` with and without
`--cycles 0` to compare a single stream, explicit result transfer and
a shared completion event. Use `--reverse` to reverse the starting order.

### Submit implicit Warp launches on the actual reader stream

Changing the Torch stream alone can leave NVIDIA Warp on a different
stream. Other modules can change Warp even if the Torch handle repeats.
The Torch CUDA capability `warp_stream_scope` advertises the scope.
Install the optional Warp dependency and initialize it before use.
This example assumes Forge and Torch already use the same CUDA device.

```python
import warp as wp

wp.init()
device = ti.interop.torch_cuda_device()
worker, reader = [torch.cuda.Stream(device=device) for _ in range(2)]
src = torch.arange(16, device=device, dtype=torch.float32)


@wp.kernel
def twice(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = 2.0 * x[i]


def run(x):
    with ti.interop.torch_cuda_warp_stream():
        y = torch.empty_like(x)
        wp.launch(twice, dim=x.numel(), inputs=[wp.from_torch(x), wp.from_torch(y)])
        return y


with ti.interop.torch_cuda_retirements() as queue:
    ticket = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    with queue.readers(ticket) as readers:
        pending = readers.call(reader, run)
assert pending.join().sum().item() == 128
```

- Enter **inside** an ordered access, worker or reader scope. On entry,
  Forge checks the current Torch stream, Warp primary device and Forge
  UUID and binds Warp as needed. Exit restores the previous device and
  stream, including on body failure. The scope adds no stream waits,
  transfers no data and manages no storage lifetime. Here the reader
  provides ordering and lifetime, and `join()` hands off fresh output.
- A single-stream plan can keep the Warp stream yielded by
  `with ti.interop.torch_cuda_warp_stream() as stream`. When reusing it
  or running backward, pass `expected=stream` to require the same device
  and stream. A different current Torch stream fails before submission.
  Keep the actual stream owner alive. A raw handle alone is insufficient.
- Submit all accesses on the selected stream inside the scope. Explicit
  side streams, later command replay and undeclared external writes need
  their own coordination. Graph capture is unsupported. Nest on one host
  thread and serialize independent changes to Warp's global device or stream.
- For a custom backward, use `torch_cuda_save_workspace` below to tie the
  plan lifetime to saved values. After `handle.unpack(ctx)`, enter the scope
  with the stream required by that plan. Reuse after save release still
  requires ordering. Release does not imply GPU completion. For logging
  alone, keeping detached losses can also avoid retaining the plan.

Run `python benchmarks/torch_cuda_warp_workspace.py` to compare keeping a
plan on the context, detaching history, and using a saved workspace.
Pass `--reverse` to reverse the starting order. Bytes count slope buffers only.

#### Look up a plan inside the active Warp scope

When a helper deeper in the call stack selects a stream-bound plan,
`current_torch_cuda_warp_stream(device)` returns the live Warp stream.
Check the Torch CUDA capability `warp_stream_query`. If you already have
the stream from scope entry, you can also pass it directly. The example
uses the `twice` kernel above.

```python
import warp as wp

wp.init()
device = ti.interop.torch_cuda_device()
worker = torch.cuda.Stream(device=device)


def plan_stream(x):
    return ti.interop.current_torch_cuda_warp_stream(x.device)


def evaluate(x):
    with ti.interop.torch_cuda_warp_stream(x.device):
        stream = plan_stream(x)
        assert (stream.cuda_stream or 0) == torch.cuda.current_stream().cuda_stream
        y = torch.empty_like(x)
        wp.launch(twice, dim=x.numel(), inputs=[wp.from_torch(x), wp.from_torch(y)])
        return y


x = torch.arange(16, device=device, dtype=torch.float32)
with ti.interop.torch_cuda_workers() as workers:
    y = workers.apply(worker, evaluate, x)
assert y.sum().item() == 240
```

- Both scope entry and lookup accept an optional Torch device for
  validation. The lookup checks the innermost scope on this host thread,
  the current runtime and both frameworks' active bindings. It raises
  outside the scope or if the device or stream changed. It never repairs
  a changed binding or inserts a wait. Use a nested scope to deliberately
  change streams and query again at the point of use.
- Keep the physical owner alive. A stream handle can be reused. When a plan
  outlives a call, keep its Warp stream and enter the next scope with
  `expected=plan.stream`. The application still owns cache keys, eviction,
  workspace lifetimes and serialization of shared launch parameters.
- For a joint backward, pass the enclosing protected saved group as
  `torch_cuda_workers(saves=group)`. If you collect worker saves separately,
  pass each record in `group.consume(also=...)` after joining. An outer
  `torch_cuda_saved_values()` alone misses saves under inner hooks.
  Run `python benchmarks/torch_cuda_warp_workspace.py --workers` to compare
  passing a stream and looking it up with two worker pools and two reverse
  passes. The benchmark uses a caller-stream view to join gradients before
  they reach a common leaf.

### Record now and submit after the readers exit

Warp's `record_cmd=True` builds a command. Its input still has to be
read when `launch()` runs. Use the Torch CUDA capability
`retirement_prepared_call` to give the queue a single future use.
Here the second stream is chosen after the recording scope closes.

```python
import warp as wp

wp.init()
device = ti.interop.torch_cuda_device()
worker, prep, late = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.arange(16, device=device, dtype=torch.float32)


@wp.kernel
def twice(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = 2.0 * x[i]


def build(x):
    with ti.interop.torch_cuda_warp_stream():
        y = torch.empty_like(x)
        cmd = wp.launch(twice, dim=x.numel(), inputs=[wp.from_torch(x), wp.from_torch(y)], record_cmd=True)

    def execute():
        with ti.interop.torch_cuda_warp_stream():
            cmd.launch()
        return y

    return execute


with ti.interop.torch_cuda_retirements(limit=1) as queue:
    ticket = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    with queue.readers(ticket) as readers:
        token = readers.prepare(prep, build)
    assert queue.collect() == 0
    pending = queue.submit(token, stream=late)
assert pending.join().sum().item() == 128
assert src.count_nonzero().item() == 0
```

- `readers.prepare(stream, build)` passes the same arguments as
  `readers.call`. Return a private zero-argument callable holding the
  recorded command and any scratch buffers. Keep all borrowed views
  read-only and confined to that callable and the reader scopes. A
  builder that fails before returning owns cleanup of its private state.
- After leaving `readers`, submit once on the same queue and thread.
  The current stream is the default for both stages. A different submission
  stream waits for preparation. Sibling readers and unrelated work on
  the preparation stream after recording supply no extra dependencies.
  Enqueue **all** uses in the callable on the selected stream and return
  fresh detached Torch outputs. Join once on the consuming stream.
- Keep private command parameters stable. Rebinding a shared launch for
  the next batch can redirect an earlier read even with both inputs alive.
  For a mutable cache, bind and launch together inside the returned
  callable. Honor any plan's stream restriction. Keep external stream
  owners alive. No graph capture, hidden replay or cross-device use.
- Failure before callable entry allows retry or `queue.discard(token)`.
  After entry the token is spent even on error. Queue exit discards
  unsubmitted tokens. Discard cannot undo work already enqueued. Cleanup
  still waits for recorded uses, including preparation. Finish or discard
  outstanding tokens before draining. Tokens share the original input
  slots and can block capacity.
- Call `queue.collect()` to drop private command state once its own last
  use finishes, even while another reader holds the same input. The
  return count only includes retired owners. Zero can still mean that
  scratch buffers were released. Collection polls without waiting. To
  bound outstanding commands separately, use command_limit below.

### Choose a future reader after inspecting the layout

Use `readers.defer_call(operation)` when the operation needs no GPU work
until submission. This requires `retirement_deferred_call`. You can decide
inside the first reader without reserving a second ticket in advance.

```python
device = ti.interop.torch_cuda_device()
worker, primary, late = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.arange(16, dtype=torch.float32, device=device)
with ti.interop.torch_cuda_retirements(limit=1) as queue:
    ticket = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    with queue.readers(ticket) as readers, readers.on(primary) as (view,):
        reduce = torch.amax if view.stride(0) > 1 else torch.sum
        token = readers.defer_call(reduce)
    result = queue.submit(token, stream=late)
assert result.join().item() == 15
assert src.count_nonzero().item() == 0
```

The operation gets the original publications in ticket order at submit
time. Bind mutable parameters and launch together there. Deferral itself
records no event. The selected stream follows each original producer
as needed. It does not inherit the first reader's work. Never close over
a borrowed view or a result that still depends on the first reader.
Use `prepare` for stream-ordered setup. Both paths use the same submit,
discard, error handling and output join rules.

Use `readers.call` for immediate work and `fork` for an independent ticket
before reading. Explicitly clone a view within its scope to release the
source early. Run `python benchmarks/torch_cuda_prepared_call.py` to
compare fork, copy and preparation. Add `--shared` to compare retaining
private commands with polling or deferring work on a long-lived input.
Use `--native` for Forge inputs and `--reverse` for reverse starting order.

### Limit outstanding calls on a long-lived input

`limit` counts owners. A single owner can have many readers. Set
`command_limit` separately to bound the number of `prepare`, `defer_call` and
`submit_read` operations sharing the queue. Check the Torch CUDA
capability `retirement_command_limit`. The default `None` leaves this
number unrestricted.

```python
device = ti.interop.torch_cuda_device()
worker, prep, late = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.arange(16, device=device, dtype=torch.float32)


def build(x):
    scratch = x.square()
    return lambda: scratch.sum()


outputs = []
with ti.interop.torch_cuda_retirements(limit=1, command_limit=2) as queue:
    last = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    for _ in range(8):
        (ticket,) = queue.fork(last)
        with queue.readers(ticket) as readers:
            token = readers.prepare(prep, build)
        outputs.append(queue.submit(token, stream=late).join())
        assert queue.pending_commands <= 2
    with queue.readers(last) as readers:
        tail = readers.call(late, torch.sum)
assert tail.join().item() == 64
assert torch.stack(outputs).eq(680).all()
assert src.count_nonzero().item() == 0
```

- Builders, open calls and spent calls awaiting collection count toward
  `pending_commands`. A call on several publications counts once.
  Unbounded reads such as `readers.call` and independent results held by your
  code are outside this limit. Bound buffer sizes and retained results separately.
- At capacity, registration polls completed commands without invoking
  input cleanup. If needed it waits **on the host** for one spent call,
  preferring the earliest recorded submission or cancellation over
  whole-stream recovery after a marker failure. It cannot predict which
  stream finishes first. Check `command_waits` for host wait attempts.
  A failed check or wait retains the affected command.
- If every slot is held by a builder or unsubmitted call, registration
  raises `RuntimeError` before calling a new builder. Leave the reader
  scope to submit or discard previously reserved tokens. Size the limit
  for the largest group reserved before submission. Use independent
  work that can complete without waiting for a future host submission.
- Discarding a deferred call frees its slot directly. A prepared call
  may have already used its buffers. Discard preserves its preparation
  fence. The queue still protects shared inputs until all readers finish.

Run `python benchmarks/torch_cuda_prepared_call.py --shared --cycles 2200000`
to compare polling with the bounded case. Repeat with `--command-limit 8`
and with `--cycles 0`. The synthetic delay models a slow reader.

### Submit directly from existing read tickets

When the tickets, operation and execution stream are already known, use
`queue.submit_read(stream, operation, *tickets)`. The Torch CUDA provider
advertises `retirement_submit_read`. The call takes the original tickets
from `final_borrow`, `adopt_result` or `fork`. It handles command admission and publishes
a fresh result with the same event used for the actual last read.

```python
device = ti.interop.torch_cuda_device()
worker, late = [torch.cuda.Stream(device=device) for _ in range(2)]
src = torch.arange(16, device=device, dtype=torch.float32)
bias = torch.ones(8, device=device, dtype=torch.float32)

with ti.interop.torch_cuda_retirements(limit=2, command_limit=1) as queue:
    a = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    b = queue.final_borrow(worker, lambda x: x, bias, cleanup=bias.zero_)
    (extra,) = queue.fork(a)
    total = queue.submit_read(late, torch.add, a, b)
    queue.discard(extra)
assert total.join().sum().item() == 72
assert src.count_nonzero().item() == 0 and bias.count_nonzero().item() == 0
```

- The callback receives one publication per ticket in argument order.
  Pass `None` as the stream to use the current one. Only the original
  producers supply dependencies. Submit every read on the selected
  stream. Keep inputs read-only. Return independent detached Torch
  outputs allocated there. Join once on the actual consumer stream.
- A full set of open commands, invalid stream or failed producer wait
  leaves the original tickets available for retry or discard. Once the
  callback starts, even partial failure spends those tickets. Other
  tickets stay independent. One call on multiple tickets shares one
  admission slot, completion and failure boundary. Use separate calls
  for independent cancellation or completion.
- Use `readers.call` for immediate work inside an open reader scope.
  Use `readers.defer_call` when the choice is made there but submission
  must happen later. Use `readers.prepare` for actual setup on a stream.
  Both return tokens for `queue.submit`. Keep any private state alive
  through the operation and bind mutable launch parameters at execution.
- Run `python benchmarks/torch_cuda_prepared_call.py --shared` to compare
  `bounded-deferred` and `direct` with the same four-command limit.
  Only the former reserves the command slots before dispatch. Both keep
  the input tickets alive while waiting to submit.

### Submit bounded reads of part of a batch

After inspecting a batch, use `readers.submit_read(stream, operation, *tickets)`
to choose inputs for a command inside the same scope. Check the Torch CUDA
capability `retirement_scoped_submit_read`. For example, compute a summary
of the batch, then use the layout to choose which input to inspect further.

```python
device = ti.interop.torch_cuda_device()
worker, main, side = [torch.cuda.Stream(device=device) for _ in range(3)]
x = torch.arange(16, device=device, dtype=torch.float32)
y = torch.ones(8, device=device)

with ti.interop.torch_cuda_retirements(limit=2, command_limit=1) as queue:
    a = queue.final_borrow(worker, lambda v: v[1::2], x, cleanup=x.zero_)
    b = queue.final_borrow(worker, lambda v: v, y, cleanup=y.zero_)
    with queue.readers(a, b) as readers:
        with readers.on(main) as (left, right):
            total = (left + right).sum()
            source = a if left.stride(0) > 1 else b
        peak = readers.submit_read(side, torch.amax, source)
        delta = readers.submit_read(side, torch.sub, b, a)

assert total.item() == 72 and peak.join().item() == 15
assert delta.join().sum().item() == -56
assert not x.count_nonzero() and not y.count_nonzero()
```

- Entry to `queue.readers` spends the tickets. Within that scope use one or
  more of those original ticket identities as selectors, in argument order.
  A selector may recur in another call, even after a failed submission.
  Do not repeat it within one call. A ticket from a fork outside this set
  is ineligible. To schedule work after scope exit, keep a separate ticket
  with `fork` or use a deferred command.
- Only selected producers supply dependencies. After a successful handoff,
  the same stream reuses those dependencies within this scope. An interrupted
  set of waits is retried together. A later visit rechecks versions. A read
  does not inherit data produced by another reader. Use only the selected
  inputs, even if a closure can see other views. Follow the same stream,
  read-only and fresh output rules as `queue.submit_read`. Join or adopt each
  successful result once.
- This uses one queue command slot until completion, even for several
  inputs. Admission may wait on the host. An executing callback still
  holds its slot during nested dispatch. Use `readers.call` for a whole
  batch when you manage command resources yourself.
- There is no rollback of submitted work. A failing callback can leave
  reads in flight and effects visible. The queue retains their fences.
  Repeat only operations safe to run again. Leaving the scope requires
  no discard of selectors.
- Compare `scoped` and `direct` in `python benchmarks/torch_cuda_prepared_call.py --shared --native`.
  Both limit commands. The scoped version keeps one input open through
  all 64 reads and the last sum.

### Share a fresh result with independent consumers

For one consumer, `result.join()` hands it the output directly. When several
consumers need read-only access, use `queue.adopt_result(result)` instead.
Check `retirement_adopt_result` in the Torch CUDA provider. Each reader
follows the original producer event. There is no copy, intermediate stream
handoff or need for the caller to register each reader with the allocator.

```python
device = ti.interop.torch_cuda_device()
worker, left, right = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.full((32,), 3.0, device=device)
with ti.interop.torch_cuda_retirements(limit=2) as queue:
    result = queue.final_call(worker, torch.square, src, cleanup=src.zero_)
    ticket = queue.adopt_result(result)
    with queue.readers(ticket) as readers:
        total = readers.call(left, torch.sum)
        peak = readers.call(right, torch.amax)

assert total.join().item() == 288 and peak.join().item() == 9
assert src.count_nonzero().item() == 0
```

- Choose once between joining and adopting the fresh result of
  `final_call`, `readers.call`, `submit` or `submit_read`. Use the original
  thread and runtime, outside capture. Leave the reader scope before
  calling the same queue again. The receiving queue can be different.
- A tensor or flat tuple, including any `None` entries, becomes one read
  ticket. Use `readers` for immediate dispatch or `fork` before giving
  independent modules tickets to consume, submit or discard later.
  Keep all access read-only. Never retain aliases or save them for backward.
  Checked writes are blocked through collection. A version check cannot
  prevent arbitrary writes by external code.
- Adoption takes one owner slot until collection, independently of the
  original inputs. At capacity it can run cleanup or wait on the host.
  A full set of open tickets prevents admission. If adoption fails, the
  result stays available. Inference tensors and views with conjugate or
  negative flags are rejected. You can still use `join()`.
  Discarding the last unused ticket still protects outstanding device work.

For several producers, `queue.adopt_results(*results)` returns a tuple of
tickets in argument order. Check `retirement_adopt_results`. Each result
keeps its producer event and occupies one slot, even when it contains
several views. Pass a nonempty batch of distinct fresh results that fits
the total owner limit. An open ticket can temporarily prevent admission.

```python
with ti.interop.torch_cuda_retirements(limit=2) as queue:
    x = torch.full((32,), 3.0, device=device)
    y = torch.full_like(x, 5)
    first = queue.final_call(left, torch.square, x, cleanup=x.zero_)
    second = queue.final_call(right, torch.neg, y, cleanup=y.zero_)
    tickets = queue.adopt_results(first, second)
    with queue.readers(*tickets) as readers:
        total = readers.call(left, lambda a, b: (a + b).sum())
        peak = readers.call(right, lambda a, b: (a - b).amax())

assert total.join().item() == 128 and peak.join().item() == 14
```

- On admission failure none of the supplied results is spent. Release
  capacity and retry the batch, or join individual results. If you loop
  over `adopt_result` instead, keep every ticket already returned when
  handling a later failure. Earlier producer work and any cleanups that
  ran during admission still take effect. After successful adoption,
  consume or discard each ticket. Entering `readers` spends the tickets
  even if a later reader fails.
- Run `python benchmarks/torch_cuda_adopt_result.py --native --cycles 6000000`
  and repeat without the delay. `hold` retains a fixed batch and signals both
  streams from the worker. `chain` also orders the second stream after
  unrelated work on the first. `copy` clones the second input. `repost` joins
  and publishes again via `final_borrow`. The `repost`, `adopt` and
  `batch` routes protect the intermediate results in the queue. Compare
  per-result adoption with one batch admission using the last two modes.

### Keeping an opaque workspace until the last backward

Check `saved_workspace` in the Torch CUDA provider capabilities. A custom
`torch.autograd.Function` may borrow a plan or a native scratch slot per
forward. Storing a strong reference on `ctx` can keep the slot busy while a
caller retains the loss for logging. Returning it on the first backward
breaks repeated gradients. Instead, tie the lease to Torch's saved tensors.
This small example uses an immutable weight for the duration of the call.

```python
from types import SimpleNamespace


class WeightedSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan):
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, x)
        return x.square() * plan.weight

    @staticmethod
    def backward(ctx, dy):
        plan, (x,) = ctx.state.unpack(ctx)
        return dy * x * (2 * plan.weight), None


x = torch.ones(8, device="cuda", requires_grad=True)
y = WeightedSquare.apply(x, SimpleNamespace(weight=3.0))
for retain in (True, False):
    (dx,) = torch.autograd.grad(y.sum(), x, retain_graph=retain)
    torch.testing.assert_close(dx, torch.full_like(x, 6.0))
```

- Call this once in forward in place of `ctx.save_for_backward`. Give it a
  non-tensor owner, followed by CUDA tensors on the Forge device or `None`.
  Read the owner and saved tuple together through `unpack(ctx)`. This checks
  the runtime generation and uses Torch's normal unpack path, including
  input version checks. Keep only the weak handle on the context.
- A one-byte CPU tensor holds the owner through its Python buffer. There is
  no device transfer. Torch can drop that reference on final backward or
  graph discard. Other references, including retained saved tensors or a
  traceback, can delay release. Do not let the lease refer to this graph,
  its context or its outputs. Keep the owner's contents stable.
- Use eager execution with ordinary saves or Forge save hooks. The CPU
  marker does not count as a CUDA save or a snapshot. Hooks that copy or
  reconstruct the marker can release the owner early and make unpack fail.
  For offload, recomputation or other incompatible hooks, keep a strong
  lease on the context instead and budget for its longer lifetime.
- Lifetime alone does not guard hidden aliases or synchronize GPU reads.
  Use the group's `workspace()` for separately retained input aliases.
  Order the final use before reusing a slot. Quarantine a partially written
  slot on failure if its state cannot be reused safely.

Run `python benchmarks/torch_cuda_save_workspace.py` with and without
`--protect` for a native scratch pool, retained gradients and live losses.
Pool bytes measure the logical capacity of the arrays, excluding allocator
overhead. An idle slot is still allocated.

### Using replacement snapshots in a workspace backward

Replacing an autograd save cannot redirect a second alias held by the
workspace. Keep plans and private scratch in the workspace. Save the
inputs through `torch_cuda_save_workspace` and use its handle's `call`
method for a mixed submission. Check the `saved_workspace_call` capability.

Here the decision to overwrite comes after forward. Both backward passes
must still see the original values.

```python
from types import SimpleNamespace


def adjoint(plan, saved, dy):
    (value,) = saved
    return dy * value * (2 * plan.weight)


class WeightedSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan):
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, x)
        return x.square() * plan.weight

    @staticmethod
    def backward(ctx, dy):
        return ctx.state.call(ctx, adjoint, dy), None


x = torch.ones(8, device=ti.interop.torch_cuda_device(), requires_grad=True)
with ti.interop.torch_cuda_saved_group(protect=True) as group:
    y = WeightedSquare.apply(x, SimpleNamespace(weight=3.0))
with ti.interop.torch_cuda_pipeline() as pipe:
    copied = pipe.snapshot_saved([group], before_writing=(x,))
    assert copied == x.nbytes
with ti.interop.torch_cuda_access(writes=(x,)):
    x.detach().zero_()
for retain in (True, False):
    with group.consume():
        (dx,) = torch.autograd.grad(y.sum(), x, retain_graph=retain)
    torch.testing.assert_close(dx, torch.full_like(x, 6.0))
```

- Each `handle.call(ctx, operation, *gradients)` unpacks again and invokes
  `operation(workspace, saved, *gradients)`. The saved tuple and incoming
  gradients share the read checks, stream handoff and fresh result rules
  of `torch_cuda_call`. Missing entries stay `None`. Results must not alias
  input storage. Current native CUDA views can participate as reads.
  Individual kernels still enforce their layout requirements.
- The call itself makes no input copies. This example requests an explicit
  copy through `snapshot_saved` before the first unpack. Read from `saved`
  and discard those bindings after each backward. The handle cannot
  redirect pointers or references held separately. Use `group.workspace()`
  before forward if the operator must retain separate aliases.
- With `on_error=quarantine`, a submission, result check or return failure
  after successful unpack calls `quarantine(workspace)` and propagates the
  original exception. Mark a slot unfit for reuse. Do not release it there,
  since the graph may retry. Unpack failure does not invoke the callback.

If forward uses only Torch, the very first Forge kernel may run on an
autograd worker. After declaring fields, pass `prepare_backward=True` to
`torch_cuda_save_workspace` on the thread that initialized Forge. This
finalizes pending field layouts as a first launch would. It does not
precompile or run the adjoint. Keep layouts stable until backward.
The default remains lazy. Check `saved_workspace_prepare_backward`.
The benchmark below exercises this cold start before timing warm steps.

Run `python benchmarks/torch_cuda_workspace_call.py` with and without
`--native` and `--reverse` to compare preemptive cloning with late snapshots
using manual unpack or the handle. Times include both backward passes.

### Reserving fixed workspace inputs

Some plans keep a matrix or a constant calibration tensor at a fixed
address. Declare these references where the operator saves the workspace.
Each live marker reserves its own reads, even without CUDA save hooks.
Check `saved_workspace_fixed_reads`.

```python
from types import SimpleNamespace


class Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        plan = SimpleNamespace(weight=weight.detach())
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, fixed_reads=(plan.weight,))
        return x * plan.weight

    @staticmethod
    def backward(ctx, dy):
        def grad(plan, saved, incoming):
            return incoming * plan.weight

        return ctx.state.call(ctx, grad, dy), None


device = ti.interop.torch_cuda_device()
x = torch.ones(8, device=device, requires_grad=True)
weight = torch.full_like(x, 3)
first = Scale.apply(x, weight)
second = Scale.apply(x, weight)
for y in (second, first):
    (dx,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(dx, torch.full_like(x, 3))
with ti.interop.torch_cuda_access(writes=(weight,)):
    weight.zero_()
```

- Use a tuple or list of ready, strided Torch CUDA tensors with version
  counters. Use Torch storage or original `torch_cuda_view` storage from
  the current runtime. No copies or layout conversion. A strided range
  includes its holes. Keep addresses, shapes and bindings stable.
- The marker pins detached aliases. They do not appear in the saved tuple.
  Both `unpack` and `call` check versions. The latter includes fixed reads
  in its stream registration and result alias checks. A collecting group's
  `consume()` holds these reservations through its return edge. Retaining a
  graph, another owner or a marker can prolong protection. Discarding the
  graph can release it without a backward. Still order all producers and
  consumers. Marker release does not signal GPU completion.
- Checked writes cannot overlap live reservations. Ordinary Torch mutations
  can bypass the guard. A shared version counter can detect changes even
  outside the declared slice, while an independent alias may have a separate
  counter. Group snapshots cannot redirect fixed inputs. For earlier reuse,
  clone explicitly before binding, use `group.workspace()` to prepare the
  inputs, or redesign backward to read the replaceable saved tuple.
- A flat CUDA Graph may read a reserved array through a local collective if
  every use is proven read-only. The save guard checks the current binding
  on each replay. Unknown writes, atomic destinations and conflicts with
  external writers remain blocked. This check does not authorize scheduling
  changes or CUDA Graph capture.

Run `python benchmarks/torch_cuda_fixed_reads.py` with and without
`--native` and `--reverse`. The `copy`, `outer` and `fixed` modes protect
Torch saves. The `plain` mode reserves the fixed weight without extra
save hooks and relies on Torch's ordinary version checks for the input.

### Letting Torch consume a Forge result

With the same tensors and stream, import managed views once and enqueue all
external work on the current Torch stream inside the scope. The two views
of `out` below alias one allocation. Forge can immediately enqueue the next
ordinary kernel after the scope. It waits on the device for the external
update, including work enqueued before an exception.

```python
with torch.cuda.stream(stream):
    shared = ti.interop.from_dlpack(out)
    source = ti.interop.from_dlpack(x)
    add(source, shared, 3.0)
    with ti.interop.torch_cuda_access(out):
        out[16:].copy_(out[:16].softmax(dim=0))
    add(shared, source, 1.0)
    # Finish any additional use on the Forge stream before reusing x on Torch.
    with ti.interop.torch_cuda_access(x):
        consumed = x.sum()
    shared.close()
    source.close()
```

The ordering covers the two named streams. Join any other producers or
consumers explicitly. The scope orders the whole stream, including any
unrelated commands submitted inside it. Close managed views after last use.
Run `benchmarks/torch_cuda_batch.py` to compare eager, managed and borrowed
submission at a common completion point.

### Declaring external writes before submission

Use `reads` and `writes` when an external operator writes to existing
storage. Independent DLPack aliases can share memory without sharing Torch
version counters. Forge checks declared output byte ranges against backward
saves and deferred reads before entering the body. One conflict rejects
the whole access.

Make the stream that runs the operation current. Here the input is ready
on the Forge default stream and the output returns to it at exit.

```python
src = ti.ndarray(ti.f32, 128)
dst = ti.ndarray(ti.f32, 128)
src.fill(3)
worker = torch.cuda.Stream()
with torch.cuda.stream(worker), ti.interop.torch_cuda_access(reads=(src,), writes=(dst,)) as (x, y):
    torch.square(x, out=y)
result = ti.interop.torch_cuda_view(dst)
torch.testing.assert_close(result, torch.full_like(result, 9))
```

If a module delegates work to another stream, it must expose the last-use
dependency. These two additional waits deliver the input to the worker and
join submitted work back to the handoff stream even on error. Submitted
writes are never rolled back.

```python
bridge = torch.cuda.Stream()
with torch.cuda.stream(bridge), ti.interop.torch_cuda_access(reads=(src,), writes=(dst,)) as (x, y):
    worker.wait_stream(bridge)
    try:
        with torch.cuda.stream(worker):
            torch.add(x, 1, out=y)
    finally:
        bridge.wait_stream(worker)
torch.testing.assert_close(result, torch.full_like(result, 4))
```

- Pass tuples or lists without positional arguments. List in-place operations
  under `writes` only. With a Forge array, Torch import or deferred read,
  the scope yields resolved reads followed by writes. Torch-only scopes
  still yield `None`. Use the original tensors directly. Keep positional
  borrowing when the caller already guarantees safe reuse.
- Protection lasts through submission of the return dependency. Checked
  reentrant CUDA kernels and JIT Graph calls cannot read or overwrite
  outputs early or overwrite inputs. Strided spans conservatively include
  gaps. Do not resize, rebind or write through undeclared aliases. Protect
  future backward saves separately.
- Declarations cannot discover hidden queues or infer actual writes.
  Join any other producers first. The caller remains responsible for
  unjoined asynchronous work, raw pointers and undeclared Torch writes.
  Use `pipe.access` inside a pipeline. Split stages for independent reuse
  or share one handoff when both results can return together.

Run `python benchmarks/torch_cuda_pipeline.py --reverse-pairs`. The
`declared` mode shares a declaration between outputs, `separate` returns
each independently and `relay` explicitly joins a delegated worker.

### Joining CUDA workers at their last use

Use a single stream when the operator can run directly on the current
stream. If a module needs multiple streams, nest `torch_cuda_workers()`
inside the handoff. Using the arrays and streams above, these independent
operations each write half of the output.

```python
other = torch.cuda.Stream()
with torch.cuda.stream(bridge), ti.interop.torch_cuda_access(reads=(src,), writes=(dst,)) as (x, y):
    with ti.interop.torch_cuda_workers() as workers:
        with workers.on(worker):
            torch.add(x[:64], 2, out=y[:64])
        with workers.on(other):
            torch.add(x[64:], 3, out=y[64:])
torch.testing.assert_close(result[:64], torch.full_like(result[:64], 5))
torch.testing.assert_close(result[64:], torch.full_like(result[64:], 6))
```

Each `workers.on(stream)` waits for prior caller work and makes that
stream current. Block exit records an event even on exceptions. Submit
unrelated work after the block to keep it out of the dependency. At group
exit the caller waits on the last registered event per worker stream.
Submitted writes remain in effect.

- Submit blocks from the thread and stream that entered the group.
  Repeated uses of one stream stay ordered. Different workers have no
  implicit dependency on each other. Put dependent operations on one
  stream. Consume combined results on the caller after group exit.
- `on` only orders streams. Make inputs and preallocated outputs
  ready, declare accesses and retain storage in the enclosing scope.
  Exit the group before leaving `torch_cuda_access`, `pipe.access` or
  `saves.consume`. Modules must join any hidden queues themselves.
  Protect saved values separately and run backward on the corresponding
  forward stream. Use one device and stay outside CUDA Graph capture.
- Pass compact arguments straight to `launch_torch_batch`. Opt into
  `pack_inputs=True` if appropriate. Use `.contiguous()` manually only
  on ready, read-only inputs that may be copied.
  If it returns a new tensor, count its `nbytes` as layout conversion
  traffic for the destination. Doing this to an output or in-place
  operand could leave writes in a temporary buffer.

Compare `workers` with `manual_fan` using the same `--reverse-pairs`
command. Both submit independent work on two streams and join last-use
events at the same completion boundary. The former handles exceptional
exits automatically. The latter uses explicit `finally` blocks. Stream
switching and checks can add noticeable overhead for short tasks.

### Returning fresh Torch allocations from independent workers

With `worker_apply`, pass ready Torch tensors to
`workers.apply(stream, operation, *inputs)`. This example computes a
loss and its derivative on a worker. The caller consumes both after
group exit. The temporary target needs no separate lifetime management.

```python
worker = torch.cuda.Stream()
with torch.cuda.stream(torch.cuda.default_stream()):
    image = torch.full((32, 2), 3.0, device="cuda")[:, 0]

    def objective(x, target):
        y = x.detach().requires_grad_()
        loss = (y - target).square().sum()
        (grad,) = torch.autograd.grad(loss, y)
        return loss.detach(), grad

    with ti.interop.torch_cuda_workers() as workers:
        loss, grad = workers.apply(worker, objective, image, torch.ones_like(image))
    assert loss.item() == 128
    torch.testing.assert_close(grad, torch.full_like(image, 4))
```

- Use Torch-owned strided CUDA tensors on the same device or pass
  Forge arrays as described below. Read only the supplied inputs. By
  default return one fresh tensor or a nonempty tuple of fresh tensors
  from this worker. No packing or cloning
  is added. Nonresizable Torch tensors and known input aliases are rejected.
  Resizability alone cannot prove ownership or freshness. For foreign
  storage, other preallocated outputs or aliases use `on` with a declared
  enclosing access and retain the owner.
- A wait orders execution. It cannot tell the allocator about the last
  read on a different stream. `apply` also calls `record_stream` for
  Torch inputs on the worker and results on the caller. It retains the tensors
  through the join and reserves input reads and pending output writes
  against checked accesses. If the operation raises, preceding work still
  joins and the input reservation lasts until group exit.
- Keep storage bindings stable. Use the result on the entering stream
  after group exit or after explicitly joining its call as shown below.
  Other streams, hidden accesses, later reads and saved values for a
  separate backward still require their own handoffs and protection.
  The helper cannot intercept raw Torch writes.

Run `python benchmarks/torch_cuda_worker_results.py` and repeat with
`--reverse` to compare single-stream execution, fixed events, `on` and
`apply` for two gradients feeding a Forge update.

#### Returning a saved activation from a worker

With `worker_saved_outputs`, the same `apply` can return an image and
its loss even when the forward saved the image for backward. There is
no extra image allocation or pack. Joining the loss publishes both outputs.

```python
x = torch.zeros(32, device="cuda", requires_grad=True)
worker = torch.cuda.Stream()


def render(t):
    image = t.sigmoid()
    return image, image.square().sum()


with ti.interop.torch_cuda_saved_group(protect=True) as group:
    with ti.interop.torch_cuda_workers(saves=group) as workers:
        image, score = workers.apply(worker, render, x)
        workers.join(score)
        observed = image.detach().mean()

with group.consume():
    (dx,) = torch.autograd.grad(score, x)
ti.interop.torch_cuda_zero(image.detach())
assert observed.item() == 0.5 and dx.eq(0.25).all()
```

- Until the join or group exit, checked reads and writes of the result
  are blocked. `join_reads(x)` alone only returns the input. After joining,
  checked writes to saved spans remain blocked through their last use.
  Retaining the graph can extend this protection. A disjoint Torch write
  can still change a saved view's shared version counter.
- Only saves made within this operation, including nested modules and
  fixed workspace reads, can participate. Each overlapping reservation
  must still belong to that forward and share the result's Torch storage.
  Earlier saves, independent read loans and separately imported DLPack
  aliases cannot be used to establish this. The checks for fresh results,
  preallocated `out=` destinations and explicit copies are unchanged.
- Finish any nested workers before returning. Keep all aliases stable.
  Use a separate handoff for another consumer stream and finish external
  reads before reuse. A failed join retains the pending result fence.
  After a submission failure, leave the worker group before recovery.

Shared autograd leaves across streams can add Torch dependencies even
after the worker has joined. Forge keeps the original graph. Detaching
each branch to create separate leaves changes where gradients accumulate.
Consider this only for independent derivatives explicitly combined by
the caller. Fewer device waits alone do not imply lower step time.

Run `python benchmarks/torch_cuda_worker_publication.py` to compare
`apply`, manual registration inside `on` and an explicit image clone.

### Reading a Forge array on a worker

When `worker_forge_inputs` is true in the `torch_cuda` provider, pass an
exportable dense CUDA `ti.ndarray` without Forge gradients directly to
`apply`. The worker receives a read-only loan of the same bytes as a Torch
tensor. Pass the array itself, including when you already have a
`torch_cuda_view`. A standalone wrapper cannot establish who frees the
allocation. There is no implicit conversion to Torch-owned storage.

```python
@ti.kernel
def fill_worker_input(x: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in x:
        x[i] = value


slot = ti.ndarray(ti.f32, 32)
fill_worker_input(slot, 3.0)
owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
with torch.cuda.stream(owner):
    with ti.interop.torch_cuda_workers() as group:
        squared = group.apply(worker, torch.square, slot)
        matched = group.join_reads(slot)
        assert matched == 1
        with torch.cuda.stream(torch.cuda.default_stream()):
            fill_worker_input(slot, 7.0)
        group.join(squared)
    torch.testing.assert_close(squared, torch.full_like(squared, 9))
```

The worker waits for preceding work on the caller and Forge default
streams. A join or group exit orders the reader before subsequent work on
both streams and retains the allocation through the handoff. Coincident
streams share ordering. A later Torch-only call on that worker need not
finish before Forge reuses the slot. Normal handoffs use device events.
A failed join keeps the loans for retry. Failure to record or return a
native read at exit can require a host wait before propagating the error.

The whole array is declared even if the operation slices it. Use a
pipeline with explicit views for finer ranges. `join_reads` releases only
matched group reads. Use checked writes and protect separately saved
values with `torch_cuda_saved_group(protect=True)` on the worker.
Even disjoint Torch views can share a version counter, so an in-place
change to one can invalidate a later backward through the other.

Run `python benchmarks/torch_cuda_worker_results.py --native` to compare
against cached aliases and an explicit clone per step. Repeat with
`--reverse`. The reported peak covers the Torch allocator only.

### Writing a preallocated Forge array from a worker

With `worker_forge_out`, pass a single exportable dense Forge CUDA array
without Forge gradients as `out=`. Use a disjoint destination with the
exact dtype and shape required by the operation. The worker receives a
Torch view as the keyword argument `out` and must fill and return that
same tensor. The handoff adds no packing, staging buffer or copy.

```python
@ti.kernel
def integrate_force(force: ti.types.ndarray(ti.f32, 1), speed: ti.types.ndarray(ti.f32, 1)):
    for i in speed:
        speed[i] += 0.5 * force[i]


force = ti.ndarray(ti.f32, 128)
owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
with torch.cuda.stream(owner):
    a = torch.full((128,), 2.0, device="cuda")
    b = torch.full_like(a, 4)
    speed = torch.zeros_like(a)
    with ti.interop.torch_cuda_workers() as group:
        written = group.apply(worker, torch.add, a, b, out=force)
        count = group.join_reads(a)
        assert count == 1
        a.zero_()
        group.join(written)
        ti.interop.launch_torch_batch([(integrate_force, (force, speed))])
    torch.testing.assert_close(speed, torch.full_like(speed, 3))
```

- The group checks and reserves the whole destination before dispatch.
  An overlapping input, outstanding read or protected save blocks the
  write. A rejected submission leaves valid queued inputs available.
  The worker waits for the entering and Forge default streams. Both
  receive the completion dependency when the call is joined.
- `join_reads` only releases input reads. To publish the write, join the
  **exact returned tensor** or exit the group successfully. A cached view
  or an earlier result from the same array cannot select a later call.
  Pass the original array to a subsequent worker. The returned view
  shares the allocation and will observe later writes. A subsequent
  Torch read on a non-default stream needs its own return dependency.
  Use `torch_cuda_access(reads=(written,))` or a pipeline around that read
  before dropping the last reference. Torch allocator tracking cannot
  retire a native allocation.
- Use an operation that supports `out=` without autograd. Keep bindings
  and layout stable. If the operation raises or returns an invalid
  tensor, exit the group before reinitializing the destination. A partial
  write is not rolled back. Direct Torch writes and hidden work on other
  streams remain the caller's responsibility.
- Keep the fresh result path if the next kernel can borrow Torch storage.
  For in-place operations or writable Torch views,
  use a pipeline access with explicit writes.

With `worker_forge_out_tuple`, one operation can fill a nonempty tuple
of distinct Forge arrays. For example, a stable sort produces values and
indices of different types. Join **one** actual result to publish **all**
outputs of that call. Pass the original arrays to the next Forge batch.

```python
def stable_order(x, *, out):
    return torch.sort(x, stable=True, out=out)


keys = ti.ndarray(ti.f32, 4)
indices = ti.ndarray(ti.i64, 4)
owner, side = torch.cuda.Stream(), torch.cuda.Stream()
with torch.cuda.stream(owner):
    x = torch.tensor([4., 1., 1., 3.], device="cuda")
    with ti.interop.torch_cuda_workers() as group:
        pair = group.apply(side, stable_order, x, out=(keys, indices))
        group.join(pair.indices)
    with ti.interop.torch_cuda_access(reads=(keys, indices)) as (a, b):
        assert a.tolist() == [1., 1., 3., 4.]
        assert b.tolist() == [1, 2, 3, 0]
```

The operation must return a tuple of the supplied tensors in order.
Torch named tuples work. Every target must pass validation before any
pending read is consumed. After dispatch, treat all targets as potentially
modified on error, including a failure halfway through filling them.
A read join alone publishes none of them. Use separate calls when outputs
need independent completion. The example's `tolist()` calls wait on the
host for verification only.

Run `python benchmarks/torch_cuda_worker_sort.py` with and without
`--reverse` to compare a stable sort and inverse permutation. The copy
control moves both results into Forge storage. The transfer count covers
only the interface. The sort can allocate its own workspace.
If the sort can stay on the submitting stream, try lending its fresh
outputs directly first. A worker is useful when scheduling independent
work. Preallocated outputs avoid copying into existing slots, but still
require reservations and stream dependencies.

Run `python benchmarks/torch_cuda_worker_results.py --out` and repeat
with `--reverse`. Each path computes the same analytical gradients.
The copy control transfers both gradients into native slots. Torch
allocator peaks exclude those slots. Add `--native` for Forge input
or `--tail-cycles 16000000 --trace-ready` to measure a delayed diagnostic.

### Using a gradient before the worker finishes a diagnostic

With `worker_join`, request the output needed by the next stage on the
entering stream. Here the operation that computes the gradient also
returns a loss. The later diagnostic runs on that same worker.

```python
worker = torch.cuda.Stream()
image = torch.full((32, 2), 3.0, device="cuda")[:, 0]
target = torch.ones_like(image)


def evaluate(x, ref):
    residual = x - ref
    return residual.square().mean(), 2 * residual / x.numel()


with ti.interop.torch_cuda_workers() as workers:
    loss, grad = workers.apply(worker, evaluate, image, target)
    metric = workers.apply(worker, torch.sum, image)
    workers.join(grad)
    correction = grad * loss
    # The diagnostic still reads image.
torch.testing.assert_close(correction, torch.full_like(image, 0.5))
assert metric.item() == 96
```

- Pass one or more original pending tensors from this group to
  `workers.join(*results)`. Any member selects its entire `apply` call.
  Views, detached wrappers, results from another group and already
  returned results are rejected. The whole request is checked before
  waiting. A repeated argument within one request counts once.
- The entering stream waits on the latest selected submission per
  worker, skipping dependencies it already received. This queues GPU
  work without blocking the host. A subsequent `apply` can now read
  those results. Keep using checked writes. Other calls keep their
  reservations even if they ran earlier, and saves needed for backward
  keep their own protection. Use group exit for the remaining calls,
  failed submissions and `on` blocks.
- Prefer the ordinary group exit when everything is needed together.
  Compare manual events, a whole group, two groups and a selective
  join with `python benchmarks/torch_cuda_worker_results.py --tail-cycles 0`.
  Use a positive cycle count to inject a delay before the diagnostic.
  Add `--trace-ready` for a separate pass with CUDA events at the update
  and at completion of both tasks. Earlier availability need not reduce
  the time to finish both.

### Reading worker statistics directly on the host

Check `worker_readback` under `ti.interop.capabilities()["providers"]["torch_cuda"]`.
Use `group.readback` for independent operations whose results go only to
the host. The group transfers the producer event to the reader, without
requiring the entering stream to receive a device result first.

```python
def statistics(x):
    return x.sum(), x.amax()


def host_decisions():
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    with ti.interop.torch_cuda_workers() as group:
        requests = []
        for i in range(4):
            samples = torch.full((64,), i, device="cuda", dtype=torch.int64)
            requests.append(
                group.readback(producer, statistics, samples, reader=reader, as_values=True)
            )
        return [ticket.wait() for ticket in reversed(requests)]


assert host_decisions() == [(192, 3), (128, 2), (64, 1), (0, 0)]
```

- Follow the input rules of `group.apply`. The operation must return one
  fresh Torch tensor or a nonempty flat tuple of fresh tensors. Use
  detached, compact, nonempty CUDA tensors with a common i32, i64, f32 or
  f64 dtype. A view of an input or independent external storage is rejected.
  Do not retain device results elsewhere or enqueue undeclared work.
  Use `apply` and `join` to consume results on the device.
- The copy runs on the producer unless you specify a reader on the same
  device. The ticket uses the same `pack`, `as_values`, `copy_count`,
  `packed_bytes` and `host_bytes` contract as `torch_cuda_readback`.
  Host transfer always copies. Bound outstanding requests and retained
  results, including when the group has already closed.
- Between submissions on the group's thread, a successful `wait()` releases
  input guards for that readback and earlier successful readback producers
  on the same worker. Their copies may still be running on other readers.
  Wait on each ticket you consume. `done()` alone only queries completion.
  Other workers, pending device results and backward saves stay protected.
- For earlier reuse, `group.join_reads(buffer)` orders the worker through
  production. A separate reader needs only the fresh outputs. If tickets
  are discarded, `group.retire_readbacks()` (capability
  `worker_retire_readbacks`) polls producer events on the entering stream
  and returns the number of retired calls. It inserts no wait. A producer
  running on the entering stream may use the copy event as its marker.
  Neither count measures physical reclamation. Finish the group on
  submission errors, then retry using checked accesses.

Run `python benchmarks/torch_cuda_worker_readback.py` with and without
`--native`, `--tail-cycles 16000000` and `--reverse`. Compare the direct
reader with fixed events and with a join before or after independent
work on the entering stream. Both decision and complete times matter.

### Reusing an input before collecting worker results

A producer may know which row to overwrite while another module chooses
its readers. With `worker_join_reads`, the producer can return those
reads without keeping a map from rows to result tensors.

```python
first, second = torch.cuda.Stream(), torch.cuda.Stream()
bank = torch.full((2, 32), 3.0, device="cuda")


def schedule(group, slots):
    left = group.apply(first, torch.square, slots[0, ::2])
    right = group.apply(second, torch.neg, slots[0, 1::2])
    metric = group.apply(first, torch.sum, slots[1])
    return left, right, metric


with ti.interop.torch_cuda_workers() as workers:
    results = schedule(workers, bank)
    matched = workers.join_reads(bank[0])
    with ti.interop.torch_cuda_access(writes=(bank[0],)):
        bank[0].zero_()
    workers.join(results[0], results[1])
    combined = results[0] + results[1]
assert matched == 2
torch.testing.assert_close(combined, torch.full_like(combined, 6))
assert results[2].item() == 96
```

- Call `workers.join_reads(*buffers)` on the entering thread and stream.
  Supply the buffers you intend to overwrite. Selection uses the actual
  input views of this group's pending `apply` calls. Strided spans include
  gaps. Repeated or overlapping targets count a matching call once.
- The return value counts matched calls, including calls already ordered
  by a later event. Waiting on the entering stream covers every input of
  each matched call. Its other inputs are released as well. The results
  stay reserved until `workers.join` or group exit. Calls still pending on
  disjoint inputs can continue. No packing, cloning or host wait is added.
- A count of zero does not authorize a write. Use a checked write after
  the handoff. Independent groups, pending tickets, workspaces and tensors
  saved for backward keep their own protection. A failed matching submission
  requires group exit. Declare every shared read. Hidden work and `on`
  blocks still need their enclosing handoff.
- When the schedule already maps inputs to results, `join` may cost less.
  A shared pipeline can order declared writes directly. Compare both with
  `python benchmarks/torch_cuda_worker_reads.py --rows 128`. Repeat with
  `--rows 512` and `--reverse` to see how queue size and order affect cost.

### Reserving data before a queued reader runs

A producer ticket can complete before the external reader submits any work.
If the caller cannot rule out reuse in this gap, call `defer_torch_cuda_read`
once per future reader at publication. This pins the original storage and
blocks checked Forge writes without queuing a stream wait. Here two frames
share a single handoff once both are ready.

```python
frames = [ti.ndarray(ti.f32, (32, 32)) for _ in range(2)]
pending = []
for i, frame in enumerate(frames):
    frame.fill(i + 2)
    pending.append(ti.interop.defer_torch_cuda_read(frame))

with torch.cuda.stream(stream), ti.interop.torch_cuda_access(*pending) as (a, b):
    diff = b.mean() - a.mean()

assert all(read.closed for read in pending)
for frame in frames:
    frame.fill(0)
torch.testing.assert_close(diff, torch.ones_like(diff))
```

- By default use compact, untransformed CUDA data on the same device. Eligible Forge
  arrays and direct Torch CUDA DLPack imports also work. Torch tensors must
  have a version counter and must not require gradients. There is no implicit
  gradient removal or layout copy. You can reserve an imported allocation
  after rebinding its producer and before closing the import.
- On the same submission thread pass the handle to `torch_cuda_access`,
  `pipe.access(reads=(read,))`, `pipe.apply(op, read)` or
  `saves.consume(reads=(read,))`. Inside the latter use `read.tensor` for
  a late cotangent. Follow the usual stream and input readiness rules.
  Use pipeline stages inside a pipeline. Combine reads that can return
  together or use separate stages for independent reuse.
- Validation failure before stage entry leaves the reservation available.
  Retry or cancel with `read.close()`. After entry, even exceptional exit
  returns the dependency and closes the handle. The device may still be
  working when `closed` becomes true. If Torch saves the input for backward,
  use `torch_cuda_saved_values()` during forward and order backward separately.
- Keep the input read-only throughout. Direct Torch writes, independent
  pointers and other queues can bypass checks. A changed version at entry
  raises, including changes through aliases sharing the counter. Keep direct
  borrowing when the last use is known. Make an explicit copy into separate
  storage if the source must be overwritten early.

#### Sharing a compact target across training stages

With `deferred_read_packing`, opt into `pack=True` at publication when a
reader needs compact data. A strided slice or dense transpose takes one
compact snapshot. A compact input still borrows storage unless selected
by `snapshot`. Selecting a noncompact input does not copy twice.
`snapshot_bytes` includes the layout copy. A copy holds the value at
publication. Reserve again for new data, even at the same address.
For a strict borrow use the default, or `allow_strided=True` to retain
the original strides. Inside a pipeline pass `pipeline=pipe` and enable
strided stages for noncompact sources.

With `reads_across_stages`, a single read-only scope can cover multiple
uses on the entering stream. Here the first loss needs the old model for
backward and the next computation uses its replacement.

```python
bank = torch.arange(32, device="cuda", dtype=torch.float32)
model = torch.ones(16, device="cuda", requires_grad=True)
pending = ti.interop.defer_torch_cuda_read(bank[::2], pack=True)
assert pending.snapshot_bytes == model.nbytes

with ti.interop.torch_cuda_access(reads=(pending,), across_stages=True) as (label,):
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        loss = (model.square() * label).sum()
    with ti.interop.torch_cuda_pipeline() as pipe:
        assert pipe.snapshot_saved([group], before_writing=(model,)) == model.nbytes
    with ti.interop.torch_cuda_access(writes=(model,)):
        model.detach().fill_(3)
    later = model.detach() * label

with group.consume():
    (grad,) = torch.autograd.grad(loss, model)
torch.testing.assert_close(grad, 2 * bank[::2])
torch.testing.assert_close(later, 3 * bank[::2])
```

- Only pending handles in `reads` qualify. The scope orders the reads with
  Forge at entry and exit. Join other streams separately. A late snapshot
  between operations must be disjoint from all shared ranges, including
  stride gaps. Both the requested write and the full selected save are
  checked. Ordinary read stages, active forward groups and backward
  consumption still block late snapshots.
- Use checked writes. A compact borrow can block source reuse. To force
  independence for that case too, pass `snapshot=(source,)` at publication.
  Each copy is a read stage with ordering and allocation costs. Use separate
  readers when consumers need different return points. A changed binding
  during submission fails before consuming the handle. Retry with its
  current binding. The outer scope consumes its handles even on a body
  exception. Saved values have their own lifetime after the scope exits.
- Run `benchmarks/torch_cuda_shared_reads.py` with and without `--native`
  to compare per-step and shared preparation, including a manual baseline.
  A stable target is an application decision. Prefer ordinary per-step
  preparation when data changes every step.

#### Dispatching a queued read to a worker

With `worker_deferred_reads`, pass a pending read to `group.apply` where
you would have passed a ready input. The operation receives the resolved
Torch tensor. Here the producing module returns a strided DLPack alias.
The pipeline checks its geometry and binds the read to the original Forge
allocation. Run this example on the default stream.

```python
def selected_pixels(image):
    return torch.from_dlpack(image[1, ::2])


image = ti.ndarray(ti.f32, (2, 32))
view = ti.interop.torch_cuda_view(image)
view.fill_(3)
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline(allow_strided=True) as producer:
    (queued,) = producer.defer_call(selected_pixels, image, rebind_aliases=True)

with ti.interop.torch_cuda_workers() as group:
    energy = group.apply(worker, torch.square, queued)
    assert queued.closed and queued.snapshot_bytes == 0
    assert group.join_reads(view[0]) == 0
    assert group.join_reads(view[1]) == 1
    with ti.interop.torch_cuda_access(writes=(image,)):
        view.fill_(7)
    group.join(energy)
torch.testing.assert_close(energy, torch.full_like(energy, 9))
```

- A reservation prevents checked overwrites while the work is queued.
  It supplies no producer event. Finish the producing pipeline's handoff
  first. Otherwise make Torch data ready on the entering stream. Native
  inputs also take the Forge default stream dependency. Inside an open
  pipeline keep using its stages for shared data.
- Use Torch-owned storage or reserve the Forge array directly. Checked
  subviews and additional readers retain its return ordering. Wrapping a
  foreign allocation in a reservation does not prove ownership. Pass
  `allow_strided=True` when reserving a strided view. Gaps count toward
  the protected range. No automatic packing or snapshot occurs. Explicit
  `snapshot_reads` copies selected values into Torch storage and reports
  bytes. The original ranges can still have other readers.
- One operation may use the same reservation twice. Reserve independently
  for separate calls. Validation before dispatch leaves a valid read
  pending. Once the operation starts, even an exception consumes the
  reservation. Its `closed` flag says nothing about device completion.
  The group guards the inputs until joined or, on failure, until group
  exit. Protect values saved for separate backward independently.

Run `python benchmarks/torch_cuda_worker_reads.py --queued --rows 128`
and repeat with `--reverse` to include publication and input reuse in
the comparison. The bridge keeps all reads in a single enclosing access.

#### When the last reader is a Forge batch

Pass the reservation directly to a proven read-only array argument of
`launch_torch_batch` or `pipe.launch_batch`. Reuse it across arguments and
commands in that batch. Its original bytes stay protected through the last
command, even if a later command fails. Submit a write to those bytes in
a separate batch after the read. Cancel unused reservations explicitly.

Use `allow_strided=True` at reservation to keep an untransformed slice or
broadcast view. The protected interval includes gaps. Torch pipeline stages
still need `torch_cuda_pipeline(allow_strided=True)` for noncompact views.
A Forge batch requires separate permission to pack such inputs. Here the
earlier `add` kernel reads a slice through a single explicit copy.

```python
storage = torch.arange(64, dtype=torch.float32, device="cuda")
selected = storage[1::2]
out = torch.empty_like(selected)
read = ti.interop.defer_torch_cuda_read(selected, allow_strided=True)
with ti.interop.torch_cuda_pipeline() as pipe:
    copied = pipe.launch_batch([(add, (read, out, 1.0))], pack_inputs=True)
assert read.closed and copied == selected.nbytes
torch.testing.assert_close(out, selected + 1)
```

A strict batch rejects this layout before submission and leaves the read
available. Use a compact input to avoid packing. Check the
`strided_deferred_read` and `deferred_batch_read` capabilities independently.
Run `python benchmarks/torch_cuda_input_packing.py --queued` for reversed
pairs with alternating Torch and Forge consumers. The direct baseline assumes
the caller controls reuse. The manual baseline retains the compact parent
reservation and closes it after the logical view is consumed.

Run `python benchmarks/torch_cuda_pipeline.py --reverse-pairs --owner forge`
or use `--owner torch` to compare separate and paired handoffs, manual events
and copying. The diagnostic count includes both frames being published
before their reads by design.

### Reading inputs produced after forward

If Forge produces a label or upstream gradient after forward, pass it in
`saves.consume(reads=(late,))` to share one handoff with the saved tensors.
This example reuses `stream` from above and overwrites the gradient input
as soon as backward has been submitted.

```python
with torch.cuda.stream(stream):
    u = torch.ones(32, device="cuda", requires_grad=True)
    scale = torch.full_like(u, 2.0)
    with ti.interop.torch_cuda_saved_values() as saves:
        prediction = u * scale

late = ti.ndarray(ti.f32, 32)
cotangent = ti.interop.torch_cuda_view(late)
late.fill(4)
with torch.cuda.stream(stream), saves.consume(reads=(late,)):
    (du,) = torch.autograd.grad(prediction, u, grad_outputs=cotangent)
late.fill(0)
torch.testing.assert_close(du, torch.full_like(u, 8.0))
```

Pass a tuple or list of dense Torch CUDA tensors or eligible native Forge
arrays on the same device. Each additional input is borrowed at entry and
read only during this scope. Exit publishes the dependency even on error.
These reads add no snapshots or forward saves and must be declared again
for another backward. Independent saves of the same bytes remain protected.
Run `python benchmarks/torch_cuda_graph_training.py` to compare separate
and combined handoffs with early reuse when Graph produces labels.

### Consuming gradients before the pipeline exits

A read stage alone does not track new outputs. If the next reader runs
after pipeline exit on the entering or default stream, no extra publication
is needed. Inside a pipeline, publish fresh Torch tensors on the producing
stream before leaving `pipe.access` or `saves.consume(pipeline=pipe)`.
The following examples reuse `add` and `stream` from above.

```python
w = torch.ones(32, device="cuda", requires_grad=True)
scale = torch.full_like(w, 3)
out = torch.empty_like(w)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(w, scale)), ti.interop.torch_cuda_saved_values() as saves:
            loss = (w * scale).sum()
        with saves.consume(pipeline=pipe):
            (dw,) = torch.autograd.grad(loss, w)
            pipe.publish(dw)
    pipe.launch_batch([(add, (dw, out, 1.0))])
torch.testing.assert_close(out, torch.full_like(w, 4))
```

For an existing destination, declare the write **before** backward. The
example accumulates into an existing leaf gradient. The caller provides
the buffer and must ensure that Torch uses it in place.

```python
w.grad = torch.full_like(w, 2)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(w, scale)), ti.interop.torch_cuda_saved_values() as saves:
            loss = (w * scale).sum()
        with saves.consume(pipeline=pipe, writes=(w.grad,)) as (dest,):
            loss.backward()
            assert w.grad is dest
    pipe.launch_batch([(add, (dest, out, 1.0))])
torch.testing.assert_close(out, torch.full_like(w, 6))
```

- `pipe.publish(dx, dy)` adds the whole fresh allocations to this stage's
  event. It adds no copy or host wait. Later stages wait for conflicts.
  Pass only actual tensors allocated by Torch in the stage. Omit absent
  gradients. Some derivatives return the incoming cotangent itself.
  Overlap with a declared input or destination, foreign non-resizable
  storage and unsupported layouts are rejected. Forge cannot prove freshness
  for undeclared storage. After rejection, finish the pipeline before using
  the results on the entering stream. Never try to publish an existing
  destination after writing it.
- `consume(writes=(buf,))` works with or without a pipeline and yields
  resolved destinations in order. Declare every updated buffer, including
  accumulated gradients. They must be disjoint from each other, saves and
  late reads. With no writes the context still yields `None`. The caller
  owns initialization, layout, autograd behavior and storage stability.
- Publication and declared writes survive exceptional exit through the
  stage event. A partial value may be invalid. Discard it or recompute.
  Join other queues before leaving the producing stage. For a delayed
  reader reserve the result before reuse, then pass that reservation to
  its actual consumer. A ready gradient can still have outstanding readers.
- Check `pipeline_publish` and `backward_writes` in Torch CUDA capabilities.
  Run `python benchmarks/torch_cuda_backward_outputs.py --delay 2000000`
  to compare handoffs in a periodic spring chain with a delayed diagnostic.

### Queuing results that may borrow inputs

Torch may return the incoming gradient for one argument and a fresh tensor
for another. When later readers need protection, use `pipe.defer_results`
inside the producing `pipe.access` or staged backward. This example uses
the earlier `stream` and `add` kernel. The outgoing reservations start
before the incoming one closes.

```python
a = torch.ones(32, device="cuda", requires_grad=True)
b = torch.ones_like(a, requires_grad=True)
scale, late = torch.full_like(a, 3), torch.full_like(a, 2)
left, right = torch.empty_like(a), torch.empty_like(b)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(a, b, scale)), ti.interop.torch_cuda_saved_values() as saves:
            y = a + b * scale
        source = ti.interop.defer_torch_cuda_read(late)
        with saves.consume(pipeline=pipe, reads=(source,)):
            gradients = torch.autograd.grad(y, (a, b), grad_outputs=source.tensor)
            da, db = pipe.defer_results(*gradients)
    assert source.closed
    pipe.launch_batch([(add, (da, left, 1.0)), (add, (db, right, 1.0))])
    assert da.closed and db.closed
torch.testing.assert_close(left, torch.full_like(left, 3))
torch.testing.assert_close(right, torch.full_like(right, 7))
```

- The operation must return only fresh Torch allocations or read-only views
  of declared inputs. Declare all shared arguments, keep bindings and sizes
  fixed, and join any workers on the stage stream. Use `writes` for existing
  destinations. Never report an in-place update as a borrowed result.
- Each tensor gets one independent read. Repeat a result for multiple
  readers. Missing gradients (`None`) retain their positions without a
  reservation. Cancel unused reads with `close()`. A later body exception
  still orders published work. Discard invalid values after partial failure.
- Only fresh storage acquires a new writer event. A borrowed result must
  share Torch storage and dtype with a declared read and use only its
  elements. For a strided input the pipeline checks the starting offset
  and advances along its axes. This covers common slices, permutations,
  singleton and broadcast dimensions. An enclosing span can contain holes.
  Unproven layouts and storage shared with a declared destination are
  rejected. Independent reimported aliases are rejected by default.
- No copies or automatic gradient removal. Use detached, versioned inputs
  to the reservation call. Enable `allow_strided=True` for strided results.
  A Forge batch still needs explicit `pack_inputs=True` to pack eligible
  noncompact inputs. A rejected tuple creates no outgoing reservations.
  Finish the pipeline before using unregistered results outside it.
- Check `deferred_results` in Torch CUDA capabilities. Keep `pipe.publish`
  for known fresh results without a reuse gap. Run
  `python benchmarks/torch_cuda_deferred_results.py --delay 2000000` to
  compare manual selection, queued results, explicit diagnostic copies and
  rotating two buffers for a slow reader.

### Receiving a read-only subview through DLPack

An external module can return either a fresh result or an input slice
with independent DLPack metadata. A new wrapper need not share the
original Torch version counter. Use `pipe.defer_call` to pass only the
declared tensors and receive one pending read per result. The module
chooses the slice. The caller needs neither a second copy of that choice
nor access to the module's internal buffers.

```python
def sensor(x):
    crop = x[1:, 2::2]
    return torch.from_dlpack(crop), crop.square()


samples = torch.arange(32, device="cuda", dtype=torch.float32).reshape(4, 8)
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
    with torch.cuda.stream(worker):
        raw, energy = pipe.defer_call(sensor, samples, rebind_aliases=True)
    squared = pipe.apply(torch.square, raw)
    with pipe.access(reads=(energy, squared)) as (expected, actual):
        torch.testing.assert_close(actual, expected)
    assert raw.closed and energy.closed
```

- Call on the producing stream with one or more ready, versioned read
  inputs. The module receives separate tensor metadata, sharing the
  underlying storage. It must use this stream or join its own work,
  leave the inputs unchanged and retain no hidden uses. The call guards
  checked writes and checks input versions on normal return. A failure
  still hands back submitted work. Changes are not rolled back.
- Return one detached tensor or a nonempty tuple following
  `defer_results`. Inside an existing stage or backward use
  `pipe.defer_results(*values, rebind_aliases=True)` directly.
  Both APIs default to rejecting independent overlapping wrappers.
  The Torch CUDA capability flags are `deferred_call` and
  `rebind_result_aliases`.
- With the option enabled a nonempty fixed-storage alias supplies only
  the geometry. The pipeline checks dtype, offset, strides and element
  coverage, then reconstructs a view of the declared read without
  copying. Its storage, version and original writer govern the read.
  For this reconstruction use Torch-managed inputs or pass the Forge
  ndarray directly. Another independent DLPack wrapper cannot identify
  an owner. Ambiguous owners, unproven coverage and aliases of declared
  destinations are rejected. Fresh allocations must be Torch-owned.
- Retire foreign aliases after handoff. Independent raw writes can
  bypass version checks. Keep bindings stable and declare every user.
  A read ends on consumption or cancellation. Sibling reads and saved
  values may still prevent reuse. For a noncompact batch input compare
  explicit packing with copying in the module while it has valid access.

Run `python benchmarks/torch_cuda_alias_results.py` with `--stride 1`
and `--stride 2`. Repeat with `--reverse` for the opposite starting order.

### Splitting a padded gradient

Check `strided_result_subviews` in Torch CUDA capabilities. Here the
gradient for `a` can borrow the second row of a padded input, while the
gradient for `b` is fresh. Pass both through the same handoff. The update
and the monitor each reserve one read of the first gradient. This example
uses the earlier `stream` and `add` kernel and cancels the unused second
gradient.

```python
a = torch.ones(32, device="cuda", requires_grad=True)
b = torch.ones_like(a, requires_grad=True)
pool = torch.full((2, 40), 3.0, device="cuda")
force = pool[:, :32]
out = torch.empty_like(a)
with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(a, b)), ti.interop.torch_cuda_saved_group(protect=True) as saves:
            pair = torch.stack((b, a - b.square()))
        with saves.consume(pipeline=pipe, reads=(force,)):
            ga, gb = torch.autograd.grad(pair, (a, b), grad_outputs=force)
            first, second, monitor = pipe.defer_results(ga, gb, ga)
    pipe.launch_batch([(add, (first, out, 1.0))])
    second.close()
    check = pipe.apply(torch.square, monitor)
torch.testing.assert_close(out, torch.full_like(out, 4))
torch.testing.assert_close(check, torch.full_like(check, 9))
```

Each reservation protects its own enclosing span, including gaps. Other
live saves and readers still apply. A Torch write to a sibling view can
increment the shared version counter even for disjoint bytes. Keep the
version stable until consumption. Compare fixed scheduling, explicit
copies and automatic handoff with
`python benchmarks/torch_cuda_shared_pipeline.py --ground`.

### Adding a reader after handoff

When a diagnostic is requested after the producer returns, the scheduler
can reserve another read from a pending handle. Do so before the first
reader enters its stage. Reuse the earlier `add` kernel here. The producer
passes through its input and the scheduler plans to reuse that slot before
the diagnostic runs.

```python
slot = torch.full((32,), 2.0, device="cuda")
updated = torch.empty_like(slot)
with ti.interop.torch_cuda_pipeline() as pipe:
    with pipe.access(reads=(slot,)):
        (current,) = pipe.defer_results(slot)
    monitor = ti.interop.defer_torch_cuda_read(current, snapshot=(slot,), pipeline=pipe)
    pipe.launch_batch([(add, (current, updated, 1.0))])
    with pipe.access(writes=(slot,)):
        slot.fill_(9)
    diagnostic = pipe.apply(torch.square, monitor)
assert monitor.snapshot_bytes == 128
torch.testing.assert_close(updated, torch.full_like(updated, 3))
torch.testing.assert_close(diagnostic, torch.full_like(diagnostic, 4))
```

- For strict sharing use `ti.interop.defer_torch_cuda_read(current)`.
  This adds no copy or stream wait. Every reader independently blocks
  checked writes until it submits or is cancelled with `close()`. Submit
  readers in either order. A closed or active handle cannot be extended.
- Only the caller knows which storage must be reused. `snapshot=(slot,)`
  explicitly permits a copy of the entire logical value if its byte span
  overlaps that slot. A fresh result elsewhere stays shared. A snapshot
  leaves all prior readers on the original allocation. Check
  `snapshot_bytes` on the new handle, even after consumption. Each request
  is independent. To share one copy, reserve from that copy's pending handle.
- A copy reads on the current Torch stream. Between stages pass the same
  `pipeline=pipe` so prior writes and subsequent readers and writers are
  ordered. Outside a pipeline provide ready inputs as for `torch_cuda_access`.
  For strided data opt in to `allow_strided=True` on the reservation and
  pipeline. Spans include gaps. A clone can change strides. Keep bindings
  stable and declare external uses. Hidden writes remain unsafe.
- Check `deferred_read_fanout` and `deferred_read_snapshot` in Torch CUDA
  capabilities. If all consumers can finish before reuse, direct handoff
  avoids this bookkeeping. For a strict delayed reader, wait to reuse the
  slot or rotate buffers. Compare these choices with
  `python benchmarks/torch_cuda_deferred_results.py --queued --delay 2000000`.

### Making room after readers have been queued

A scheduler may learn that a slot must be reused after it has already
distributed pending reads. Prefer a free slot or submit the readers first
if the schedule allows. If copying is acceptable, call `snapshot_reads`
between stages on the same pipeline or a linked one. Pass only the readers
you can move and the buffers you plan to write. The queues keep their
original handles and can consume them in either order.

```python
slot = torch.full((32,), 2.0, device="cuda")
with ti.interop.torch_cuda_pipeline() as pipe:
    with pipe.access(reads=(slot,)):
        first, second = pipe.defer_results(slot, slot)
    copied = pipe.snapshot_reads([first, second], before_writing=(slot,))
    with pipe.access(writes=(slot,)):
        slot.fill_(9)
    b = pipe.apply(torch.neg, second)
    a = pipe.apply(torch.square, first)
assert copied == 128
torch.testing.assert_close(a, torch.full_like(a, 4))
torch.testing.assert_close(b, torch.full_like(b, -2))
```

- Pass a tuple or list of pending reads. Only reads overlapping
  `before_writing` move. A match copies the **entire logical value** on
  the current stream. Gaps count for overlap. Use `allow_strided=True`
  on the pipeline for strided values. Cloning can change strides.
- The return value counts logical bytes copied in this call. Equal views
  with the same Torch storage, dtype, offset, shape and strides share one
  copy. Each handle's `snapshot_bytes` counts its cumulative logical
  snapshots, including shared ones. Do not sum these counters for traffic.
- Validation and copying precede replacement. On a copy failure the
  original reads remain reserved. Unlisted readers and saved tensors keep
  their protection. Use a checked write and keep using the same group.
  Select return ranges **after** moving readers. Earlier selections refer
  to their original storage. Do not mutate, rebind or consume the handles
  concurrently.
- Check `pipeline_snapshot_reads` in Torch CUDA capabilities. Compare
  early copying, queue replacement, late snapshots and direct handoff with
  `python benchmarks/torch_cuda_queued_snapshots.py --delay 1000000`.

### Deciding which backward inputs to preserve after forward

If you can wait, finish backward or rotate slots to avoid copying. For a
known overwrite, select the snapshot during forward. If the request arrives
later, use `pipeline_snapshot_saved` only when the module permits cloning
and its saved tensors cover **all** backward reads of those bytes.

```python
@ti.kernel
def reuse_weight(row: ti.types.ndarray(ti.f32, 1)):
    for i in row:
        row[i] = -1.0


weights = torch.full((2, 32), 3.0, device="cuda")
x = torch.ones(32, device="cuda", requires_grad=True)
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(worker):
        with pipe.access(reads=(x, weights)), ti.interop.torch_cuda_saved_group(protect=True) as group:
            loss = (x * torch.from_dlpack(weights[0])).sum()
        requested = weights[0]
        copied = pipe.snapshot_saved([group], before_writing=(requested,))
        assert copied == requested.nbytes
    pipe.launch_batch([(reuse_weight, (requested,))])
    with torch.cuda.stream(worker), group.consume(pipeline=pipe):
        (grad,) = torch.autograd.grad(loss, x)
        pipe.publish(grad)
torch.testing.assert_close(grad, torch.full_like(x, 3))
```

- Call `snapshot_saved` between stages on the collecting thread and CUDA
  stream, after forward and before the first unpack of each affected save.
  An unpacked save in a retained graph is too late. Keep bindings stable
  and order related accesses and every backward through the pipeline.
- Supply collecting groups and write targets as tuples or lists. Each
  overlapping live save is cloned in full. Strided spans include gaps,
  require `allow_strided=True` for strided reads and may change strides
  when cloned. A save shared by nested groups counts once. Separate saves
  of the same value count separately. The result counts logical bytes
  copied by this call. The group's `snapshot_bytes` still counts forward
  snapshots only.
- Failed cloning or registration leaves the original saves protected.
  A version conflict requires a valid new forward. Workspace references
  cannot be redirected. Prepare them before the call with `group.workspace`.
  Other groups, pending reads and undeclared uses remain separate. Always
  submit a checked write. Do not rely on this to handle hidden aliases,
  concurrent submission, raw external mutation or graph capture.
- Run `python benchmarks/torch_cuda_saved_aliases.py --reuse-first` to
  compare fixed scheduling, forward snapshots and late reuse. Fewer copied
  bytes need not reduce peak memory or step time.

### Reusing a slot while diagnostics are queued

Use direct handoff when the order is fixed. For variable delays the
scheduler can inspect a candidate between pipeline stages. Query on the
intended Torch stream, or the default stream for a Forge batch. This
example reuses the earlier worker `stream`. Only the diagnostic reading
`slot` needs to be submitted early.

```python
slot = torch.full((32,), 2.0, device="cuda")
other = torch.full_like(slot, 3)
with ti.interop.torch_cuda_pipeline() as pipe:
    with pipe.access(reads=(slot, other)):
        waiting = list(pipe.defer_results(other, slot))
    assert pipe.write_status(slot) == "protected"
    reader = next(job for job in waiting if job.overlaps(slot))
    waiting.remove(reader)
    with torch.cuda.stream(stream):
        diagnostic = pipe.apply(torch.square, reader)
    assert reader.closed and pipe.write_status(slot) in ("pending", "ordered")
    with pipe.access(writes=(slot,)):
        slot.fill_(9)
    later = pipe.apply(torch.square, waiting.pop())
torch.testing.assert_close(diagnostic, torch.full_like(slot, 4))
torch.testing.assert_close(later, torch.full_like(other, 9))
```

| `pipe.write_status(buffer)` | Decision for a checked pipeline write |
| --- | --- |
| `protected` | A live read, saved value or external access still protects the range. Choose another buffer or finish the relevant uses first. |
| `pending` | Another stream has an incomplete conflicting access that this stream has not waited for. The pipeline can order the write. To avoid that dependency, look for another slot. |
| `ordered` | No such conflict was found. Work on this stream may still be running. |

The hint uses existing range guards and event queries without inserting
waits, recording events or copying data. It neither reserves storage nor
validates a destination layout. It excludes the common pipeline entry
fence and cannot see undeclared work or unlinked pipelines' event histories.
A closed handle indicates handoff or cancellation. It does not establish
device completion. Keep using checked stages, with sizes and bindings fixed.

`reader.overlaps(*buffers)` checks a pending reader against the supplied
storage, including stride gaps. It does not consume the reader. Inspect
again after submitting a reader because other uses may still protect the
same bytes. If no eligible reader can run, choose another slot, delay reuse
or plan an explicit snapshot. The caller owns queue limits, cancellation
and the decision to run a diagnostic early. Do not poll for an unsubmitted
reader to finish. Close unused reservations on failure.

Check `pipeline_write_status` and `deferred_read_overlap` in Torch CUDA
capabilities. Run `python benchmarks/torch_cuda_deferred_results.py --lag 4`
to compare a fixed ring, manual lifetime tracking, checked selection,
single-slot snapshots and a smaller pool allowing early submission.

### Cooperating pipeline scopes

Prefer a single pipeline when the modules can use the same handle. When
each opens its own scope, pass `share=engine` at entry on the same host
thread, before exchanging data. Here the engine submits the update and
reuses the saved input while the training scope is still open. The example
uses the earlier `add` kernel and `stream`.

```python
src = torch.ones(32, device="cuda")
weight = torch.ones_like(src, requires_grad=True)
slot, out = torch.empty_like(src), torch.empty_like(src)
with ti.interop.torch_cuda_pipeline() as engine:
    engine.launch_batch([(add, (src, slot, 1.0))])
    with ti.interop.torch_cuda_pipeline(share=engine) as train:
        with torch.cuda.stream(stream), train.access(reads=(weight, slot)):
            with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                loss = (weight * slot).sum()
        assert engine.write_status(slot) == "protected"
        with torch.cuda.stream(stream), saves.consume(pipeline=train):
            (grad,) = torch.autograd.grad(loss, weight)
            (reader,) = train.defer_results(grad)
        engine.launch_batch([(add, (reader, out, 1.0)), (add, (src, slot, 8.0))])
torch.testing.assert_close(out, torch.full_like(out, 3))
torch.testing.assert_close(slot, torch.full_like(slot, 9))
```

- Linked scopes share declared ranges, stage events, waits and storage
  loans across streams. A checked write is blocked while the graph still
  holds the value. After the final backward the write can be submitted and
  the pipeline orders it after the actual read. Submit backward on the
  collecting stream. Keep existing snapshot, publication and cancellation
  rules. Layout and packing options remain local.
- An entry brings in the entering stream's preceding work. By default each exit,
  including an exception, joins **all** linked stages submitted so far on
  the default stream and returns the dependency to that scope's entering
  stream. It does not wait on the host. Continue using declared stages
  while sharing data. Interleave stages between modules, never nest them.
  Prefer one scope per group of operations to avoid frequent joins.
- Unlinked scopes have separate event histories. A pending read guards
  bytes before submission, but passing a handle alone does not order
  independent streams. Neither a closed handle nor an `ordered` hint
  proves that work outside the declared group has finished. For separate
  groups explicitly order both directions or finish one scope and hand its
  results to the next on a stream that received the return dependency.
- Check `shared_pipeline_order` in Torch CUDA capabilities. Run
  `python benchmarks/torch_cuda_shared_pipeline.py --delay 2000000` to
  compare immediate use, a single pipeline, explicit events and three
  cooperating modules. The fixed schedule can omit reservations because
  it knows the exact alias and the last use of each ring slot. Keep the
  checks when those assumptions can change.

### Returning the current result while other work continues

A module that exits every step can accidentally wait for an unrelated
diagnostic. If another linked scope stays open, call `return_only` once
between stages to select the ranges that the default and entering streams
need at normal exit. This example uses the earlier `stream` and keeps the
diagnostic with the engine. Reusing `other` through the engine still waits
for the diagnostic's read.

```python
src = torch.full((32,), 2.0, device="cuda")
other = torch.full_like(src, 3)
diagnostic_stream = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline() as engine:
    with ti.interop.torch_cuda_pipeline(share=engine) as model:
        with torch.cuda.stream(stream):
            updated = model.apply(torch.square, src)
        with torch.cuda.stream(diagnostic_stream):
            diagnostic = engine.apply(torch.square, other)
        model.return_only(updated)
    delivered = updated + 1
    with engine.access(writes=(other,)):
        other.fill_(9)
torch.testing.assert_close(delivered, torch.full_like(src, 5))
torch.testing.assert_close(diagnostic, torch.full_like(src, 9))
```

- Selection uses the current storage and includes gaps in strided views.
  At exit, the group returns dependencies on all submitted reads and writes
  overlapping those ranges, including peer accesses after selection. Work
  earlier on the same stream and the normal entry and default-stream
  dependencies still apply. No host wait or data copy is added.
- `model.return_only()` leaves all stages with the group. Use this when
  every subsequent use goes through a remaining pipeline. Unselected
  storage stays subject to the group's ordering and lifetime rules. Keep
  bindings fixed. External accesses are never inferred. Returning a range
  does not consume a pending reader or release a saved tensor.
- A scope exiting with an exception and the final linked scope always
  return the whole group. Without another open scope selection is rejected.
  A single long-lived pipeline avoids repeated scope entry and selection.
- Check `pipeline_return_only` in Torch CUDA capabilities. Compare the
  policies with `python benchmarks/torch_cuda_shared_pipeline.py --per-step --delay 2000000`.
  Use `--delay 8000000 --delay-every 4` to concentrate the same extra
  cycles into one of every four samples.

### Combining losses from separate forwards

When one backward uses several protected forwards, pass their scopes together.
This gives Forge one return dependency even if autograd releases the last
reference to a saved tensor inside backward. Use the same CUDA device and
stream for the example below. For independent worker forwards, see
the joined worker example under `saved_group_workers` below.

```python
with torch.cuda.stream(stream):
    w = torch.ones(32, device="cuda", requires_grad=True)
    left = torch.full_like(w, 2)
    right = torch.full_like(w, 5)
    with ti.interop.torch_cuda_saved_values() as first:
        a = w * left
    with ti.interop.torch_cuda_saved_values() as second:
        b = w * right
    loss = (a + b).sum()
    with first.consume(also=(second,)):
        (dw,) = torch.autograd.grad(loss, w)
torch.testing.assert_close(dw, torch.full_like(dw, 7))
```

Pass a tuple or list in `also`. Repeating a scope is harmless. Each scope
keeps its own snapshot policy and counters. Include all participating
scopes on each backward, including after `retain_graph=True`. Forge cannot
infer the other scopes from a loss. Completing forward does not permit
overwriting a value still saved for backward.

For a staged backward, use
`first.consume(also=(second,), reads=(late,), pipeline=pipe)` as a single
read stage under the same layout and fresh-output rules as above.
Keep late inputs in `reads`. Omitting a scope can let a subsequent writer
run before the device finishes reading its values. Stages cannot nest.
If one scope already covers all the saves, keep using `saves.consume()`.

When a cotangent is ready at backward entry, pass it directly in
`reads`. With the `guarded_handoff_registration` capability, checked
writes cannot overwrite it during allocator registration, even during
registration of an earlier operand. The same protection applies to
declared inputs of `torch_cuda_access`, `pipe.access`, `pipe.apply`
and `pipe.defer_call`. Protection covers registration through the return
dependency or pipeline stage event. Existing backward destinations,
`torch_cuda_access` writes and `pipe.apply` outputs also exclude checked
readers. In plain `pipe.access`, destinations exclude reentry through
admission. The body then owns the declared writes and can run a checked
Graph. Continue to order later users through the pipeline. A stage event
can still be pending.

For an earlier producer or a gap between stages, reserve the value at
production with `defer_torch_cuda_read` or `pipe.defer_results` and pass
the handle in `reads`. A registration failure leaves pending handles
available. Once the stage starts, an error can consume the handles and
leave partial writes. Keep bindings stable during argument resolution
and submission. Join independent work and exclude undeclared writers.

Run `python benchmarks/torch_cuda_joint_backward.py` to compare manual
ordering, nested and joint handoffs, and staged reads with a hand-written
or automatically collected second read set. Forge consumes the fresh
gradient after pipeline exit and the timing includes buffer reuse.

### Collecting saves across module boundaries

When the participating modules depend on the input, wrap their calls in
`torch_cuda_saved_group()`. Each module still protects its own operations
with `torch_cuda_saved_values()` and can return just its result. Nesting
ordinary save scopes alone can miss inner saves because Torch uses only
the innermost hook. By default a group installs no extra hook.

```python
def project(w, feature):
    with ti.interop.torch_cuda_saved_values():
        return w * feature


with torch.cuda.stream(stream):
    w = torch.ones(32, device="cuda", requires_grad=True)
    features = [torch.full_like(w, v) for v in (2, 5, 3)]
    with ti.interop.torch_cuda_saved_group() as group:
        loss = sum(project(w, feature).sum() for feature in features)
    with group.consume():
        (dw,) = torch.autograd.grad(loss, w)
torch.testing.assert_close(dw, torch.full_like(dw, 10))
```

- The default group observes CUDA saves made through Forge hooks while it is
  active. Unguarded operations, earlier saves and saves on other threads
  are outside its scope. Consumption requires a CUDA save or live
  `fixed_reads` on a workspace marker. The latter can have a zero save
  count. A nonzero count cannot establish that every module participated.
- The group tracks live saves without keeping the graph alive, including
  after a partial forward or discarded output. Modules can choose local
  snapshots. Nested groups count shared snapshots independently without
  making another copy.
- For direct consumption enter `group.consume()` on the collecting
  thread, device and stream for each backward. Use
  `group.consume(pipeline=pipe, reads=(late,))` for a staged read with late
  inputs. This orders all surviving saves in the group, even branches the
  loss does not use. Use smaller groups or explicit `also` lists for tighter
  control. For noncompact saves use `allow_strided=True` or consume outside
  the pipeline.
- Groups do not coordinate gradient accumulation across streams. Torch may
  add synchronization when graphs on different streams share a leaf. Keep
  direct borrowing when the last reader is known and writes are ordered.

Run `python benchmarks/torch_cuda_joint_backward.py --alternate` to compare
manual ordering, explicit lists and group collection with a third branch
on alternating steps.

#### Requesting gradients from another stream

When a coordinator supplies the cotangent after forward, use
`group.call_backward(operation, *reads)` on that coordinator. Forge runs
the callback on the collecting stream and orders the result back to the
requesting stream. Check `saved_group_call_backward` in Torch CUDA capabilities.

```python
collector = torch.cuda.Stream()
coordinator = torch.cuda.Stream()
with torch.cuda.stream(collector):
    w = torch.ones(16, device="cuda", requires_grad=True)
    x = torch.full_like(w, 3.0)
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        y = w * x

with torch.cuda.stream(coordinator):
    late = torch.full((32,), 2.0, device="cuda")[::2]
    (dw,) = group.call_backward(lambda dy: torch.autograd.grad(y, w, dy), late)
    ti.interop.torch_cuda_zero(late)
    torch.testing.assert_close(dw, torch.full_like(dw, 6.0))
```

- Stay on the collecting thread, device and runtime. Keep external stream
  owners alive. Use `also=(other_group,)` for groups collected on the same
  stream. Issue separate calls for different collectors. Finish all worker
  forwards first. Shared leaves may introduce additional Torch synchronization.
- Provide ready read-only inputs on the requesting or Forge default stream.
  Pass Torch allocations, current canonical Forge exports, eligible dense
  Forge arrays or pending reads of those values. The callback gets resolved
  tensors in order, with no packing. Join all other work to the collector
  before returning or raising. A stream switch alone does not order writes.
- Return a fresh detached Torch CUDA tensor or a flat tuple with optional
  `None` entries. The group checks against live saves, fixed workspace
  operands and declared inputs, and registers results on a different caller
  stream. Avoid hidden aliases. A derivative can return its cotangent
  unchanged. Use an explicit clone if independent storage is needed, or
  keep `consume()` on the collecting stream for aliases, existing outputs
  and pipelines.
- Both return dependencies stay inside the read guards. An entry failure
  leaves pending inputs available. Once entered, failure spends them even
  if result validation fails. Backward may already have released the graph.
  A failed return wait can require synchronizing the collector for recovery.

Run `python benchmarks/torch_cuda_group_call.py` to compare `call_backward`
with manual waits and registration. Both paths consume two protected
forwards in reverse order.

#### Letting the caller select early reuse

If a protected module runs beside an ordinary Torch operation, a nonempty
group can still miss the ordinary operation. Set `protect=True` to install
a Forge save hook for the surrounding code. Keep the scope narrow. A hook
around the whole model can capture many more saves than a hook around the
loss. In this example the module above saves `a` and plain Torch saves `b`.
Only the caller knows that the first allocation will be reused early.

```python
with torch.cuda.stream(stream):
    w = torch.ones(32, device="cuda", requires_grad=True)
    early = torch.full_like(w, 2)
    late = torch.full_like(w, 4)
    queued = ti.interop.defer_torch_cuda_read(early)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(queued,)) as group:
        with ti.interop.torch_cuda_access(queued, late) as (a, b):
            loss = (project(w, a) + w * b).sum()
    assert queued.closed and group.saved_count == 2
    assert group.snapshot_count == 1 and group.snapshot_bytes == early.nbytes
    with ti.interop.torch_cuda_access(writes=(early,)):
        early.fill_(9)
    with group.consume():
        (dw,) = torch.autograd.grad(loss, w)
torch.testing.assert_close(dw, torch.full_like(dw, 6))
```

- The two options are independent. With no `snapshot` selection at any
  level the hooks borrow all saves. Without `protect=True`, a selection
  applies only to saves that already pass through a Forge hook. A local
  hook and all active groups contribute their selections. Matching several
  selections copies the full saved tensor once per save. Repeated saves can
  observe different contents at the same address even with equal versions.
- Group selectors accept same-device dense strided Torch tensors, eligible
  Forge arrays, direct Torch CUDA imports and pending deferred reads. Both
  the selector and saved tensor include stride gaps in overlap checks.
  Selecting a queued input keeps its storage through the scope and leaves
  the read pending. Inside an active read use its resolved tensor instead.
  Keep storage sizes fixed. Other readers and unsnapshotted saves can still
  prevent reuse.
- The group does not order forward or detect hidden writes. Declare access,
  return any worker streams, and order each backward on the collecting
  stream. Other threads and unrelated save hooks can bypass collection.
  Avoid checkpointing, capture and runtime reset inside the scope.
- Check `saved_group_protection` and `saved_group_snapshot` in Torch CUDA
  capabilities. Run `python benchmarks/torch_cuda_group_reuse.py` to
  compare two buffers, a manual clone, immediate protected use and two
  queued paths with a separate current reader and reverse backward.

#### Collect worker saves for a joint backward

A module can keep its own Forge save hook and return just its result.
Here the caller saves one input and the two workers each save a weight.
Check the Torch CUDA capability `saved_group_workers`.

```python
device = ti.interop.torch_cuda_device()
left, right = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
x = torch.full((64,), 3.0, device=device, requires_grad=True)
weight = torch.full_like(x, 2.0)


def term(image, w):
    with ti.interop.torch_cuda_saved_values():
        return (image * w).sum()


with ti.interop.torch_cuda_saved_group(protect=True) as group:
    image = x.square()
    with ti.interop.torch_cuda_workers(saves=group) as workers:
        a = workers.apply(left, term, image, weight)
        b = workers.apply(right, term, image, weight)
    loss = a + 2 * b

assert group.saved_count == 3 and group.snapshot_bytes == 0
with group.consume():
    (grad,) = torch.autograd.grad(loss, x)
assert grad.eq(36).all()
```

- Pass the sole active `torch_cuda_saved_group(protect=True)` on its
  collecting thread, device and stream. Only the streams entered through
  these workers participate. Finish the entire worker group before each
  `consume()`, even after a partial join. Run each backward on the
  collecting stream with autograd operations that return their work to it.
- `apply` handles the forward dependencies and allocator registration.
  With `on`, manage storage lifetime yourself. Declare any external reads
  through their last use. Other hook implementations can hide saves.
- To copy a worker operand explicitly, select it with `snapshot=(weight,)`
  on the enclosing group before forward. Late replacement on the caller
  would need an extra dependency to the original worker for backward.
  Selecting any worker save in `snapshot_saved` rejects the whole request.
  Caller-only saves remain eligible. Declare aliases held independently
  by a workspace in `fixed_reads` and keep them stable through backward.
  The declaration checks the active forward stream even if the custom
  function saves only a CPU marker.
- Run `python benchmarks/torch_cuda_warp_workspace.py --worker-saves`.
  Compare separate and joined collection without inner hooks (`split`,
  `joined`) and with module hooks (`manual`, `nested`). Only `manual`
  requires both modules to export their records.

#### When a module saves an independent wrapper

A module may reimport a read-only input through DLPack and save just
one slice for backward. Torch's version counter on that wrapper can be
independent of the input's counter. Declare the input and enable the
existing save hooks. The caller below can recycle a row without knowing
which row the module chose.

```python
@ti.kernel
def clear_gain(row: ti.types.ndarray(ti.f32, 1)):
    for i in row:
        row[i] = 0.0


def module(x, gains):
    gain = torch.from_dlpack(gains[1])
    return (gain * x).sum()


x = torch.ones(32, device="cuda", requires_grad=True)
gains = torch.full((2, 32), 3.0, device="cuda")
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(worker), pipe.access(reads=(x, gains)):
        with ti.interop.torch_cuda_saved_group(protect=True) as saves:
            loss = module(x, gains)
    for row in gains.unbind():
        if pipe.write_status(row) != "protected":
            pipe.launch_batch([(clear_gain, (row,))])
    with torch.cuda.stream(worker), saves.consume(pipeline=pipe):
        (grad,) = torch.autograd.grad(loss, x)
        pipe.publish(grad)
torch.testing.assert_close(grad, torch.full_like(x, 3))
assert gains[0].eq(0).all() and gains[1].eq(3).all()
```

- Use `torch_cuda_access(reads=...)`, `pipe.access(reads=...)` or
  `workers.apply` around the forward operation. Collect actual saves
  with `torch_cuda_saved_values` or a protecting group. This includes
  deferred reads consumed in an access stage. A deferred read can close
  while the saved subview remains protected. A worker must collect and
  consume on its own forward stream.
- For a borrowed CUDA save, the hook also watches the versions of
  overlapping declared inputs on this thread. Each unpack checks for
  changes, including repeated backward. The additional references are
  detached and follow that save's lifetime. An explicit hook snapshot
  removes this dependency. A nonversioned overlapping input requires
  a snapshot or a versioned source.
- Checked writes are excluded over the saved byte span, including
  stride gaps. Torch in-place operations can increment a counter shared
  with a disjoint view. Use checked Forge writes for disjoint storage
  ranges. `write_status` is a hint. The checked submission still applies
  stream ordering and conflict checks.
- Keep input bindings stable. Version checks cannot see writes through
  another independent pointer. They do not protect unreported uses, work
  on other threads or separate workspace references. Keep the explicit
  workspace declaration for those additional backward reads.

Run `python benchmarks/torch_cuda_saved_aliases.py` with `--stride 1`
or `--stride 2` and repeat with `--reverse`. The benchmark checks the
gradient, state and number of rows still protected before backward.

#### Declaring inputs retained in a backward workspace

Some custom operators save an intermediate via Torch and separately keep
a view of an input. A hook snapshot of the intermediate cannot redirect
that view. When the operator keeps a nonempty CUDA save through each
dependent backward, declare its extra read-only inputs in the collecting
group with `group.workspace(*inputs)`. Pass the returned tensors to **all**
uses in the call, including the workspace. Here two squares stand in for
two calls sharing an input. A single differentiable clone serves both.

```python
with torch.cuda.stream(stream):
    x = torch.full((32,), 2.0, device="cuda", requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(x[8:16],)) as group:
        with group.workspace(x) as (operand,):
            loss = (operand.square() + operand.square()).sum()
    assert group.workspace_snapshot_bytes == x.nbytes
    assert group.snapshot_bytes == 0
    with ti.interop.torch_cuda_access(writes=(x.detach(),)):
        x.detach().fill_(9)
    for keep in (True, False):
        with group.consume():
            (dx,) = torch.autograd.grad(loss, x, retain_graph=keep)
        torch.testing.assert_close(dx, torch.full_like(x, 8))
```

- Provide ready, versioned, strided Torch CUDA tensors on the collecting
  thread and stream with gradient recording enabled. The declaration adds
  no stream edges. Order forward normally, for example inside a pipeline
  read stage. Keep bindings and contents stable through the last read.
- With no matching selector the operator receives the same tensor. Only
  **group** selections active at declaration time apply before the call.
  Overlap includes stride gaps. Each matching tensor object is cloned once
  per declaration. Different views can be cloned separately and strides
  can change. Select only operands whose semantics permit this. Check
  `workspace_snapshot_bytes` on a group active at declaration. It counts
  logical bytes separately from hook copies in `snapshot_bytes`. Do not
  sum nested group counters. Later selections cannot redirect workspace
  aliases that already exist.
- Every live nonempty CUDA save collected inside the block keeps the
  declared reads protected. Use `consume()` for each backward to include
  them in the handoff through the return event. Retained graphs and other
  saves can extend protection. Discarding a graph releases its saves.
  Forward failure can leave live saves. A failed backward need not release
  them. A traceback that retains a Torch output can keep its graph and
  guards alive. Store the error text instead if the graph must be dropped.
  Submitted operations are never undone.
- A normal exit without a live nonempty CUDA save raises. This check
  cannot prove that each operator keeps a suitable save. Keep declarations
  narrow. A save from an unrelated branch cannot cover another operator's
  lifetime. For callbacks that outlive the graph or operators without a
  suitable save, reserve reads separately through their actual last use.
  Independent writes, hidden queues and workspace recycling remain the
  caller's responsibility. Use ordinary save hooks alone for operators
  that read only their actual saves.

Check `saved_group_workspace` in Torch CUDA capabilities. Run
`python benchmarks/torch_cuda_workspace.py` for a custom backward that
retains the transform separately, a plain Torch control and fixed events.

### Comparing ownership of training buffers

If the inputs already live in Torch, borrow them with `from_dlpack`. If Forge
regenerates the inputs and labels every step, you can allocate two
`ti.ndarray` buffers, bind them to Graph and expose the same allocations
to Torch with `torch_cuda_view`. Both paths need stream ordering and
protection for values saved for backward.

Run `python benchmarks/torch_cuda_graph_training.py --compare-owners` to
alternate the two layouts on the same graphs and consumer stream. The
benchmark checks gradients and updated parameters at each validation step.
It reports binding qualification, blockers and the median of paired
differences (Forge-owned time minus Torch-owned time). Negative values
favor Forge ownership in that run. Reusing a preflattened binding frame
and sharing storage are independent properties. Timings exclude initial
allocation, binding and any migration of existing data. The comparison
raises if native export is unavailable.

### Reusing CUDA imports across submissions

For a compact CUDA tensor with a stable layout, import once with
`ti.interop.from_dlpack(tensor, copy=False)` and pass the view to
`graph.bind`. When the rest of the ordinary JIT Graph also qualifies,
`bound.fast_path_qualified` is true. Each `graph.submit(bound)` reuses
the argument descriptors and still checks closure, storage generations
and writes that overlap live backward saves. Order subsequent Torch
writes with the Graph separately. This qualification does not extend to
CUDA graph capture or `bind_batch`.

- After an in-place update, order the streams and submit again. When
  storage changes, import again and call `bound.update(dst=new_view)`,
  using the graph's argument name in place of `dst`. Closing an import
  invalidates future submissions with that import even if a new one
  has the same address. The runtime retains work already in flight.
- For one-off calls, pass a dictionary directly to `submit`. The raw
  argument cache releases the direct CUDA import after the call. Passing
  the same dictionary again repeats validation and argument preparation.
- Run `python benchmarks/torch_cuda_graph_training.py --compare-bindings`
  to alternate prebuilt dictionaries and published bindings on the same
  two imports, graphs and consumer stream. A negative paired difference
  favors binding in that run. Timing includes group completion and one
  diagnostic read, excluding initial import, dictionary creation and
  binding publication.

### Consuming an earlier allocation after the producer moves on

A direct import of a plain compact Torch CUDA tensor can serve both Forge
and Torch. Reuse `add` and `stream` from above. The producer moves to a
new allocation with `set_`. The consumer reads the previous allocation
via `dst` without maintaining a separate mapping back to Torch.

```python
with torch.cuda.stream(stream):
    producer = torch.empty(8, device="cuda")
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    with ti.interop.from_dlpack(x) as src, ti.interop.from_dlpack(producer) as dst:
        add(src, dst, 2.0)
        producer.set_(torch.zeros_like(producer))
        with ti.interop.torch_cuda_access(dst) as (original,):
            w = torch.ones_like(original, requires_grad=True)
            with ti.interop.torch_cuda_saved_values() as saves:
                loss = (original * w).sum()
    with saves.consume():
        (grad,) = torch.autograd.grad(loss, w)
    torch.testing.assert_close(grad, x + 2)
    torch.testing.assert_close(producer, torch.zeros_like(producer))
```

- `torch_cuda_view(dst)` gives independent tensor metadata with the original
  storage, offset and Torch version counter. It does not order streams.
  Imports also work with `torch_cuda_access`, pipeline `access` and `apply`,
  `snapshot` and `consume(reads=...)`. Torch-only access scopes still yield
  `None`. Other DLPack producers do not automatically qualify for a Torch
  alias. Check `capabilities()["providers"]["torch_cuda"]["torch_dlpack_alias"]`.
- Rebind before forward saves the value or after the last backward. Even
  `set_` on an adjacent slice may increment the shared version counter and
  invalidate backward. Request a snapshot during forward if you must mutate
  early. Never resize borrowed storage. A detected change of address or
  capacity retires the direct import. This cannot protect concurrent resizes
  or work already submitted.
- Closing the import prevents new submissions and new aliases through it.
  Existing Torch tensors and backward saves can keep the allocation alive.
  To check retirement of all Graph leases at a group boundary, keep each
  ticket and query each `done()` after the ordered consumer stream completes.
  The final ticket only covers its own submission. Continue protecting
  values still needed by backward.

Run `python benchmarks/torch_cuda_import_turnover.py` for 1, 4 and 32 steps
per allocation. Timing includes allocation, import, publication or update,
consumption, backward, close and group completion checks. The `manual`
route keeps a detached alias alongside the Graph binding. The `raw` and
`bound` routes consume the import directly using a dictionary and a binding
respectively. For an ordinary single kernel, compare `batch` as well. It
borrows tensors directly and skips import and Graph publication.

### When a Graph can write again

Reuse `add` and `stream` above. After the first ticket completes, Torch can
read the output. Once forward saves that output, changing the binding or
waiting on the ticket cannot make another write safe. Moving the second
submission before `consume()` raises before execution. On exit, the Forge
default stream has a dependency on the consumer stream. Writes still fail
if another graph or a retained backward needs the value.

```python
builder = ti.graph.GraphBuilder()
builder.dispatch(
    add,
    ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=1),
    ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=1),
    ti.graph.Arg(ti.graph.ArgKind.SCALAR, "bias", ti.f32),
)
graph = builder.compile()
src, dst = ti.ndarray(ti.f32, 8), ti.ndarray(ti.f32, 8)
src.fill(1)
bound = graph.bind({"src": src, "dst": dst, "bias": 1.0})
graph.submit(bound).wait()
with torch.cuda.stream(stream):
    with ti.interop.torch_cuda_access(dst) as (target,):
        u = torch.ones_like(target, requires_grad=True)
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = (u * target).sum()
    bound.update(bias=6.0)
    with saves.consume():
        (du,) = torch.autograd.grad(loss, u)
graph.submit(bound).wait()
torch.testing.assert_close(du, torch.full_like(du, 2.0))
torch.testing.assert_close(target, torch.full_like(target, 7.0))
```

Python JIT Graph checks current array bindings on every `run` (including
tracing), `submit` and `submit_batch`. Both frames of a pair are checked
before either runs. Proven reads and disjoint outputs remain usable. DLPack
imports and native slices use their reachable byte ranges. Unknown effects
or mixed access in an argument pack may cause conservative rejection. The
check adds no wait or snapshot. The explicit `wait()` calls above cover
individual executions and cannot account for future backward reads.

Use only declared stages inside a pipeline and submit Graph work directly
after pipeline exit. This protection does not cover loaded AOT graphs,
independent raw pointer writes or CUDA Graph capture.

### Using Torch on Forge-owned arrays

Pass an existing CUDA `ti.ndarray` directly to a handoff. Forge keeps ownership
of its allocation. This example reuses `add` and `stream` from above. Torch
updates the right half and later produces a fresh result. The last batch
still takes native arrays.

```python
a = ti.ndarray(ti.f32, 32)
b = ti.ndarray(ti.f32, 32)
with ti.interop.torch_cuda_access(a) as (t,):
    t.copy_(torch.arange(32, device=t.device, dtype=t.dtype))
add(a, b, 1.0)

with torch.cuda.stream(stream), ti.interop.torch_cuda_access(b) as (values,):
    left, right = values.chunk(2)
    torch.softmax(left, dim=0, out=right)
add(b, a, 2.0)

with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        squared = pipe.apply(torch.square, a)
        with pipe.access(reads=(squared,), writes=(b,)) as (src, dst):
            dst.copy_(src)
    pipe.launch_batch([(add, (b, a, 1.0))])

view = ti.interop.torch_cuda_view(a)
x = torch.arange(1, 17, device=view.device, dtype=view.dtype)
expected = (torch.cat((x, x.softmax(0))) + 2).square() + 1
torch.testing.assert_close(view, expected)
```

- With at least one native array, `torch_cuda_access` yields all corresponding
  Torch tensors in argument order. `pipe.access` yields reads followed by
  writes. Unpack a tuple even for one result. Torch-only scopes still yield
  `None`. The read-only operation in `pipe.apply` receives resolved inputs.
- Pass the current array directly when storage changes. The first export
  stores a private Torch base on the array. Subsequent handoffs share its
  storage and version counter while returning independent tensor metadata.
  For repeated use, prepare `ti.interop.torch_cuda_view(a)` once and pass that
  tensor or compact slices to the handoff methods.
  Preparation does not order streams. Use the view directly only on the Forge
  default stream. Use a scope on other streams. Keep shapes and storage fixed
  during a stage, including when supplying `out=` buffers.
- A view pins its original allocation. Destroying the array or resetting the
  runtime invalidates native access. Surviving Torch aliases retain the storage.
  Replacing an array with one of the same shape does not redirect old views.
  Release unused aliases, including slices kept across resets. Reuse requires
  both the last alias and outstanding work to finish. Torch's `record_stream`
  alone cannot protect a Forge allocation. The pipeline holds borrowed storage
  through completion or submission of the return dependency.
- Repeated exports of one native array through these methods share a Torch
  version counter. In-place Torch writes through any alias can invalidate
  saved values, even on adjacent slices. Direct Forge kernel writes still
  bypass version checks. Protect saved values and clone before saving if
  isolation is required.

Use ordinary nonempty dense arrays without gradients, allocated in stream
order in the same CUDA primary context. Supported scalar types are
`f16/f32/f64`, `i8/i16/i32/i64` and `u8`. Vector and matrix components add
trailing dimensions. Fields, structs, Graph-specific pools, host readback
storage, legacy cached suballocations and Vulkan CiG are excluded.
`forge_ndarray_export` indicates that the native export entry exists. Runtime
checks still apply to each allocation. Ineligible exports raise without
copying. Account separately for operator workspace and result allocations.

### Using strided views in Torch stages

If the Torch operator accepts strides, opt into
`torch_cuda_pipeline(allow_strided=True)`. Here one stream produces a
transpose and a second writes the odd columns of the original buffer.
Neither view requires an explicit layout copy.

```python
a = torch.arange(32, device="cuda", dtype=torch.float32).view(4, 8)
bank = torch.full((8, 8), -1.0, device="cuda")
dst = bank[:, 1::2]
first, second = torch.cuda.Stream(), torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
    with torch.cuda.stream(first):
        src = pipe.apply(lambda x: x.square().t(), a)
    with torch.cuda.stream(second), pipe.access(reads=(src,), writes=(dst,)):
        torch.add(src, 1, out=dst)
torch.testing.assert_close(dst, a.square().t() + 1)
torch.testing.assert_close(bank[:, ::2], torch.full_like(dst, -1))
```

- Without `out=`, `pipe.apply` can return a view on fresh storage. The pipeline checks
  for overlap between the result storage and all supplied input storages,
  including offset DLPack aliases. It tracks the whole new storage as
  written. The operation must still guarantee freshness. Use
  `out=` for disjoint Forge destinations or `pipe.access(writes=...)` for in-place work.
- Reads can broadcast. For writes, axes are checked in increasing stride
  order. The pipeline rejects ambiguous overlap and broadcast destinations.
  Dependencies and saved-value checks cover enclosing byte ranges including
  gaps. Interleaved views may therefore serialize or conflict conservatively.
  Declare the views used, keep bindings and sizes stable and join all workers.
- `saves.consume(pipeline=pipe)` accepts strided saved values and late
  gradient inputs in this mode. Use the forward stream and declare any
  existing destinations in `writes`. Check the operator's own layout rules and
  internal copies. This option does not pack Forge arguments or write back
  temporary outputs. Kernel input packing still requires `pack_inputs=True`.

Run `python benchmarks/torch_cuda_input_packing.py --rgba` to compare
declaring the parent buffers, explicitly packing the pooled result and
passing RGB views directly. All three update RGB in existing RGBA storage
on a second stream before Forge reads the result.

### Deferring waits until stages conflict

Group related stages in a `torch_cuda_pipeline()` when the next batch can work
on independent data. Using the earlier `add` kernel and `stream`, the right half
can run concurrently with the square on the left. The last batch waits for the
square. The later negation on the same worker is joined at scope exit.

```python
with torch.cuda.stream(stream):
    worker = torch.cuda.Stream()
    src = torch.arange(32, device="cuda", dtype=torch.float32)
    buf, dst = torch.empty_like(src), torch.empty_like(src)
    left, right = buf.chunk(2)
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(add, (src, buf, 1.0))])
        with torch.cuda.stream(worker):
            squared = pipe.apply(torch.square, left)
        pipe.launch_batch([(add, (right, dst[16:], 2.0))])
        with torch.cuda.stream(worker), pipe.access(writes=(left,)):
            left.neg_()
        pipe.launch_batch([(add, (squared, dst[:16], 3.0))])
    torch.testing.assert_close(dst[:16], (src[:16] + 1).square() + 3)
    torch.testing.assert_close(dst[16:], src[16:] + 3)
    torch.testing.assert_close(left, -(src[:16] + 1))
```

Have all existing storage, including output buffers, ready on the entering
stream. Within the group, submit all shared accesses through the following
methods. Keep argument generation free of writes. Do not resize or rebind
storage or switch streams within a stage.

- `pipe.launch_batch(commands)` reuses strict batch binding. Forge derives byte
  ranges from actual arguments. Only proven read-only arguments can run
  alongside other readers. Treat all others as possible writes. Forge
  batches run on the same default stream.
- `pipe.apply(operation, *inputs)` invokes a read-only Torch operation on the
  current stream. Pass all shared inputs explicitly. By default return one compact tensor
  backed by fresh Torch storage allocated on that stream. Forge registers the result without a staging
  copy. The operation still pays for its computation and allocation. Returning
  an input storage alias raises. Forge cannot detect hidden accesses in closures
  or prove that an allocation is fresh.
- `with pipe.access(reads=(x,), writes=(y,)):` uses existing buffers on the
  current Torch stream. Declare all shared ranges first. List in-place uses
  under `writes` only. Concurrent readers can proceed together. Writes wait
  for all prior overlapping readers and writers, including through other views.

At exit the Forge default stream and entering stream receive outstanding
dependencies, including work submitted before an exception. There is no host
wait or rollback. Join any other streams explicitly. Use these same methods
for intermediate consumption since stages do not immediately return control
of the data to the caller stream.

Use one device and one host thread. Ordinary CUDA submissions require
compact Torch-owned tensors or eligible Forge arrays by default. Only `pipe.launch_batch`
can opt into packing noncompact read-only inputs. Do not nest stages, reset
the runtime or capture a CUDA Graph. The rules for saved values still apply. Each stage records an event.
Checking conflicts costs more as the number of tracked ranges grows. Long
groups periodically query completion without blocking and retire finished
entries. Pending work still consumes resources. Scope the group to related
work. For immediate use, `launch_torch_batch` and `torch_cuda_access` avoid
range tracking.

Run `python benchmarks/torch_cuda_pipeline.py --window 8` to compare immediate
handoffs, manual double buffering and range-based ordering. The benchmark
alternates two images and checks the mean of every pooled frame. A separate
diagnostic counts how often the next write finishes before the previous
consumer. Timed groups include temporary pooling allocations and a final wait
on the default stream. Add `--owner forge` to use Forge allocations for both
images and results. Torch is the default. Use a window of 2 for small operations.

### Use fresh results on different streams

Set `allow_tuple=True` on `pipe.apply` to accept a tensor or a flat tuple
of tensors, including named results. Check `pipeline_fresh_tuple` under
`ti.interop.capabilities()["providers"]["torch_cuda"]`. For a missing
gradient, leave `None` in its position. At least one tensor is required.
Forge passes resolved inputs to the callable and returns the original
result object. The entire stage records one completion event. Later
consumers of either result can run on different streams.

```python
def fresh_order(x):
    return torch.sort(x, stable=True)


device = ti.interop.torch_cuda_device()
producer, consumer = (torch.cuda.Stream(device=device) for _ in range(2))
keys = torch.tensor([2.0, 1.0, 1.0, -1.0], device=device)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(producer):
        pair = pipe.apply(fresh_order, keys, allow_tuple=True)
    with torch.cuda.stream(consumer):
        rank = pipe.apply(torch.clone, pair.indices)
    squares = pipe.apply(torch.square, pair.values)

assert rank.tolist() == [3, 1, 2, 0]
assert squares.tolist() == [1, 1, 1, 4]
```

- Each result must use fresh Torch-owned storage. Multiple views can
  share a new allocation. Dependencies cover the whole allocation even
  for a slice. Use `allow_strided=True` on the pipeline for supported
  noncompact results. No implicit packing occurs.
- Returning an input alias or a non-resizable foreign allocation raises.
  A DLPack round trip can hide the allocator from `record_stream`.
  Keep the original Torch result. For input views with a future reader,
  use `pipe.defer_call` under its alias rules. For existing Forge slots,
  use `out=` separately without `allow_tuple`.
- An invalid member prevents publication of the whole tuple. Discard
  failed results. Work already submitted is still ordered, including
  input reads. A queued input is consumed once the stage starts.
  Keep inputs read-only. Checked writes during the operation are blocked,
  but Forge cannot intercept raw mutations.
- For a multi-statement stage, `pipe.access` with `pipe.publish` remains
  available. Compare `publish` and `apply` in
  `python benchmarks/torch_cuda_worker_sort.py` and repeat with `--reverse`.
  Both use fresh outputs and include caller completion.

## Measuring interoperability cost

Zero-copy describes a storage path, not a latency guarantee. Include ownership
handoffs, packing, synchronization and presentation in the application's measured
window. Reuse imported views while the allocation is valid; recreating them per
call includes setup cost. Compare like-for-like layouts and completion boundaries.

Use display statistics to distinguish shared and staged submissions. Measure
dedicated/shared GPU memory and host memory separately; do not infer transfer-free
execution from a pointer or capability query alone.

### Write Torch results into existing Forge arrays

Check `ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_forge_out"]`.
Use `pipe.apply(op, *inputs, out=dst)` for a Torch operation that writes
a dense Forge array or a nonempty tuple of such arrays. For example, a
stable sort produces values and indices with different element types.

```python
def pipeline_sort():
    sorter, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    keys = torch.tensor([2., 1., 1., -1.], device="cuda", dtype=torch.float32)
    values = ti.ndarray(ti.f32, 4)
    indices = ti.ndarray(ti.i64, 4)

    def stable(x, *, out):
        return torch.sort(x, stable=True, out=out)

    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(sorter):
            pair = pipe.apply(stable, keys, out=(values, indices))
        with torch.cuda.stream(consumer):
            squared = pipe.apply(torch.square, pair.values)
            order = pipe.readback([indices])
        with pipe.access(writes=(values,)) as (dst,):
            dst.zero_()
    return squared, order


squared, order = pipeline_sort()
assert squared.tolist() == [1., 1., 1., 4.]
assert order.wait()[0].tolist() == [3, 1, 2, 0]
```

- Declare every input, including pending reads. The operation receives
  Torch tensors and the destination views as the keyword argument `out`.
  Write all outputs on the current stream and return those exact objects
  in order, with unchanged bindings and layouts. Named tuples such as
  the sort result keep their fields. The views alias the slots, so save
  or consume a result before overwriting it.
- The pipeline checks destination conflicts before consuming pending
  reads. Input and output byte ranges must be disjoint and destinations
  cannot overlap each other. Use `pipe.access` for in-place work. A
  protected backward value can still block a write. A stage does not
  automatically save or differentiate an operation.
- One event covers the inputs and all outputs. Keep using declared
  stages, including when passing a returned view to a linked pipeline.
  Subsequent reads and writes wait only for the conflicting stages.
  If the call raises or returns invalid outputs, pending reads used by
  the operation are consumed. Treat all destinations as partially written
  and overwrite them before relying on their contents.
- The handoff does not copy results. The operation can allocate scratch.
  Only the explicit readback above transfers indices to the host. The
  final assertions also consume results on the host. If an operation lacks
  an output argument, explicitly copy fresh results into the slots in a
  declared stage or use the fresh results directly.

Run `python benchmarks/torch_cuda_worker_sort.py` and repeat with
`--reverse`. Compare `pipeline_out` with the same slots bound by hand
in `pipeline`, the fixed events in `manual`, and the explicit `copy` path.

## Read CUDA counters before deciding whether to retry

Check `ti.interop.capabilities()["providers"]["torch_cuda"]["readback"]`.
When a host decision needs exact values, `torch_cuda_readback` requests
an explicit copy. A renderer can submit a count snapshot, enqueue safe
bounded work, and check capacity before publishing results. The renderer
still owns the overflow policy and any retry.

```python
def count_snapshot(a, b):
    return ti.interop.torch_cuda_readback((a, b))


with torch.cuda.stream(torch.cuda.Stream()):
    x = torch.tensor([11, 19], dtype=torch.int64, device="cuda")
    first = count_snapshot(x[:1], x[1:])
    x.add_(1)
    second = count_snapshot(x[:1], x[1:])
    assert first.packed_bytes == first.host_bytes == 16
    assert [v.item() for v in second.wait()] == [12, 20]
    assert [v.item() for v in first.wait()] == [11, 19]
```

- Pass a nonempty list or tuple of compact, detached CUDA tensors owned by
  Torch, exportable dense Forge arrays, compact views of their current
  CUDA exports, or pending reads of these sources. Use
  nonempty inputs of one type, i32, i64, f32 or f64. Supply Torch values
  ready on the current stream. Join worker outputs before submission.
  Invalid layouts fail before pending reads are consumed. Once the read
  starts, a failed pack or copy consumes those reads. If the return
  dependency for a native read fails, Forge waits on the reader stream
  before releasing reservations and propagating the error.
- One source copies directly to pinned CPU storage. By default, multiple
  sources first use a contiguous CUDA buffer. `packed_bytes` counts bytes written
  into that buffer and `host_bytes` counts bytes transferred to the host.
  Count earlier application packing separately. No change to strict
  borrowing or Vulkan `readback_batch`.
- Reuse inputs on the submitting stream after enqueue. The Forge default
  stream receives the last native read, after packing or after the last
  direct copy. A pending read protects bytes until submission, not an immutable
  historical value. Order other writers yourself.
- `done()` polls the copy event. `wait()` waits through that copy and returns
  by default the same tuple of CPU tensors in input order and shapes on repeated calls.
  Later stream work falls outside the wait. Each ticket has independent
  storage. Bound outstanding requests and retained results to limit pinned
  memory. The Torch allocator can cache released blocks. Allocation and
  first use can incur costs even when no explicit host wait is requested.

For small capacity decisions, check `direct_readback` and `readback_values`
in the same provider. Both options also work with `pipe.readback`.

```python
def capacity_ticket():
    counts = torch.arange(4, device="cuda", dtype=torch.int64)
    ticket = ti.interop.torch_cuda_readback(
        (counts[1:2], counts[2:]), pack=False, as_values=True
    )
    counts.zero_()
    return ticket


ticket = capacity_ticket()
assert ticket.copy_count == 1 and ticket.packed_bytes == 0
assert ticket.host_bytes == 24 and ticket.wait() == (1, 2, 3)
```

- `pack=False` skips CUDA packing. Consecutive slices adjacent in one
  storage share a copy. Separate allocations, gaps and repeated ranges
  can increase `copy_count`. Each ticket still uses one pinned buffer.
  Keep packing when fewer transfers or earlier reuse matters more.
- `as_values=True` flattens all sources in order into one tuple of Python
  numbers at `wait()`. A successful wait caches that tuple and drops the
  ticket's pinned storage and event references. A failed wait retains them
  for retry. This conversion costs CPU time and space per element. Keep
  the tensor default for large results or when shapes matter.

Run `python benchmarks/torch_cuda_readback.py` with and without `--native`.
Add `--tail-cycles 16000000` to compare host decision latency with the
time to finish later work. Repeat with `--reverse` for the other order.
Both benchmarks use separate counters. `direct` skips packing and
`values` also requests Python numbers. Reported packing includes the
application's own staging.

### Read the end of a shared prefix sum

Check `readback_native_views` in the Torch CUDA provider. When successive
scans overwrite one native buffer, request the count after each scan.
The example takes one eight-byte host copy per scan without a separate
device counter, publication kernel or staging copy. The tickets may be
consumed later in either order.

```python
device = ti.interop.torch_cuda_device()
prefix = ti.ndarray(ti.i64, 337)
scan = ti.algorithms.PrefixSumExecutor(337)
with torch.cuda.stream(torch.cuda.default_stream(device)):
    view = ti.interop.torch_cuda_view(prefix)
    tail = view[-1:]
    tickets = []
    for weight in (2, 3):
        view.fill_(weight)
        scan.run(prefix)
        tickets.append(ti.interop.torch_cuda_readback([tail], pack=False, as_values=True))

second, first = reversed(tickets)
assert second.wait() == (1011,) and first.wait() == (674,)
assert all(t.host_bytes == 8 and t.packed_bytes == 0 for t in tickets)
```

Use compact, detached views of the current runtime's `torch_cuda_view`
export. Each view shares the allocation and its native stream ordering.
Recreate it when replacing the allocation. A separate DLPack import of
the same pointer is ineligible. A pending read of such a canonical view
works too. On a pipeline use `pipe.readback` so later stages see the
selected byte ranges. For independent worker writes, join them first.

An alias alone does not capture a value. Submit before the next overwrite.
Each request has its own completion and pinned storage. If you need a
single host wait for several successive scans, explicitly clone each
tail on the producer stream and read the copies together. Count those
device copies separately. For noncompact views, explicitly arrange a
compact input or handle the rejection. Neither path changes strict
zero-copy kernel binding.

Run `python benchmarks/torch_cuda_prefix_readback.py` to compare both
routes with a publication kernel, a reusable pinned buffer and full-array
readback. Change `--size` and `--views` to vary the cost of each decision.

### Reading counters written by a pipeline stage

Check `ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_readback"]`.
When a worker stage writes a counter, call `pipe.readback` between stages
on the stream that should perform the copy. The standalone function has
no access to pipeline history. Calling it on another stream without
ordering the writer first can return an old value.

```python
def pipeline_counts():
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    counts = torch.empty(2, device="cuda", dtype=torch.int64)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(writer), pipe.access(writes=(counts,)):
            counts.fill_(17)
        with torch.cuda.stream(reader):
            ticket = pipe.readback([counts[:1], counts[1:]])
        with pipe.access(writes=(counts,)):
            counts.zero_()
    return ticket


ticket = pipeline_counts()
assert ticket.packed_bytes == ticket.host_bytes == 16
assert [t.item() for t in ticket.wait()] == [17, 17]
```

The source requirements and ticket are the same as above. Even with
`allow_strided=True`, supply compact sources. Declare every conflicting
access in this pipeline or a linked peer. Join independent worker results
before use. A linked reader can call `peer.return_only()` after submitting
the request if another scope stays open and no data needs to return early.

- The read waits for overlapping writes, including peer writes. With one
  source or with `pack=False`, the final copy event orders later writes
  to all inputs. With several packed sources,
  later writes can reuse the originals once packing finishes. A later
  stage on the copy stream still follows the transfer in stream order.
- Wait on the ticket to consume the host values, even after pipeline exit.
  Bound both pending requests and retained CPU results. The application
  decides when to check capacity and what to retry.
- If recording a stage event fails, the pipeline synchronizes that stream
  before releasing its loans and propagating the error. If returning
  recorded work to the default stream fails, it waits on recorded events.
  These recovery waits assume CUDA can still complete work. They do not
  undo partial writes.

Run `python benchmarks/torch_cuda_pipeline_readback.py` with and without
`--tail-cycles 16000000`, then repeat with `--reverse`. Compare the time to
the host decision and the time to finish all work. The staged control also
orders by range and packs the counters explicitly.

### Retiring storage inside an open pipeline

Check `pipeline_retire_completed` under
`ti.interop.capabilities()["providers"]["torch_cuda"]`. In a long group,
a temporary Forge array can lose its last application reference while a
worker still needs it. Each declared worker use keeps its storage alive.
The following producer, reduction and host copy run on different streams.

```python
def residual_norm():
    x = torch.full((64,), 3.0, device="cuda")
    y = torch.ones_like(x)
    residual = ti.ndarray(ti.f32, 64)
    writer, worker, reader = (torch.cuda.Stream() for _ in range(3))
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(writer):
            pipe.apply(torch.sub, x, y, out=residual)
        with torch.cuda.stream(worker):
            score = pipe.apply(torch.linalg.vector_norm, residual)
        with torch.cuda.stream(reader):
            ticket = pipe.readback([score], as_values=True)
        del residual
        (value,) = ticket.wait()
        return value


assert residual_norm() == 16.0
```

- A successful `wait()` between stages on the submitting thread releases
  pipeline loans covered by the copy, including earlier work ordered
  through intermediate events. A later use of the same bytes and a reader
  on an unrelated stream retain their own loans. This also works after a
  linked producer exits with `return_only()`. Polling `done()` alone does
  not release these references.
- With no host decision, call `pipe.retire_completed()` between stages
  when holding completed work is costly. It queries distinct recorded
  events in the shared range history and removes completed records and
  their loans. It adds no stream wait. Its return value counts dropped
  loans. Several can refer to one allocation. Querying every stage adds
  overhead, so prefer existing decision or batch boundaries.
- Saved tensors, deferred reads, live aliases and allocator caches have
  separate lifetimes. Neither count nor ticket completion measures
  physical memory returned. Keep using checked stages for reuse. The
  caller must still protect owners of independent foreign wrappers.

Run `python benchmarks/torch_cuda_pipeline_retirement.py` and repeat with
`--reverse`. It compares fixed events, grouped use of the same slots and
changing native storage. The untimed sample tracks Python storage wrappers.

## Latest-completed batch readback

For a display or a sampled diagnostic, offer a snapshot after the producer update. The producer can ignore the return value and continue. A poll consumes the newest complete sample once or returns `None`. The NumPy arrays in one sample belong to the same submission and survive later updates and stream closure.

```python
# position is a 1-D vector array. status is a scalar array or Field.
with ti.interop.prepare_readback([(position, [7, 2, 7]), status], slots=3) as stream:
    for step in range(1, 101):
        advance(position, status)
        stream.submit()
        if step % 8 == 0:
            sample = stream.poll()
            if sample is not None:
                points, flags = sample.values
                display(sample.index, points, flags)
    counts = stream.stats()
```

- Mix ordinary compact ndarrays and scalar, vector or matrix Fields. Select rows of 1-D sources with a nonempty integer sequence or slice. Positions are zero-based, including for offset Fields. Order and duplicates are preserved. Preparation validates and freezes the indices. Rebuild the stream to change the selection. Order writers and offers on one Program queue.
- CUDA reuses pinned host slots and Vulkan reuses host-readable staging. CPU copies eagerly. Selecting every row in order skips the index upload and gather. For other selections a CPU ndarray of at most 256 KiB is copied to reusable host scratch before gathering. Other projections and Field conversions launch additional kernels and may compile on first use. Preparation, close and explicit synchronization can wait. Offers and polls do not wait for device completion. Host locks still apply.
- For complete 1-D scalar or vector Fields of the same dtype and similar lengths, one kernel and one transfer can serve several columns. Return order, shapes and total bytes are preserved. Mixed types, offset Fields and irregular selections retain their individual paths.
- Use `stream.submit(before_capture=update_diagnostics)` to defer optional display work. The producer calls the zero-argument callback immediately before capture only when a slot is available. A skipped offer never calls it. Exceptions propagate without advancing the offer index. Device writes already made by the callback remain in effect. Keep recursive submissions, required updates, rejection checks and alarms out of this callback.
- Choose an integer `slots` from 1 to 256 (default 3). Preparation allocates storage for one full packet per slot. Under pressure, a completed older sample may be replaced or the offer skipped (`False`). A `True` return means the copy was scheduled. No acknowledgement is required. A single slot may be reused before a poll. Latency and delivery rate depend on load.
- `sample.index` counts all offers from one, including skips. It matches the step number only with one offer per step. Inspect `submitted`, `skipped`, `superseded`, `delivered`, `pending` and `packet_bytes` with `stats()`. Close retires unconsumed samples. Read explicitly if you need the exact final state.
- For Graph JIT use `graph.submit(args, observations="latest")` and `graph.poll_observations()`. For a standalone Runtime graph exported with `add_observed_graph`, `run.submit_latest()` runs the payload once even on snapshot saturation. `run.poll_observations()` returns an `index` and a flat port dictionary in `values`. Only latest offers count towards that index and `run.latest_observation_stats()`. The method requires directly readable private slots and rejects unsupported storage before launch. Slots whose raw arrays escaped through exact leases are ineligible for latest samples.

Keep exact reads or device-side decisions for convergence, rejection and alarms that require every intermediate value. Run `python benchmarks/latest_readback.py cuda --every 16` to compare preparation, submission, consumption and drain costs alongside sample counts, skips and lag. Substitute `cpu` or `vulkan` for other backends.

### Checking every step

Choose the delivery policy according to when the result affects computation. Three slots bound storage. They cannot guarantee a deadline.

- Use the default `delivery="latest"` for display or trends. A fault can occur between two healthy samples. To retain the first fault, store its step and cause on the device on every update and clear them only after an exact read and handling.
- Use `delivery="ordered"` when the CPU must log every result and can lag behind. The example below assumes that later computation is independent of the log. Include the application step in the packet.
- If the next step depends on a CPU decision, obtain the exact result for this step before advancing. Process older packets first. The head may belong to an earlier step. Use exact observation tickets for Graph JIT and exact observation leases for standalone Runtime graphs.
- For same-step device decisions, use a kernel guard or have a Graph condition write a predicate for `if_then_else`. Only qualified device branches avoid host selection. Check `ti.graph.structured_control_capabilities()["device_control"]["if"]` and use `lowering_mode="native_required"` when device execution is mandatory. Place display capture after the decision. See [control flow](graph_runtime_optimization.en.md) and the [three-backend test](../../tests/python/graph/test_graph_readback_control.py).

```python
with ti.interop.prepare_readback([step_id, status], delivery="ordered") as stream:
    for _ in range(100):
        advance(step_id, status)
        try:
            stream.submit()
        except BufferError:
            record(*stream.wait_next().values)
            stream.submit()
        sample = stream.poll()
        if sample is not None:
            record(*sample.values)
    while (sample := stream.wait_next()) is not None:
        record(*sample.values)
```

With ordered delivery, `poll()` checks only the oldest packet and returns `None` if it is not ready. `wait_next()` waits for that packet or returns `None` on an empty queue. A full stream raises `BufferError` before the callback and does not assign an index. Take one packet and retry the same step before modifying the sources. The example uses one producer and one consumer on the same thread. Drain the stream before normal exit. Unread packets cause `close()` to raise. Explicit `close(discard=True)` or exceptional context exit retires unread results and counts them in `stats()["discarded"]`.

## Vulkan snapshots and PyTorch CUDA storage

Use `ticket = ti.interop.readback_batch([counts, colors])` on the Vulkan compute queue. The ticket captures the arrays before later writes. Poll with `ticket.done()` and consume the NumPy results in input order with `counts_np, colors_np = ticket.wait()`. Each ticket owns one packed host-readable allocation. The native submission pins the resources, records the copies and a transfer-write to host-read barrier, then records a queue-prefix completion. The first wait maps, invalidates and copies once. Subsequent waits return the cached arrays. Consume tickets before resetting their Program. Materialized results survive reset. Bound the number of outstanding tickets to bound staging memory. [Khronos synchronization examples](https://docs.vulkan.org/guide/latest/synchronization_examples.html)

```python
with ti.interop.TorchVulkanBuffer(ti.math.vec3, n) as shared:
    project(shared.ndarray)
    with shared.torch_access(stream) as xyz:
        xyz.mul_(2)                      # CUDA tensor with shape (n, 3)
    consume(shared.ndarray)
```

When a CUDA operation needs several shared allocations together, give them to the same stream in one scope. Each allocation retains its own lifetime and ownership barrier. Forge uses the first buffer's semaphore pair for the group.

```python
with ti.interop.torch_access((keys, indices), stream) as (k, i):
    torch.sort(k, stable=True, out=(sorted_values, i))
```

Here `keys` and `indices` are shared buffers. Allocate `sorted_values` on the same CUDA device before the loop. Reuse the buffers and join any CUDA side streams before leaving the scope. [Khronos multi-buffer interop test](https://github.com/KhronosGroup/OpenCL-CTS/blob/d338b42e8f97da34dfcaf71683acb1bd31c09fcc/test_conformance/vulkan/test_vulkan_interop_buffer.cpp#L553-L605)

Vulkan owns a dedicated, exportable, device-local buffer with exclusive compute queue access. Forge checks the external handle capabilities, physical device UUID and active CUDA context, then imports one CUDA mapping. DLPack gives PyTorch a compact tensor whose storage deleter retains that mapping independently of the Vulkan Program. A CUDA slice can survive owner close or Program reset.

In builds with interop support, `ti.interop.capabilities()["providers"]["torch_vulkan"]` reports `candidate` when Vulkan external memory and external semaphores are enabled. The `graphics_buffers` flag also requires a graphics queue. The vendor and device name are diagnostic. An opened buffer exposes its qualified `device_uuid`. [NVIDIA simpleVulkan](https://github.com/NVIDIA/cuda-samples/blob/v12.5/Samples/5_Domain_Specific/simpleVulkan/VulkanBaseApp.cpp) · [PyTorch DLPack](https://docs.pytorch.org/docs/stable/generated/torch.from_dlpack.html)

The two binary semaphores bracket an eager CUDA access scope. The Vulkan queue flushes pending producers, releases the whole buffer and signals the selected Torch stream. That stream waits, runs the tensor operations and signals the Vulkan queue before its acquire. Submit all work on that stream or explicitly join side streams before leaving the scope. Use cached aliases only during the corresponding owner's access. Reuse buffers across iterations and account separately for cold creation, retirement, and copying an existing ordinary Torch tensor into the shared allocation. The interface supports compact scalar, vector and matrix elements. DSL kernels keep their ordinary ndarray ABI. [CUDA graphics interoperability](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html)

The [reproducible benchmark](../../benchmarks/vulkan_torch_interop_bench.py) measures submission, first observation and a full Vulkan/Torch round trip separately. For 1 MiB on a Windows RTX 5090, two fresh Python 3.14.3 processes with Torch 2.11.0+cu130 measured median times across 40 warmed samples. The original blocking four-array read took 0.982 ms in both runs. Ticket read followed immediately by wait took 1.081–1.100 ms. The submission alone took 0.129–0.135 ms. A one-array round trip including a Vulkan dispatch, one Torch operation and a completion wait took 4.264–4.343 ms through host staging and 0.428 ms through shared storage. A separate Nsight Systems capture of 20 warmed interop iterations recorded 20 CUDA kernels, 20 external waits, 20 external signals and zero CUDA memory copies. These measurements cover the transfer boundary. Renderer frame time requires its own workload.

### Consumer delay and buffer reuse

Two fresh processes ran the cases in opposite orders on the same RTX 5090. Each warmed case contributed nine samples per process. Each readback sample updated every array once per frame for eight frames and included draining the last result. The synchronous reference used default `copy_ndarrays_to_host` with preallocated NumPy destinations. Ranges show the two process medians in milliseconds per batch.

| Batch bytes / arrays | Blocking bulk read | Ticket with immediate wait | Up to three outstanding |
| --- | ---: | ---: | ---: |
| 4 KiB / 16 | 0.867–0.886 | 0.860–0.927 | 0.848–0.857 |
| 1 MiB / 4 | 0.914–0.967 | 1.001–1.023 | 0.733–0.739 |
| 8 MiB / 4 | 6.350–6.381 | 7.175–7.352 | 5.653–5.677 |

Diagnostics and deferred output consumers can move the wait off the producer's critical path. Compare against blocking bulk read when the next decision depends on the current CPU result. Choose queue depth against both the consumer's latency budget and the staging memory retained by every unconsumed batch.

The staged exchange reused pinned host and CUDA scratch buffers. The following totals in milliseconds include creating the Vulkan buffer in a warm process, running the specified number of round trips, waiting at each completion, and retiring the buffer.

| Bytes / exchanges | Pinned staging | Shared allocation |
| --- | ---: | ---: |
| 4 KiB / 1 | 1.005–1.015 | 1.536–1.555 |
| 4 KiB / 16 | 9.528–10.389 | 7.392–7.689 |
| 64 KiB / 4 | 3.166–3.421 | 2.601–2.751 |
| 1 MiB / 1 | 3.757–3.803 | 1.548–1.570 |
| 8 MiB / 1 | 22.858–22.977 | 1.528–1.594 |

Producers that can write directly into reusable shared storage amortize export, import and close. Staging was faster for a single small exchange. Migrating existing tensors, synchronizing additional streams, and the cost of the actual operators can move the crossover. Applications opt in based on their workload and device. [Readback depth and reuse benchmark](../../benchmarks/vulkan_interop_scope_bench.py)

## Prepared Torch aliases on Vulkan

`torch_access_session` now records the provenance of its shared Torch storage.
Prepare aliases once and retain the bindings while their storage and layout stay
fixed. The preparation reuses Forge's native storage descriptors; it does not
allocate GPU data, copy tensors, or transfer ownership.

```python
with ti.interop.torch_access_session((input_buffer, output_buffer), stream) as session:
    x, y = session.tensors
    bindings = session.prepare(x, y)
    for _ in range(steps):
        x.add_(1)                         # Torch writes the shared allocation
        with ti.interop.vulkan_access(bindings):
            compute(*bindings)           # Forge accesses the same allocation
        consume_with_torch(y)
```

`ti.interop.from_external(x, element_shape=(3,))` strictly prepares a vector
alias, selecting the `torch_vulkan` provider on Vulkan. Ordinary CUDA allocations
are rejected: DLPack and a device pointer alone do not supply exportable memory
or the required ownership protocol. `torch_vulkan_view(...)` is the dispatcher
variant: it returns `None` for storage without session provenance, but raises for
an invalid view of known shared storage. gswarp uses this distinction to bypass
its staging path for both shared inputs and outputs.

Ordinary Torch kernel arguments also recognize registered aliases, but they must
be submitted within `session.vulkan_access()`. Use prepared bindings to move
layout validation out of repeated execution. Positive index slices, offsets,
detach aliases and unchanged element layouts are supported; dtype reinterpretation,
broadcasts, axis permutations and rank-changing reshapes are rejected. Rebinding
a Torch tensor does not redirect an existing prepared view. Prepare new views
after storage/shape changes. Session exports have independent tensor metadata so
rebinding them does not rebind the buffer owner's private export.

The group helper deduplicates sessions and preserves their GPU semaphore ordering.
It requires their selected CUDA stream and does not insert a host completion wait.
Close and reset remain retirement boundaries. Closed sessions cannot submit views;
escaped Torch storage aliases retain their existing lifetime guarantee. The view
cache and provenance index use weak references. Kernel Graphs on the Program
compute queue accept these views. Prepare `graph.bind({"x": view})` outside the
borrow, then call `graph.run(binding)` or `graph.submit(binding)` inside
`session.vulkan_access()`. Every invocation checks current access rights, even
when a flattened binding is cached. Explicit bindings retain their storage
snapshots; a raw argument mapping does not leave shared views pinned in the
Graph replay cache after submission. GPU completion still protects in-flight
storage. This is reported by `scoped_graph_replay` in the provider capabilities.
Independent Graph execution domains remain rejected: a session orders the
Program queue, not another queue. Use explicit gradient arrays or
an application autograd function; this adapter does not create an autograd graph.

Zero-copy applies only while producers and consumers use this storage. A Torch
operation that returns a fresh ordinary tensor creates a new storage boundary.
Allocating shared outputs up front, or using supported Torch `out=` operations,
keeps those outputs on the direct path. Migrating an existing tensor still costs
a copy and must be measured as setup. Tests cover aliases, stream/thread ownership,
exceptions, reset, retirement and Graph rejection in `test_torch_vulkan_buffer.py`.

## Support boundary

Vulkan accepts the scoped Torch aliases and fixed-domain imports described
above. A raw DLPack pointer cannot establish Vulkan ownership. Other exclusions
include CPU-GPU zero-copy across discrete memory, automatic synchronization
with arbitrary external streams, general affine external views, universal
DLPack export and user-defined synchronization providers.

See also [Dense storage views](storage_views.en.md), [Display frame submission](display_frame.en.md), and the [Forge API reference](forge_api_reference.en.md).
