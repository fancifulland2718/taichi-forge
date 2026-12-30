# Graph execution and optimization

[中文](graph_runtime_optimization.zh.md) · [Documentation](index.en.md)

Use Graphs to reuse a stable sequence of kernel and supported native operations.
This guide covers binding, completion, control flow, diagnosis and optimization.
Start with the [runnable example](quickstart.en.md); exact signatures are in the
[API reference](forge_api_reference.en.md). These are current source contracts;
an installed release may lack a newer optional capability.

## Build, bind and reuse

```python
# builder contains your dispatches; arrays match its declared runtime arguments.
graph = builder.compile()
bindings = graph.bind({"source": source, "output": output})
try:
    graph.run(bindings)
    ticket = graph.submit(bindings)
    ticket.wait()
finally:
    graph.close()
```

- `compile()` freezes dispatch structure. Later builder changes do not modify
  an existing Graph.
- `run()` accepts an exact argument dictionary or a `GraphBindingSet` from
  that Graph. Missing/extra keys are errors.
- `bind()` publishes scalar/matrix values and resource identities. Array
  contents remain live; permitted in-place updates are visible on the next run.
- Reuse bindings for fixed resources. Publish new bindings for replacements;
  rebuild the definition when shape, topology or semantic assumptions change.
- `GraphBindingSet.update()` / `replace()` publish a new version only after
  validation succeeds. A failed publication leaves the previous version intact.
- `run()` is not a universal device-completion wait. Do not overwrite
  in-flight inputs or consume GPU results on the host without completion.

Each Graph serializes its host invocation. That does not prevent data races
between independent Graphs or simulation/rendering users of the same storage.
Use application-owned slots, snapshots or a producer/consumer protocol.

## Decide who needs this step's result

Start with the last read of each value. In a work queue, publish the
extent, use it for the current dispatch, then reset the queue. A display
can lag even when the dispatch cannot. Observe the extent and a generation
before reset. Keep the actual reader in the Graph.

| Consumer | What to express | What the caller still owns |
| --- | --- | --- |
| Device work on this step | Bind the extent to `dispatch_bounded` or use the predicate in device control. An unrelated write can stay between publication and use. | Define capacity, overflow and retry behavior. A possible count write through a view can restore preparation. |
| Host feedback | Keep the default exact ticket and call `ticket.observations()` before the dependent update. | Bound retained tickets. A busy slot can force a wait or a copy. A decision history works only if every required outcome arrives before reuse. |
| Display on demand | Call `request_observation()` and submit with `observations="requested"`. Call `poll_observations()` for a complete sample or `None`. | Requests coalesce. Use the recorded generation, since a full ring can defer capture to another step. |
| Both host feedback and display | Use `observations="exact_and_requested"` for one packet with two readers. | Every step still pays for exact delivery. Polling cannot release the ticket's claim. |
| External reader or another stream | Establish ordering with the consumer and keep the owner alive through its last read. | A Graph ticket covers its own work. Reuse external storage only after the external user releases it. |

Keep private storage exclusive unless all uses are already ordered.
`exclusive_submission=False` declares that guarantee. It creates no fence.
The display ring bounds pending samples. Separately account for retained
exact results, application histories and recording storage across bindings.
Keep a handwritten schedule as a comparison for short runs, frequent
exact reads and workloads with more active domains than available slots.

## Select an execution contract at construction time

Use the public selector when the application requires a particular complete
execution contract, rather than selecting a performance winner:

```python
definition = builder.freeze()
selection = definition.select_execution_recipe(
    queue="graphics", binding_reuse="require",
)
with definition.materialize(selection) as materialized:
    graph = materialized.executor
    bindings = graph.bind(arguments)
    graph.submit(bindings).wait()
```

`queue="graphics"` requires the complete Vulkan Graph on a compute-capable
graphics queue. `queue="preserve"` keeps existing compute/native queues and their
ordered boundaries. Neither enables independent fork/join scheduling implicitly.
`binding_reuse="require"` requires immutable published bindings; `"prefer"`
allows baseline fallback **only** with `queue="preserve"`. Inspect
`selection.manifest.is_baseline` to distinguish that fallback. An unsupported
required contract raises `ti.graph.GraphRecipeProviderError` with
`error_key="execution_contract_unavailable"`; it does not silently switch queues.

The returned `GraphRecipeHandle` owns the provider contract required by
`definition.materialize()`. No private provider imports or fragment-name matching
are needed. Eligibility is structural: binding-specific layout, alias and
lifetime requirements are still checked at `graph.bind()`; a failed bind does
not retry baseline. Reuse published bindings rather than rebuilding an argument
dictionary each frame. Close the materialized handle before its resource owners.

Selection performs no benchmark and does not change `compile()` or runtime
defaults. Use complete-recipe search with application-window measurements when
comparing alternative physical strategies; explicit queue selection alone is
not evidence of lower frame cost.

## Runtime arguments and dense fields

Declare runtime inputs with `ti.graph.Arg`. Bind a data-oriented `self`,
a captured Field or another `ti.template()` parameter at definition time with
`dispatch(..., template_args={...})`; do not repeat it in the run dictionary.

Use an `ArgKind.NDARRAY` slot for a compatible dense Field or storage view that
must be replaceable between invocations. A view being constructible does not
mean every native consumer or capture route accepts it.

| Resource | Usage and cautions |
| --- | --- |
| Compact ndarray | Bind matching dtype, rank and element shape; retain the owner |
| Dense Field / positive-stride view | Check [layout and consumer support](storage_views.en.md); no implicit permission to alias writable arguments |
| Static/template Field | Data can change; replacing layout/tree requires rebuilding the Graph |
| Texture / RW texture | Match dimension, format and sampler contract; backend replay support is narrower than ordinary kernel execution |
| Acceleration structure | Use the declared AS argument type and a compatible live scene; see [ray APIs](forge_api_reference.en.md) |
| Managed external storage | Follow [interop ownership and synchronization](zero_copy_interop.en.md); zero-copy does not imply cross-device support |

Destroying a referenced tree or calling `ti.reset()` invalidates old Graphs
and bindings. A new object at the same address does not revive an old binding.

## Backend execution model

| Backend | Execution | Important distinction |
| --- | --- | --- |
| CPU | Cached compiled dispatches | Not GPU Graph capture |
| CUDA | Capture/replay for eligible work; ordinary execution where supported | New bindings can require patching or preparation; an explicit selected recipe cannot silently change physical strategy |
| Vulkan | Recorded command replay for eligible work; ordinary execution where supported | In-flight replay storage is bounded; saturation can use ordinary dispatch |

A top-level replay label does not mean every segment was captured. A Graph
can include recorded regions, ordinary kernels and root-ordered native calls.
Inspect per-segment execution information for the actual boundary.

Optional libraries do not automatically enable new algorithms. See
[hardware recording and search support](external_hardware_providers.en.md#recording-and-complete-recipe-search-are-separate-capabilities).

### Demand preparation of CUDA random state

CUDA uses the existing compiled runtime-state inventory to determine whether
random state is required. This applies to ordinary JIT, CUDA Graph registration,
and LLVM bitcode/PTX/cubin AOT registration. Produce records direct and callee
random dependencies. Prepare allocates and initializes state in its runtime on
first demand, completing initialization before publishing an executable or
capturable handle. Perform reuses that state without per-step dependency scans,
allocation, or reinitialization. Measure first-use preparation separately from
steady execution.

Kernels proven not to need random state do not trigger its allocation. Legacy
code without an inventory, external calls, and unqualified state uses retain
conservative preparation. The generator, initial seed, and thread-state indexing
keep their existing semantics. Each runtime owns and retires its own state;
CPU/AMDGPU retain their existing initialization. This policy does not expand
Graph eligibility: existing restrictions on shared random state in independent
execution domains still apply. A common AOT registration path is not a claim of
performance qualification for every artifact/Graph combination.

## Structured control

Build a condition and body from `builder.create_sequential()`, then call
`while_loop()`, `if_then_else()` or `switch()`. Conditions run as Graph work,
not Python callbacks. A while condition writes a one-element integer predicate:
nonzero means continue. Optional status records an application-defined reason;
an optional counter records logical iterations. Always provide a finite
`max_iterations` bound.

The following is a construction fragment; `evaluate_stop`, `update_state`
and the symbolic arguments are supplied by the application:

```python
condition = builder.create_sequential()
condition.dispatch(evaluate_stop, state, predicate)
body = builder.create_sequential()
body.dispatch(update_state, state)

builder.while_loop(
    condition,
    body,
    predicate=predicate,
    carried_state=(state,),
    counter=counter,
    max_iterations=32,
    lowering_mode="auto",
    name="iterate",
)
```

Sequential regions have one owner and form a tree. The current structured
depth limit is two. Do not reuse a mutable control node at multiple call sites
or form cycles. Recordable native actions can enter a body only where their
provider explicitly supports it.

Host native actions can also be appended with `Sequential.append_native()`.
They remain explicit host boundaries between compiled kernel segments, including
host-only bodies. On CUDA/Vulkan, enclosing IF/SWITCH/WHILE regions must select
`lowering_mode="portable"` and execute through `Graph.run()`. These loops check
the predicate after every iteration, including when kernels request masked
chunking, so skipped iterations never invoke the host action. This is macro
Graph composition, not admission to a captured CUDA conditional body.
Providers still own their synchronization and lifetime contracts. AOT export
additionally requires the action's reconstruction contract; CUDA host branches
and exact portable CUDA host WHILE are supported. Host WHILE uses execution
plan version 26 and matching frontend/native ABI 144. The selected body and its
tail condition are retained; chunked speculative replay is not exported as an
exact loop. Runtime-only consumers read one predicate scalar per iteration.

| Mode | Meaning |
| --- | --- |
| `portable` | Force the portable control route |
| `auto` | Select a supported control implementation |
| `native_required` | Reject the graph if its backend control requirements cannot be met |

Query `ti.graph.structured_control_capabilities()` on the active runtime.
Important current boundaries:

- CPU uses exact host control over compiled dispatches.
- Eligible flat CUDA control uses conditional Graphs on supported Driver API
  12.8+ runtimes; older capture-capable runtimes can use bounded masked control.
  Masking preserves logical results but may still issue inactive tasks.
  In JIT, `auto` can submit flat CUDA branches when the condition and arms
  consist of eligible ordinary kernels. Provider capture retains its explicit
  route. A late capture failure raises even if the condition has already run.
  Submission never repeats the condition on the host. Synchronous CUDA
  `run()` saves the decision before executing the branch for deferred
  statistics, using an extra device command and four bytes per node.
- Vulkan can select flat `if` and `switch` branches on device in JIT and AOT.
  Use an i32 singleton selector. Arms can have different lengths. Each kernel
  must have array-only runtime arguments and exactly one task, either serial
  or a range over a one-dimensional scalar array. Launch packets use the same
  decision before any arm runs. A selected serial task launches one group.
  Commands in an arm share a packet for the same array and block size, and
  serial commands in that arm share one packet. Inactive tasks launch zero groups. Deferred JIT statistics for synchronous runs read the original
  decision even if an arm or later cleanup changes the selector. Allow 12 bytes
  per indirect packet and 4 bytes per branch node for the decision. If any task
  is ineligible, synchronous `auto` retains host selection for the entire branch.
  Device submission and `native_required` reject unsupported routes. Profiling
  and the dispatch cache disable indirect replay.
- For eligible flat CUDA and Vulkan loops in `auto`, omit `counter` when
  the next kernel only needs the terminal predicate or status. Use
  `graph.submit()` with ordinary direct dispatches and a finite nonnegative
  signed 32-bit bound. The condition runs initially and after every executed
  body. A nonzero predicate at the bound means the loop still requested
  work. Check it before consuming a solution. Capture a display record
  before reusing the state. A zero bound still evaluates the condition.
  Ordinary submission adds no iteration-count update. Vulkan reserves a
  private four-byte binding for a positive bound. Explicit `summary` or
  `timestamps` telemetry uses a separate replay with a gated increment
  per executed body in ticket storage. Call `graph.prepare_telemetry()`
  with the desired mode to move compilation outside a measured step.
  Synchronous `run()` without a counter retains portable control reads.
  Keep an explicit counter for `native_required`, nested native loops,
  and any algorithm that consumes the count. Debug mode, indirect tasks,
  native providers and temporary actions are outside this shortcut.
  Compare complete deliveries with
  `python benchmarks/graph_projected_terminal_bench.py --arch cuda --mode predicate`.
  Run `counted`, `guarded`, `portable` and CUDA-only `block` in fresh processes.
  Add `--schedule mixed` for a seven-load cycle across eight-step batches.
  Recheck both cold and steady costs. A specialized solver may be faster.
- A solve can be part of the condition passed to `if_then_else` or
  `switch`. Append one or more eligible flat loops and ordinary direct
  kernels to the condition sequence. An existing scalar i32 argument of
  a loop check or an unconditional dispatch can select the arm directly.
  For example, if `changed` already encodes 0 for success, 1 for unfinished
  and -1 for invalid input, use `switch(solve, [accept, reject],
  selector=changed, default_region=invalid)`. Keep the loop predicate,
  counter and status distinct from this argument. Initialize it even for
  zero iterations. A binding confined to a loop body does not qualify.
  Writes after the last check still affect selection. When the state
  needs translation, finish the sequence with a classifier instead.
  In eligible CUDA and Vulkan `auto` submissions, the condition runs once before
  choosing an arm. A loop inside an arm is still guarded and does not
  qualify. Synchronous execution retains its trace and control reports.
  Standalone plans preserve the same order. Loop telemetry keeps the
  nested path and reports one invocation per condition evaluation.
  Existing alias checks apply across the condition and its parent.
  On Vulkan a Graph-owned private scalar selector can use an observation
  slot if its sole use is this branch, a single final classifier provably
  overwrites it, and neither preparation nor the arms reference it.
  A prior read, an unproven indexed load or a retained scratch dependency
  can keep the ordinary workspace lease. Closing a display never removes
  the solve or the selected arm. Independent private scalars outside the
  branch can also use the slot after a proven full write. All mandatory
  readers and producers still run on unsampled steps.
  Compare `python benchmarks/graph_projected_commit_bench.py --mode ordered`
  with `split`, `hand`, `guarded`, `portable` and CUDA-only `block`.
  Use `--storage bound` to supply the selector, or `--storage indexed`
  to classify by looking up the original load again. Use `--mode direct`
  to select on the existing state. Add `--device-only` to time batches
  without host snapshots and check the device history afterwards.
  In `benchmarks/graph_frontier_commit_bench.py --mode direct` the queue
  always has positive capacity, so overflow leaves a nonempty frontier.
  A queue that can truncate to zero needs a separate overflow check.
- Vulkan supports bounded native while replay. A region
  is limited to eight chunks of at most 64 iterations each (512 total).
  Profiler/dispatch-cache configurations can prevent this replay route.
- Another supported asynchronous depth-two GPU shape is an outer while containing
  one or more ordered inner whiles, with eligible dispatch/action gaps. There
  is no separate region-count cap; structured-control capability schema 9
  reports `nested_native_max_ordered_inner_regions=None` when available.
  Each loop needs a separate counter; predicate, counter and optional status
  controls are distinct one-element i32 arrays from the same runtime.
  Expanded CUDA routes use positive int64 loop budgets; Vulkan uses
  positive uint32 budgets. Other nested shapes can require portable parent
  control and may reject asynchronous submission.
- Explicit CUDA nested device-update/masked recipes no longer have the old
  64-iteration/4096-action software admission limits. Shared recorders still check
  count overflow, node-field representation and actual storage. Capability schema 9
  reports `nested_native_max_encoded_actions=None`, meaning no fixed software
  action cap, not unlimited resources. Default cost preferences may still choose
  qualified compact control beyond the old scale; explicit recipes retain their
  selected route. Flat CUDA masked control also removes its 4096-dispatch limit
  and reports `max_encoded_dispatches=None`; encoding multiplication overflow and
  branch-count consistency with the physical sequence are still checked. Vulkan
  nested JIT now shares the AOT/GFX capacity contract: positive uint32 loop/chunk
  budgets, no fixed 4096-action cap, and the recorder's storage/address/overflow
  checks. Budgets travel through int64 bindings before checked conversion;
  private ABI 79 requires matching Python/native components. This change does
  not alter flat Vulkan admission. Masked control still issues
  inactive nodes, so large budgets can increase materialization and replay cost;
  removing an admission cutoff is not a speedup.
  Complete-recipe search can offer compressed nested conditional execution on
  capable CUDA runtimes; that route uses int64 budgets and one copy per static
  region, without a separate static-dispatch cap. Kernel/native body actions
  require their own conditional-body qualification; ordinary vendor capture
  alone is insufficient. Compact execution does not become the global default.

Small Windows checks cover nine ordered inner loops through CUDA device-update,
CUDA masked replay and Vulkan replay. The Vulkan graph also exports and runs
with an actual suffix adjoint in standalone and borrowed AOT runtimes. Selected
expanded CUDA routes also support persistence through the shared recorder; see
the [v13/v14 AOT SDK contracts](aot_sdk.en.md). Four-element checks cover explicit
65-by-1 and 1-by-65 budgets, about 4098 expanded dispatches, and actual suffix
`kernel.grad`. This qualifies those boundaries, not low construction cost for
arbitrarily large expanded graphs.

The Vulkan checks additionally cover 65-by-1, 1-by-65, 64-by-20 (4097 encoded
dispatches) and 1-by-513, including zero trips, early exit, exhausted budgets,
standalone/borrowed AOT gradients and retirement. The artifact retains each static
kernel once, but driver command recording and replay still scale with the encoded
budget. A representable budget is not a promise of low materialization or runtime
cost.

Compressed control can help large budgets with early exit; highly active small
kernels can favor expanded control. Choose using actual workload measurements,
not a fixed speed threshold. `control_flow_stats()` and explicit trace/terminal
observation describe logical progress; logical early exit alone does not prove
that the device stopped issuing all encoded work.

### Skipping converged iterations

If each inactive sweep still visits the whole domain, try wrapping one update
in `while_loop`. Test the device residual at the original precision and keep
the same tolerance and iteration cap. Count accepted updates in the solver.
Keep final corrections and residual checks outside the loop. A true predicate
at the cap indicates an unfinished solve.

When control dominates, group several **already guarded** sweeps in the body.
The outer predicate controls entry to the next group. Each inner update must
still check convergence and leave values, counts, faults and random state
untouched after convergence. Use the number of full groups as the loop budget
and append guarded sweeps for the remainder. Loop telemetry counts groups.
Keep the numerical iteration count separately.

```sh
python benchmarks/graph_projected_terminal_bench.py --arch cuda --mode predicate --budget 11 --group-size 4 --schedule mixed
```

Compare against group size 1 and `--mode guarded`. Exercise both early exit
and budget exhaustion. Check all outputs and include binding, submission,
final waits and consumption. Vulkan may still encode the full budget.
Keep the fixed graph available for small or frequently exhausted solves.

Vulkan can finish the encoded budget with empty dispatches after convergence.
The example below groups 96 sweeps into 12 groups, two groups per control
chunk, followed by one separately guarded sweep. Convergence at sweep 16
can report `[2, 12]` for groups entered and groups encoded. Skipping a whole
chunk does not shorten the encoded budget. The separate diagnostic window
also reports `skipped_chunks` for coarse conditional skips. Zero such skips
still allows empty dispatches within a chunk.

If a full replay ring requires a wait, the runtime submits the pending
prefix before waiting and keeps the batch open for subsequent commands.
The timed window reports available backend wait, queue submission and
command buffer counts in `batch_totals`, including replay backpressure.

```sh
python benchmarks/graph_projected_terminal_bench.py --arch vulkan --mode predicate --budget 97 --group-size 8 --chunk-size 2 --schedule mixed
```

Use `--first-chunk coarse_conditional` to gate the first chunk too on devices
with conditional rendering. Larger groups need more task packets per body.
Smaller chunks can increase submission costs. Check compiled task counts
against device limits and compare with default chunking, per-sweep checks
and the fixed budget.

### Restoring a rejected trial

If each row reads and writes only its own previous value, save that value on the first write and record independent error flags. After all rows have finished validation, restore the whole batch on device if any row failed. Only then publish the accepted count, rejection count and first rejected attempt. A missed display sample cannot change the starting state of the next trial.

- The example uses separate error bits for negative and nonfinite values. Combining a floating-point comparison with an exponent test can miss computed NaNs or infinities on some Vulkan drivers. For tasks that directly inspect floating-point bits, Forge requests `SignedZeroInfNanPreserve` at pipeline creation on Vulkan 1.2 or later for each supported precision. This applies to JIT and existing AOT modules. Earlier Vulkan versions and unsupported precisions retain their previous behavior. Test both computed and directly loaded exceptional values on the target device.
- For a short recovery, use a parallel trial followed by `range(ti.select(rejected[None] != 0, n, 0))` in the same kernel. Clear the predicate before each trial. An empty range can still incur dispatch costs.
- To select a sequence of kernels, dispatch the flag reset and parallel trial separately in the condition of `if_then_else`. Restore in the true branch and publish the result after the branch. Use `native_required` when device selection is mandatory. The portable CPU branch uses host selection.
- For cross-row dependencies, snapshot the whole input first or write candidates to a separate buffer. Defer external publication, clock advances and irreversible history changes until acceptance. The model defines the state to restore and the diagnostic counters to retain. This handles explicit model rejections only. A kernel failure can leave a partial update.

The [runnable example](../../benchmarks/graph_checked_update.py) compares exact host checks, a device-controlled range and a conditional graph. Run `python benchmarks/graph_checked_update.py cuda --every 8` to inject two consecutive rejections before every eighth accepted step. Use `--every 0` for a clean run. Compare `bound` and `guarded` with the same prebound arguments. The former uses a conditional graph. The latter dispatches a single pointwise kernel with a recovery range that is empty on success. Only fuse the save into the update if no row reads another row's modified state. The first round includes initial compilation. Later rounds alternate order. Total time per accepted step includes graph construction for the round, allocation, uploads, all attempts, synchronization, final reads and closure. Measure each size and rejection rate separately.

### Dynamic frontiers and display sampling

`benchmarks/graph_frontier_bench.py` cycles through empty, point, stripe,
full, overflowing and periodic multisource grids on the device. Each level
expands the current frontier, publishes the next count and recycles the old
queue. Overflow stops traversal with an error flag. The next search starts
fresh. At the iteration limit, depth and remaining count stay visible.
The solver records every terminal state. The display counts reached cells
on demand. A current-step reader of that count keeps the reduction live.

```sh
python benchmarks/graph_frontier_bench.py --arch vulkan --samples 11 --rounds 16 --period 8
python benchmarks/graph_frontier_bench.py --arch cuda --schedule short --budget 64 --period 8
```

Compare both backends with matching arguments. Add `--device-range` to
read each level's loop bound directly from the active count on device.
`probe` and `retained` schedule the same control graph, with the latter
forcing the reduction to run. `masked` unrolls every level with the same
display requests. `hand` and `control` supply no display results.
`reader` saves the count on every traversal. Compare the fourth entry of
`p50` and `p95` to include polling at the end of each batch. The first
three entries give submission and completion time per traversal and the
final wait per batch. Check `displayed_kinds`, `superseded` and `host`
to confirm comparable delivery.

### Publishing only completed traversals

`python benchmarks/graph_frontier_commit_bench.py --arch vulkan` uses a
switch after traversal. Publish the new field and its step number only after
convergence. Report budget exhaustion or overflow without touching the last
valid field. The next device reader checks the version before reading. Both
the exact ticket and the requested display sample precede cleanup. Compare
`--mode shared` (single workspace), `public` (caller-owned selector), `hand`
(guarded publication) and `unrolled` (also expand the traversal). Compare
`--mode portable` to `--sync` for synchronous host and device selection.
Use `--arch cuda` for the CUDA controls.

Under the existing Vulkan slot limits, a private scalar selector may rotate
when one condition kernel always defines it before use. No arm or other
command may use that storage. Later observations may sample the decision.
A conditional store, previous-value read or earlier observation keeps the
original workspace. Rotating slots can still cost extra recordings.

### Counting reached cells only for display

Keep the count producer and its observation on the same graph as the
traversal. Use `graph.request_observation()` for display demand, then
`graph.submit(bound, observations="requested")` on every step. Poll with
`graph.poll_observations()`. The current field reader still validates the
published version on device. A display request cannot replace that check.

On eligible CUDA and Vulkan JIT graphs an ordered solve condition can
precede a chain of display-only kernels. An unsampled submission can omit
proven full writes to private scalars when the only remaining consumers
are observations. Dependencies include all arms, even a possible read of
the preceding step's value. A live reader retains the part it needs.
An earlier unconditional check can validate the same argument declaration.
A loop body, an arm or a different declaration sharing the name cannot.
Telemetry retains the original commands.

After an ordered decision, Vulkan may record the remaining plain top-level
dispatches together on unsampled steps. This keeps kernel order and removes
no mandatory writes. The shared cache is counted once. Per-segment task
counts can be unavailable. Sampling keeps the original observation points.

Run `python benchmarks/graph_frontier_sampling_bench.py --arch vulkan`.
Use `--mode retained` for unconditional counting, `pair` for two graphs
sharing application arrays, `hand` for guarded publication or `unrolled`
for expanded levels. Compare `--off`, `--rounds 1` and the default rotating
request. Add `--history` to require the count every step. The manual
`pair` omits the reduction on unsampled steps and cannot serve that case.
Check delivered generations, build cost, waits and resident bytes together.

### Reusing a count across a conditional commit

Count components above a threshold in the published field and call
`observe(step, above, name="before")`. Solve, publish only on success,
then overwrite the same private scalar `above` and observe it again as
`after`. On failure the field stays intact. The current-step reader
checks its version before sampling.

Eligible Vulkan and CUDA JIT recordings can consider each definition
independently with straight-line kernels, loops or ordered solve conditions.
Each count must fully overwrite its private
outputs unconditionally, without other side effects. Unsampled
steps can omit both display counts. Saving the first count on device
before overwriting it keeps that reduction live. A read by a branch or a
later invocation also keeps the corresponding reduction live.

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --modes direct retained pair guarded_single guarded
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --reader before --fixed --modes direct late pair
```

`direct` uses one graph. `retained` runs both reductions every step.
`pair`, `hand` and `guarded` manually alternate two graphs sharing the
application arrays and, for a device reader, a caller-owned count.
`hand` guards publication and `guarded` also unrolls the solve. With `hand_single`,
`guarded_single` or `block_single` (small CUDA cases), keep the hand
kernels in one graph with a private count. Use
`--reader after` to save the post-commit count instead. Multiple modes
run in random order per batch. Use one mode per process for setup costs.
`--fixed` requests the first step of each batch instead of rotating it.

With fixed requests the primary workspace can serve every capture.
If a device reader still needs the count and the whole private frame
is proven fresh, an unsampled Vulkan step facing contention can allocate
independent scalars on an existing observation slot. The packed result
and slot count stay unchanged. Reading the packet does not release a
busy scalar. Reuse and close respect its separate completion. Compare
with `late`, which disables this first allocation on unsampled steps.
Check recording memory and tail waits alongside whole-step time.

### Read joint outputs at different times

An MPM grid holds momentum before the grid update and velocity afterwards.
Sum mass and vertical momentum before the update. Afterwards sum mass and
mass-weighted vertical velocity. Reuse the mass scalar while retaining the
two momenta to compute their difference divided by total mass before grid
cleanup. A device history of incoming momentum keeps the first scan live,
even if recorded after the second scan. Recording the change every step
requires both scans and the conversion.

Ordinary CUDA and Vulkan JIT graphs check all outputs of each joint write.
Some scalars can have a single writer while others are overwritten several
times. Missing evidence for any output keeps that dispatch. A snapshot
before the first write can expose the previous step and keeps its producer.

Straight replay also supports observations before the first command.
For example, sample the step number and prior cleanup markers at entry.
Packing stays in place. An observation-only graph has no payload to replay.

```sh
python benchmarks/graph_mpm_impulse_bench.py --arch cuda --reader before --samples 3
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --joint --active-change --modes direct guarded_single guarded fused
```

In the MPM benchmark, `single` reuses mass, `split` allocates two mass
scalars and `pair` selects between two graphs. Independent runs of the
same public counters (`public`, `repeat`) expose floating atomic variation.
The projected solve retains both active counts to compute their difference
with `--active-change`. Add `--entry` to check cleanup markers.

**MPM qualification.** The impulse benchmark compares every component
of the final affine matrix `C` with `public` using
`abs(actual - reference) <= 1e-4 + 2e-4 * abs(reference)`. Each row
reports `C_mismatches`. Any violation fails the run even when aggregate
errors are small. With 4096 particles and `--reader before`,
`--samples 3` (25 steps) and `--samples 40` (321 steps) both failed on an RTX 5090
with CUDA and Vulkan. Even `repeat` failed. Independent scatters can
differ before the first observation. Keep the application's qualified
solver for uses that depend on this tolerance.

The [shared-grid test](../../tests/python/graph/test_graph_mpm_impulse.py)
supplies identical grid inputs after one scatter per step. It checks
the update, particle state, optional readers and clearing against a
direct path for 25 steps. This isolates the observation schedule.
It cannot qualify independent trajectories or measure their speed.

### Reuse a count after a device decision

A projected solve can save the old field's high count only on a rejection
or only after a successful commit. Both cases need the pre-commit count
even if the arm reads it after replacing the field. Reuse the same private
scalar for a second scan of the published field. An unsampled step can skip
the second scan when it feeds only the display.

CUDA and Vulkan JIT inspect every recorded arm, including the default.
If the condition also reads the value, each use in the ordered prefix must
be read-only, including loop bodies that might not run. A possible write,
unknown access or selector use blocks this proof. The first scan stays
live even on steps where the reader's arm is not selected.

In Vulkan JIT, a selected arm can read an exclusive counter from this
step's scratch when the branch is recorded with the surrounding commands.
Both sampled and unsampled recordings must bind the arm from the same
submission as its producer. Every exclusive value that moves needs a
complete definition before its first read on this step. Control bindings
stay in place. The existing single automatic lane, default wait policy and
two to four slots still apply. Carried inputs, segmented execution and
CUDA branches retain their existing constraints.

```sh
python benchmarks/graph_projected_sampling_bench.py --arch cuda --reader rejected --joint --active-change --entry --modes direct split pair guarded_single guarded fused
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --modes direct split retained pair guarded guarded_pair unrolled
```

The frontier case uses the reached count for both a retry decision and
the retry record, then reuses it to count cells within two hops. Add
`--history` to require that second count every step. Compare `split`
(separate counters) with `pair` (separate graphs). Fewer scans need not
reduce submissions or waits on shared storage. Measure the guarded and
unrolled alternatives before choosing a schedule.

**Ordering just the cursor on a resumed traversal.** `--ordered-cursor`
enables resumption. In the direct graph only the cursor has a single
ordered queue guarantee. The count remains exclusive. The `canonical`
control uses the same graph and caches as `direct` and disables scratch
borrowing on both sampled and unsampled steps. Use three observation slots.

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --ordered-cursor --history --samples 128 --modes canonical direct split guarded ordered reuse_ordered unrolled
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --joint --active-change --fixed-thresholds --reader rejected --samples 144 --modes direct canonical split ordered pair guarded_single fused
```

On a shared RTX 5090, batches of eight steps rotated the display position.
Including completion and polling, mean time per resumed step fell from
495 to 327 microseconds. The 95th percentile of batch means fell from 686 to 424 microseconds.
Known resident storage grew from 3292 to 4724 bytes. Making the cursor
exclusive still required waits on both paths. In the projected solve,
mean step time fell from 436 to 340 microseconds. A manual graph pair
took 279 microseconds and a guarded pair with fused scans took 188.
Known storage excludes the driver, host metadata and application arrays.
Changing output lengths or alias relationships can increase backend
argument storage even with a fixed observation capacity.

**Check recording storage.** When rotating outputs, track array lengths
and alias relationships alongside the observation capacity. For example,
a four-slot projection graph switched result arrays every two steps and
returned one exact packet per pair. Over 4096 steps the number of rotating
targets grew from 1 to 17. The last `persistent_argument_bytes` reading
was 20496 with equal lengths and 97312 with lengths spaced 32 elements
apart. Both runs reported 272 `persistent_observation_bytes`. These
figures depend on recording and completion order and give no bound on
process GPU memory.

### Reuse recordings across independent solve domains

Call `graph.bind(args)` once per domain when each has its own field,
controls, loads and history. Submit the corresponding binding as each
domain becomes ready. Device updates to array contents require no new
binding. Use `update()` or rebind to change arrays or by-value arguments.
Keep state carried between steps in the correct domain. A private scalar
on one graph instance cannot hold independent histories for several domains.

On Vulkan JIT graphs that rotate scratch and record by slot, automatic
exact submissions (including those shared with a display) prefer a free
slot last used by the same stable binding version. Each slot keeps one
weak reference. Revision numbers, dimensions and addresses alone cannot
establish a match. Scratch still requires its own completion check.
A miss follows normal admission without waiting, reading a packet or
allocating extra slots to get a hit. Display-only submissions, raw
dictionaries, explicit lanes and telemetry keep their original selection.
Each result uses this submission's arguments and write order.

```sh
python benchmarks/graph_projected_domains_bench.py --samples 256
python benchmarks/graph_projected_domains_bench.py --samples 192 --stride 2 --sizes 509 1018 1527 2036 2545 3054 3563 4072
```

Set `TI_GRAPH_OBSERVATION_SLOTS=4`. Each batch advances every domain
once in shuffled order, waits for completion and reads exact packets in
reverse order. Timing includes submission, waiting and retrieval, with
the first batch reported separately. Use `--fixed-order` to keep the
order stable or `--modes separate` to time one graph per domain alone.

On a shared RTX 5090 the default four lengths were 509, 1018, 1527 and
2036. Each timing below is the mean and the 95th percentile of batch
means in microseconds per domain step. Bytes are known argument storage
at the last check. `first` disables only the free slot preference.
`direct` uses ordinary submission.

| Requests | first | direct | Separate graphs | Argument bytes (first → direct) |
| --- | ---: | ---: | ---: | ---: |
| Four shuffled domains, all exact | 493 / 739 | 431 / 566 | 416 / 542 | 52572 → 14748 |
| Four in fixed order, all exact | 417 / 505 | 416 / 523 | 417 / 656 | 14748 → 14748 |
| Four shuffled, all lengths 4096 | 557 / 861 | 457 / 596 | 454 / 690 | 13716 → 13716 |
| Eight shuffled, every other result exact | 597 / 818 | 569 / 808 | 441 / 642 | 119020 → 119020 |

Fresh processes running 161 batches of the default shuffled domains took
777, 727 and 948 microseconds per domain step for `first`, `direct` and
`separate`, including array setup, graph construction, binding and the
first batch, excluding process startup. In the eight-domain case the
separate graphs allocated eight observation slots in total and used
43904 known argument bytes. When stable domains outnumber slots, weigh
the extra setup against repeated use. Slot counts alone cannot predict
total storage or guarantee lower tail latency.

### Separate an ordered update from exclusive display storage

A private array is exclusive by default. Keep that default unless the
application already guarantees that all uses of the array execute in
order. For example, the single-producer benchmarks below use one ordered
device stream, one Graph instance and no external access to the counters.
They use `exclusive_submission=False` only for the raw counters and, on
resumed traversals, the seed cursor. This flag does not establish ordering.
Private state belongs to one instance. Do not distribute a stateful sequence
over independent workspace lanes.

For CUDA and Vulkan JIT replay with a proven unsampled payload, Graph
checks the private arguments still used by the retained commands. If none
requires exclusivity, an automatic single lane with the default wait policy
can leave the previous exclusive completion untouched. The next capture
still has to respect it. A retained joint scan that writes even one exclusive
destination requires protection, as does a mandatory late read. Explicit
workspace lanes, raising on saturation and telemetry keep their usual
admission. This check does not qualify new storage for slot rotation.

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --reader rejected --entry --joint --active-change --modes direct ordered_high ordered pair guarded_ordered guarded
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --modes split ordered pair guarded_ordered guarded_pair unrolled
```

Compare `ordered_high` (only the high count is nonexclusive) with
`ordered` (all raw counts). Derived display values stay exclusive.
With `--resume`, a qualifying frontier continues at the next step with
the same queue, depth and seed. The device advances the seed after
completion, overflow or a decision not to retry. The ordered case keeps
the two-hop count exclusive. Add `--history` to require it on every
step. Compare whole steps as well as lane acquisitions and waits.

For the same single-producer setup with a retry log, `reuse_ordered`
uses the reached counter again after the retry decision. The next step
reads the log, so the two-hop count can overwrite the reached count.
Both observations still capture the value at their own position. With
`--history`, this avoids a separate exclusive write on every step.
Compare with `guarded_reuse_ordered` for a handwritten conditional write.
These are explicit benchmark choices.

### Record a display and cleanup after a device decision

Leave the observation at the point where its inputs are valid. For example,
record the published count, then clear the field. CUDA and Vulkan JIT
submission can record the final sequence of ordinary kernels and snapshot
packs after a top-level IF or switch together. Packing still reads the
value before cleanup. The decision, its arms and any preceding loop stay
in place. A required history keeps its scan even without a display request.

On unsampled steps, the final recording needs at least two remaining
segments. On sampled steps, Vulkan can also record ordinary kernels and
packs before or between decisions. These runs normally stop at a decision.
CUDA keeps the final run only. In the tested solves, a separate recording
before the loop reduced submission time but increased completion time.

Each workspace instance owns its recordings. A nonrotating private frame
with an exclusive binding can protect a single cache per run. With no
exclusive binding, each admitted snapshot slot gets its own cache on
first use, for up to four slots. Larger nonexclusive rings normally retain
separate segments on sampled steps. Only the packing destinations change with the
slot. Carried counts stay at the same address.

The `public` cases expose the counter to the application. Even an unsampled
step must leave its final value available. For example, with a retry log the
frontier records the reached count before the two-hop scan overwrites it.
Keep the same argument declaration for each name. Redeclarations can prevent
joining. Telemetry and synchronous `run()` retain the original segments.
Joining alone never permits skipping a producer, rotating storage or
bypassing a workspace wait.

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --reader accepted --joint --active-change --fixed-thresholds --rounds 1 --modes segmented tail_direct direct ordered pair guarded_ordered fused
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --history --modes segmented_reuse_ordered tail_reuse_ordered reuse_ordered public pair guarded_reuse_ordered guarded_pair unrolled
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --modes segmented_public public idle_ordered ordered pair guarded
```

Compare `segmented` and `direct` with the same producer checks. The
`tail_` cases combine only the final run and the solve's `idle_ordered`
joins only unsampled work. `joined` and `capture_runs` count original
kernel segments in the respective recordings. They do not count physical
submissions. Use `--rounds 1` for a display every step. Compare construction,
first step, steady completion and batch tail waits against the handwritten
alternatives. One recording can still issue several command buffers.

### Let one device choice guard the work

In the traversal, use `if_then_else` to record a retry only when the
current frontier qualifies. The next step reads that log before deciding
whether to start another seed. In the projection, `switch` selects acceptance,
an unfinished solve or an invalid load. Only acceptance publishes the field.
Put the event stamp and any required count reader in their respective arms.
A rejected trial reads the previous published count before the trial scan
reuses that storage. A display request never decides whether to retry or publish.

For a flat automatic Vulkan IF or SWITCH already lowered to indirect
dispatches, JIT submission can record the condition, packet generation,
all gated commands and the surrounding kernels together. Each side needs
ordinary work and at least one side needs an observation alongside it.
The decision is latched before any arm can overwrite the selector.
The original barriers and indirect launches remain. The unsampled
recording omits only proven display work. Where sampling can also be
recorded, a nonrotating exclusive frame protects one recording. Without
exclusive storage, up to four distinct snapshot destinations get separate
recordings. Additional slots keep their original commands. For a choice
preceded by a device loop, see the next section.

A stable single-lane binding can certify a private selector and the
observation sources together at bind or update. This also applies to
eligible automatic CUDA choices with a recorded suffix. CUDA retains
its original launch boundaries. Raw dictionaries and volatile bindings
still require replay validation. A binding certificate covers storage
identity and layout. It says nothing about the current selector value,
ordering on another stream or completion of a read.

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --samples 96 --modes branch_ordered branch_single branch_public unrolled_ordered unrolled adaptive_reuse_ordered
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --trial --reader rejected --fixed-thresholds --samples 96 --modes branch_ordered branch_single branch_public guarded_ordered guarded adaptive_ordered
```

`branch_ordered` assumes a single ordered stream and no other users of the
nonexclusive arrays. Use `branch_single` for default exclusive storage.
`branch_public` retains externally visible count writes even without a
request. All three keep the bounded expansion or guarded sweeps. Only the
final choice moves out of handwritten guards. Add `--history` to require
both queue scans. Remove `--entry` in the trial to sample only after the
choice. The `adaptive` cases also change the loop implementation.

On one RTX 5090 with driver 610.88 and three slots, 96 batches of eight
steps rotated one request per batch. Median/P95 microseconds per step
include submission, waiting for the final ticket and polling, after the
first step. The ordered Vulkan choice measured 370/456 for traversal
and 235/303 for projection. Handwritten single graphs measured 350/391
and 192/255. On CUDA the respective pairs were 237/248 versus 140/146
and 125/138 versus 59/70. Retain the handwritten paths for latency
comparisons. A single Vulkan recording still pays for packet generation and
gated launches. Run each mode separately to compare construction,
first use and `inclusive_us` without sharing warmed kernels.

### Use the last loop check to choose the next action

The frontier can let a device WHILE own termination. Expand only the
current range and publish the next level unconditionally inside the body.
An empty frontier or overflow must stop the loop before another queue swap.
After the loop, record a retry with an IF and collect the optional two-hop
count. The next step reads the retry before moving to another seed.
This removes the per-level guards and repeated dispatches from the application.

Vulkan JIT can now record the work **after** one automatic flat WHILE
through a following automatic IF or SWITCH and the remaining ordinary
work. This includes a loop in the unconditional part of the choice's
condition. The original loop still runs its initial check, even at zero
budget, and rechecks after every completed iteration. A condition with
side effects runs exactly once at each of these points. The recording
uses the resulting state without replaying the loop.

The combined tail requires the existing indirect choice lowering,
ordinary work after the choice and an eligible observation after the loop.
A separate recording before the loop can keep its own snapshot cache.
Each nonexclusive recording admits at most four distinct destinations.
If any recording cannot accept the current slot, the submission uses
the original segments. Snapshots still precede destructive cleanup.
Telemetry, synchronous execution, loops inside selected arms and explicit
recipes retain their previous paths.

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --budget 16 --samples 72 --modes unrolled_ordered branch_ordered loop_ordered
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --trial --reader rejected --fixed-thresholds --samples 96 --modes ordered direct public branch_ordered guarded_ordered guarded
```

Use `loop_single` for default exclusive workspace and `loop_public` to
expose the counter. Use `loop_ordered` only for a single ordered stream
with no other users of the nonexclusive storage. Add `--history` to require
the second scan every step. The unguarded loop body must never run on
inactive iterations. A masked schedule still needs its original guarantees.

On one RTX 5090 with driver 610.88, three slots and a 128 by 128 grid,
72 batches of eight steps rotated one display request per batch. Median
microseconds per step include submission, waiting for the last ticket
and polling after a separate first step.

| Budget | Device loop and IF | Expanded levels and IF | Handwritten guards |
| --- | --- | --- | --- |
| 7 | 268 | 229 | 212 |
| 16 | 288 | 365 | 358 |
| 32 | 385 | 635 | 616 |

Compare within a row. Changing the budget changes which frontiers retry.
The short traversal favored handwritten guards. So did the projection
in a separate 96-batch run at 292 microseconds for the loop versus 203
for guarded single-graph execution. On CUDA the 16-level loop measured
540 versus 183 with handwritten guards. These observations do not set
a dispatch threshold.

### Keep one flat graph with a large snapshot ring

For example, a traversal can expand a fixed number of guarded levels,
record a retry, then reuse the reached count for a two-hop display.
Keep the probes in place even when a slow reader holds several exact
tickets. With more than four slots, ordinary CUDA and Vulkan JIT graphs
can replay the remaining commands together on a step without a snapshot.
The retry still consumes this step's count. A history reader keeps the
second scan live, as does a caller-owned output. A previous-step reader
keeps the last definition live across submissions.

This path covers flat kernel sequences with scalar observations, including
a snapshot before the first write. The same public scalar ndarray can
be declared again across segments when rank, dtype and gradient contract
agree. Every use keeps its original argument checks. A device choice,
an explicit recipe or a provider-owned command retains its own rules.

On Vulkan, a joined flat payload can also record the sampling step.
Exclusive storage protects a single shared recording. Otherwise the
first four distinct destinations get one recording each. Later destinations
use the original segments without evicting a recording or reducing ticket
capacity. CUDA keeps its existing sampling path. Exact tickets can still
cause backpressure. A display request with no available slot remains pending.

JIT graphs with observations check raw argument names on the snapshot
taken after pacer admission, before reserving a workspace or packet.
Missing or extra names leave older packets and display demand intact.
Value, shape and alias checks still require the final bindings. Exact
admission can preserve an older packet before those checks fail.

For JIT `"latest"` and `"requested"` submissions, a completed display-only
packet retains its slot during preparation. A missing argument or invalid
shape leaves that packet readable and the request armed. Replacing it
requires no extra readback. Once execution may write the slot, a launch
error cannot safely restore the old bytes.

Set `TI_GRAPH_OBSERVATION_SLOTS=8` before starting each process.

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --samples 96 --modes unrolled_ordered unrolled unrolled_public unrolled_single
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 96 --modes guarded_ordered guarded guarded_single
```

The `unrolled` and `guarded` pairs maintain separate entries and shared
state. Their `_single` counterparts keep default exclusive storage.
Use `_ordered` only on a single ordered stream without other users.
These examples keep the handwritten expansion or guards. One graph
removes the second entry and the application switch for display steps.
Try `--rounds 1` for frequent display or `--off` to suppress it.
For the queue, add `--history` for a mandatory reader or replace
`--resume` with `--carry --stream` for fixed-size state.

Compare one mode per fresh process. On one RTX 5090 the CUDA queue's
median step fell from 145 to 136 µs versus segmented replay, while
construction and first use raised the 769-step average from 621 to
643 µs. The pair averaged 696 µs. A short run can favor fewer recordings.

### Keep a count for the next submission

When a private scalar is read before its first complete definition, the last
store of the preceding submission can supply that read. This includes a
leading observation or a read by a branch that might not run. Initialize
the state or guard the first read. Keep the sequence on one graph instance.

On eligible CUDA and Vulkan JIT paths, Graph keeps that final store on
every step and keeps the address fixed. Between the last read and the next
complete overwrite, a separate display calculation can still be omitted.
This requires proof of complete writes and of the uses of each value.
Partial updates, unknown effects and possible writes in a branch prevent
this split. A joint scan stays live if any of its outputs is needed.

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --carry --stream --modes direct split retained ordered pair unrolled
python benchmarks/graph_projected_sampling_bench.py --arch cuda --trial --reader rejected --joint --active-change --entry --modes direct split ordered pair guarded_single guarded fused
```

With `--carry`, the next traversal uses the previous reached count, active
queue and overflow status instead of reading a retry log. The two-hop scan
precedes the new reached count. Add `--history` to require both scans or
`--stream` to omit the per-step audit log. With `--trial`, the selected arm
can record the previous published count before the tentative and committed
fields are scanned. Only the tentative scan depends solely on display demand.
Compare `split` (separate counter) and `pair` (two entries with shared state)
against one graph. Omitting a scan need not reduce completion latency.

### Bind thresholds to the graph

Use `builder.private_scalar("high", ti.f32, 0.6)` to run one kernel with
different cutoffs. JIT keeps immutable parameters in the original binding.
A matching, in-range fixed i32 integer or f32 float needs no per-step
validation when omitting a display calculation. Public inputs still
require their checks. Use `--fixed-thresholds` to vary parameter binding
and `--fixed` to control request timing independently.

Straight CUDA replay can also borrow independent storage on an existing
slot for unsampled steps. This applies when only some complete writes to
a private scalar serve the display and a current reader still needs the
workspace. It requires a fresh private frame, default automatic lane
selection and a capacity of two to four slots. The capture address stays
fixed. Explicit lanes, busy scratch or no allocated slots keep the original
workspace. Changing addresses can increase recording memory. Small jobs
and short batches may see little benefit.

```sh
python benchmarks/graph_projected_sampling_bench.py --arch cuda --fixed-thresholds --joint --reader after --modes guarded_single guarded_wait guarded fused
```

Compare each `_single` with `guarded_wait` or, on small CUDA cases,
`block_wait` to disable borrowing with the same kernels. The `idle_reuses`
counter includes seven verification steps outside the timed window.

### Display a ratio and keep a raw count on device

Count field components above two thresholds. Display the high count
as a fraction of the low count in basis points, using zero for an empty
field. Observe just the ratio. Reuse the same private scalars before and
after a conditional commit. An unsampled step can omit four reductions
and two conversions. Saving the post-commit high count on device keeps
that reduction. If one pass produces both counts, either live output
keeps the entire pass.

Graph checks every reader of each definition, including consumers
restored for public argument validation. All outputs must be distinct
private scalars fully overwritten before use. Partial writes, visible
side effects and unknown access prevent this optimization.

A subsequent device loop can use a count to find the median distance
before the same address holds a display rank. For eligible non-nested
loops, Graph checks the entry condition and all possible body and check
reads, even on zero trips. A read keeps its input producer live. On CUDA
this proof leaves the loop's captured addresses unchanged. Adding a
device rank reader with `--record-rank` keeps the second reduction too.

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --ratio --modes direct pair guarded_single guarded fused
python benchmarks/graph_projected_sampling_bench.py --arch cuda --joint --reader after --modes direct pair guarded_single guarded fused
python benchmarks/graph_frontier_cadence_bench.py --arch cuda --median-rank --result-only --cadence burst
```

`--joint` counts both thresholds in one loop. The `fused` pair also
computes the fraction in that kernel. The `omitted` field counts automatic
dispatch omissions on the final unsampled verification step, outside the
timing window. Compare whole steps with matching readers and display
cadence. Check first use and cache residency separately.

### Comparing CUDA schedules with one loop definition

For loops already safe to run with `masked_execution=True`, keep
`lowering_mode="auto"` and the default chunk size. Submit the same
`graph.bind(...)` version repeatedly. Define the condition and body once.
When both native routes are available, Forge can compare the conditional
graph and a predicate-latched masked graph at existing batch-end
`ticket.wait()` calls. Each invocation runs once. Keep the application's
usual waits and enable masking only for compatible loops.

Current admission requires one automatic workspace lane and one flat WHILE
with a budget of 1 to 16 and at most 64 condition and body dispatches
across that budget. Explicit recipes, dictionaries, telemetry, blocking
wait mode, pinned lanes, paced submissions and other backends retain
their normal routes. A new binding version resets the comparison.
Most comparisons require 4 to 128 consecutive submissions with matching
capture positions and prompt waits. Joined loops with a terminal choice
can also compare shorter batches as described below. Dropped tickets
require no extra polls.

An observed JIT graph may also have one automatic IF or SWITCH after
the loop. Every submission route, including skipped and active snapshots,
must execute the same loop before the same decision. This includes a loop
in the unconditional part of an ordered condition. A loop inside an arm
does not qualify. The selector, selected arm, snapshots and cleanup
keep their order. Private storage remains exclusive by default. Reuse
nonexclusive counts only on one ordered stream with no other users.

The same comparison can include the terminal choice when all its arms
are ordinary array or scalar dispatches and the expanded loop plus all
arm dispatches fit the 64-dispatch limit. Otherwise only the loop varies.
On separate recordings the conditional baseline selects an arm on device.
The masked alternative latches the selector before running any arm and
gates each arm kernel. An arm can overwrite the selector. Both schedules
evaluate the condition once per choice, including its side effects.

On an unsampled step, either loop schedule can record the entire sequence
in one CUDA graph. In the conditional graph, WHILE still stops on device.
After the loop, both schedules record the selector producer, latch, gated
arms and cleanup in source order. Even inactive arms issue gated work.
Older native libraries without this capability keep the conditional choice
separate. Forge uses the existing idle plan, including required
readers and cleanup. All dispatches must be ordinary and agree on one
binding frame. The latch uses the bound i32 selector's allocation and
requires the same four bytes at offset zero. Changing that allocation
requires a matching recording or a fresh capture. An independent IF may
reuse the loop predicate after its last read. A SWITCH containing the
loop in its condition still requires distinct control allocations.

On a sampled step, an admitted joined loop can include the original
observation packs in the same CUDA graph for rings of one to four slots.
It records the complete sequence, including producers omitted on idle
steps. A pack between the loop and the branch stays before the latch.
Forge counts physical pack dispatches, each of which can read up to four
values. Each loop schedule retains at most one cache per slot in addition
to its idle cache. Larger rings, ambiguous bindings and unsupported native
libraries retain separate submissions. Existing admission, readback and
overwrite rules protect every slot on both paths.

For a stable published binding, Forge can prepare the idle recording's
array and scalar arguments once. The binding version owns the converted
values and their Python owners. Updates prepare another version before
publication. Borrowing scratch bypasses the prepared idle arguments.

Joined captures prepare their own arguments on first use. The conditional
and masked routes can share one conversion per destination for the same
binding version. Switching to slot-local scratch replaces that conversion.
The recording retains at most one version's set of frames, keyed weakly by
version identity. Alternating bindings can require repeated preparation.
Every replay still checks access rights, resources and allocation signatures.

A completed CUDA display with a separate pinned copy stays readable until
the next copy into that slot can begin. This covers a native argument
rejection and a failure after device work but before the copy. A failure
can leave device side effects in place. Once a copy may have started,
the old bytes are no longer eligible for display. Host-visible packs can
be overwritten by the graph itself and keep the earlier cutoff.

If preparation declines before launch, trials stop and the ordinary route
executes only the unlaunched work. This covers the whole step for a joined
recording and just the arms for a separate branch. An exception after
launch propagates without replay.

Eligible bound submissions share gated kernel registrations. Conditional
loops hold the loop gate open. Only separately selected conditional arms
use a permanently open arm gate. Each recording still costs a separate
capture and device storage. The ordinary, conditional trial and masked
trial caches are independent. Dictionary calls use the ordinary cache.

For observed JIT graphs, the recurring pattern is one repeated batch
or a cycle of 2 to 8 batches. Forge checks lengths, consumer modes and actual
capture positions. It keeps eight recent descriptions and counts exact
matches at each distance. A varying pattern must repeat twice before
measurement starts. Each cycle sums submission through completion time
and divides by the total step count, excluding gaps between batches.
A missed capture invalidates a mismatched sample. A gap over 1 ms within
a batch or before entering the wait interrupts the comparison.

For a joined CUDA loop and terminal choice, a pattern containing a batch
of **one to three steps** is repeated in full until a measurement covers
at least four waits. A one-batch pattern takes four repeats. Rotations of
two and three batches take two repeats each. Other patterns take one.
Each ticket still completes at the application's own wait. Forge stores
only the descriptions and times, and divides total elapsed time across
the waits by total steps. The same route runs for the whole measurement.
A different binding or incomplete match discards partial evidence.

For measurements spanning several waits, warm up each route for one unit,
then compare masked, conditional, conditional, masked. Both routes see
early and late units and both parities. Choose early only if the slower
unit on one route beats the faster one on the other by more than 20%.
A warm review uses the reverse assignment and can only renew the same
clear winner. A reversal or unclear comparison needs all 12 units.

Other trials start with four conditional units. A full comparison drops
the first unit on each route. Normally at least four of five masked timings
must beat the conditional median by more than 10%. A joined rotation can
alternate between short and long workloads on successive cycles. If the
remaining odd and even cycle times occupy disjoint ranges, compare within
each group. In **both** groups the slowest masked cycle must take less than
90% of the fastest conditional cycle. This avoids comparing three short
cycles on one route against three long ones on the other. The rule uses
existing timings and never reads workload counters back to the host.
Reuse lasts at most 48 batches in whole units, less after repeated slowdowns.
Timing includes host submission and completion waits, so unrelated host
delays may affect selection. Trials cost capture time and cache storage.
Keep a fixed route if an occasional long batch would be unacceptable.

Compare the same maskable loop with selection disabled (`conditional_*`)
and enabled (`adaptive_*`). Use `looponly_*` to vary only the loop and
`separate_*` to include the terminal choice with separate recordings.
Use `splitchoice_*` to join only the masked loop and keep the conditional
choice separate. `fullcycle_*` uses that recording with the original
12-cycle comparison. Use `idleonly_*` for both joined idle schedules with
per-call conversion, and `boundidle_*` to add prepared idle arguments.
Both keep sampled steps segmented. `batchonly_*` adds sampled recording
but ignores short waits. `adaptive_*` also compares short waits.
`percall_*` keeps adaptive selection and converts capture arguments on
every sampled step. `comparison.prepared_capture_slots` counts the current
version's retained destination frames after timing.
Use `ungrouped_*` to disable only grouping of readback sources.
`comparison.readback_sources` lists the source count of each allocated
observation slot after timing. An empty list means no slot was allocated.
The projection modes use the same counted sweep.
Use `--load-profile short` or `--load-profile long` to change early exits
with a fixed budget. `reference_sweeps` reports useful iterations for each
input, excluding inactive work issued by masked or unrolled schedules.
For an eight-position rotation, `--load-profile alternating` switches
between zero and six useful sweeps every eight batches at the default
budget. `reversed` starts the measured batches at full load instead.
The benchmark checks `comparison.idle_choice` and
`comparison.joined_conditional` after timing to identify successful
joined masked and conditional launches on idle steps. Separate arm
caches also count toward `comparison.arm_trial`. The
`prepared_arguments` flag records successful binding preparation.
`sampled_conditional_slots` and `sampled_masked_slots` count successful
slot recordings for each route. These fields do not identify the winner.
`period` counts batches in the matched pattern and `measurement_batches`
counts batches in a complete timing unit.
The guarded, unrolled and fused controls change the implementation.
The default request rotates across eight positions in a batch. This
takes 16 batches to recognize, then 48 to choose a clear winner or 96
for the full comparison. A warm review can finish in 32. Add `--fixed`
for the first position or `--off` for no requests. Run one mode per
process to compare construction, first use and `inclusive_us`.

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --samples 192 --modes conditional_reuse_ordered looponly_reuse_ordered separate_reuse_ordered splitchoice_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 192 --modes conditional_ordered looponly_ordered separate_ordered splitchoice_ordered guarded_ordered
```

The following measurements used one RTX 5090, three slots, eight steps
per batch and `--fixed` added to the commands above, with each mode in a
fresh process. Times are microseconds. P50 and P95 cover whole steps
averaged within each of 192 batches, including trials. Submit is the
median per step. Wait is the median for the final ticket of **eight**
steps. The last column includes construction and the first step across
1,537 steps. The hand controls use a single graph.

| Workload and mode | P50 | P95 | Submit | Batch wait | Mean with setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retry, separate | 178 | 318 | 88 | 728 | 472 |
| Retry, joined | 168 | 329 | 59 | 863 | 455 |
| Retry, hand-unrolled | 135 | 138 | 37 | 770 | 374 |
| Projection, separate | 93 | 220 | 88 | 26 | 394 |
| Projection, joined | 71 | 219 | 52 | 144 | 367 |
| Projection, hand-guarded | 61 | 67 | 51 | 56 | 265 |

The host returned earlier and spent longer at the final wait. Known
persistent storage increased from 1,816 to 2,704 bytes for retry and
from 2,876 to 3,956 bytes for projection, excluding driver allocations.
One backend submission covers a joined idle launch. The conditional
baseline and segmented checks still take five for retry and three for
projection. Counts from the extra verification steps depend on which
schedule executes after the change in wait cadence.

With the original 12-cycle comparison, rotating requests and interleaved
modes, joining reduced mean step
time from 251 to 243 µs for retry and 147 to 142 µs for projection, but
the medians rose from 257 to 269 and 183 to 193 µs. In an earlier run,
comparing separate arm trials with loop-only trials reduced mean step
time from 281 to 244 µs and 170 to 145 µs. Measure the full distribution
before replacing specialized paths.

To isolate trial duration, keep the joined recording and rotate one request
per eight-step batch. The following runs interleaved the three modes in
each row for 192 batches on the same RTX 5090 with three slots. Values
are mean / P95 microseconds per step including trials, final wait and poll,
excluding construction and first use.

| Workload | Original 12 cycles | Balanced cycles | Hand-written graph |
| --- | ---: | ---: | ---: |
| Retry | 243 / 347 | 217 / 342 | 140 / 145 |
| Projection | 147 / 232 | 119 / 225 | 60 / 69 |

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --samples 192 --modes unrolled_ordered splitchoice_reuse_ordered fullcycle_reuse_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 192 --modes guarded_ordered splitchoice_ordered fullcycle_ordered
```

Both workloads ran 136 masked batches instead of 96. This reduces time
spent sampling the costlier route. Fixed positions keep the old policy.
Timings vary with host and device load. In a projection run with
`--load-profile short --size 1048576 --samples 144`, mean step time rose
from 322 to 363 µs. Reversing mode order gave 263 to 243 µs. Tail latency
and speedups at larger sizes remain workload dependent.

To isolate the conditional recording, use the same rotation and change
only how unsampled conditional steps handle the final choice. This run
used the same GPU model and slot count with variable system load.
Each row interleaved four modes in a single process. Values are mean /
P50 / P95 microseconds per step, including trials, wait and poll, excluding
setup and the first step. Compare within a row.

| Workload | Trials off | Only masked loop joined | Both loops eligible | Hand-written graph |
| --- | ---: | ---: | ---: | ---: |
| Retry | 659 / 694 / 902 | 354 / 234 / 822 | 300 / 239 / 572 | 191 / 188 / 239 |
| Projection | 342 / 288 / 627 | 188 / 97 / 608 | 150 / 101 / 373 | 81 / 78 / 115 |

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --samples 192 --modes conditional_reuse_ordered splitchoice_reuse_ordered idleonly_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 192 --modes conditional_ordered splitchoice_ordered idleonly_ordered guarded_ordered
```

Both trial modes ran 56 conditional and 136 masked batches. The conditional
recording reduced the mean and P95 while the median increased slightly.
In separate fresh processes, known persistent storage rose from 2,704 to
3,600 bytes for retry and from 3,956 to 4,844 for projection, excluding
driver allocations. Including setup over 1,537 steps, means went from
613 to 584 µs and 459 to 445 µs. The hand-written graphs took 455 and
320 µs. With `--load-profile alternating --size 4194304 --samples 240`
on projection, the mean fell from 378 to 364 µs while the worst batch
average rose from 760 to 941 µs. Keep the fixed route for predictable
scheduling. The comparison does not guarantee bounded latency.

**Short steps with one rotating request per batch.** On Windows with an
RTX 5090 and driver 610.88, interleave the modes over 192 eight-step
batches after the first step. The table shows mean / P50 / P95 in µs per
step from submission through the last wait and display poll. All three
trials used 56 conditional and 136 masked batches. The hand-written
graphs unroll retry or guard each projection sweep.

| Work | Trials off | Idle join | + Prepared arguments | + Sampled join | Hand-written |
| --- | --- | --- | --- | --- | --- |
| Retry | 251 / 252 / 268 | 120 / 97 / 186 | 119 / 97 / 185 | 115 / 94 / 174 | 80 / 80 / 84 |
| Projection | 180 / 178 / 190 | 84 / 68 / 117 | 81 / 66 / 117 | 77 / 67 / 107 | 55 / 54 / 61 |

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --side 65 --budget 7 --samples 192 --modes conditional_reuse_ordered idleonly_reuse_ordered boundidle_reuse_ordered adaptive_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --size 256 --load-profile short --samples 192 --modes conditional_ordered idleonly_ordered boundidle_ordered adaptive_ordered guarded_ordered
```

Separate counts on sampled steps fell from seven backend submissions
to one for retry and from four to one for projection. First capture
can still wait. In fresh processes, comparing the idle join with both
changes, known persistent storage grew from 3,600 to 4,584 bytes and
from 4,844 to 5,932 bytes, excluding driver and host argument storage.
Including setup over 1,537 steps, the means changed from 379 to 376 µs
and from 378 to 346 µs. Faster submission can leave more of the batch
for the final wait.

With `--rounds 1` and short-wait comparisons disabled (use `batchonly_*`
in place of `adaptive_*`), every step samples and waits.
Means fell from 311 to 231 µs and from 242 to 206 µs, but
the worst projection step rose from 369 to 1,874 µs. With eight steps
and `--size 1048576 --load-profile reversed --samples 144`, the projection
mean rose from 177 to 180 µs. Recording sampled steps adds overhead,
and the effect on completion time depends on the workload.

In a separate diagnostic, hold the joined route fixed after the usual
policy entry. Interleave fixed conditional, fixed masked, automatic and
hand-written modes. Short retry averaged 161 / 93 / 113 / 81 µs and
short projection 198 / 96 / 131 / 80 µs. A fixed masked schedule still
issued inactive work. With 16,777,216 items, a budget of 12 and only two
useful sweeps across seven inputs, projection averaged 691 / 582 / 620 /
622 µs over 112 batches. The slowest automatic batch averaged 1,113 µs
per step. These measurements isolate the cost of switching routes on this
machine. They do not establish a universal cutoff for early exit.

**Short waits with a real reader.** On the same RTX 5090, interleave
240 batches after the first step. Compare the same joined recordings
with short waits excluded (`batchonly_*`) and included (`adaptive_*`).
The table reports mean / P95 µs per step through the last wait and poll.
The hand-written column gives the mean with explicit unrolling or guards.

| Work | Steps per wait | Excluded | Included | Hand-written |
| --- | --- | --- | --- | --- |
| Retry | 1 | 232 / 277 | 204 / 261 | 167 |
| Retry | 2 | 186 / 223 | 147 / 217 | 125 |
| Retry | 3 | 179 / 214 | 133 / 203 | 106 |
| Projection | 1 | 200 / 248 | 200 / 241 | 171 |
| Projection | 2 | 148 / 173 | 148 / 172 | 118 |
| Projection | 3 | 133 / 151 | 120 / 142 | 97 |

Both routes submitted once per step with two steps per wait. The first
masked recordings added waits. In fresh processes, known persistent
storage grew from 2,352 to 4,584 bytes for retry and from 3,036 to
5,932 bytes for projection, excluding driver and host argument storage.
With one step per wait, the worst retry step rose from 330 to 1,163 µs.

```sh
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --side 65 --budget 7 --rounds 2 --samples 240 --modes conditional_reuse_ordered batchonly_reuse_ordered adaptive_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --size 256 --load-profile short --rounds 2 --samples 240 --modes conditional_ordered batchonly_ordered adaptive_ordered guarded_ordered
python benchmarks/graph_projected_feedback_bench.py --samples 240
python benchmarks/graph_projected_feedback_bench.py --samples 240 --writer index
```

With the default settings the feedback benchmark waits for the **current exact ticket** before
doubling the next load up to 4,096 on acceptance or quartering it on
rejection. Display polling shares that packet. The host writes a single
f32 element, so `fill` updates the whole input. Never use it for a
partial update. The indexed writer also allocates staging storage and
synchronizes.

On 4,096 items, all three modes delivered the same 163 acceptances
and 78 rejections, reading 48 bytes per step. With `fill`, excluding the
first step, mean times were 296 / 262 / 207 µs for the previous policy,
short-wait comparison and guarded graph. Exact readback medians were
143 / 97 / 81 µs. P95 changed little between the policies (305 µs each).
Using indexed assignment in a separate process took 13.2 ms at the
median for the update alone with short-wait comparison. This overhead
can dominate the entire graph. It depends on the device and runtime.

**Rotating loads.** `--lanes` counts input elements. They share one
published field and one Graph workspace lane. Each step updates only
the element it consumed, and only if another step needs it. With
`--writer kernel`, the host waits for the last ticket, reads each exact
result and queues individual writes on the same stream before the next
batch. This assumes no concurrent external access. A batch can visit
each element at most once. Use `--writer index` to include synchronous
indexed assignment. Only a single input permits `fill`.

When the device owns the decision, `--writer device` updates the element
after its last reader in the existing cleanup kernel. This permits
revisits within a batch. Exact mode still checks every ticket and shares
the last one with display. Only device feedback permits `--readback display`
(one capture per batch) or `off`. Both retain the current device reader.
The benchmark checks history, the published field, cleanup and the
entire final input array against an independent host trajectory.

```sh
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --lanes 4 --rounds 4 --samples 192 --writer device --readback exact --modes canonical_ordered adaptive_ordered guarded_ordered
```

For an already joined CUDA loop and final choice, a busy workspace can
hold up the next capture. Bound adaptive submissions on the automatic
lane with two to four slots can use slot storage for fresh exclusive
snapshot outputs when the unsampled path needs only explicitly
nonexclusive private state. Every exclusive output needs proof of full
overwrite. The previous count keeps its address and the original fence
still protects the workspace. Slot completion protects the two local
scalars (`share` and `delta`, eight bytes here). The benchmark control
`canonical_ordered` disables just this substitution.

On an RTX 5090 with 4,096 items, the three modes above agreed on all
769 steps (516 accepted, 253 rejected, 36,912 bytes read per mode).
Excluding the first step, the mean / P95 / maximum batch times divided
by four were 200 / 240 / 1,096 µs with original storage and
191 / 226 / 1,369 µs with local outputs. The guarded graph averaged
161 µs. Median submission fell from 155 to 95 µs per step while the
remaining wait and decode rose from 29 to 79 µs. Internal storage waits
fell from 576 to zero. Known persistent bytes including caches grew
from 12,764 to 16,860, excluding driver and host argument storage.

With 384 batches and the first two modes reversed, means in the
original order were 193 / 184 / 157 µs. Two steps per batch gave mixed
results (204 to 208 µs, then 223 to 205 µs). With eight steps and
192 batches, 1,344 internal waits disappeared but slot waits rose from
zero to 507. Exact tickets still require bounded storage and backpressure.

**Repeated exact feedback.** To isolate capture argument conversion,
compare the following modes in one process. For setup and first use,
run one mode per fresh process.

```sh
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --writer kernel --lanes 4 --rounds 1 --samples 1024 --modes percall_ordered adaptive_ordered guarded_ordered
```

On the same GPU, each mode accepted 686 and rejected 339 steps, including
the first step. With that step excluded, means were 256 / 236 / 219 µs.
Median submission fell from 106 to 90 µs, and the remaining exact wait
and decode took 91 / 89 µs. Reversing the first two modes for 1,536
measured steps gave means of 239 / 227 / 203 µs in the original order.
P95 fell from 301 to 283 µs but the maximum rose from 1,206 to 3,701 µs.
Scheduling decisions can vary with the timing samples. Known device and
readback storage stayed equal between the adaptive modes. The additional
host argument maps are outside that count.

With `--writer device --rounds 8 --samples 192` in the reversed run,
the two adaptive means were both about 181 µs per step. Waiting for a
free slot became more frequent (363 to 497 waits). Preparing arguments
can reduce submission time without improving throughput.

**Fewer CUDA copies for the same exact packet.** An eligible joined
capture on one automatic workspace lane can share a private array per
scalar type within each slot. Each pack writes a disjoint slice at its
original point in the graph. The pinned tail copy reads each array once.
Freezing a ticket restores the original group order before decoding.
This preserves repeated reads of a value before and after a write.
A slot whose views cannot be prepared uses separate buffers. Synchronous
reads use the actual layout of their slot too.

This applies only to the existing one-to-four-slot CUDA recording with
attached pinned readback, when grouping removes at least three copies.
On small retry queues, reducing three sources to one shortened submission
without consistent whole-step gains. Those queues retain three sources.
Larger rings, host-visible packs and deferred readback keep their layout.

```sh
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --lanes 4 --writer device --readback exact --rounds 8 --samples 192 --modes guarded_ordered adaptive_ordered ungrouped_ordered
```

On an RTX 5090, each mode accepted 1,028 steps and rejected 509, including
the first step. Each read 73,776 bytes. Grouping ten i32 and two f32 values
reduced the sources from seven to two in each slot. Both adaptive runs
used 168 masked batches. Excluding the first step, mean / P95 / maximum
batch times divided by eight changed from 194 / 233 / 1,044 to
180 / 220 / 816 µs. The guarded graph measured 181 / 200 / 654 µs.
Median submission fell from 120 to 108 µs per step, and the remaining
wait and decode took 57 / 55 µs. Slot waits rose from 383 to 601.
Known persistent storage stayed at 16,860 bytes for both adaptive runs
versus 8,444 bytes for the guarded graph, excluding driver and host
metadata. Grouping adds view descriptors and can require reordering
on the host.

With `--rounds 4 --samples 384`, adaptive means fell from 187 to 176 µs,
versus 169 µs guarded. Sampling only the last step of each eight-step
batch gave little benefit (85 to 84 µs). Some host feedback runs and
larger projections regressed on a busy machine. Compare whole batches
with the required readers and the strongest available implementation.

A device reader can require a value that is also displayed. In the
projection benchmark, `--metric share` records published coverage in
basis points and `--metric delta` records the difference between published
and trial active counts. Both check the entire device history, including
rejected trials and steps without a host packet.

For the opt-in CUDA loop with a joined terminal IF or SWITCH, the single
automatic lane can reuse scratch in a two-to-four-slot observation arena.
Every exclusive output needs a full definition before use. The producer
and its required readers use the same addresses until completion. The
previous count read by a rejection stays in ordered storage. Under
contention an unsampled step can borrow available scratch from an existing
slot without taking its packed result. It creates no display capacity.
A later capture checks that use independently of the pack. With no safe
slot the ordinary workspace fence still applies.

```bash
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --metric share --lanes 4 --writer device --readback display --rounds 8 --samples 192 --modes canonical_ordered adaptive_ordered guarded_ordered
```

On an RTX 5090 the three runs delivered 193 packets each. After the first
step, mean / P95 / maximum time through completion and polling per step
(batch time divided by eight) was 244 / 387 / 593 µs with canonical
scratch, 169 / 398 / 621 µs with reuse and 202 / 263 / 697 µs guarded.
Workspace waits fell from 1,344 to 653. Known persistent bytes rose from
6,852 to 13,500 including argument storage, excluding driver and host
metadata. With four steps per batch and exact readback, mean time rose
from 321 to 323 µs despite fewer workspace waits. With readback off from
the start there is no slot to borrow.

The machine was shared. In a separate 128-batch display comparison,
reuse took 184 µs versus 213 µs for a guarded graph with the same grouped
readback. Explicitly allowing ordered reuse of both derived scalars on
one device queue brought that guarded graph to 99 µs. This stronger
application guarantee is never inferred from the display rate.

**Vulkan JIT with a prior-step reader.** A rejected projection can read
the previously published count while this step records an activity delta.
Keep the count at one address on the explicitly ordered queue. The
exclusive derived values can use separate scratch when each has a proven
full definition before any read. This applies to eligible control graphs
and hand-guarded replays. A carried exclusive value still requires its
original workspace. The example keeps all required reductions even with
display off.

With a single automatic lane, default waiting and two to four observation
slots, contention before the first capture can allocate just the first
slot's private scalars. The slot inherits any unfinished use when its
packet is first allocated. If no capture occurs, closing the graph still
drains that use. After the first capture only existing slots can lend
scratch. Exact tickets keep their packets. The display may skip a full
ring. Explicit workspace selection retains its original fence.

```bash
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --arch vulkan --metric delta --lanes 4 --writer device --readback off --rounds 8 --samples 144 --modes canonical_ordered adaptive_ordered canonical_guarded_ordered guarded_ordered
```

On a shared RTX 5090, with 4,096 elements and up to six iterations, mean
time through completion per step fell from 429 to 306 µs for the loop and
303 to 250 µs for the guarded graph. The canonical controls disable scratch
borrowing but use the same recording caches. Neither route read back a
packet. The two private scalars cost eight bytes. Including backend
arguments, known persistent storage rose from 2,456 to 4,848 bytes for
the loop and 3,188 to 6,364 bytes for the guarded graph. These figures
exclude driver and host metadata.

With four slots and four exact results per batch, the loop mean fell
from 544 to 419 µs but P95 of the batch averages rose from 625 to 675 µs.
An application that can explicitly order all derived values on one queue
can still run faster. Display cadence alone does not grant that permission.

**Exact decisions with a display at the batch boundary.** The projection
example can use a narrower host dependency when the update needs only
acceptance. `--readback decisions` records one bit per solve before
cleanup. An exact ticket at the end of the batch contains the completed
step count, the last 31 decisions (newest in bit zero) and the full
display for that step. The host checks the endpoint and consumes the
last batch's bits in execution order. A batch cannot exceed 31 steps or
visit a load twice. The host must apply feedback before reusing a load.
Invalid inputs and exhausted iteration budgets both prevent publication
and trigger the same load reduction. Device history distinguishes them.

Keep `--readback exact` (the default) for intermediate samples, versions
or rejection reasons. Each requested display shares the last exact
ticket. `--display-every 0` stops display requests but keeps the exact
host read. The optional `--writer batch` returns the host's decisions in
one launch, excluding loads with no future use. It works with either
exact reader. These choices belong to this application. Graph never
infers permission to drop intermediate results.

```bash
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --compare-host --metric share --lanes 8 --rounds 8 --samples 128 --modes adaptive_ordered guarded_ordered
```

The comparison shuffles all four reader/writer combinations and includes
a synchronization after host updates. On an RTX 5090, each run accepted
733 steps and rejected 292 including setup. With 129 complete displays,
readback fell from 49,200 to 6,708 bytes. Excluding setup, the adaptive
graph took 198 µs per step for full packets with scalar updates, 120.5 µs
for decisions with scalar updates and 99 µs for decisions with one batch
update. The last combination took 94 µs on the guarded graph. Adaptive
P95 fell from 234 to 157 µs. These are batch times divided by eight.
Reversing mode order gave 202 to 108 µs. At one step per batch the
decision word increased each packet from 48 to 52 bytes with no
consistent speedup. Use separate processes for startup comparisons and
individual writer runs to measure continuous execution without the extra
synchronization.

Start with the binding if you want the comparison. On an eligible first
capture, both schedules share one gated kernel registration for each
condition and body kernel. The conditional graph holds the gate open.
The masked graph keeps it open for the initial check and uses the device
predicate for each iteration. The two schedules still have separate
recordings. Kernel preparation starts on the first submission, even for jobs
that end before a comparison. Short jobs may finish sooner on a fixed
route.

If a dictionary submission records the ordinary region first, that Graph
keeps the conditional route even after switching to bound arguments.
This avoids compiling a second set of kernels during a later batch.
A dictionary call after shared preparation interrupts the comparison.
Subsequent bound submissions can start a new comparison.

The adaptive masked route runs the prefix and first condition once.
One decision covers both the body and the next condition, including
visible writes after a predicate update. Any nonzero i32 means continue.
The suffix executes once even on immediate exit. A sequence embedded in a
parent qualifies when the whole payload fits one CUDA region. A selected
device-range launch plan retains the conditional route. A pre-launch
decline may fall back. A launch exception propagates without replay.

An adaptive CUDA JIT recording can skip the latch kernel for each budget
slot. Graph checks compiler effects against the actual device allocations.
Only the last dispatch of the iteration may write the predicate, and it
must consist of a single serial task running one thread. That task reads
the decision on entry and may publish the next one before it finishes.
An earlier write through another argument, an unknown effect or a parallel
check retains the latch. Rebinding can change the proof even when shapes
stay the same. No condition calls or their side effects are removed.

An active snapshot keeps its position before later writes. When no copy
is admitted, a separate recording can combine the remaining work across
that position. A reduction used by the current step still runs. Only
proven optional producers can disappear. The two recordings can consume
additional memory, and masked commands can issue up to the budget. Inspect
`execution_stats().segments` for the WHILE or covered sequence's `last_path`.

Run `python benchmarks/graph_frontier_policy_bench.py --schedule phases --samples 144`
for short, long and short searches on one binding. The post-warmup `mean`
includes trials. `last_half` is the median of the second half. Manual
unrolling is a separate comparison and remains outside automatic selection.

Use `--only auto`, `--only conditional` and `--only hand` in separate
processes to measure cold costs. Run `--counters` separately on the
frontier benchmark to distinguish backend submissions and actual transfers
from the number of snapshots delivered.

```sh
python benchmarks/graph_projected_solve_bench.py --samples 48 --only auto
python benchmarks/graph_projected_solve_bench.py --samples 240 --only auto
```

The embedded red-black solver records the iteration count, check count,
terminal predicate and midpoint for each solve. Its Graph sweeps take
neither a predicate nor a check counter. The hand version guards each
sweep and folds the condition into initialization and the second sweep.
In both benchmarks, `direct_predicate` describes the recorded masked
variants. The number of masked batches indicates actual use. Compare
`mean_us` (includes trials after one solve), `inclusive_us` (also includes
construction and the first solve) and `worst_batch_ms`. A percentile can
miss the single most expensive capture. In both benchmarks,
`first_masked_batch_ms` measures the whole first masked batch when one
occurs. Compare its one-based index with `worst_batch`. The frontier
benchmark includes both warmup steps and the initial poll in
`inclusive_us`. Add `--raw-first` to the solver with `--only auto` to
check the dictionary-first case.

To test recovery independently of throughput, run
`python benchmarks/graph_frontier_recovery_bench.py` with and without
`--reader`. The display stops polling while it continues requesting every
step. Run with `TI_GRAPH_OBSERVATION_SLOTS=1` to expose capacity skips.
A snapshot can predate the last step. Check its generation and compare
the exact reader's coverage against the full history. Reported peaks
sample Graph-owned storage at batch boundaries and exclude driver memory.

## Opt-in completion tickets

On the CUDA conditional route, `submit()` materializes an eligible flat WHILE with
adjacent plain kernel segments in one CUDA root graph. The prefix and first
condition evaluation precede the conditional node; the suffix depends on its
completion. This uses one `cuGraphLaunch`, including for zero iterations, and
also applies when a sequential step is embedded in a parent Graph. Existing
bindings, generation invalidation, storage leases and completion tickets retain
their contracts; applications need no additional submission manager.

An optional external probe stays separate so capture and idle steps can
reuse the same conditional region. Combined prefixes and suffixes report
the region's path with unknown individual task counts. Control caches
still contribute to persistent bytes.

This currently requires the conditional-Graph route and ordinary kernel
dispatches. Native provider commands, indirect/bounded dispatch, nested control,
and explicitly fused or parallel segments retain their existing execution
boundaries. `run()` and `submit(..., telemetry=...)` retain control-observation
boundaries; telemetry timings therefore describe that instrumented path, not
the single-root path. Failed region preparation falls back before user work is
launched; an execution failure does not rerun the step.

`ticket = graph.submit(bindings)` returns a completion ticket for that
invocation. `ticket.done()` queries completion; `ticket.wait()` waits for it.
CPU work may already be complete, and short GPU work can finish before return.

Keep application resources valid until completion. Dropping a ticket is not a
cancellation or permission to overwrite its buffers. A completion or observation
failure must be surfaced; do not rerun side-effecting work through a fallback.

Choose `graph.submit(bindings, wait_mode="blocking")` at submission, then use
the existing `ticket.wait()`. CUDA uses an untimed blocking event so the waiting
thread can sleep. `wait_mode="default"` preserves the original busy wait.
Blocking waits save CPU time but can increase wake latency; measure short work
and end-to-end throughput separately. Vulkan uses its existing fence wait in
both modes; CPU submissions are normally already complete. Explicit blocking
mode on other backends is rejected before submission.

The mode is fixed when the ticket is created, not when `wait()` is called.
No replacement event is recorded and unrelated later stream work is not added
to the wait. CUDA event caches keep the two modes separate under the existing
combined cache limit. `done()` remains a nonblocking query. Backend waiting
does not hold the completion state lock; first-error, reset and resource-release
contracts are unchanged.

Use the read-only startup contract to identify capabilities instead of inferring
them from the `0.7.0` version or source hash:

```python
features = ti.validate_runtime_contract()["features"]  # also safe before ti.init()
can_block = (
    features.get("completion_wait_concurrent") is True
    and features.get("completion_blocking_wait") is True
)
# Select wait_mode="blocking" if can_block; otherwise retain application polling.
```

| Feature | Declared scope |
| --- | --- |
| `display_shared_image_reuse` | Built with CUDA, Vulkan and GGUI; repeated display prefers a renderable already holding the same shared image, avoiding replacement/destruction caused by that selection. Acquire/release semaphore ownership is preserved. |
| `completion_wait_concurrent` | Backend completion waiting does not hold the completion state lock; same-ticket queries and other submissions can proceed. Does not declare multiple streams or concurrent device execution. |
| `completion_blocking_wait` | The paired shim/runtime supports the CPU/CUDA/Vulkan `Graph.submit(wait_mode="blocking")` contract above. |

These native build facts do not create a Program, GPU context or window, prove
device availability, or qualify cross-platform performance. Existing ABI and
compiler compatibility checks still apply; use paired packages. A missing key
means unknown, even if an older build contains a particular fix, and calls for
the conservative application path.

For related asynchronous producers, optionally share a `SubmissionPacer`:

```python
pacer = ti.graph.SubmissionPacer(2, max_in_flight_per_lane=1, max_queued=8)
first = graph_a.submit(bindings_a, pacer=pacer, lane="simulation")
second = graph_b.submit(bindings_b, pacer=pacer, lane="render")
first.wait()
second.wait()
```

Pacing bounds admitted invocations and queued callers; it does not guarantee
independent GPU streams, parallel execution, priorities or memory limits.
It affects only calls using that pacer. Start with a small queue and increase
it only when useful overlap offsets retained memory and latency.

## Keeping headed submission independent of completion

For CUDA operations submitted on the same Forge runtime stream, enqueue
`simulation(n) -> snapshot(n) -> render(n) -> pack(n)` in dependency order.
Host completion between those stages is unnecessary if their storage stays
alive and no other producer can overwrite it. Serialize each short submission
sequence with any other host producers that could change this order; never
hold that admission gate while waiting for a ticket. This does not establish
dependencies for external streams or another Program.

Use a bounded snapshot ring and enough workspace lanes for simultaneous Graph
invocations. A submitted snapshot may be leased to an ordered device consumer
before its CPU-visible publication is committed. Keep those two states distinct:
only a completed simulation ticket may advance the completed physics clock.
Retire a snapshot lease after its render ticket completes, and a framebuffer
after the pack read completes. `Canvas.submit_frame(frame, track_source=True)`
records `frame.source_completion` for the latter. CUDA/Vulkan shared-image
ownership continues through the external semaphores and display completion;
the application must not release that storage when the pack ticket alone ends.
On close/reset/fault, stop admission and drain or invalidate users before
releasing their owners.

`acquire_frame()` may return `None`, and `Window.show()` may return `False` when
the display cannot accept a frame. Keep simulation admission independent of
such display pressure, preserve the previous image, and bound pending render
work. Do not wait inside the simulation submission lock for a display fence.
With Vulkan, `vsync=False` prefers IMMEDIATE presentation where supported;
this permits tearing. Otherwise MAILBOX/latest-ready/FIFO remain fallbacks.
Compositor and monitor scheduling still apply.

`vsync=True` prefers MAILBOX when supported. The display updates at vertical
blank, but a newer submission can replace a pending image, so a loop or submission
rate above monitor refresh does not establish a vsync failure. See the
[Vulkan present-mode specification](https://docs.vulkan.org/refpages/latest/refpages/source/VkPresentModeKHR.html).
Count submissions only when `window.show()` returns `True`, or read
`window.get_display_stats()["window_submitted_frames"]`; neither measures monitor
scanout. In current source the title FPS also counts window submissions, excluding
event-only, dropped and minimized iterations. Set `fps_limit=60` to pace visible
frame presentations. This does not throttle iterations that submit no frame or
simulation steps. Distinguish these counters before tracing actual display events;
a high loop rate alone does not warrant disabling display adapters.

Measure successful **new** presents and completed physics steps alongside
host submission time and service p95. A render service interval includes prior
device work on an ordered stream; it is not all host blocking. Replacing a busy
wait with a blocking wait saves CPU but does not remove device queue latency.
Moving waits out of a path is useful only if it improves useful work or latency
without creating an unbounded queue, stale snapshots, or more dropped renders.

## Close, reset and failure recovery

- Close Graph/materialization owners when finished. `Graph.close()` is
  idempotent; caller-owned inputs are not transferred to the Graph.
- For recipe execution, keep the materialized handle alive for all uses of
  its executor and close the handle/context afterward.
- Runtime reset invalidates execution plans, bindings and prepared resources;
  reconstruct them in the new runtime.
- A pre-submission unsupported optimized route may use a documented ordinary
  path. An explicitly selected recipe must preserve its execution contract.
- Once side-effecting work has been submitted, an error is not an instruction
  to run it again ordinarily.
- For context-fatal CUDA errors or Vulkan device loss, stop producers and
  retire the runtime. Reset does not guarantee device recovery; restart the
  process if necessary.

## Diagnostics

`graph.execution_stats()` returns a passive snapshot of execution and resources.
Use the public report, not underscored caches.

| Question | What to inspect |
| --- | --- |
| Did the graph replay? | Per-segment path, replay eligibility and fallback classification |
| Why ordinary or native-ordered work? | Segment boundaries and reasons, not only the aggregate label |
| Were counters collected? | `counters_complete`; uncollected zero values do not prove zero activity |
| What was retained? | Graph memory and deduplicated provider-memory reports |
| Where did time go? | Explicit ticket telemetry or a profiler, not an ordinary status query |
| How did control terminate? | Control-flow/terminal observation under the declared control contract |

Use `graph.submit(..., telemetry="summary")` or `"timestamps"` when that
invocation needs measurement. Reporting does not implicitly enable telemetry.
Kernel `task_manifest()`, Graph task manifests and dispatch labels help
correlate compiled work; they are not launch-parameter search APIs.

For cached Vulkan work that a profiler cannot fully attribute, inspect the
ticket's explicit GPU timestamps:

```python
report = graph.submit(bindings, telemetry="timestamps").telemetry()
for stage in report.pipeline.stages:
    print(stage.path_id, stage.name, stage.gpu_timestamp_scope, stage.gpu_duration_ns)
```

`execution_stage` measures a compiled Graph or a native stage. Prepared Vulkan
frames also expose their source-stage boundaries inside coalesced secondary,
graphics-queue and fork/join command buffers, without splitting their submissions.
Timed submissions lazily cache instrumented command variants for the observed
in-flight concurrency. Each variant has independent queries, and becomes reusable
only after its ticket freezes the results. Warm this diagnostic path separately:
first use can prepare argument images and commands, and the cached variants use
additional memory. They close with the binding/Graph; driver query-pool bytes
remain unknown. Ordinary commands and their physical identity are unchanged.

A stage containing several kernels or passes is **not** a per-kernel/pass
breakdown. Older shims or unsupported queue timestamp capabilities leave
unavailable durations as `None`, not zero. Spans can include dependency waits and
GPU idle time, not just shader execution; overlapping fork branches must not be
summed as whole-frame time. Timestamp instrumentation is reported as
`gpu_measurement_path_changed=True`; compare uninstrumented full-frame costs
separately. Queries belong to the submission ticket and are read after completion,
without a host wait between passes. Ordinary execution and `summary` mode do not
record these timestamps.

To correlate a stage with compiled work, inspect its existing task mapping:

```python
for stage in report.pipeline.stages:
    print(stage.path_id, stage.gpu_queue_or_stream_id, stage.task_mapping_status)
    for task in stage.tasks:
        print(task.dispatch_index, task.kernel_name, task.task_name, task.task_id)
```

These fields describe compiled membership, not a new per-task clock. Native
stages instead expose `native_actions`; missing mappings remain unavailable.
Adding dispatch labels can inhibit composition, so label a diagnostic variant
only when that trade-off is acceptable. Start the profiler before recording and
include warm-up in the capture to retain command-buffer creation context. For
CUDA Graph kernel detail use `--cuda-graph-trace=node`; for Vulkan inspect both
the API and GPU workload tracks. Profiler coverage depends on its version and
capture mode; absence of an event is not zero GPU work. See the
[Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/).
Keep warm, uninstrumented full-window timing as the performance comparison.

## Performance and memory trade-offs

Separate preparation, first execution and repeated execution. Measure the
complete useful step/frame, including required completion and publication.
Keep equivalent input state, tolerances and synchronization on both sides.
CUDA event spans can include idle gaps; host wall time is not device time.

For small gains, repeat measurements and alternate baseline/candidate order.
Use Nsight Systems to inspect launch/copy/wait boundaries and Nsight Compute
when kernel behavior needs explanation. Profiling is opt-in and can alter timing.

Distinguish these quantities:

- caller-owned arrays;
- Graph/plan requested persistent and temporary bytes;
- memory retained by multiple bindings or workspace lanes;
- allocator reservation/high-water state;
- opaque driver/vendor memory and measured process/device peaks.

Unknown memory is not zero. Do not add provider bytes already counted by an
owner twice. `memory.deferred_host_argument_bytes` is retained CPU upload
storage, not VRAM or cumulative transfer volume; older reports may mark it
unavailable. Requested Graph bytes alone are not a device peak.

## Offline modified-CompileIQ Graph recipe search

`builder.freeze()` creates the semantic definition. Use
`definition.search_recipes(...).run(evaluator)` to evaluate complete physical
alternatives. Ordinary `definition.compile()` explicitly uses the baseline;
search does not install a global selector or change runtime defaults.

Candidates depend on semantics, backend and provider set. Examples include map
fusion, memory staging, offload phases, traversal, scheduling, workspace and
structured control. An available provider need not produce a candidate for every
Graph. Hardware regions can require explicit providers and prepared operations.

For installation, an executable example, JSON/Markdown reports, checkpoint
resume and cross-process selection restoration, use
[Complete Graph recipe integration](graph_recipe_integration.en.md).
No raw block, workgroup, PTXAS or library-route axis is exposed to CompileIQ.

## Numerical and automatic-differentiation contract

Graph execution preserves the declared semantics, but different legal physical
recipes can change floating-point reduction order within the stated numerical
contract. The application owns its reference and tolerances; do not assume
bitwise equality or one universal f32/f64 tolerance.

Automatic Tape/FwdMode recording through `Graph.run()` is unsupported and
rejected. An explicitly dispatched `kernel.grad` Graph may run outside an
automatic AD context. Do not infer native-node gradients from primal execution.

## Native and AOT boundary

`GraphBuilder.append_native()` accepts supported Forge-produced actions, not
arbitrary Python callbacks or a universal native ABI. Root ordering does not
mean backend capture.

`ti.aot.Module.add_graph()` supports the documented ordinary kernel CGraph
subset. Complete recipe selection artifacts are not AOT binaries. JIT-only
native/control/fusion behavior must not be assumed serializable.

See [API reference](forge_api_reference.en.md),
[dense Field Graph](dense_field_graph.en.md),
[native algorithms](native_algorithms.en.md) and
[hardware providers](external_hardware_providers.en.md) for operation-specific limits.
