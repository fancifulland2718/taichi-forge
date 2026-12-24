# Graph Compatibility and Migration Guide

For the `0.6.3` complete-recipe workflow, see the
[integration and external provider guide](graph_recipe_integration.en.md).
Explicit offline freeze/search/resolve does not change ordinary compile/run or runtime auto.

> The base Graph modernization and native replay model shipped in `0.4.1`.
> Dense Field Graph, replay lifetime hardening, diagnostics, and stricter
> concurrency/AD contracts are `0.5.0` work. See
> [release notes](release_notes.en.md).
> Version `0.6.0` adds structured control, asynchronous tickets and pacing,
> runtime dense-storage binding, recordable operator actions, and Vulkan
> device-written indirect dispatch.

This document describes the public behavior and compatibility boundary of Forge
graph support relative to vanilla Taichi 1.7.4. Backend architecture,
performance, memory policy, and diagnostics are maintained separately in
[Graph runtime and optimization](graph_runtime_optimization.en.md).

For exact signatures of Forge-only graph and native replay APIs, see
[Forge API reference](forge_api_reference.en.md).

## Public compatibility

Forge keeps the familiar graph-builder surface:

- `ti.graph.GraphBuilder`
- `GraphBuilder.dispatch(kernel, *args, template_args=None, label=None)`
- `GraphBuilder.create_sequential()`
- `GraphBuilder.append(sequential)`
- `GraphBuilder.compile()`
- `Graph.run(args)`
- `ti.graph.Arg(...)`

Ordinary kernel graphs continue to use the public CGraph model. AOT graph
serialization for ordinary kernel-dispatch graphs remains compatible with the
existing public model.

## What Forge adds

Forge keeps the graph-builder model and adds explicit Forge extensions plus
backend-owned execution planning for structured control, asynchronous
submission, device-driven dispatch, and DSL-defined native replay.

The user-visible additions are:

- `GraphBuilder.dispatch()` and `Sequential.dispatch()` can use the
  keyword-only `template_args=` parameter to bind a data-oriented `self`, a
  Field, or another definition-time argument;
- optional per-dispatch `label=` values and the thread-local
  `ti.profiler.dispatch_label()` scope correlate stable task identities with
  profiler/NVTX events;
- read-only `kernel.task_manifest()` and one-segment JIT
  `Graph.task_manifest()` reports expose requested/selected/actual geometry
  without adding launch control;
- runtime argument handling for scalar, matrix, ndarray, texture, and RW
  texture paths;
- runtime-storage binding for compatible dense Fields, `DenseNdarrayView`, and
  managed external storage;
- `GraphBuilder.while_loop()`, `if_then_else()`, `switch()`, and structured
  `Sequential` composition to depth two;
- Vulkan device-written single-task execution through
  `GraphBuilder.dispatch_indirect()` / `Sequential.dispatch_indirect()`; CPU
  and CUDA currently fail explicitly;
- `Graph.submit()`, `SubmissionTicket`, opt-in region telemetry, and shared
  `SubmissionPacer` admission control;
- stable ordinary-dispatch fallback when an optimized replay path is not
  supported;
- public `Graph.execution_stats()` execution/fallback/resource reports;
- stop-position and branch reports through `Graph.control_flow_stats()` and
  `Graph.run(trace=True)`;
- explicit `kernel.grad` dispatch for manually managed gradient Graphs outside
  automatic-AD contexts;
- internal native replay for Forge-defined primitive sequences produced by the
  algorithm layer;
- `GraphBuilder.append_native(node, prewarm=False)` for Forge DSL-defined
  nodes such as `PrimitiveSequence`, `DeviceCheckResult`, and
  `DeviceMetricResult`;
- qualified recordable provider actions such as `LinearOperator.graph_action()`
  in a Graph root or structured body, with adjacent ordinary CGraphs eligible
  for same-backend region fusion.

## Definition and lifetime contracts

- `GraphBuilder.compile()` freezes the current dispatch and sequential
  definition. Later builder changes do not change an already compiled graph or
  its lazy AOT result.
- `Graph.run(args)` requires argument keys to exactly match the declared
  runtime arguments. Missing and unexpected keys raise `TaichiRuntimeError`
  before submission.
- One call on one `Graph` is a complete host invocation. Independent graphs
  remain independently submitable; this protection does not wait for GPU
  completion or add a default `ti.sync()`.
- `ti.reset()` invalidates graphs from the old runtime. Rebuild the builder
  and graph after reset.
- Closed-over or `template_args` dense Fields are definition-time bindings.
  Their contents may change, but replacing identity/layout or destroying their
  generation-qualified SNodeTree requires rebuilding the Graph. Use an
  `ArgKind.NDARRAY` runtime slot to replace compatible dense Fields between
  runs. Numeric tree-id reuse does not revive a static binding.
- Same-structure runtime resources may use backend replay; structural changes
  may recapture or fall back. Both paths preserve binding and execution
  semantics.
- Runtime graph safety does not replace an application-level snapshot, slot,
  or producer-consumer protocol for shared simulation and rendering data.
- New engine code should bind a `self`, Field, or another `ti.template()`
  argument through `template_args=`; the Field still does not enter each run's
  dictionary.
- `Graph.run()` is primal-only. Active `ti.ad.Tape()` and
  `ti.ad.FwdMode()` are rejected before submission instead of silently losing
  gradient/dual recording. An explicit `kernel.grad` Graph may be run manually
  outside those contexts.

The implementation details behind CUDA resource leases and dynamic patching,
Vulkan identity and deferred retirement, fixed replay capacity, failure
recovery, and `Graph.execution_stats()` are documented in
[Graph runtime and optimization](graph_runtime_optimization.en.md).
Dense Field users should also read
[Dense Field Graph](dense_field_graph.en.md) for the static-binding contract.

## Strict runtime-key migration

Definition-time template bindings must be removed from the runtime dictionary.
Code that kept passing them may have appeared to work with a permissive legacy
adapter, but Forge now rejects the extra key:

```python
builder.dispatch(
    solver.step,
    template_args={"self": solver, "state": solver.state},
)
graph = builder.compile()

graph.run({"state": solver.state})  # wrong: unexpected runtime argument
graph.run({})                       # correct for this zero-runtime-arg graph
```

Keep only declared `ti.graph.Arg` names in `Graph.run()`. This catches stale
engine adapters and misspelled parameters before backend submission.

## Heterogeneous multi-environment layout

Do not create one Graph per homogeneous environment. Use one block/Graph per
stable solver-layout-shape-feature signature and store homogeneous environments
on a leading Field axis. Separate heterogeneous blocks keep independent
writable Fields and submit independently. Simulation/render overlap still
requires slot/epoch-owned snapshot Fields; Graph does not add data-hazard
tracking.

## Deploying a Graph with observations

Keep `builder.observe(step, total, vertical, name="probe")` at the last point
where the values are available, before destructive cleanup. Include an explicit
step number to identify delayed results. Compile the Graph once in the producer.

```python
# Producer
module.add_observed_graph("step", graph)
module.archive("solver.tcm")

# Independent consumer, with public arrays allocated on runtime
from taichi_forge_runtime.aot import WorkspaceLease

loaded = runtime.load_module("solver.tcm")
with loaded.prepare_observed_graph("step", arguments, capacity=3) as step:
    step.request_observation()
    with step.submit(observations="requested") as ticket:
        ticket.wait()
        if isinstance(ticket, WorkspaceLease):
            values = step.read(ticket)
            print(values["probe.step"], values["probe.vertical"])
```

- The ordinary plans `step` and `step.observed` share kernel entries. Reserve
  both names and deploy the complete module. Only the capture plan adds result
  arrays. Keep persistent state in the same public bindings for both paths.
- `submit()` runs one step and returns a completion ticket. With
  `observations=True` it returns an exact lease or raises `WorkspaceBusyError`
  before submission. With `"requested"`, multiple requests coalesce. A full
  pool runs the payload and leaves the request armed. A request is consumed
  only by a successful requested capture.
- Wait or poll completion independently of consumption. Keep the lease until
  done reading. `read` returns a host copy keyed by `observation.argument`.
  Same-type values in each observation share storage. Release after use or
  discard an unwanted lease. Discarded slots still require completion before reuse.
- You can queue more steps before calling `step.read(lease)`. It waits for
  that capture. With private host-visible outputs, reading a completed result
  leaves later work pending. Wait for that work separately before using its
  results. The standalone runtime uses host-readable storage on Vulkan and
  pinned host storage on matching ordinary CUDA primary contexts with unified
  addressing. Budget for driver allocation overhead per group in each slot.
- Use `read` directly to preserve private ownership. Accessing `lease.arrays`
  permits other writers, so that slot uses ordered transfers even on reuse.
  Borrowed runtimes and unsupported storage paths also use ordered transfers,
  which can wait for later submissions. Completion and mapping failures propagate.
- Tested on CUDA and Vulkan with scalar ndarray observations, flat scalar
  and ndarray kernels and selected single-level native while regions. Private
  scalars must be fully overwritten before any use on each replay. A current
  reader, including a loop condition, keeps its producer even without a sample.
  Unsupported graphs and output name collisions fail at export. Existing
  `add_execution_plan` and `add_graph` retain their original contracts.

See the [MPM comparison](../../benchmarks/graph_observed_aot_bench.py) and
[frontier traversal](../../benchmarks/graph_frontier_aot_bench.py). Compare
complete steps including transfers and cold preparation. Each slot prepares
its own resources. A short masked traversal may still favor static unrolling.
With the same MPM export, run the [delayed read benchmark](../../benchmarks/graph_observation_tail_bench.py)
using `python -I benchmarks/graph_observation_tail_bench.py cuda <directory> --independent`.
Use `--defer` to omit the initial wait or `--expose` to exercise ordered reads.
Compare pending counts before and after the read and include the final wait
when measuring throughput.

### Comparing CUDA loops in an observed AOT graph

When the loop already permits `masked_execution=True`, keep the default
chunk size and `lowering_mode="auto"`. Use `add_observed_graph` and
`prepare_observed_graph` as above. No training run or second graph is needed.
The ordinary payload and capture remain usable on their own.

The same export accepts an ordered `Sequential` containing the loop. Keep
the observation on the parent, for example between a solve and a kernel
that publishes the result or clears temporary data. The planner visits
sequence children in order. It treats each control region as a reader of
all its inputs, including on zero-trip steps. A private scalar probe may
be skipped only with matching dispatches, proven writes and no remaining
reader. A current reader keeps the computation even with sampling off.

For one eligible CUDA loop (1–16 iterations, up to 64 condition and body
dispatches across the budget), the exporter can include a private payload
plan with gated copies of the body and tail condition kernels. The runtime
prepares one extra payload frame. For pools of up to four slots it also
records the capture with those entries once per slot. Both writers use the
same output arrays, lease generation and release rules. The extra argument
and scratch bytes count toward the pool totals. Larger pools keep the
original capture schedule. Failure to prepare an alternate due to missing
support or memory leaves its original route available. Submission errors
propagate without replay. Fixed recipes, selected device range dispatches,
borrowed runtimes and Vulkan keep their existing control routes.

Keep normal batch waits. The [shared policy](graph_runtime_optimization.en.md)
compares submission through completion for matching batches of 4–128 steps,
including capture positions. With both capture routes prepared, standalone
AOT also groups matching 1–3 step batches that capture every step until
they cover at least 16 steps per measurement. Each invocation runs once.
Waiting on an older ticket does not close the current batch. Consumer work
between waits is excluded. Include readback and preparation when evaluating
total cost. A masked graph schedules tasks even after early exit. Short jobs
may finish sooner with the default `masked_execution=False`.

To compare, export the frontier benchmark with and without `--compare`
to separate directories. Consume each with `--schedule mixed --batches 120`.
Repeat with `--reverse` to prepare the hand control first. Use `--schedule shift`
for long, empty and mixed phases on the same binding. The `masked` benchmark
case is hand unrolling with guarded kernels. The automatic alternative gates
the full physical loop, preserving condition effects and its terminal predicate.

Use `--batch-size 1 --period 1 --batches 1920` for immediate consumption.
Export with `--workload solve --side 256` for a projected red-black solve
with visible condition counts. Its three cases use the same loads and
snapshot cadence. Consume with `--only auto`, `--only conditional` or
`--only hand` in separate processes for isolated preparation times.
For a known CUDA target, compare default bitcode with `--artifact cuda-cubin
--sm 120` (replace 120 with the deployment capability). This requires
ptxas and moves work to export. The binary has no implicit PTX fallback.

### Combining the serial end of an iteration with its check

Use the same observed Graph API. When a single condition kernel uses scalar
i32 arrays and the last body kernel ends in a serial task, the exporter can
combine the ordered pair in the private gated CUDA candidate. An initial
parallel range stays separate. The first check runs outside the loop.
Each executed iteration updates the state before checking once, including
the last iteration at the budget. Inactive iterations leave the check
counter untouched but still incur scheduling and gating costs.

The combined kernel must remove one compiled task and preserve the earlier
task types. The pair takes ordinary public arrays. Distinct symbols need
distinct owned storage at prepare time. Aliases, imports and uncertain
separation retain the original conditional path. Explicit compile overrides,
task policies, multiple condition kernels, labels and unknown effects retain
separate dispatches. Hand schedules, fixed choices and the two public plans
are unchanged. Older consumers can ignore the private candidate.

For CUDA binaries and PTX the benchmark reports gated task entries and code
bytes. Entries can be shared, so these counts do not measure driver submissions.
The number of prepared frames and snapshot slots is unchanged. Include their
preparation cost when comparing short runs.

## Native graph boundary

Native graph support is intentionally narrow:

- Supported: native nodes produced by Forge's own DSL/native algorithm layer.
- Not supported: arbitrary user native callbacks inside graph.
- Not supported: AOT serialization for graphs containing Forge native nodes;
  `ti.aot.Module.add_graph()` accepts ordinary kernel CGraphs only.
- Same-backend ordinary CGraphs and recordable providers may fuse. Every node
  must match the active runtime/backend; this does not provide cross-device
  execution.
- Numeric-check result nodes replay only device-side native work. Result reads
  remain explicit through `to_int()`, `to_bool()`, `ok()`, or
  `to_float()`.

This keeps resource ownership and backend lifetime rules explicit.

## Suitable workloads

Graph is most useful when dispatch topology is stable and replayed many times:

- fixed-shape simulation substeps;
- repeated native primitive chains;
- rendering or staging chains with stable resource structure;
- AOT deployments that need a named graph entry point.

Graph is less useful when Python changes dispatch topology every frame, shapes
or resource structure change frequently, or one large kernel dominates launch
overhead.

## Difference from vanilla

Vanilla Taichi 1.7.4 primarily records ordinary kernel dispatches. Forge keeps
that model, then adds backend planning and native primitive replay under the
same public entry point. Unsupported optimized paths fall back instead of
changing graph semantics.
# Private storage in repeated regions

Use `builder.create_sequential(private_scope=True)` when a reusable recorder
declares private ndarrays with local names. Each such region receives distinct,
deterministic names within its parent recording, so repeated or nested recordings
can both declare `region.private_ndarray("scratch", ti.i32, ())` without sharing
storage. Pass the returned symbol when a descendant deliberately uses an outer
resource. Children inherit the scope unless they request their own.

The default remains `private_scope=False`. This option changes private naming;
it does not change control lowering, ordering, allocation lifetime, or device
admission. Create composed regions from the same builder; independently recorded
graphs still need their existing composition and binding contracts.
