# Execution diagnostics and timing

[中文](execution_diagnostics.zh.md) · [Validation and overhead](execution_diagnostics_validation.md) · [Vulkan](vulkan_diagnostics.md) · [Graph execution](graph_runtime_optimization.en.md)

Measure application wall time with instrumentation off first. Use short, separate windows to answer specific questions. CPU timing, CUDA driver events and Vulkan queue timestamps work without a vendor profiler.

| Question | Instrument | Interpretation |
|---|---|---|
| Where did first use stall? | `with ti.compile_profile() as p`, then `p.records()`, `p.dump_python_csv("frontend.csv")` or `p.dump_chrome_trace("compile.json")` | Export immediately. Nested frontend, IR, code generation and pipeline work can overlap. Runtime preparation includes cache lookup and loading |
| What did the host do? | `ti.runtime.trace` and differences between `ti.runtime.stats()` snapshots | Host scopes, submission and fallback counts, synchronization and wait time, memory ownership and logical transfer bytes. Unavailable counters can be null. Payload bytes alone cannot establish bus time |
| Which tasks cost most? | `ti.profiler.kernel_profiler_summary()` | CPU task wall time, CUDA events on the launch stream or Vulkan queue timestamp intervals |
| Is the CPU scheduler busy? | `ti.profiler.set_cpu_scheduler_telemetry(True, reset=True)` and `ti.profiler.query_cpu_scheduler_telemetry()` | Enabling adds per-job clock reads and worker accounting. Disable with `False` after the window |
| How long did a Graph or asynchronous batch take? | Graph telemetry or completion timing | Read the scope, status and ticket identity. A wait can overlap the device work it observes |

## Reproduce a call

Choose an available backend explicitly. To sample, set `TI_KERNEL_PROFILER_SAMPLE_EVERY=16` before starting the process. The default is 1.

```python
import json
from pathlib import Path
import taichi_forge as ti

ti.init(arch=ti.vulkan, enable_fallback=False, kernel_profiler=True)
x = ti.ndarray(ti.i32, shape=4096)
x.fill(0)

@ti.kernel
def advance(a: ti.types.ndarray(ti.i32, ndim=1)):
    for i in a:
        a[i] += 1

advance(x)
ti.sync()
tasks = advance.task_manifest(x)
ti.profiler.clear_kernel_profiler_info()
with ti.runtime.trace("run.json", max_threads=2, events_per_thread=4096) as capture:
    with ti.profiler.dispatch_label("phase=advance"):
        for _ in range(128):
            advance(x)
    ti.sync()
print(capture.summary.dropped_events)
report = ti.runtime.diagnostic_report(tasks=tasks, collect_profiler=True)
print(report["profiler"]["coverage"])
Path("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
```

The example explicitly waits at the batch boundary. Tracing by itself does not synchronize the device. Load `run.json` in Perfetto. Check `programDomain`, `session` and `droppedEvents`. Host steady-clock timestamps and durations use microseconds in Chrome Trace JSON. An `X` denotes a measured scope and an `i` denotes an instant. Bounded per-thread slots are allocated on activation. Disabled tracing skips tag computation and trace clocks. Time export separately.

- `runtime.kernel.submit` includes host checks and any waits inside the submission. Match `specializationTag` to `specialization_tag` and `labelTag` to `ti.runtime.trace_tag("phase=advance")`. The 32-bit hashes can collide and may be guessable.
- `kernel.task_manifest(*args)` may compile a specialization without launching it. Use full `task_id`, `logical_task_id`, task ordinal and type locally to check offload identity. `graph.task_manifest()` adds static dispatch indices and labels. Multiple nodes can reuse the same specialization. Dispatch labels remain JIT-only. No additional source maps, labels or cache keys are stored in AOT packages.
- `runtime.graph.run` covers the ordinary and cached JIT entry points. `staticDispatches` counts static dispatches. Logical and backend submission markers can occur inside a run. `runtime.native.submit` covers tracked native methods. External callbacks can have just an entry marker, with no timing of provider internals. Ndarray creation and retirement events describe host lifetime operations. Actual reclamation may occur later.
- `runtime.completion.record` traces recording a completion. Interpret its sequence within the owning Program. Neither a sequence allocation nor an enqueue establishes completion. Some paths expose counters or markers only. Device intervals have no calibrated position on this host trace.

## Checking replay on an unfamiliar Vulkan device

Use the first command for routine host timings and route counters. For first use on a device,
run the second command with a new directory. It explicitly starts six fresh processes.

```text
python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --calls 128 --rounds 7
python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --compare-dir vk-first
```

Check the device, driver, file digests and `replay_comparison` in `comparison.json`.
Program domains and sequences are local to each process. A runs the graph. B submits
without telemetry, C with summary and D with timestamps. E_sample and E_full use
run with task timing. Valid bits and period come from E_full on the matched adapter.
Each case retains raw counters. B/C/D also retain individual tickets.

1. Compare A with B before checking C and D. Stop comparing native replay costs if
   device identity is uncertain, the baseline is unqualified or fallback or saturation
   occurs. Captures include recording cost. If `replay_slot_saturation_fallbacks` is
   nonzero, repeat **all cases** at `--calls 8 --rounds 7` in another directory.
   Conclusions apply only to that cadence.
2. Require `instrumented_exact`, `whole_ticket`, `gpu_timestamp_exact=true` and a
   nonnegative `gpu_duration_ns` for a ticket interval. `median_gpu_ns` requires every
   ticket to qualify. Each interval must fit within one timestamp wrap period.
   `gpu_measurement_path_changed=true` identifies instrumented execution even if replay survives.
3. `run_us` includes the block sync. `collect_us` covers reading and releasing tickets.
   Both are amortized per call. Preparation, execution and collection counters are separate.
   `ticket.telemetry()` calls wait, which may return immediately. Subtracting GPU time
   from host time cannot establish queue delay. When device evidence is missing use
   the host results and reported reasons. See [validation](execution_diagnostics_validation.md).

## Interpret partial coverage

Sampling rotates the selected position within successive blocks of N eligible backend tasks or CUDA replays. The first interval is selected. An incomplete final block may contribute no samples. Clear resets sampling. The default history limit is 131072 records, with a maximum of 1048576 via `TI_KERNEL_PROFILER_MAX_RECORDS`. Query and clear periodically to avoid exhausting the budget. `periodic_sampling` marks partial data. Sample sums remain unscaled.

Clearing after every A, B pair at stride 2 always selects A. Warm up, clear once, then run multiple periods in one continuous window. Repeating the same short window does not give independent samples.

`kernel_profiler_summary(include_names=True)` groups by exact record name and reports count, minimum, mean, maximum and sum in milliseconds. Names are hidden by default. `sum_ms` adds recorded intervals, which can overlap on different streams. Trace-mode printing lists durations in record order. The legacy `query_kernel_profiler_info` performs a regex prefix match and can add extrema from equal-count tasks. These extrema cannot establish invocation extrema. Inspect `coverage.complete`, `total_time_complete` and `reasons` before interpreting totals. Missing timestamps do not imply zero cost.

`include_records=True` adds `kind` and `duration_ms` per interval in collection order. Names still require consent. `duration_domain` identifies the clock source. Check `replay_path` and compare `ti.runtime.stats().graph` deltas for the same input. `coverage.sampling_opportunities` counts entries into the sampler since clear, including attempts subsequently rejected by the driver. It has no fixed ratio to DSL calls or Graph nodes. An unavailable count is `None`. `recorded_intervals` counts the intervals obtained. With no records `sum_ms` is `None`. A measured zero remains 0. Inspect `window_state` for empty, unsupported, unobserved and failed windows. Direct collection errors propagate.

| Example | recorded_tasks | recorded_graphs | sampling_opportunities | complete | total_time_complete |
|---|---:|---:|---:|---|---|
| Full CUDA native replay | 0 | 128 | 128 | false | true |
| Radeon Vulkan tasks sampled at 1/16 | 32 | 0 | 512 | false | false |

The first case has no node detail. The second changed the replay path. Both used the same four-dispatch Graph. See [validation](execution_diagnostics_validation.md).

Query, printing and clearing may wait or copy history. CUDA waits on a tail event per recorded stream at collection and retains up to 4096 idle pairs after successful reads. Vulkan uses up to 64 disjoint pairs per pool within one recording and batches reads after fence completion. A profiler query asks for a Program drain only with unpublished samples. Elapsed ticks use modular subtraction over queue-valid bits and the device timestamp period. Intervals must be shorter than one wrap period. Multiple wraps cannot be recovered. The sampled event mode excludes CUPTI.

CUDA native replay is one `__cuda_graph_replay__` record. Some Vulkan replay paths change with task profiling enabled. For ticket timing run separately with `kernel_profiler=False`. Inspect `gpu_timestamp_status`, `gpu_timestamp_scope`, `gpu_duration_ns` and `gpu_measurement_path_changed` from `graph.submit(args, telemetry="timestamps").telemetry()`. Summary telemetry omits device timestamps. On supported execution domains opt into `gpu_timing=True` and submit selected work with `sample_gpu=True`. Read `ticket.gpu_timing` by owner and sequence and use durations only when ready. Never add ticket durations to constituent task sums. Native operations and external providers lack a general per-task coverage guarantee.

## Triage and sharing

Explicitly check a boundary with `ti.algorithms.all_finite(velocity).assert_ok("velocity")` or `ti.algorithms.index_bounds_check(indices, lower=0, upper=n).assert_ok("neighbors")`. Each assertion reads one result before workspace reuse and reports a count with available contract details. It does not identify the first offending element. DSL assertions, `debug=True` and `check_out_of_bound` depend on backend support and can change timing substantially. For Vulkan pipeline issues see `ti.tools.vulkan_runtime_diagnostics()`, `TI_VULKAN_VALIDATE_SPIRV=1` and the separate, sensitive `ti.tools.export_vulkan_kernel(advance, x, directory="shader")` export.

Passing `ticket=ticket` reads only the JIT ticket's `program_domain` and `sequence`. Check `same_program` after reset. A static manifest, shared domain or recent sequence cannot establish the faulting instruction. Explicit collection can be the first point of failure. The report then refreshes the fault, explains skipped queries in `unavailable_reasons`, and keeps the primary exception separate from the collection error.

Inside `except Exception as exc`, before reset, call `ti.runtime.diagnostic_report(error=exc, tasks=tasks)`. Obtain manifests in advance or omit them on compilation failure. The default snapshot launches no work and skips profiler collection. Hashing the on-disk libraries may incur significant file I/O. Check file digests alongside build metadata because a cached build can carry an older revision.

The kernel definition and observation stage provide context for the original exception. `last_allocated_sequence` is an allocation watermark. A first fault can surface at a later wait, leaving the original device instruction unknown. After fatal faults check `unavailable` for skipped device queries. If Vulkan graphics retirement cannot be proven, the quarantined owner and allocator are retained for process lifetime. Actual device loss may require a process restart.

With only the runtime installed, call `rt.diagnostic_report(artifact="model.tcm", error=exc)` on an existing `taichi_forge_runtime.aot.Runtime`. The optional file contributes size and SHA-256. C consumers can use `ti_get_runtime_fault_snapshot_ext` and `ti_get_completion_gpu_timing_ext`. Raw C faults and `ti.runtime.fault_snapshot()` may contain application text. Shareable reports omit paths, task names, labels and raw messages by default. `include_sensitive=True` adds available names, IDs and messages. Review metadata, hashes, compile records and shader files before sharing.
