# 0.7.3 execution diagnostics validation

[Usage](execution_diagnostics.en.md) · [使用方法](execution_diagnostics.zh.md)

## What was measured

Windows x64, 2026-12-12. This is a local diagnostic workload with correctness checks. Use an idle, controlled host and freshly identified release binaries before drawing throughput or regression conclusions.

| Target | Evidence |
|---|---|
| AMD Ryzen 9 9950X | x64, 4 CPU workers for the microbenchmark |
| GeForce RTX 5090 | CUDA and Vulkan, NVIDIA 610.88. Vulkan compute timestamps have 64 valid bits, 1 ns per tick, subgroup size 32 |
| AMD Radeon(TM) Graphics | Vulkan, Windows driver 32.0.21045.16010. Compute timestamps have 64 valid bits, 10 ns per tick, subgroup size 64 |
| Build | CPython 3.14.3, LLVM 20.1.7, Release, incremental MSVC/Ninja build. Staged Python trees and matching runtime bitcode. No fallback in the microbenchmark |

Source changes start at `7f3002315`. The candidate code through `f12fb533b` ran with the following on-disk SHA-256 identities. The reference was the locally available pre-change binary pair. Both builds printed the cached revision `ac7a7809`. The reference has no independently confirmed clean-build source identity. This limits attribution of differences to a specific patch.

| Binary | Reference | Candidate |
|---|---|---|
| Runtime DLL | `f3e24f6e5009dc866c13a5cbcb56a8b363c0b7b9b9d2c819a8e4767d08d58ae3` | `f16823e065700edf123681a8ef6ea5b7117c74618b459ac8551076bf36c9feb4` |
| Python extension | `8f0c62111d05fa0ef0fa66ece57efb6422e25fbaea496fd8b581f2bfb13bf1e5` | `b2dab2ddcaf91ffef46a9bcb99546031fbf7069bd0b7294823992edcffa8dfab` |

## Cross-adapter Vulkan checks

Use a fresh process for each adapter and each implementation setting. Get the
target UUID independently, for example from the device section of
`vulkaninfo --summary` under the intended loader configuration. Supply that
UUID to the benchmark. The selector is a hint to the loader or Forge, and the
UUID is the check. Adapter order may change between processes.

```powershell
$env:TI_VISIBLE_DEVICE = "0"
$env:TI_VULKAN_EXPECTED_UUID = "<deviceUUID from the target's inventory row>"
python -m tests.python.vulkan.vulkan_primitive_probe
python -m tests.python.vulkan.vulkan_primitive_probe --operation chain
python -m tests.python.vulkan.vulkan_primitive_probe --operation chain --profile
python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --calls 128 --rounds 7
python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --calls 8 --rounds 7 --compare-dir vk-first
$env:TI_VULKAN_SCAN_ENABLE_SUBGROUP = "1"
python -m tests.python.vulkan.vulkan_primitive_probe --profile
$env:TI_VULKAN_SCAN_SMALL_SUBGROUP_MAX_N = "0"
$env:TI_VULKAN_SCAN_SUBGROUP_BLOCK_MIN_N = "256"
python -m tests.python.vulkan.vulkan_primitive_probe --operation scan --profile
```

Run from the checkout with matching frontend and native builds. Choose a new
comparison directory each time. For a compute-only sort control, set
`TI_VULKAN_SORT_ENABLE_RADIX8=0`, then separately add
`TI_VULKAN_SORT_ENABLE_SUBGROUP_RANK=0`. Run the probe with
`--operation sort --profile` each time. Set `TI_VULKAN_DIAGNOSTICS_DIR` to a
fresh directory for the actual pipeline manifests and SPIR-V. Profiling can
change command replay. Use the unprofiled invocation for ordinary execution.

* `device_identified` indicates a usable runtime UUID. The Graph comparison
  reports `same_adapter_verified` for agreement among child processes and
  `target_verified` for an independent match. An absent target leaves the
  latter unverified. Qualification requires the target. Benchmarks read
  `TI_VULKAN_EXPECTED_UUID` and do not use it to select the device.
* `ti.tools.vulkan_runtime_diagnostics()` includes the selected index, selection
  reason and UUID in `device`. Its `primitive_policy` (also available as
  `vulkan_primitive_policy` in the runtime report) describes a new native
  cache under current settings. Existing caches retain their original choices.
  Enabling a subgroup optimization allows it where eligible. Inspect the
  profiled task names for actual JIT dispatches and the manifests for pipeline
  creation. A creation event alone does not prove execution.
* The probe checks prepared and Graph sorts with guard elements, verifies the
  standalone runtime's own physical UUID through the Vulkan interop handle,
  and tests stable ordering and scan results on repeated inputs. For the
  floating-point prefix check only the end of the second subgroup changes.
* The chain uses 4,097 entries and two sets of allocations. Each set runs
  four masks (full, partial, empty, different partial) through a native
  compact and two dependent kernels. The kernels read the count on device.
  Tickets for count, packed data and output are checked in reverse order.
  Counters cover enqueue through the last snapshot request, before waits.
  A mixed Graph can count ordinary submissions and native replays in one
  frame. Compare those counters before using profiled shader names to
  explain an unprofiled run.
* Compare `ti.tools.vulkan_runtime_diagnostics()["compute_capabilities"]`
  with the enabled levels in `ti.runtime.diagnostic_report()["device_capabilities"]`
  and `runtime.device_capabilities()` on the same adapter. Missing Runtime
  keys mean level zero. Buffer and workgroup atomics have independent
  requirements. In particular, FP64 availability alone does not establish
  shared FP64 add, min/max or the shared int64 compare-exchange fallback.
  These flags describe enabled features. A specific driver and shader
  combination still needs its own numerical check.
* If the device is lost, stop GPU retries. Preserve the first backend
  operation and code, current input, shader and driver version. The first
  observation may occur during a diagnostic readback after earlier work.
  The compute probe above does not run the shared FP64 atomic stress case.
  The preceding outputs must stay at one. At width 16 the radix histogram
  would need 4096 words for its 2048-word allocation, so this adapter needs
  a different device path. Never force a capability in order to test it.

## Small-kernel overhead

Run [the benchmark](../../benchmarks/execution_diagnostics_bench.py) once per process. Select a Vulkan driver through the loader and confirm the device using the independent UUID check above. These Windows driver manifest filters worked on this machine. Adjust them for other installations.

```powershell
$env:VK_LOADER_DRIVERS_SELECT = '*amd*'
python benchmarks/execution_diagnostics_bench.py vulkan off
python benchmarks/execution_diagnostics_bench.py vulkan sample
python benchmarks/execution_diagnostics_bench.py vulkan full --inspect
python benchmarks/execution_diagnostics_bench.py vulkan trace
python benchmarks/execution_diagnostics_bench.py vulkan debug
```

Use `*nv*` for the second Vulkan path here, and `cpu` or `cuda` for other targets. Leave `--inspect` off for wall-time comparisons. It additionally reads interval sums outside timed batches and can affect later batches.

The workload increments 4096 i32 elements, warms up for 64 calls and measures nine batches of 512 calls with one explicit synchronization per batch. Offline cache is off. Each element must end at 4672. There were two tasks per CPU call and one per GPU call. The sample window recorded 64 CPU or 32 GPU tasks per batch at 1/16. Full profiling recorded 1024 or 512 respectively. All 84 primary processes passed. Trace used one thread shard and 8192 slots. The timed loop excluded trace activation and export, compilation, clearing, warmup and final validation. Each timed profiling batch included one coverage query after synchronization. Query time includes copying the records. Debug used `debug=True` with the regular kernel and no separate validation kernel.

Values are **host microseconds per Python kernel call**, median of three fresh-process medians of batch cost including collection. Each cell gives the median followed by the sample coefficient of variation across those three medians. The two reference columns used the same workload in a separate package environment. Process ordering was reference off, off, reference full, full, sample, trace, debug, then reversed, then sample, debug, trace, reference full, full, reference off, off.

| Target | Reference off | Off | Host trace | Sample 1/16 | Full | Debug | Reference full |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 22.55 ± 0.9% | 24.23 ± 4.5% | 22.78 ± 2.6% | 22.50 ± 2.2% | 24.69 ± 4.7% | 25.75 ± 0.8% | 24.47 ± 2.3% |
| CUDA | 27.63 ± 11.9% | 27.94 ± 6.3% | 30.08 ± 3.3% | 24.15 ± 18.2% | 61.66 ± 15.7% | 239.00 ± 3.5% | 142.47 ± 27.6% |
| Vulkan NVIDIA | 8.39 ± 11.9% | 8.35 ± 5.9% | 8.40 ± 7.9% | 9.01 ± 9.7% | 9.16 ± 3.6% | 19.66 ± 12.8% | 12.00 ± 3.4% |
| Vulkan AMD | 7.79 ± 3.8% | 8.30 ± 8.8% | 7.85 ± 0.9% | 8.13 ± 3.1% | 11.11 ± 2.7% | 19.09 ± 13.7% | 14.45 ± 8.1% |

The ± values describe variability, not confidence intervals. Candidate median coverage collection costs per call in sample/full mode were 0.15/0.79 µs on CPU, 0.14/1.04 µs on CUDA, 0.13/0.41 µs on NVIDIA Vulkan and 0.13/0.39 µs on AMD Vulkan. These separately aggregated medians cannot be subtracted to recover exact batch timings. A sampled run below the off median is consistent with noise.

## Follow-up checks and limitations

- Alternating six reference/candidate pairs at `--calls 1536 --rounds 15` with profiling off gave median paired deltas of +3.4% on CPU (range −8.4% to +12.4%), +1.1% on AMD Vulkan (−3.8% to +12.7%) and +5.6% on NVIDIA Vulkan (−0.3% to +10.4%). Another NVIDIA Vulkan series gave +0.6% with competing GPU work. Small off-path effects remain unresolved.
- Additional CUDA pairs were unstable. Per-process medians ranged from 14 to 211 µs per call across the two follow-ups. A separate Python GPU process was observed and pre-run graphics utilization sometimes reached 98%. Low utilization at launch did not guarantee isolation. These runs do not establish CUDA performance. No other process was interrupted.
- For an independent nine-batch `--inspect` check, sample/full recorded interval sums had CVs of 6.7/9.7% (CPU), 1.3/1.0% (NVIDIA Vulkan), 14.8/16.0% (AMD Vulkan), and 40.3/55.5% (CUDA under interference). Sampling changes the task mix. Interval sums and host wall time answer different questions.
- The disabled path skips event/query allocation, host tag hashing and trace clock reads. Existing runtime accounting, atomic enable checks and ordinary launch costs remain. No general zero-overhead or cross-machine speedup claim follows from these samples.

## Functional checks

- The combined Python run passed 228 tests with two existing Python warnings. It covered runtime trace, public APIs, CUDA event profiling, coverage and reset, task manifests, runtime faults, CPU scheduling, statistics, completion, device checks, Vulkan diagnostics, execution diagnostics, batched readback, assertions, execution domain timing, CUDA memory pools and launch allocation. Additional cases covered cached Vulkan secondary timestamp reuse, CUDA/Vulkan region telemetry, summary and preparation modes, bounded ticket timing and whole-Graph timing.
- The Radeon selection ran with `TI_WANTED_ARCHS=vulkan`. It passed 30 cases and skipped 19 under the architecture filters. The usage example recorded 128 calls, zero drops and the expected final array on Radeon.
- A targeted C++ executable passed 25 profiler, pipeline, fault and trace tests plus five diagnostic memory tests. Eight Vulkan tests were repeated on Radeon. A **separate** Windows executable for `VulkanSubmitClosureProbe` passed all six cases on each GPU, including allocation failure, rejected submissions and ownership after partial fence queries. Its allocator override must stay isolated from production and other tests.
- CUDA stream-tail collection, event reuse and capture exclusion were checked. Vulkan exercised discarded recordings, 131 scopes across pools, single collection and synthetic 16/36/64-bit wrap cases. GGUI destruction and fresh Program initialization were tested after an injected fatal fault. Real hardware loss and zero-valid-bit hardware were unavailable.
- A unified bitcode archive was exported once on CPU. Isolated `-I -S` interpreter processes with only the staged Runtime package visible consumed it on x64, CUDA and both Vulkan devices. Prepared calls with specialization off and on alternated disjoint, aliased and disjoint storage. Observed and final values were 5, 7, 5. The report matched the runtime file and the 3327-byte archive digest `d6639cf04d3cd81f51b0df9c8e18a54a4a670bf38461827d0a1f2399ab70dfd0`. This checks package isolation and execution, without qualifying a newly packaged wheel.
- GeoPhys at local revision `0dd8f7243` with existing working changes ran `test/verification/mpm/mpm_graph_smoke.py` through its test runner on CUDA and AMD Vulkan. The 64-particle dense MPM case checked Graph equivalence, reuse and hook fallback. It provides application correctness evidence only.

No other GPU models, operating systems, hardware counters or external profiler comparisons were qualified. Provider internals and GPU instruction-level fault locations remain outside the measured scope.

## Four-dispatch windows

Use a fresh process for each mode. Repeat in reverse order and compare two identical runs first.

```text
python benchmarks/execution_diagnostics_bench.py cpu sample --workload periodic --calls 128 --rounds 7
python benchmarks/execution_diagnostics_bench.py cuda full --workload graph --calls 128 --rounds 7 --inspect
python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --calls 128 --rounds 7
```

Run `off`, `trace`, `sample` and `full` separately. Each call performs three increments and one double increment over 4096 i32 elements. The driver verifies every element after 64 warmup calls and all measured calls. A block ends in one explicit sync. `run_us`, `clear_us` and `collect_us` are amortized per call. `median_with_clear_us` includes all three. `mean_with_trace_export_us` also amortizes activation and stop/export over all calls. Use `--inspect` separately to examine grouped samples outside the timed window. `first_ready_ms` starts after init and includes allocation, input preparation, any Graph construction, the first invocation and its wait.

In a local 128-call window the x64 periodic sequence produced 64 samples from 1024 task opportunities at stride 16, including both functions. RTX 5090 CUDA preserved 896 replays in seven blocks in all four modes. Full timing measured 128 replay intervals per block with no node breakdown. On Radeon Vulkan the two uninstrumented candidate processes each recorded 893 replays and three captures. Task profiling yielded 896 ordinary fallbacks, 512 task opportunities per block and 32 samples per block at stride 16. This changes the execution route. Compare these counts before interpreting timing ratios. CUDA processes shared the device with other workloads, so these runs do not establish an isolated CUDA cost.

## Graph entry, telemetry and replay

From the repository root with a matching Forge environment, run
`python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --compare-dir vk-first`.
Use a new directory for every comparison. Six separate processes each perform 64 warmups and
7 blocks of 128 Graph calls, then verify 4096 values against `5 * (64 + 7 * 128)`.
For a single case choose `--graph-entry submit`, `summary` or `timestamps` with off mode.
The equivalent `graph.submit` arguments are `telemetry=False`, `"summary"` and `"timestamps"`.
A uses `graph.run`. E_sample and E_full use `graph.run` with task profiling.

B, C and D retain tickets for one block and sync once at its end. C and D explicitly prepare
enough slots for the larger of the block and the 63-call second warmup. The D preparation
includes an empty transaction and a completion wait. `telemetry_preparation` reports these
separately. B reads identities and releases tickets after sync. C and D also call
`ticket.telemetry()` there. Compare `execution_counters` with `collection_counters`.
Completion wait time includes the cost of checking an already complete ticket.
`median_us` is the median of paired run plus collection times. It need not equal the sum
of two separate medians. Use `median_with_clear_us` to include clearing in E.

For the current flat Vulkan graph, `GfxRuntime::launch_graph_impl` in
`taichi/runtime/gfx/runtime.cpp` rejects replay for an active task profiler before
per-task sampling. Both E modes can therefore change the route. A missing timestamp
capability can disable that profiler. Check the reported device and coverage before
interpreting these counters on another driver.

A second, independent fallback occurs when `GraphReplayExecutable::acquire_ready_slot`
finds no available slot. The current ring has eight slots. Its saturation count is a
subset of ordinary fallbacks. Do not add them together. The telemetry arena has a
separate capacity. Captures and recaptures also cost time. Review the per-block counts
before attributing a slowdown.

On 2026-12-12 a loaded host showed saturation even in A on both Radeon and RTX 5090
Vulkan. At a matched 7 × 8 cadence both devices retained the native route in A through D.
The first Radeon D run had 55 replays and one capture. RTX D had 56 replays. Each returned
56 exact whole-ticket durations marked as instrumented. Collection made 56 completion
wait calls with zero additional backend waits and no snapshot readback bytes for this
flat graph. Both E modes had 56 ordinary fallbacks and no slot saturation on each device.
These observations qualify the tested cadence only. They do not establish a universal
queue depth, production throughput or timings for other devices.

### Reading a comparison by field

For this flat benchmark a replay, a capture or an ordinary fallback accounts for one
Graph submission. Vulkan and CUDA both count recaptures inside captures. Vulkan slot
saturation is a subset of ordinary fallbacks. Check zero failed submissions and the
expected number of submissions before checking these subsets and the sum. Compound
graphs may record several paths per submission and need separate validation.

```python
import json
from pathlib import Path

case = json.loads(Path("vk-first/comparison.json").read_text(encoding="utf-8"))["cases"]["D"]
a = case.get("accounting", {})
print(case.get("source_file", "D.json"), case["route"], case.get("route_reason"),
      a.get("expected_submissions"), a.get("graph_submissions"),
      a.get("accounted_submissions"), a.get("unaccounted_submissions"))
```

Synthetic example with six replays, one capture and one recapture in eight submissions.

```text
D.json unverified route_count_mismatch 8 8 7 1
```

`submission_gap` is expected minus submitted. `unaccounted_submissions` is submitted
minus accounted. Negative gaps indicate excess counts. A missing count produces a
`missing_<field>` reason and unknown totals stay null. Older summaries lack these
additions. Recheck their original case files before qualifying a route. Use `graph`
for raw counts and inspect `batches[].execution_counters` in `source_file` to find
the affected block. `capture_only` has no replay to compare. `replay_with_capture`
includes capture costs. Check `timestamp_status`, `exact_whole_tickets` and
`measurement_path_changed` independently. For task profiling check the same case's
`batches[].coverage` and `reasons`. Its `identity` contains build and device facts
from `diagnostic_report()`. Keep Program domains and ticket sequences process-local.
