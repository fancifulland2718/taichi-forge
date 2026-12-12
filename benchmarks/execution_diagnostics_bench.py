"""Run one execution diagnostics mode per fresh process. See docs/forge/execution_diagnostics_validation.md."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("mode", choices=("off", "sample", "full", "trace", "debug"))
    parser.add_argument("--workload", choices=("single", "periodic", "graph"), default="single")
    parser.add_argument("--calls", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--inspect", action="store_true", help="Collect interval sums outside timed batches")
    args = parser.parse_args()
    if min(args.calls, args.rounds) < 1:
        parser.error("calls and rounds must be positive")
    timing = args.mode in ("sample", "full")
    stride = 16 if args.mode == "sample" else 1
    os.environ["TI_KERNEL_PROFILER_SAMPLE_EVERY"] = str(stride)
    import taichi_forge as ti

    init_start = perf_counter_ns()
    ti.init(
        arch=getattr(ti, args.arch),
        enable_fallback=False,
        kernel_profiler=timing,
        debug=args.mode == "debug",
        offline_cache=False,
        cpu_max_num_threads=4,
    )
    initialized = perf_counter_ns()
    values = ti.ndarray(ti.i32, shape=4096)
    values.from_numpy(np.zeros(4096, np.int32))

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, ndim=1)):
        for i in x:
            x[i] += 1

    @ti.kernel
    def double_increment(x: ti.types.ndarray(ti.i32, ndim=1)):
        for i in x:
            x[i] += 2

    sequence = (bump, bump, bump, double_increment)
    if args.workload == "graph":
        builder = ti.graph.GraphBuilder()
        x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
        for task in sequence:
            builder.dispatch(task, x)
        graph = builder.compile()
        arguments = {"x": values}

    def run(count):
        if args.workload == "graph":
            for _ in range(count):
                graph.run(arguments)
        elif args.workload == "periodic":
            for _ in range(count):
                for task in sequence:
                    task(values)
        else:
            for _ in range(count):
                bump(values)
        ti.sync()

    run(1)
    first_ready = perf_counter_ns()
    run(63)
    warmed = perf_counter_ns()
    tasks = len(bump.task_manifest(values)) if timing and args.workload == "single" else None
    batches = []
    # Structural counters are captured outside all timed regions.
    before = ti.runtime.stats()
    with tempfile.TemporaryDirectory() as tmp:
        capture = nullcontext()
        if args.mode == "trace":
            capture = ti.runtime.trace(
                Path(tmp) / "run.json", max_threads=1, events_per_thread=max(8192, args.rounds * (8 * args.calls + 2))
            )
        opened = perf_counter_ns()
        with capture as trace:
            begin = perf_counter_ns()
            for _ in range(args.rounds):
                clear_start = perf_counter_ns()
                if timing:
                    ti.profiler.clear_kernel_profiler_info()
                start = perf_counter_ns()
                run(args.calls)
                end = perf_counter_ns()
                coverage = ti.profiler.get_kernel_profiler_coverage() if timing else None
                collected = perf_counter_ns()
                batch = {
                    "run_us": (end - start) / (1000 * args.calls),
                    "collect_us": (collected - end) / (1000 * args.calls) if timing else 0,
                    "clear_us": (start - clear_start) / (1000 * args.calls) if timing else 0,
                }
                if timing:
                    batch["coverage"] = asdict(coverage)
                    batch["recorded"] = coverage.recorded_tasks + coverage.recorded_graphs
                    opportunities = getattr(coverage, "sampling_opportunities", None)
                    if opportunities is not None:
                        groups, remainder = divmod(opportunities, stride)
                        if not groups <= batch["recorded"] <= groups + bool(remainder):
                            raise RuntimeError(f"Unexpected interval count. {coverage}")
                    if tasks is not None and "timestamp_unavailable" not in coverage.reasons:
                        groups, remainder = divmod(args.calls * tasks, stride)
                        if not groups <= coverage.recorded_tasks <= groups + bool(remainder):
                            raise RuntimeError(f"Unexpected timing coverage for {tasks} tasks per call. {coverage}")
                    if args.inspect:
                        inspect_start = perf_counter_ns()
                        summary = ti.profiler.kernel_profiler_summary(include_names=True)
                        batch["inspect_us"] = (perf_counter_ns() - inspect_start) / (1000 * args.calls)
                        batch["interval_sum_ms"] = summary["sum_ms"]
                        batch["duration_domain"] = summary["duration_domain"]
                        batch["intervals"] = summary["intervals"]
                batches.append(batch)
            closing = perf_counter_ns()
        closed = perf_counter_ns()
        if trace is not None and trace.summary.dropped_events:
            raise RuntimeError(f"Trace overflow. {trace.summary}")
    after = ti.runtime.stats()
    expected = (64 + args.rounds * args.calls) * (1 if args.workload == "single" else 5)
    np.testing.assert_array_equal(values.to_numpy(), np.full(4096, expected, np.int32))
    stats = {}
    for group in ("submission", "graph", "synchronization", "transfer"):
        a, b = asdict(getattr(before, group)), asdict(getattr(after, group))
        stats[group] = {k: v - a[k] if v is not None and a[k] is not None else None for k, v in b.items()}
    activation = (begin - opened) / 1000 if trace is not None else 0
    export = (closed - closing) / 1000 if trace is not None else 0
    totals = [b["run_us"] + b["collect_us"] + b["clear_us"] for b in batches]
    print(json.dumps({
        **vars(args),
        "backend": after.backend,
        "expected": expected,
        "counters": stats,
        "tasks_per_call": tasks,
        "init_ms": (initialized - init_start) / 1e6,
        "first_ready_ms": (first_ready - initialized) / 1e6,
        "remaining_warmup_ms": (warmed - first_ready) / 1e6,
        "trace_start_us": activation,
        "trace_stop_export_us": export,
        "trace_dropped": trace.summary.dropped_events if trace else None,
        "median_us": median(b["run_us"] + b["collect_us"] for b in batches),
        "median_with_clear_us": median(totals),
        "mean_with_trace_export_us": (sum(totals) + (activation + export) / args.calls) / len(totals),
        "batches": batches,
    }))



if __name__ == "__main__":
    main()
