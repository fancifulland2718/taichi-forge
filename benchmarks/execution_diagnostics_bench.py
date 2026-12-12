"""Run one execution diagnostics mode per fresh process. See docs/forge/execution_diagnostics_validation.md."""

import argparse
from contextlib import nullcontext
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

    ti.init(
        arch=getattr(ti, args.arch),
        enable_fallback=False,
        kernel_profiler=timing,
        debug=args.mode == "debug",
        offline_cache=False,
        cpu_max_num_threads=4,
    )
    values = ti.ndarray(ti.i32, shape=4096)
    values.from_numpy(np.zeros(4096, np.int32))

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, ndim=1)):
        for i in x:
            x[i] += 1

    def run(count):
        for _ in range(count):
            bump(values)
        ti.sync()

    run(64)
    tasks = len(bump.task_manifest(values)) if timing else None
    batches = []
    with tempfile.TemporaryDirectory() as tmp:
        capture = nullcontext()
        if args.mode == "trace":
            capture = ti.runtime.trace(
                Path(tmp) / "run.json", max_threads=1, events_per_thread=max(8192, args.rounds * (args.calls + 1))
            )
        with capture as trace:
            for _ in range(args.rounds):
                if timing:
                    ti.profiler.clear_kernel_profiler_info()
                start = perf_counter_ns()
                run(args.calls)
                end = perf_counter_ns()
                coverage = ti.profiler.get_kernel_profiler_coverage() if timing else None
                collected = perf_counter_ns()
                batch = {
                    "run_us": (end - start) / (1000 * args.calls),
                    "collect_us": (collected - end) / (1000 * args.calls),
                }
                if timing:
                    groups, remainder = divmod(args.calls * tasks, stride)
                    if not groups <= coverage.recorded_tasks <= groups + bool(remainder):
                        raise RuntimeError(f"Unexpected timing coverage for {tasks} tasks per call. {coverage}")
                    batch["recorded"] = coverage.recorded_tasks
                    if args.inspect:
                        summary = ti.profiler.kernel_profiler_summary()
                        batch["interval_sum_ms"] = summary["sum_ms"]
                        batch["duration_domain"] = summary["duration_domain"]
                batches.append(batch)
        if trace is not None and trace.summary.dropped_events:
            raise RuntimeError(f"Trace overflow. {trace.summary}")
    np.testing.assert_array_equal(values.to_numpy(), np.full(4096, 64 + args.rounds * args.calls, np.int32))
    print(json.dumps({
        **vars(args),
        "tasks_per_call": tasks,
        "median_us": median(b["run_us"] + b["collect_us"] for b in batches),
        "batches": batches,
    }))


if __name__ == "__main__":
    main()
