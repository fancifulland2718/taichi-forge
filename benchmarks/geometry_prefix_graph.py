"""Measure a complete fixed-binding sort graph, including device input reset."""

import argparse
import time

import numpy as np
import taichi_forge as ti


def measure(size, repeat):
    keys = ti.ndarray(ti.i32, size)
    values = ti.ndarray(ti.i32, size)
    n = ti.ndarray(ti.i32, 1)
    n[0] = size - 1

    @ti.kernel
    def reset(a: ti.types.ndarray(ti.i32, 1), b: ti.types.ndarray(ti.i32, 1)):
        for i in range(size):
            a[i] = (i * 73) % 173
            b[i] = i

    graphs = {}
    ref = np.arange(size)
    ref[:-1] = np.argsort(ref[:-1] * 73 % 173, kind="stable")
    for width in (1, 16):
        plan = ti.algorithms.prepare_sort(keys, values, count=n, rank_width=width)
        builder = ti.graph.GraphBuilder()
        builder.dispatch(
            reset,
            *[
                ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1)
                for name in ("a", "b")
            ],
        )
        builder.append_native(plan.record(), admission="auto")
        graphs[width] = builder.compile()
    timings = {width: [] for width in graphs}
    bindings = {"a": keys, "b": values}
    for r in range(10 + repeat):
        for width in (list(graphs) if r % 2 else list(graphs)[::-1]):
            start = time.perf_counter_ns()
            graphs[width].run(bindings)
            ti.sync()
            if r >= 10:
                timings[width].append((time.perf_counter_ns() - start) / 1000)
            if r == 0:
                np.testing.assert_array_equal(values.to_numpy(), ref)
    for width, times in timings.items():
        print(size, width, "us p50 p99", np.percentile(times, [50, 99]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cuda", "vulkan"])
    parser.add_argument("--repeat", type=int, default=100)
    opt = parser.parse_args()
    ti.init(arch=getattr(ti, opt.arch), enable_fallback=False)
    for size in (129, 4097, 65537):
        measure(size, opt.repeat)
