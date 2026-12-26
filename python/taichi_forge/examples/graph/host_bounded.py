"""Reuse one host-sized batch in JIT and export its ordinary execution plan."""

import argparse
import json

import taichi_forge as ti

CAPACITY = 65
REQUESTS = (33, 0, -1, 70, 1, 33)


@ti.kernel
def clear(n: ti.i32, tag: ti.i32, y: ti.types.ndarray(ti.i32, 1), state: ti.types.ndarray(ti.i32, 1)):
    state[0], state[1], state[2] = 0, n, tag
    state[3] += 1
    for i in y:
        y[i] = -7


@ti.kernel
def transform(n: ti.i32, x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1)):
    for i in range(n):
        y[i] = x[i] + n


@ti.kernel
def reduce_prefix(n: ti.i32, y: ti.types.ndarray(ti.i32, 1), state: ti.types.ndarray(ti.i32, 1)):
    for i in range(n):
        ti.atomic_add(state[0], y[i])


def build():
    n = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n", ti.i32)
    tag = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "tag", ti.i32)
    x, y, state = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in ("x", "y", "state"))
    builder = ti.graph.GraphBuilder()
    builder.dispatch(clear, n, tag, y, state)
    handle = builder.dispatch_bounded(transform, n, x, y, count=n, capacity=CAPACITY)
    builder.dispatch_bounded(reduce_prefix, n, y, state, count=n, capacity=CAPACITY)
    return builder.compile(), handle


def run(archive):
    import numpy as np

    graph, handle = build()
    x, y = (ti.ndarray(ti.i32, shape=CAPACITY + 7) for _ in range(2))
    state = ti.ndarray(ti.i32, shape=4)
    x.from_numpy(2 * np.arange(CAPACITY + 7, dtype=np.int32) + 1)
    state.fill(0)
    try:
        for frame, raw in enumerate(REQUESTS, 1):
            graph.run(dict(n=raw, tag=70, x=x, y=y, state=state))
            report = handle.snapshot(raw)
            n = min(max(raw, 0), CAPACITY)
            assert report.useful_count == n and report.overflow == (n != raw)
            expected = [2 * i + 1 + n if i < n else -7 for i in range(CAPACITY + 7)]
            assert y.to_numpy().tolist() == expected
            result = state.to_numpy().tolist()
            assert result == [2 * n * n, n, 70, frame]
            print("JIT", raw, n, report.overflow, result)
        module = ti.aot.Module()
        plan = module.add_execution_plan("batch", graph)
        print("Plan", json.loads(plan.to_json()))
        module.archive(str(archive))
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    run(args.archive)
