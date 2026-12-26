"""Transform a variable prefix, reduce it and fetch the winning attribute on device."""

import argparse
import math

import taichi_forge as ti
from taichi_forge.examples.graph.step_parameters import CAPACITY, FRAMES, scalar, transform


@ti.kernel
def select_tag(
    n: ti.i32,
    tags: ti.types.ndarray(ti.i32, 1),
    argmax: ti.types.ndarray(ti.i32, 1),
    state: ti.types.ndarray(ti.i32, 1),
):
    winner = argmax[0]
    state[0] = -1
    if winner >= 0:
        state[0] = tags[winner]
    state[1] = n
    state[2] += 1


def batch():
    builder = ti.graph.GraphBuilder()
    n, gain, bias = scalar("n", ti.i32), scalar("gain", ti.f32), scalar("bias", ti.f32)

    def port(name, dtype=ti.f32):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1)

    x, y, argmax = port("x"), port("y"), port("argmax", ti.i32)
    builder.dispatch_bounded(transform, n, bias, gain, x, y, count=n, capacity=CAPACITY)
    builder.reduce(y, port("total"), count=n, capacity=CAPACITY, absolute_tolerance=1e-5, relative_tolerance=1e-6)
    builder.reduce(y, port("low"), count=n, capacity=CAPACITY, op="min", indices=port("argmin", ti.i32))
    builder.reduce(y, port("high"), count=n, capacity=CAPACITY, op="max", indices=argmax)
    builder.dispatch(select_tag, n, port("tags", ti.i32), argmax, port("state", ti.i32))
    return builder.compile()


def run(path=None):
    import numpy as np

    graph = batch()
    try:
        args = {key: ti.ndarray(ti.f32, shape=1) for key in ("total", "low", "high")}
        args.update({key: ti.ndarray(ti.i32, shape=1) for key in ("argmin", "argmax")})
        args.update(x=ti.ndarray(ti.f32, 72), y=ti.ndarray(ti.f32, 72), tags=ti.ndarray(ti.i32, 72),
                    state=ti.ndarray(ti.i32, 3), bias=0.25)
        args["x"].from_numpy(np.arange(1, 145, 2, dtype=np.float32))
        args["tags"].from_numpy(1000 + 3 * np.arange(72, dtype=np.int32))
        args["state"].fill(0)
        args["y"].fill(777)
        expected = [777.0] * 72
        for frame, (raw, gain) in enumerate(FRAMES, 1):
            graph.run(dict(args, n=raw, gain=gain))
            n = min(max(raw, 0), CAPACITY)
            prefix = [gain * (2 * i + 1) + 0.25 for i in range(n)]
            expected[:n] = prefix
            assert args["y"].to_numpy().tolist() == expected
            total, low, high, i, j = (args[key][0] for key in ("total", "low", "high", "argmin", "argmax"))
            assert total == sum(prefix)
            if n:
                assert (low, high) == (min(prefix), max(prefix))
                assert (i, j) == (prefix.index(low), prefix.index(high))
            else:
                assert math.isnan(low) and math.isnan(high) and (i, j) == (-1, -1)
            assert args["state"].to_numpy().tolist() == [1000 + 3 * j if n else -1, n, frame]
            print("JIT prefix", raw, total, low, i, high, j)
        if path is not None:
            module = ti.aot.Module()
            module.add_execution_plan("batch", graph)
            module.archive(str(path))
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("path")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    run(args.path)
