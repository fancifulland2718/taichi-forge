"""Reuse the same graphs with multiple buffer capacities."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph import array_disjoint as pairs
from taichi_forge.examples.graph import host_bounded as host


def reactions(arrays):
    # The original two disjoint pairs still apply. Only the first 18 entries are written.
    return pairs.reaction_graph(arrays).require_shape(pairs.symbol("injections", ti.f32), minimum=(18,))


def bounded():
    n = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n", ti.i32)
    tag = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "tag", ti.i32)
    x, y, state = map(pairs.symbol, ("x", "y", "state"))
    builder = ti.graph.GraphBuilder()
    builder.require_shape(x, minimum=(host.CAPACITY,))
    builder.require_shape(y, minimum=(host.CAPACITY,))
    builder.require_shape(state, exact=(4,))
    builder.dispatch(host.clear, n, tag, y, state)
    builder.dispatch_bounded(host.transform, n, x, y, count=n, capacity=host.CAPACITY)
    builder.dispatch_bounded(host.reduce_prefix, n, y, state, count=n, capacity=host.CAPACITY)
    return builder


@ti.kernel
def gather(source: ti.types.ndarray(ti.i32, 2), out: ti.types.ndarray(ti.i32, 1)):
    for i, j in ti.ndrange(2, 3):
        out[3*i+j] = source[i, j]


def tile():
    source = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "source", ti.i32, ndim=2)
    marker, out = pairs.symbol("marker"), pairs.symbol("out")
    builder = ti.graph.GraphBuilder()
    builder.dispatch(pairs.stamp, marker)
    builder.dispatch(gather, source, out)
    builder.require_shape(marker, exact=(4,))
    builder.require_shape(source, minimum=(2, 3))
    builder.require_shape(out, exact=(6,))
    return builder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, fast_math=False)
    arrays = pairs.buffers()
    pairs.batch.upload(arrays, pairs.frame())
    with (
        closing(reactions(arrays).compile()) as solve,
        closing(bounded().compile()) as batch,
        closing(tile().compile()) as read,
    ):
        if args.archive:
            module = ti.aot.Module()
            module.add_execution_plan("reactions", solve, source_bindings=pairs.source_bindings(arrays))
            module.add_execution_plan("batch", batch)
            module.add_execution_plan("tile", read)
            module.archive(args.archive)
        outputs = arrays["injections"], ti.ndarray(ti.f32, 23)
        for dst in (*outputs, outputs[0]):
            dst.fill(42)
            solve.submit(solve.bind(dict(injections=dst))).wait()
            values = dst.to_numpy()
            print("sums", len(values), values[:18:6].tolist(), "tail", values[18:].tolist())
        for capacity, n in ((65, 33), (72, 0), (65, 70)):
            x, y, state = (ti.ndarray(ti.i32, size) for size in (capacity, capacity+2, 4))
            x.from_numpy(2*np.arange(capacity, dtype=np.int32) + 1)
            state.fill(0)
            batch.run(dict(n=n, tag=70, x=x, y=y, state=state))
            print("batch", capacity, n, state.to_numpy().tolist())
        source = ti.ndarray(ti.i32, (2, 4))
        source.from_numpy(np.arange(8, dtype=np.int32).reshape(2, 4))
        out = ti.ndarray(ti.i32, 6)
        read.run(dict(source=source, marker=ti.ndarray(ti.i32, 4), out=out))
        print("tile", out.to_numpy().tolist())


if __name__ == "__main__":
    main()
