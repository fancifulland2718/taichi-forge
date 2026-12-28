"""Declare only the storage pairs that must stay separate during a Graph invocation."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph import device_laplacian_batch as batch


@ti.kernel
def stamp(marker: ti.types.ndarray(ti.i32, 1)):
    for i in range(4):
        marker[i] = 40 + i


@ti.kernel
def rotate(source: ti.types.ndarray(ti.i32, 1), target: ti.types.ndarray(ti.i32, 1)):
    for i in range(4):
        target[i] = source[(i + 1) % 4]


@ti.kernel
def scale(source: ti.types.ndarray(ti.i32, 1), target: ti.types.ndarray(ti.i32, 1)):
    for i in range(4):
        target[i] = 2 * source[i] + 1


def symbol(name, dtype=ti.i32):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1)


def rotation(guarded=True):
    # a is dead by the time c is written. They may share storage.
    a, b, c, marker = map(symbol, ("a", "b", "c", "marker"))
    builder = ti.graph.GraphBuilder()
    builder.dispatch(stamp, marker)
    builder.dispatch(rotate, a, b)
    builder.dispatch(scale, b, c)
    if guarded:
        builder.require_disjoint(a, b).require_disjoint(b, c)
        builder.require_disjoint(marker, c)  # No dispatch sees both.
    return builder


def reaction_graph(arrays, *, fixed_output=False):
    """Protect a separate destination without using the solver's scratch."""
    a = arrays
    output = a["injections"] if fixed_output else symbol("injections", ti.f32)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(batch.publish, a["request"], a["counts"])
    builder.device_laplacian_batch_solve(
        a["src"], a["dst"], a["weights"], a["loads"], a["x"], a["removed"], a["residual"],
        a["labels"], a["forest"], a["work"], a["limit"], a["status"], a["info"],
        counts=a["counts"], upstream_status=a["assembled"], flux=a["flux"], balance=a["balance"],
        boundary=tuple(a[k] for k in ("fixed", "prescribed", "conductance", "external", "exchange", "reaction")),
    )
    builder.dispatch(batch.consume, a["status"], a["labels"], a["reaction"], output)
    builder.require_disjoint(a["reaction"], output)
    builder.require_disjoint(a["x"], output)  # x is used only by the solver.
    return builder


def source_bindings(arrays, *, fixed_output=False):
    # These names, not the internal retained names, must reach Runtime.
    names = dict(reaction="support", injections="totals", x="potential")
    return {names.get(k, k): v for k, v in arrays.items() if fixed_output or k != "injections"}


def buffers():
    a, _ = batch.buffers()
    a["injections"] = ti.ndarray(ti.f32, 18)
    return a


def frame(shift=0):
    data = next(batch.frames())
    data.update(request=[1, 6, 4, 1, 2, 1, 1, 2, 1])
    data["conductance"][7] = 2
    data["loads"][0] += shift
    data["loads"][12] = 1
    data["src"][16], data["dst"][16], data["weights"][16] = 0, 1, 1
    data["fixed"][12:14] = [1, 1]
    data["prescribed"][12:14] = [5, 1]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, fast_math=False)
    a = buffers()
    shared = ti.ndarray(ti.i32, 4)
    ports = dict(a=shared, b=ti.ndarray(ti.i32, 4), c=shared, marker=ti.ndarray(ti.i32, 4))
    shared.from_numpy(np.array([2, 5, 7, 11], np.int32))
    batch.upload(a, frame())
    with closing(rotation().compile()) as reorder, closing(reaction_graph(a).compile()) as solve:
        if args.archive:
            module = ti.aot.Module()
            module.add_execution_plan("rotate", reorder)
            module.add_execution_plan("reactions", solve, source_bindings=source_bindings(a))
            module.archive(args.archive)
        reorder.submit(reorder.bind(ports)).wait()
        solve.submit(solve.bind({"injections": a["injections"]})).wait()
        print("rotated", ports["b"].to_numpy().tolist())
        print("scaled", shared.to_numpy().tolist())
        print("status", a["status"].to_numpy().tolist())
        print("group sums", a["injections"].to_numpy()[::6].tolist())


if __name__ == "__main__":
    main()
