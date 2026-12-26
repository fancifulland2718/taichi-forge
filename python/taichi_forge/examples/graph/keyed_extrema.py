"""Pick one point per object and fetch its ID in the same device graph."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


@ti.kernel
def produce(
    requested: ti.types.ndarray(ti.i32, 1),
    keys: ti.types.ndarray(ti.i32, 1),
    gaps: ti.types.ndarray(ti.f32, 1),
    state: ti.types.ndarray(ti.i32, 1),
):
    count = ti.device_extent_publish(state, 7, requested[0])
    if count == 7:
        for i in ti.static(range(7)):
            keys[i] = (1, 0, 1, 2, 0, -1, 4)[i]
            gaps[i] = (1.0, 4.0, 1.0, 7.0, -2.0, -99.0, -88.0)[i]
    elif count == 4:
        # Leave the previous frame's group-zero winner in slot four.
        for i in ti.static(range(4)):
            keys[i] = (3, 0, 3, 2)[i]
            gaps[i] = (6.0, 4.0, 1.0, ti.math.nan)[i]


@ti.kernel
def gather(
    points: ti.types.ndarray(ti.i32, 1),
    indices: ti.types.ndarray(ti.i32, 1),
    ids: ti.types.ndarray(ti.i32, 1),
):
    for group in range(4):
        i = indices[group]
        point = -1
        if i >= 0:
            point = points[i]
        ids[group] = point


def build_graph(op, bounded=True):
    extent = ti.DeviceExtent(7)
    fixed = dict(
        keys=ti.ndarray(ti.i32, 7),
        gaps=ti.ndarray(ti.f32, 7),
        state=extent.state,
        output=ti.ndarray(ti.f32, 4),
        indices=ti.ndarray(ti.i32, 4),
    )
    builder = ti.graph.GraphBuilder()
    arg, kind = ti.graph.Arg, ti.graph.ArgKind.NDARRAY
    builder.dispatch(produce, arg(kind, "requested", ti.i32, ndim=1), fixed["keys"], fixed["gaps"], fixed["state"])
    builder.keyed_reduce(
        fixed["keys"],
        fixed["gaps"],
        fixed["output"],
        op=op,
        indices=fixed["indices"],
        extent=extent if bounded else None,
    )
    builder.dispatch(gather, arg(kind, "points", ti.i32, ndim=1), fixed["indices"], arg(kind, "ids", ti.i32, ndim=1))
    return builder.compile(), fixed


def run(archive=None):
    module = ti.aot.Module() if archive else None
    requested, points, ids = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 7), ti.ndarray(ti.i32, 4)
    points.from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
    frames = []
    for name in ("fixed_min", "min", "max"):
        bounded = name != "fixed_min"
        graph, fixed = build_graph("max" if name == "max" else "min", bounded)
        with closing(graph):
            if module:
                module.add_execution_plan(name, graph, source_bindings=fixed)
            bound = graph.bind(dict(requested=requested, points=points, ids=ids))
            for n in ((7, 4, 0, 9) if bounded else (7, 4)):
                requested.from_numpy(np.array([n], np.int32))
                graph.submit(bound).wait()
                frames.append(
                    (
                        name,
                        fixed["output"].to_numpy(),
                        fixed["indices"].to_numpy(),
                        ids.to_numpy(),
                        fixed["state"].to_numpy(),
                        tuple(s.last_path for s in graph.execution_stats().segments),
                    )
                )
    if module:
        module.archive(str(archive))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    print("Count and overflow, followed by (gap, input index, point ID) for each object.")
    for name, values, indices, ids, state, _ in run(args.archive):
        print(name, state.tolist(), list(zip(values.tolist(), indices.tolist(), ids.tolist())))


if __name__ == "__main__":
    main()
