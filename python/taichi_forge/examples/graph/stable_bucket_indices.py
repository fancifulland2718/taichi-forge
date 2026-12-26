"""Group candidate indices once, then look up point IDs and sum weights per group."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


@ti.kernel
def produce(
    requested: ti.types.ndarray(ti.i32, 1), keys: ti.types.ndarray(ti.i32, 1), state: ti.types.ndarray(ti.i32, 1)
):
    count = ti.device_extent_publish(state, 7, requested[0])
    if count == 7:
        for i in ti.static(range(7)):
            keys[i] = (1, 0, 1, 2, 0, -1, 4)[i]
    elif count == 4:
        # Leave the valid group-zero key from the previous frame at slot 4.
        for i in ti.static(range(4)):
            keys[i] = (3, -1, 3, 2)[i]
    elif count == 2:
        keys[0], keys[1] = -1, 4


@ti.kernel
def consume(
    offsets: ti.types.ndarray(ti.i32, 1),
    indices: ti.types.ndarray(ti.i32, 1),
    state: ti.types.ndarray(ti.i32, 1),
    points: ti.types.ndarray(ti.i32, 1),
    weights: ti.types.ndarray(ti.f32, 1),
    ids: ti.types.ndarray(ti.i32, 1),
    sums: ti.types.ndarray(ti.f32, 1),
):
    for i in range(7):
        point = -1
        if i < ti.device_extent_count(state):
            point = points[indices[i]]
        ids[i] = point
    for group in range(4):
        total = 0.0
        for j in range(offsets[group], offsets[group + 1]):
            total += weights[indices[j]]
        sums[group] = total


def build_graph(bounded):
    source = ti.DeviceExtent(7)
    target = ti.DeviceExtent(7)
    fixed = dict(
        keys=ti.ndarray(ti.i32, 7),
        offsets=ti.ndarray(ti.i32, 5),
        indices=ti.ndarray(ti.i32, 7),
        input_state=source.state,
        output_state=target.state,
    )
    arg, kind = ti.graph.Arg, ti.graph.ArgKind.NDARRAY
    builder = ti.graph.GraphBuilder()
    builder.dispatch(produce, arg(kind, "requested", ti.i32, ndim=1), fixed["keys"], source.state)
    builder.stable_bucket_indices(
        fixed["keys"], fixed["offsets"], fixed["indices"], target, extent=source if bounded else None
    )
    builder.dispatch(
        consume,
        fixed["offsets"],
        fixed["indices"],
        target.state,
        arg(kind, "points", ti.i32, ndim=1),
        arg(kind, "weights", ti.f32, ndim=1),
        arg(kind, "ids", ti.i32, ndim=1),
        arg(kind, "sums", ti.f32, ndim=1),
    )
    return builder.compile(), fixed


def run(archive=None):
    module = ti.aot.Module() if archive else None
    requested, points, ids = (ti.ndarray(ti.i32, n) for n in (1, 7, 7))
    weights, sums = ti.ndarray(ti.f32, 7), ti.ndarray(ti.f32, 4)
    points.from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
    weights.from_numpy(np.array([1.5, 3.25, 1.5, -2, 4, 99, 88], np.float32))
    frames = []
    for name, counts in (("full", (7,)), ("prefix", (7, 4, 0, 9, 2))):
        graph, fixed = build_graph(name == "prefix")
        with closing(graph):
            if module:
                module.add_execution_plan(name, graph, source_bindings=fixed)
            bound = graph.bind(dict(requested=requested, points=points, weights=weights, ids=ids, sums=sums))
            for raw in counts:
                requested.from_numpy(np.array([raw], np.int32))
                graph.submit(bound).wait()
                state = fixed["output_state"].to_numpy()
                size = state[0]
                frames.append(
                    (
                        name,
                        fixed["offsets"].to_numpy(),
                        fixed["indices"].to_numpy()[:size],
                        ids.to_numpy()[:size],
                        sums.to_numpy(),
                        fixed["input_state"].to_numpy(),
                        state,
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
    for name, offsets, indices, ids, sums, source, target, _ in run(args.archive):
        print(
            name,
            source.tolist(),
            "->",
            target.tolist(),
            "offsets",
            offsets.tolist(),
            "indices",
            indices.tolist(),
            "IDs",
            ids.tolist(),
            "sums",
            sums.tolist(),
        )


if __name__ == "__main__":
    main()
