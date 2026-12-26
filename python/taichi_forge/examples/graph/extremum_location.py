"""Generate point gaps, locate extrema and read point IDs without a host barrier."""

import argparse
from contextlib import closing

import numpy as np

import taichi_forge as ti


@ti.kernel
def gaps(heights: ti.types.ndarray(ti.f32, 1), values: ti.types.ndarray(ti.f32, 1)):
    for i in values:
        values[i] = heights[i] - 10.0


@ti.kernel
def gather(
    points: ti.types.ndarray(ti.i32, 1),
    whole: ti.types.ndarray(ti.i32, 1),
    segments: ti.types.ndarray(ti.i32, 1),
    ids: ti.types.ndarray(ti.i32, 1),
):
    for i in range(4):
        index = whole[0]
        if i > 0:
            index = segments[i - 1]
        point = -1
        if index >= 0:
            point = points[index]
        ids[i] = point


def build_graph(op):
    layout = ti.algorithms.SegmentedLayout.from_offsets(np.array([0, 3, 3, 6], np.int32))
    fixed = dict(
        values=ti.ndarray(ti.f32, 6),
        whole=ti.ndarray(ti.f32, 1),
        origin=ti.ndarray(ti.i32, 1),
        segments=ti.ndarray(ti.f32, 3),
        origins=ti.ndarray(ti.i32, 3),
    )
    builder = ti.graph.GraphBuilder()
    arg, kind = ti.graph.Arg, ti.graph.ArgKind.NDARRAY
    builder.dispatch(gaps, arg(kind, "heights", ti.f32, ndim=1), fixed["values"])
    builder.reduce(fixed["values"], fixed["whole"], count=6, op=op, indices=fixed["origin"])
    builder.segmented_reduce(fixed["values"], layout, fixed["segments"], op=op, indices=fixed["origins"])
    builder.dispatch(
        gather, arg(kind, "points", ti.i32, ndim=1), fixed["origin"], fixed["origins"], arg(kind, "ids", ti.i32, ndim=1)
    )
    return builder.compile(), fixed


def run(archive=None):
    module = ti.aot.Module() if archive else None
    heights, points, ids = ti.ndarray(ti.f32, 6), ti.ndarray(ti.i32, 6), ti.ndarray(ti.i32, 4)
    points.from_numpy(np.array([101, 305, 208, 502, 409, 703], np.int32))
    frames = []
    for op in ("min", "max"):
        graph, fixed = build_graph(op)
        with closing(graph):
            if module:
                module.add_execution_plan(op, graph, source_bindings=fixed)
            bound = graph.bind(dict(heights=heights, points=points, ids=ids))
            for data in ([14, 11, 11, 17, 8, 15], [14, 16, 11, np.nan, np.nan, np.nan]):
                heights.from_numpy(np.array(data, np.float32))
                graph.submit(bound).wait()
                frames.append(
                    (
                        op,
                        np.concatenate([fixed["whole"].to_numpy(), fixed["segments"].to_numpy()]),
                        np.concatenate([fixed["origin"].to_numpy(), fixed["origins"].to_numpy()]),
                        ids.to_numpy(),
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
    print("Global result followed by the three segments. Columns are value, input index and point ID.")
    for op, values, indices, ids, paths in run(args.archive):
        print(op, list(zip(values.tolist(), indices.tolist(), ids.tolist())), paths)


if __name__ == "__main__":
    main()
