"""Bucket candidates on device, reduce weights and map winning slots to point IDs."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.stable_bucket_indices import produce


@ti.kernel
def gather(
    order: ti.types.ndarray(ti.i32, 1),
    state: ti.types.ndarray(ti.i32, 1),
    weights: ti.types.ndarray(ti.f32, 1),
    values: ti.types.ndarray(ti.f32, 1),
):
    for slot in range(7):
        if slot < ti.device_extent_count(state):
            values[slot] = weights[order[slot]]


@ti.kernel
def select_points(
    slots: ti.types.ndarray(ti.i32, 1),
    order: ti.types.ndarray(ti.i32, 1),
    points: ti.types.ndarray(ti.i32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    ids: ti.types.ndarray(ti.i32, 1),
):
    for group in range(4):
        point = -1
        if status[0] == 0 and slots[group] >= 0:
            point = points[order[slots[group]]]
        ids[group] = point


def build_graph():
    source, target = ti.DeviceExtent(7), ti.DeviceExtent(7)
    fixed = {name: ti.ndarray(ti.i32, size) for name, size in (
        ("keys", 7), ("offsets", 5), ("order", 7), ("points", 7), ("slots", 4),
        ("ids", 4), ("sum_status", 1), ("max_status", 1),
    )}
    fixed.update(source=source.state, target=target.state, weights=ti.ndarray(ti.f32, 7),
                 values=ti.ndarray(ti.f32, 7), sums=ti.ndarray(ti.f32, 4), peaks=ti.ndarray(ti.f32, 4))
    size = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "size", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(produce, size, fixed["keys"], source.state)
    builder.stable_bucket_indices(fixed["keys"], fixed["offsets"], fixed["order"], target, extent=source)
    builder.dispatch(gather, fixed["order"], target.state, fixed["weights"], fixed["values"])
    builder.device_segmented_reduce(
        fixed["values"], fixed["offsets"], fixed["sums"], fixed["sum_status"], extent=target
    )
    builder.device_segmented_reduce(
        fixed["values"], fixed["offsets"], fixed["peaks"], fixed["max_status"],
        extent=target, op="max", indices=fixed["slots"],
    )
    builder.dispatch(select_points, fixed["slots"], fixed["order"], fixed["points"], fixed["max_status"], fixed["ids"])
    return builder.compile(), fixed


def run(archive=None):
    graph, fixed = build_graph()
    frames = []
    with closing(graph):
        fixed["points"].from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
        fixed["weights"].from_numpy(np.array([1.5, 3.25, 1.5, -2, 4, 99, 88], np.float32))
        fixed["values"].fill(999)
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("buckets", graph, source_bindings=fixed)
            module.archive(str(archive))
        size = ti.ndarray(ti.i32, 1)
        bound = graph.bind(dict(size=size))
        for raw in (7, 4, 0, 9, 4):
            size.fill(raw)
            graph.submit(bound).wait()
            result = {key: fixed[key].to_numpy().tolist() for key in (
                "target", "order", "offsets", "sums", "peaks", "slots", "ids", "sum_status", "max_status",
            )}
            result["order"] = result["order"][:result["target"][0]]
            frames.append((raw, result, tuple(s.last_path for s in graph.execution_stats().segments)))
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    for request, data, paths in run(args.archive):
        print(request, data, paths)
