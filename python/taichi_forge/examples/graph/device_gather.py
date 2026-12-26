"""Gather two columns in bucket order, then reduce and select IDs on device."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.stable_bucket_indices import produce


@ti.kernel
def select_ids(
    slots: ti.types.ndarray(ti.i32, 1),
    packed_ids: ti.types.ndarray(ti.i32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    winners: ti.types.ndarray(ti.i32, 1),
):
    for group in range(4):
        point = -1
        if status[0] == 0 and slots[group] >= 0:
            point = packed_ids[slots[group]]
        winners[group] = point


def build_graph():
    source, selected, packed = (ti.DeviceExtent(7) for _ in range(3))
    fixed = {key: ti.ndarray(ti.i32, n) for key, n in (
        ("keys", 7), ("order", 7), ("offsets", 5), ("points", 7), ("packed_ids", 7),
        ("slots", 4), ("winners", 4), ("status", 1), ("sum_status", 1), ("max_status", 1),
    )}
    fixed.update(source=source.state, selected=selected.state, packed=packed.state,
                 weights=ti.ndarray(ti.f32, 7), values=ti.ndarray(ti.f32, 7),
                 sums=ti.ndarray(ti.f32, 4), peaks=ti.ndarray(ti.f32, 4))
    size = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "size", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(produce, size, fixed["keys"], source.state)
    builder.stable_bucket_indices(fixed["keys"], fixed["offsets"], fixed["order"], selected, extent=source)
    builder.device_gather(
        (fixed["points"], fixed["weights"]), fixed["order"], (fixed["packed_ids"], fixed["values"]),
        packed, fixed["status"], source_extent=source, index_extent=selected,
    )
    builder.device_segmented_reduce(
        fixed["values"], fixed["offsets"], fixed["sums"], fixed["sum_status"], extent=packed
    )
    builder.device_segmented_reduce(
        fixed["values"], fixed["offsets"], fixed["peaks"], fixed["max_status"],
        extent=packed, op="max", indices=fixed["slots"],
    )
    builder.dispatch(select_ids, fixed["slots"], fixed["packed_ids"], fixed["max_status"], fixed["winners"])
    return builder.compile(), fixed


def run(archive=None):
    graph, fixed = build_graph()
    frames = []
    with closing(graph):
        fixed["points"].from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
        fixed["weights"].from_numpy(np.array([1.5, 3.25, 1.5, -2, 4, 99, 88], np.float32))
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("gather", graph, source_bindings=fixed)
            module.archive(str(archive))
        size = ti.ndarray(ti.i32, 1)
        bound = graph.bind(dict(size=size))
        for raw in (7, 4, 0, 9, 4):
            size.fill(raw)
            graph.submit(bound).wait()
            data = {key: fixed[key].to_numpy().tolist() for key in (
                "order", "selected", "packed", "status", "packed_ids", "values", "sum_status", "max_status",
                "sums", "slots", "winners",
            )}
            data["order"] = data["order"][:data["selected"][0]]
            frames.append((raw, data, tuple(s.last_path for s in graph.execution_stats().segments)))
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    for request, result, paths in run(args.archive):
        print(request, result, paths)
