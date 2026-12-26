"""Share 13 slots across four buckets and recover each record's original point."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.device_segmented_scan import gather
from taichi_forge.examples.graph.stable_bucket_indices import produce


@ti.kernel
def emit(
    item_groups: ti.types.ndarray(ti.i32, 1),
    offsets: ti.types.ndarray(ti.i32, 1),
    record_groups: ti.types.ndarray(ti.i32, 1),
    record_state: ti.types.ndarray(ti.i32, 1),
    sources: ti.types.ndarray(ti.i32, 1),
    ordinals: ti.types.ndarray(ti.i32, 1),
    order: ti.types.ndarray(ti.i32, 1),
    points: ti.types.ndarray(ti.i32, 1),
    ids: ti.types.ndarray(ti.i32, 1),
    tags: ti.types.ndarray(ti.i32, 1),
):
    # The bucket operation provides boundaries in [0, 7], including repeats.
    for g in range(5):
        record_groups[g] = offsets[item_groups[g]]
    for j in range(13):
        if j < ti.device_extent_count(record_state):
            # sources indexes the bucketed sequence. order maps back to points.
            point = points[order[sources[j]]]
            ids[j] = point
            tags[j] = point * 10 + ordinals[j]
        else:
            ids[j] = -1
            tags[j] = -1


def append_records(builder):
    """Append the bucket, expansion and point-tag stages for a downstream consumer."""
    source, items, records = ti.DeviceExtent(7), ti.DeviceExtent(7), ti.DeviceExtent(13)
    fixed = {
        name: ti.ndarray(ti.i32, n)
        for name, n in (
            ("keys", 7),
            ("item_groups", 5),
            ("order", 7),
            ("requests", 7),
            ("counts", 7),
            ("offsets", 8),
            ("status", 1),
            ("sources", 13),
            ("ordinals", 13),
            ("points", 7),
            ("record_groups", 5),
            ("ids", 13),
            ("tags", 13),
        )
    }
    fixed.update(source=source.state, items=items.state, records=records.state)
    size = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "size", ti.i32, ndim=1)
    builder.dispatch(produce, size, fixed["keys"], source.state)
    builder.stable_bucket_indices(fixed["keys"], fixed["item_groups"], fixed["order"], items, extent=source)
    builder.dispatch(gather, fixed["order"], items.state, fixed["requests"], fixed["counts"])
    builder.expand_counts(
        fixed["counts"],
        fixed["offsets"],
        records,
        fixed["status"],
        extent=items,
        sources=fixed["sources"],
        ordinals=fixed["ordinals"],
    )
    builder.dispatch(
        emit,
        fixed["item_groups"],
        fixed["offsets"],
        fixed["record_groups"],
        records.state,
        fixed["sources"],
        fixed["ordinals"],
        fixed["order"],
        fixed["points"],
        fixed["ids"],
        fixed["tags"],
    )
    return fixed, records


def build_graph():
    builder = ti.graph.GraphBuilder()
    fixed, records = append_records(builder)
    fixed.update(prefix=ti.ndarray(ti.i32, 13), sums=ti.ndarray(ti.i32, 4), scan_status=ti.ndarray(ti.i32, 1))
    builder.device_segmented_scan(
        fixed["ids"], fixed["record_groups"], fixed["prefix"], fixed["sums"], fixed["scan_status"], extent=records
    )
    return builder.compile(), fixed


def run(archive=None):
    graph, fixed = build_graph()
    size = ti.ndarray(ti.i32, 1)
    fixed["points"].from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
    frames = []
    with closing(graph):
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("expand", graph, source_bindings=fixed)
            module.archive(str(archive))
        bound = graph.bind(dict(size=size))
        for name, n, first in (
            ("full", 7, 2),
            ("exact", 7, 3),
            ("too_many", 7, 4),
            ("short", 4, 2),
            ("empty", 0, 2),
            ("zero_item", 7, 0),
            ("negative", 7, -1),
            ("overflow", 9, 2),
            ("recovered", 7, 2),
        ):
            size.from_numpy(np.array([n], np.int32))
            fixed["requests"].from_numpy(np.array([first, 1, 3, 4, 2, 9, 9], np.int32))
            graph.submit(bound).wait()
            data = {k: v.to_numpy().tolist() for k, v in fixed.items()}
            frames.append((name, data, tuple(s.last_path for s in graph.execution_stats().segments)))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for name, data, _ in run(args.archive):
        n = data["items"][0]
        print(
            name,
            "status",
            data["status"][0],
            "records",
            data["records"],
            "offsets",
            data["offsets"][: n + 1],
            "groups",
            data["record_groups"],
            "sums",
            data["sums"],
        )


if __name__ == "__main__":
    main()
