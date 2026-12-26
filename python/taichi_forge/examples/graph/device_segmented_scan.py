"""Allocate five record slots per group from changing device offsets."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.stable_bucket_indices import produce

SLOTS = 5


@ti.kernel
def gather(
    order: ti.types.ndarray(ti.i32, 1),
    state: ti.types.ndarray(ti.i32, 1),
    requests: ti.types.ndarray(ti.i32, 1),
    counts: ti.types.ndarray(ti.i32, 1),
):
    for i in range(7):
        if i < ti.device_extent_count(state):
            counts[i] = requests[order[i]]


@ti.kernel
def emit(
    offsets: ti.types.ndarray(ti.i32, 1),
    order: ti.types.ndarray(ti.i32, 1),
    starts: ti.types.ndarray(ti.i32, 1),
    totals: ti.types.ndarray(ti.i32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    points: ti.types.ndarray(ti.i32, 1),
    records: ti.types.ndarray(ti.i32, 1),
):
    for g in range(4):
        base = g * SLOTS
        for slot in range(SLOTS):
            records[base + slot] = -1
        if status[0] == 0:
            for i in range(offsets[g], offsets[g + 1]):
                end = totals[g]
                if i + 1 < offsets[g + 1]:
                    end = starts[i + 1]
                for slot in range(starts[i], end):
                    records[base + slot] = points[order[i]]


@ti.kernel
def consume(
    records: ti.types.ndarray(ti.i32, 1), totals: ti.types.ndarray(ti.i32, 1), sums: ti.types.ndarray(ti.i32, 1)
):
    # A rejected frame publishes all-zero totals.
    for g in range(4):
        result = 0
        for i in range(totals[g]):
            result += records[g * SLOTS + i]
        sums[g] = result


def build_graph():
    source, target = ti.DeviceExtent(7), ti.DeviceExtent(7)
    fixed = {
        name: ti.ndarray(ti.i32, n)
        for name, n in (
            ("keys", 7),
            ("offsets", 5),
            ("order", 7),
            ("requests", 7),
            ("counts", 7),
            ("starts", 7),
            ("totals", 4),
            ("status", 1),
            ("points", 7),
            ("records", 4 * SLOTS),
            ("sums", 4),
        )
    }
    fixed.update(source=source.state, target=target.state)
    builder = ti.graph.GraphBuilder()
    size = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "size", ti.i32, ndim=1)
    builder.dispatch(produce, size, fixed["keys"], source.state)
    builder.stable_bucket_indices(fixed["keys"], fixed["offsets"], fixed["order"], target, extent=source)
    builder.dispatch(gather, fixed["order"], target.state, fixed["requests"], fixed["counts"])
    builder.device_segmented_scan(
        fixed["counts"],
        fixed["offsets"],
        fixed["starts"],
        fixed["totals"],
        fixed["status"],
        extent=target,
        segment_capacity=SLOTS,
    )
    builder.dispatch(
        emit,
        fixed["offsets"],
        fixed["order"],
        fixed["starts"],
        fixed["totals"],
        fixed["status"],
        fixed["points"],
        fixed["records"],
    )
    builder.dispatch(consume, fixed["records"], fixed["totals"], fixed["sums"])
    return builder.compile(), fixed


def run(archive=None):
    graph, fixed = build_graph()
    size = ti.ndarray(ti.i32, 1)
    fixed["points"].from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
    frames = []
    with closing(graph):
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("allocate", graph, source_bindings=fixed)
            module.archive(str(archive))
        bound = graph.bind(dict(size=size))
        for name, n, first in (
            ("full", 7, 2),
            ("short", 4, 2),
            ("empty", 0, 2),
            ("too_many", 7, 3),
            ("overflow", 9, 2),
            ("recovered", 7, 2),
        ):
            size.from_numpy(np.array([n], np.int32))
            fixed["requests"].from_numpy(np.array([first, 1, 3, 4, 2, 9, 9], np.int32))
            graph.submit(bound).wait()
            state = fixed["target"].to_numpy()
            length = state[0]
            frames.append(
                (
                    name,
                    fixed["order"].to_numpy()[:length],
                    fixed["starts"].to_numpy()[:length],
                    fixed["totals"].to_numpy(),
                    fixed["records"].to_numpy().reshape(4, SLOTS),
                    fixed["sums"].to_numpy(),
                    int(fixed["status"].to_numpy()[0]),
                    state,
                    tuple(s.last_path for s in graph.execution_stats().segments),
                )
            )
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for name, order, starts, totals, records, sums, status, state, _ in run(args.archive):
        print(
            name,
            "state",
            state.tolist(),
            "status",
            status,
            "order",
            order.tolist(),
            "starts",
            starts.tolist(),
            "totals",
            totals.tolist(),
            "records",
            records.tolist(),
            "sums",
            sums.tolist(),
        )


if __name__ == "__main__":
    main()
