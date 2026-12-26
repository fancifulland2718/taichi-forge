"""Combine contributions, update each record once and return the result to every source."""

import argparse

import numpy as np
import taichi_forge as ti


@ti.kernel
def update_once(
    current_to_previous: ti.types.ndarray(ti.i32, 1),
    sums: ti.types.ndarray(ti.i32, 1),
    output_state: ti.types.ndarray(ti.i32, 1),
    match_status: ti.types.ndarray(ti.i32, 1),
    history: ti.types.ndarray(ti.i32, 1),
    updated: ti.types.ndarray(ti.i32, 1),
):
    for i in range(6):
        updated[i] = 0
        if match_status[0] == 0 and i < ti.device_extent_count(output_state):
            old = current_to_previous[i]
            value = sums[i]
            if old >= 0:
                value = ti.bit_cast(ti.bit_cast(history[old], ti.u32) + ti.bit_cast(value, ti.u32), ti.i32)
            updated[i] = value


@ti.kernel
def scatter_back(
    inverse: ti.types.ndarray(ti.i32, 1),
    updated: ti.types.ndarray(ti.i32, 1),
    match_status: ti.types.ndarray(ti.i32, 1),
    returned: ti.types.ndarray(ti.i32, 1),
):
    for i in range(8):
        returned[i] = 0
        if match_status[0] == 0 and inverse[i] >= 0:
            returned[i] = updated[inverse[i]]


@ti.kernel
def save_history(
    unique_ids: ti.types.ndarray(ti.i32, 1),
    output_offsets: ti.types.ndarray(ti.i32, 1),
    output_state: ti.types.ndarray(ti.i32, 1),
    updated: ti.types.ndarray(ti.i32, 1),
    match_status: ti.types.ndarray(ti.i32, 1),
    previous_ids: ti.types.ndarray(ti.i32, 1),
    previous_offsets: ti.types.ndarray(ti.i32, 1),
    previous_state: ti.types.ndarray(ti.i32, 1),
    history: ti.types.ndarray(ti.i32, 1),
):
    # Match rejects an overflowing output extent. Only a successful match
    # (including a real empty frame) replaces the previous snapshot.
    for writer in range(1):
        if match_status[0] == 0:
            for i in range(6):
                previous_ids[i] = unique_ids[i]
                history[i] = updated[i]
            for g in range(5):
                previous_offsets[g] = output_offsets[g]
            ti.device_extent_publish(previous_state, 6, ti.device_extent_count(output_state))


def _frames():
    ids = [40, -1, 40, 10, 40, 7, 40, -1]
    offsets = [0, 4, 4, 7, 8]
    values = [2, 3, 5, 7, 11, 13, 17, 19]
    return (
        ("full", [8, 0], offsets, ids),
        ("capacity", [8, 0], offsets, ids[:6] + [41, -1]),
        ("overflow", [8, 1], offsets, ids),
        ("length", [-1, 0], offsets, ids),
        ("offsets", [8, 0], [0, 4, 3, 7, 8], ids),
        ("recover", [4, 0], [0, 3, 3, 4, 4], [10, 40, 40, 40] + [0] * 4),
        ("empty", [0, 0], [0] * 5, ids),
        ("restart", [1, 0], [0, 1, 1, 1, 1], ids),
    ), values


def run(archive=None, *, eager=False):
    if eager and archive:
        raise ValueError("Select graph execution to export the example")
    source, output, previous = ti.DeviceExtent(8), ti.DeviceExtent(6), ti.DeviceExtent(6)
    fixed = {
        name: ti.ndarray(ti.i32, n)
        for name, n in (
            ("ids", 8),
            ("offsets", 5),
            ("values", 8),
            ("unique_ids", 6),
            ("output_offsets", 5),
            ("counts", 6),
            ("sums", 6),
            ("inverse", 8),
            ("status", 1),
            ("previous_ids", 6),
            ("previous_offsets", 5),
            ("history", 6),
            ("current_to_previous", 6),
            ("previous_to_current", 6),
            ("match_status", 1),
            ("updated", 6),
            ("returned", 8),
        )
    }
    fixed.update(input_state=source.state, output_state=output.state, previous_state=previous.state)
    frames, values = _frames()
    for key, data in dict(
        previous_ids=[10, 40, 7, 40, 0, 0],
        previous_offsets=[0, 2, 2, 4, 4],
        history=[100, 400, 70, 440, 0, 0],
        previous_state=[4, 0],
        values=values,
    ).items():
        fixed[key].from_numpy(np.array(data, np.int32))

    def pipeline(builder=None):
        ops = builder if builder is not None else ti.algorithms
        dispatch = builder.dispatch if builder is not None else _launch
        ops.device_segmented_coalesce(
            fixed["ids"],
            fixed["offsets"],
            fixed["values"],
            fixed["unique_ids"],
            fixed["output_offsets"],
            fixed["counts"],
            fixed["sums"],
            fixed["inverse"],
            fixed["status"],
            extent=source,
            output_extent=output,
        )
        ops.device_segmented_match(
            fixed["previous_ids"],
            fixed["previous_offsets"],
            fixed["unique_ids"],
            fixed["output_offsets"],
            fixed["current_to_previous"],
            fixed["previous_to_current"],
            fixed["match_status"],
            previous_extent=previous,
            current_extent=output,
        )
        dispatch(
            update_once,
            fixed["current_to_previous"],
            fixed["sums"],
            output.state,
            fixed["match_status"],
            fixed["history"],
            fixed["updated"],
        )
        dispatch(scatter_back, fixed["inverse"], fixed["updated"], fixed["match_status"], fixed["returned"])
        dispatch(
            save_history,
            fixed["unique_ids"],
            fixed["output_offsets"],
            output.state,
            fixed["updated"],
            fixed["match_status"],
            fixed["previous_ids"],
            fixed["previous_offsets"],
            previous.state,
            fixed["history"],
        )

    def _launch(kernel, *args):
        kernel(*args)

    results = []
    graph = None
    if not eager:
        builder = ti.graph.GraphBuilder()
        pipeline(builder)
        graph = builder.compile()
    try:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("contributions", graph, source_bindings=fixed)
            module.archive(str(archive))
        if graph is not None:
            bound = graph.bind({})
        for name, state, offsets, ids in frames:
            for key, data in dict(input_state=state, offsets=offsets, ids=ids).items():
                fixed[key].from_numpy(np.array(data, np.int32))
            if eager:
                pipeline()
                ti.sync()
                paths = ("eager",)
            else:
                graph.submit(bound).wait()
                paths = tuple(s.last_path for s in graph.execution_stats().segments)
            results.append((name, {k: a.to_numpy().tolist() for k, a in fixed.items()}, paths))
    finally:
        if graph is not None:
            graph.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for name, data, _ in run(args.archive, eager=args.eager):
        print(
            name,
            "status",
            data["status"][0],
            "sums",
            data["sums"],
            "history",
            data["history"],
            "returned",
            data["returned"],
        )


if __name__ == "__main__":
    main()
