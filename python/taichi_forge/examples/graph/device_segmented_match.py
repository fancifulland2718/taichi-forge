"""Carry caller-owned history across changes in group membership and order."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


@ti.kernel
def gather_ids(
    ids: ti.types.ndarray(ti.i32, 1),
    order: ti.types.ndarray(ti.i32, 1),
    state: ti.types.ndarray(ti.i32, 1),
    current_ids: ti.types.ndarray(ti.i32, 1),
):
    for i in range(6):
        if i < ti.device_extent_count(state):
            current_ids[i] = ids[order[i]]
        else:
            current_ids[i] = 0


@ti.kernel
def transfer(
    current_to_previous: ti.types.ndarray(ti.i32, 1),
    previous_to_current: ti.types.ndarray(ti.i32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    previous_state: ti.types.ndarray(ti.i32, 1),
    current_state: ti.types.ndarray(ti.i32, 1),
    history: ti.types.ndarray(ti.i32, 1),
    inherited: ti.types.ndarray(ti.i32, 1),
    updated: ti.types.ndarray(ti.i32, 1),
    exited: ti.types.ndarray(ti.i32, 1),
):
    for i in range(6):
        inherited[i] = 0
        updated[i] = 0
        if status[0] == 0 and i < ti.device_extent_count(current_state):
            old = current_to_previous[i]
            value = 0
            if old >= 0:
                value = history[old]
            inherited[i] = value
            updated[i] = value + 1
    for j in range(7):
        exited[j] = 0
        if status[0] == 0 and j < ti.device_extent_count(previous_state):
            exited[j] = ti.cast(previous_to_current[j] < 0, ti.i32)


@ti.kernel
def save_history(
    current_ids: ti.types.ndarray(ti.i32, 1),
    current_offsets: ti.types.ndarray(ti.i32, 1),
    current_state: ti.types.ndarray(ti.i32, 1),
    updated: ti.types.ndarray(ti.i32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    previous_ids: ti.types.ndarray(ti.i32, 1),
    previous_offsets: ti.types.ndarray(ti.i32, 1),
    previous_state: ti.types.ndarray(ti.i32, 1),
    history: ti.types.ndarray(ti.i32, 1),
):
    # A separate dispatch runs after all reads of the old history. This example
    # reserves seven history entries for at most six current records.
    for writer in range(1):
        if status[0] == 0:
            size = ti.device_extent_count(current_state)
            for i in range(7):
                if i < size:
                    previous_ids[i] = current_ids[i]
                    history[i] = updated[i]
                else:
                    previous_ids[i] = 0
                    history[i] = 0
            for g in range(5):
                previous_offsets[g] = current_offsets[g]
            ti.device_extent_publish(previous_state, 7, size)


def build_graph():
    source, previous, current = ti.DeviceExtent(6), ti.DeviceExtent(7), ti.DeviceExtent(6)
    fixed = {
        name: ti.ndarray(ti.i32, n)
        for name, n in (
            ("keys", 6),
            ("ids", 6),
            ("order", 6),
            ("current_ids", 6),
            ("current_offsets", 5),
            ("previous_ids", 7),
            ("previous_offsets", 5),
            ("history", 7),
            ("current_to_previous", 6),
            ("previous_to_current", 7),
            ("status", 1),
            ("inherited", 6),
            ("updated", 6),
            ("exited", 7),
        )
    }
    fixed.update(source_state=source.state, previous_state=previous.state, current_state=current.state)
    builder = ti.graph.GraphBuilder()
    builder.stable_bucket_indices(fixed["keys"], fixed["current_offsets"], fixed["order"], current, extent=source)
    builder.dispatch(gather_ids, fixed["ids"], fixed["order"], current.state, fixed["current_ids"])
    builder.device_segmented_match(
        fixed["previous_ids"],
        fixed["previous_offsets"],
        fixed["current_ids"],
        fixed["current_offsets"],
        fixed["current_to_previous"],
        fixed["previous_to_current"],
        fixed["status"],
        previous_extent=previous,
        current_extent=current,
    )
    builder.dispatch(
        transfer,
        fixed["current_to_previous"],
        fixed["previous_to_current"],
        fixed["status"],
        previous.state,
        current.state,
        fixed["history"],
        fixed["inherited"],
        fixed["updated"],
        fixed["exited"],
    )
    builder.dispatch(
        save_history,
        fixed["current_ids"],
        fixed["current_offsets"],
        current.state,
        fixed["updated"],
        fixed["status"],
        fixed["previous_ids"],
        fixed["previous_offsets"],
        previous.state,
        fixed["history"],
    )
    return builder.compile(), fixed, source, previous


def run(archive=None):
    graph, fixed, source, previous = build_graph()
    previous.set(5)
    for key, data in dict(
        previous_ids=[40, 10, 20, 40, 70, 0, 0],
        previous_offsets=[0, 2, 4, 4, 5],
        history=[400, 100, 200, 440, 700, 0, 0],
    ).items():
        fixed[key].from_numpy(np.array(data, np.int32))
    frames = []
    with closing(graph):
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("history", graph, source_bindings=fixed)
            module.archive(str(archive))
        bound = graph.bind({})
        for name, n, keys, ids in (
            ("full", 5, [0, 1, 0, 2, 0, -1], [10, 40, 50, 70, 40, 0]),
            ("duplicate", 3, [0, 1, 0, 2, 0, -1], [10, 40, 10, 70, 40, 0]),
            ("overflow", 7, [0, 1, 0, 2, 0, -1], [10, 40, 50, 70, 40, 0]),
            ("short", 4, [0, 2, 0, 1, 0, 0], [40, 70, 50, 40, 99, 99]),
            ("empty", 0, [0] * 6, [77] * 6),
            ("new", 2, [0, 1, 0, 0, 0, 0], [-1, 40, 0, 0, 0, 0]),
        ):
            source.set(n)
            fixed["keys"].from_numpy(np.array(keys, np.int32))
            fixed["ids"].from_numpy(np.array(ids, np.int32))
            graph.submit(bound).wait()
            data = {
                key: buffer.to_numpy().tolist() for key, buffer in fixed.items() if key not in ("keys", "ids", "order")
            }
            frames.append((name, data, tuple(s.last_path for s in graph.execution_stats().segments)))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for name, data, _ in run(args.archive):
        print(
            name,
            "status",
            data["status"][0],
            "to previous",
            data["current_to_previous"],
            "to current",
            data["previous_to_current"],
            "inherited",
            data["inherited"],
            "history",
            data["history"],
        )


if __name__ == "__main__":
    main()
