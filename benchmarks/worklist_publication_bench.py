"""Vulkan worklist publication through an intervening dispatch.

Run from a built checkout. Use --samples 9 --rounds 100 for steady state.
One sample batches submissions and waits only on its final ticket. Queue
counters are collected separately and cover the whole device window.
"""

import argparse
import json
import os
import random
import time
from unittest.mock import patch

import numpy as np

import taichi_forge as ti
from taichi_forge.graph._graph import _queue_submission_snapshot

CAPACITY = 4097
BLOCK = 64
COUNTS = (0, 1, 63, 64, 65, 201, CAPACITY, CAPACITY + 13, 7)
VECTOR = ti.types.ndarray(dtype=ti.i32, ndim=1)
SCALAR = ti.types.ndarray(dtype=ti.i32, ndim=0)


@ti.kernel
def produce(values: VECTOR, extent: VECTOR, generated: SCALAR, overflow: SCALAR, limit: ti.i32, count: ti.i32):
    for i in range(count):
        ti.algorithms.device_worklist_append(values, extent, generated, overflow, limit, i + 1)


@ti.kernel
def publish(destination: VECTOR, count: ti.i32):
    for _ in range(1):
        destination[0] = count


@ti.kernel
def consume(values: VECTOR, extent: VECTOR, output: VECTOR):
    ti.loop_config(block_dim=BLOCK)
    for i in range(CAPACITY):
        if i < ti.device_extent_count(extent):
            output[i] = values[i] * 3


def build(mode):
    work = ti.algorithms.DeviceWorklist(CAPACITY, ti.i32)
    ports = work.graph_args("front")
    state = work.next_extent.dispatch_state(BLOCK) if mode == "explicit" else None
    count = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    output = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.i32, ndim=1)
    side = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "side", ti.i32, ndim=1)
    graph = ti.graph.GraphBuilder()
    graph.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    graph.dispatch(produce, *ports.append_arguments(), count)
    graph.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next(dispatch_state=state))
    if mode == "write":
        graph.dispatch(publish, ports.next_extent, count)
    elif mode != "adjacent":
        graph.dispatch(publish, side, count)
    payload = (consume, ports.next_values, ports.next_extent, output)
    handle = None
    if mode == "masked":
        graph.dispatch(*payload)
    else:
        handle = graph.dispatch_bounded(
            *payload, extent=ports.next_extent, capacity=CAPACITY, block_dim=BLOCK, launch_state=state
        )
    compiled = graph.compile()
    bindings = work.runtime_arguments("front", include_capacity=True)
    bindings.update(output=ti.ndarray(ti.i32, shape=CAPACITY), count=1)
    if mode not in ("write", "adjacent"):
        bindings["side"] = work.next_extent.state if mode == "alias" else ti.ndarray(ti.i32, shape=2)
    return compiled, bindings, work, handle


def sample(graph, args, rounds):
    start = time.perf_counter_ns()
    for i in range(rounds):
        args["count"] = COUNTS[i % len(COUNTS)]
        ticket = graph.submit(args)
    end = time.perf_counter_ns()
    ticket.wait()
    done = time.perf_counter_ns()
    return ((end - start) / rounds / 1000, (done - start) / rounds / 1000, (done - end) / 1000)


def verify(graph, args, work, _):
    for count in COUNTS:
        args["output"].fill(-1)
        args["count"] = count
        graph.submit(args).wait()
        active = min(count, CAPACITY)
        snapshot = work.next_extent.snapshot()
        assert snapshot.count == active and snapshot.overflow == (count > CAPACITY)
        output = args["output"].to_numpy()
        assert np.all(output[active:] == -1)
        accepted = work.next_values.to_numpy()[:active]
        np.testing.assert_array_equal(output[:active], accepted * 3)
        assert len(np.unique(accepted)) == active
        assert np.all((accepted >= 1) & (accepted <= count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=90)
    parser.add_argument("--samples", type=int, default=9)
    options = parser.parse_args()
    if min(options.rounds, options.samples) < 1:
        parser.error("rounds and samples must be positive")
    ti.init(arch=ti.vulkan, offline_cache=False, enable_fallback=False)
    modes = ["adjacent", "independent", "consecutive", "explicit", "masked", "write", "alias"]
    cases = {}
    rows = {}
    results = {}
    for mode in modes:
        start = time.perf_counter_ns()
        policy = "reuse_consecutive" if mode == "consecutive" else "auto"
        with patch.dict(os.environ, TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY=policy):
            cases[mode] = case = build(mode)
        row = rows[mode] = {"build_ms": (time.perf_counter_ns() - start) / 1e6}
        row["first_completed_us"] = sample(*case[:2], 1)[1]
        verify(*case)
        sample(*case[:2], options.rounds)
        results[mode] = []
    rng = random.Random(123)
    for _ in range(options.samples):
        rng.shuffle(modes)
        for mode in modes:
            results[mode].append(sample(*cases[mode][:2], options.rounds))
    for mode, (graph, args, _, handle) in cases.items():
        row = rows[mode]
        before = _queue_submission_snapshot()
        initial_waits = ti.runtime.stats().synchronization.backend_waits
        ticket = graph.submit(args)
        submitted_waits = ti.runtime.stats().synchronization.backend_waits
        ticket.wait()
        completed_waits = ti.runtime.stats().synchronization.backend_waits
        after = _queue_submission_snapshot()
        if None not in (initial_waits, submitted_waits, completed_waits):
            row["submit_backend_waits"] = submitted_waits - initial_waits
            row["tail_backend_waits"] = completed_waits - submitted_waits
        if before is not None and after is not None:
            row["device_window"] = {k: after[k] - v for k, v in before.items()}
        stats = graph.execution_stats()
        row.update(
            logical_dispatches=stats.dispatch_count,
            compiled_tasks=stats.compiled_task_count,
            persistent_argument_bytes=sum(s.persistent_argument_bytes for s in stats.segments),
            path=stats.execution_path,
            reserved_prepare=handle.capabilities.preparation_dispatches if handle else None,
            packet_bytes=handle.workspace_bytes if handle else 0,
            selected_prepare_skips=[s.get("publication_prepare_skips", 0) for s in graph._graph_stats],
        )
        for index, name in enumerate(("return_us_per_step", "complete_us_per_step", "batch_tail_us")):
            column = np.array(results[mode])[:, index]
            row[name] = dict(zip(("p50", "p95"), np.percentile(column, (50, 95)).tolist()))
    print(json.dumps(dict(rounds=options.rounds, samples=options.samples, rows=rows), indent=2))


if __name__ == "__main__":
    main()
