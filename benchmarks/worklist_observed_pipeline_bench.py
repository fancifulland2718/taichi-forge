"""Two device consumers of one worklist with observations at publication and between them.

All policies write a complete per-step device history. Hold the latest request
and exact records until the device tail completes. Use --only to isolate cold
costs. Queue counters are sampled in separate steps after timing.
"""
import argparse
import json
import os
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti

from worklist_publication_bench import BLOCK, CAPACITY, COUNTS, SCALAR, VECTOR, consume
from taichi_forge.graph._graph import _queue_submission_snapshot


@ti.kernel
def emit(values: VECTOR, extent: VECTOR, generated: SCALAR, overflow: SCALAR,
         limit: ti.i32, counts: VECTOR, step: SCALAR):
    for i in range(counts[step[None] % counts.shape[0]]):
        ti.algorithms.device_worklist_append(values, extent, generated, overflow, limit, step[None] * (CAPACITY + BLOCK) + i + 1)


@ti.kernel
def store(output: VECTOR, extent: VECTOR, step: SCALAR, history: VECTOR):
    ti.loop_config(block_dim=BLOCK)
    for i in range(CAPACITY):
        if i < ti.device_extent_count(extent):
            history[step[None] * CAPACITY + i] = output[i] + step[None]


@ti.kernel
def advance(step: SCALAR):
    step[None] += 1


def build(mode, counts, steps, placement):
    work = ti.algorithms.DeviceWorklist(CAPACITY, ti.i32)
    ports = work.graph_args("front")
    state = work.next_extent.dispatch_state(BLOCK) if mode == "explicit" else None
    graph = ti.graph.GraphBuilder()
    args = work.runtime_arguments("front", include_capacity=True)

    def port(name, shape):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    plan = port("counts", (len(counts),))
    step, output = port("step", ()), port("output", (CAPACITY,))
    history = port("history", (steps * CAPACITY,))
    args["step"].fill(0)
    args["counts"].from_numpy(np.asarray(counts, dtype=np.int32))
    args["history"].fill(-1)
    graph.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    graph.dispatch(emit, *ports.append_arguments(), plan, step)
    graph.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next(dispatch_state=state))
    handles = []

    def dispatch(kernel, *arguments):
        if mode == "masked":
            graph.dispatch(kernel, *arguments)
        else:
            handles.append(graph.dispatch_bounded(kernel, *arguments, extent=ports.next_extent,
                                                  capacity=CAPACITY, block_dim=BLOCK, launch_state=state))

    if placement == "both":
        ports.observe(graph, name="publish")
    dispatch(consume, ports.next_values, ports.next_extent, output)
    if placement != "tail":
        graph.observe(step, name="current")
    dispatch(store, output, ports.next_extent, step, history)
    if placement != "both":
        ports.observe(graph, name="publish")
    if placement == "tail":
        graph.observe(step, name="current")
    graph.dispatch(advance, step)
    graph.observe(step, name="end")
    compiled = graph.compile()
    return compiled, compiled.bind(args), args, ports, handles, work


def check(case, values, index, counts):
    assert values["current"]["step"] == index and values["end"]["step"] == index + 1
    stats = case[3].decode_observation(values["publish"])
    n = counts[index % len(counts)]
    assert stats.generation == index + 1
    assert stats.generated == n and stats.accepted == stats.winners == min(n, CAPACITY)
    assert stats.overflow == (n > CAPACITY) and stats.rejected == max(n - CAPACITY, 0)
    assert stats.conflicts == 0


def measure(case, exact, tail):
    graph, bound = case[:2]
    t0 = perf_counter_ns()
    assert graph.request_observation()
    display = graph.submit(bound, observations="requested")
    last = display
    held = []
    for _ in range(exact):
        last = graph.submit(bound)
        held.append(last)
    for _ in range(tail):
        last = graph.submit(bound, observations=False)
    t1 = perf_counter_ns()
    last.wait()
    t2 = perf_counter_ns()
    records = [ticket.observations() for ticket in reversed(held)]
    sample = graph.poll_observations()
    assert sample is not None and sample.sequence == display.sequence
    records.append(sample.values)
    t3 = perf_counter_ns()
    width = 1 + exact + tail
    return records, [(t1 - t0) / width, t2 - t1, t3 - t2, (t3 - t0) / width]


def window(graph, bound, capture):
    before, q = ti.runtime.stats(), _queue_submission_snapshot()
    ticket = graph.submit(bound, observations=capture)
    returned = ti.runtime.stats().synchronization.backend_waits
    ticket.wait()
    after, p = ti.runtime.stats(), _queue_submission_snapshot()
    if capture:
        ticket.observations()
    return dict(backend=after.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                fallback=after.graph.ordinary_fallbacks - before.graph.ordinary_fallbacks,
                submit_waits=returned - before.synchronization.backend_waits,
                tail_waits=after.synchronization.backend_waits - returned,
                queue={k: p[k] - v for k, v in q.items()} if q else {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ["auto", "consecutive", "explicit", "masked"]
    parser.add_argument("--only", choices=modes)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--exact", type=int, default=2)
    parser.add_argument("--tail", type=int, default=5)
    parser.add_argument("--placement", choices=("both", "middle", "tail"), default="both")
    schedules = dict(mixed=COUNTS, sparse=(0, 1, 7, 62, 0), dense=(CAPACITY, CAPACITY + 7, CAPACITY - 1))
    parser.add_argument("--schedule", choices=schedules, default="mixed")
    a = parser.parse_args()
    if min(a.exact, a.tail) < 0 or a.samples < 1:
        parser.error("use nonnegative exact and tail and positive samples")
    if a.only:
        modes = [a.only]
    counts = schedules[a.schedule]
    width = 1 + a.exact + a.tail
    steps = a.samples * width + 1
    if 3 * (steps + 2) * (CAPACITY + BLOCK) + steps + 2 > np.iinfo(np.int32).max:
        parser.error("history tags require fewer steps")
    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
    cases, rows, times = {}, {}, {}
    for mode in modes:
        policy = "reuse_consecutive" if mode == "consecutive" else "auto"
        start = perf_counter_ns()
        with patch.dict(os.environ, TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY=policy):
            case = cases[mode] = build(mode, counts, steps + 2, a.placement)
        ready = perf_counter_ns()
        first = case[0].submit(case[1]).observations()
        warm = perf_counter_ns()
        check(case, first, 0, counts)
        rows[mode] = dict(build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1000, residency=[])
        times[mode] = []
    rng = random.Random(306)
    for batch in range(a.samples):
        rng.shuffle(modes)
        for mode in modes:
            records, costs = measure(cases[mode], a.exact, a.tail)
            times[mode].append(costs)
            for offset, values in enumerate(reversed(records)):
                check(cases[mode], values, 1 + batch * width + offset, counts)
            if batch + 1 in (1, 12, a.samples // 2, a.samples):
                memory = cases[mode][0].execution_stats().memory
                rows[mode]["residency"].append((batch + 1, memory.persistent_bytes, memory.observation_arena_slots))
    for mode, (graph, bound, args, ports, handles, work) in cases.items():
        assert args["step"][None] == steps
        data = args["history"].to_numpy().reshape(-1, CAPACITY)
        for i in range(steps):
            n = counts[i % len(counts)]
            active = min(n, CAPACITY)
            assert np.all(data[i, active:] == -1)
            values = data[i, :active] - i - 3 * i * (CAPACITY + BLOCK)
            assert np.all((values > 0) & (values <= n * 3) & (values % 3 == 0))
            assert np.unique(values).size == active
        stats = graph.latest_observation_stats()
        assert stats["delivered"] == a.samples and not (stats["skipped"] or stats["pending"] or stats["request_pending"])
        mem = graph.execution_stats().memory
        records = 1 + a.samples * (1 + a.exact)
        assert mem.observation_materializations == records and mem.observation_host_readback_bytes == records * 36
        row = rows[mode]
        us = np.array(times[mode]) / 1000
        row.update(prepare=[h.capabilities.preparation_dispatches for h in handles],
                   packets=[h.workspace_bytes for h in handles], waits=mem.observation_arena_waits,
                   storage_waits=mem.internal_storage_waits, host=mem.observation_host_readback_bytes,
                   p50=np.median(us, axis=0).tolist(), p95=np.percentile(us, 95, axis=0).tolist(),
                   inclusive_us=(row["build_ms"] * 1000 + row["first_us"] + us[:, -1].sum() * width) / steps,
                   off=window(graph, bound, False), on=window(graph, bound, True))
        graph.close()
    print(json.dumps(dict(config=vars(a), steps=steps, rows=rows)))


if __name__ == "__main__":
    main()
