"""Read one exact frontier result while continuing the same device schedule.

A batch fills the ring, then admits one more exact submission or replaces a
completed display. The oldest ticket is consumed on a worker. All exact
records and the newest requested display must be delivered. The batch ends
only after the worker, remaining tickets, device tail and poll have finished.

The default runs without hooks. --pause-ms models a descheduled reader at
the chosen boundary and synchronizes entry to it, not normal runtime cost.
--inline reads on the submitting thread instead. Use separate processes for
cold costs. Timings in microseconds, normalized by all steps except where
the key names a single operation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
import threading
from time import perf_counter_ns, sleep
from unittest.mock import patch

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import build, check_entry, kernels, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="vulkan")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--tail", type=int, default=6)
    parser.add_argument("--pressure", choices=("exact", "display"), default="display")
    parser.add_argument("--mode", choices=("reader", "reader_public", "reader_unrolled"), default="reader")
    parser.add_argument("--inline", action="store_true")
    parser.add_argument("--pause-ms", type=float, default=0)
    parser.add_argument("--boundary", choices=("copy", "decode"), default="copy")
    a = parser.parse_args()
    if a.samples < 1 or a.tail < 0 or not 0 <= a.pause_ms <= 1000:
        parser.error("use positive samples, nonnegative tail and 0..1000 ms pause")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    capacity = int(os.environ.get("TI_GRAPH_OBSERVATION_SLOTS", "4"))
    if capacity < 2:
        parser.error("use at least two observation slots")
    side, budget = 128, 16
    schedule = list(range(7))
    refs = [reference(side, budget, kind) for kind in schedule]
    display = a.pressure == "display"
    width = capacity + 1 + a.tail
    steps = 1 + width * a.samples
    start = perf_counter_ns()
    graph, bound, args = build(a.mode, kernels(side), side, budget, schedule, steps + len(refs),
                               maskable=True, early_history=True, entry=True)
    arena = graph._instance._observation_arena
    assert capacity == arena.capacity
    ready = perf_counter_ns()
    first = graph.submit(bound).observations()
    warm = perf_counter_ns()

    def check(values, step):
        i = step % len(refs)
        check_entry(values, a.mode, side, schedule[i])
        r = values["display"]
        assert r["generation"] == step
        assert tuple(r[k] for k in ("depth", "active", "status", "total")) == refs[i][0]

    check(first, 0)
    entered = threading.Event()
    target = "_read_slot" if a.boundary == "copy" else "_decode"
    original = getattr(arena, target)

    def delayed(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            sleep(a.pause_ms * 0.001)
        return original(*args, **kwargs)

    hook = patch.object(arena, target, delayed) if a.pause_ms else nullcontext()
    timings, residency = [], []
    with hook, (nullcontext() if a.inline else ThreadPoolExecutor(max_workers=1)) as pool:
        if pool:
            pool.submit(lambda: None).result()
        for batch in range(a.samples):
            base = 1 + batch * width
            entered.clear()
            begin = perf_counter_ns()
            held = [graph.submit(bound) for _ in range(capacity - int(display))]
            if display:
                # A ready replaceable display is independent of the exact read.
                graph.submit(bound, observations="latest").wait()
                assert graph.request_observation()
            else:
                held[-1].wait()
            if pool:
                future = pool.submit(held[0].observations)
                if a.pause_ms and not entered.wait(5):
                    future.result(timeout=5)
                    raise RuntimeError("reader did not reach the selected boundary")
            else:
                oldest = held[0].observations()
            t0 = perf_counter_ns()
            next_ticket = graph.submit(bound, observations="requested" if display else True)
            returned = perf_counter_ns()
            tail = next_ticket
            for _ in range(a.tail):
                tail = graph.submit(bound, observations=False)
            submitted = perf_counter_ns()
            tail.wait()
            completed = perf_counter_ns()
            if display:
                sample = graph.poll_observations()
                assert sample is not None and sample.sequence == next_ticket.sequence
                current = sample.values
            else:
                current = next_ticket.observations()
            others = [t.observations() for t in reversed(held[1:])]
            if pool:
                oldest = future.result(timeout=5)
            end = perf_counter_ns()
            timings.append(((returned - t0) / 1000, (submitted - begin) / width / 1000,
                            (completed - submitted) / 1000, (end - completed) / 1000, (end - begin) / width / 1000))
            check(oldest, base)
            for offset, result in enumerate(reversed(others), 1):
                check(result, base + offset)
            check(current, base + capacity)
            if batch + 1 in (1, 12, a.samples // 2, a.samples):
                memory = graph.execution_stats().memory
                residency.append((batch + 1, memory.persistent_bytes, memory.observation_arena_slots))

    memory = graph.execution_stats().memory
    samples = 1 + a.samples * (capacity + 1 - int(display))
    assert memory.observation_arena_slots == capacity
    assert memory.observation_materializations == samples
    assert memory.observation_host_readback_bytes == 24 * samples
    stats = graph.latest_observation_stats()
    assert stats["delivered"] == a.samples * int(display) and not stats["pending"] and not stats["skipped"]
    assert not stats["request_pending"]
    for i in range(steps, steps + len(refs)):
        check(graph.submit(bound).observations(), i)
        np.testing.assert_array_equal(args["distance"].to_numpy(), refs[i % len(refs)][1])
    expected = [refs[i % len(refs)][0] for i in range(steps + len(refs))]
    np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
    graph.close()
    costs = np.asarray(timings)
    print(json.dumps(dict(config=vars(a), steps=steps, records=samples, host=memory.observation_host_readback_bytes,
                          storage_waits=memory.internal_storage_waits, slot_waits=memory.observation_arena_waits,
                          residency=residency, build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1000,
                          columns=["next_submit", "producer", "batch_tail", "batch_drain", "whole"],
                          p50=np.median(costs, axis=0).tolist(), p95=np.percentile(costs, 95, axis=0).tolist(),
                          inclusive_us=((warm - start) / 1000 + costs[:, -1].sum() * width) / steps)))


if __name__ == "__main__":
    main()
