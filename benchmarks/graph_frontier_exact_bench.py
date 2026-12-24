"""Measure lossless frontier consumers, including pressure from unread tickets.

All modes must deliver both snapshots for every selected generation. Serial
keeps inline capture but serializes on the original private reduction. Public
makes the caller own that scalar. Unrolled also replaces WHILE with a fixed
hand schedule. Reader additionally publishes the count to device history.
Each batch waits for the last traversal then consumes exact tickets backwards.
Use --only to charge a single implementation for all cold preparation.
"""
import argparse
import json
import random
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import build, check_entry, kernels, reference


def hold_exact(case, start, count, check):
    """Keep exact tickets across a stalled request and a display restart."""
    import tracemalloc

    graph, bound, _ = case
    before = graph.execution_stats().memory
    if count < before.observation_arena_capacity:
        raise ValueError("--hold must fill the entire observation ring")
    tracemalloc.start()
    try:
        tickets = [graph.submit(bound) for _ in range(count)]
        tickets[-1].wait()
        held, peak = tracemalloc.get_traced_memory()
        full = graph.execution_stats().memory
        slots = full.observation_arena_slots
        spills = full.observation_materializations - before.observation_materializations
        assert slots == before.observation_arena_capacity and spills == count - slots
        assert graph.request_observation()
        # All exact slots are complete, but none may be taken for a display.
        for _ in range(32):
            last = graph.submit(bound, observations="requested")
        last.wait()
        assert graph.poll_observations() is None
        stalled = graph.latest_observation_stats()
        assert stalled["request_pending"] and stalled["skipped"] == 32
        assert graph.execution_stats().memory.observation_materializations == full.observation_materializations
        check(tickets.pop().observations(), start + count - 1)
        resumed = graph.submit(bound, observations="requested")
        resumed.wait()
        sample = graph.poll_observations()
        assert sample.sequence == resumed.sequence and sample.index == 33
        check(sample.values, start + count + 32)
        for i in reversed(range(count - 1)):
            check(tickets.pop().observations(), start + i)
        drained, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    after = graph.execution_stats().memory
    assert after.observation_arena_slots == slots
    assert after.observation_host_readback_bytes - before.observation_host_readback_bytes == 24 * (count + 1)
    assert not graph.latest_observation_stats()["request_pending"]
    return dict(tickets=count, slots=slots, spills=spills, skipped=stalled["skipped"],
                resumed=sample.values["display"]["generation"], traced_held=held, traced_peak=peak,
                traced_drained=drained, known=after.persistent_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--period", type=int, default=1)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--device-range", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--late-history", action="store_true")
    schedules = dict(mixed=[0, 1, 2, 3, 4, 5, 6], short=[0, 3, 4], long=[1, 2, 1])
    parser.add_argument("--schedule", choices=schedules, default="mixed")
    modes = ["serial", "probe", "public", "unrolled", "reader"]
    parser.add_argument("--only", choices=modes)
    parser.add_argument("--residency", action="store_true", help="Inspect storage outside timing")
    parser.add_argument("--hold", type=int, default=0,
                        help="After timing, retain N tickets across 32 display requests and trace Python allocations")
    a = parser.parse_args()
    if a.hold < 0:
        parser.error("use a nonnegative ticket count")
    if min(a.samples, a.rounds, a.period, a.budget) < 1 or a.side < 4:
        parser.error("use positive counts and a side of at least four")
    if a.only:
        modes = [a.only]
    schedule = schedules[a.schedule]
    refs = [reference(a.side, a.budget, k) for k in schedule]
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    ops = kernels(a.side, a.device_range)
    cases, rows, times = {}, {}, {}
    steps = a.samples * a.rounds + 1

    total = steps + len(schedule) + (a.hold + 33 if a.hold else 0)

    def check(mode, values, step):
        index = step % len(schedule)
        check_entry(values, mode, a.side, schedule[index])
        display = values["display"]
        assert display["generation"] == step
        assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[index][0]

    for mode in modes:
        start = perf_counter_ns()
        cases[mode] = build(mode, ops, a.side, a.budget, schedule, total,
                            maskable=a.adaptive, early_history=not a.late_history, entry=True)
        graph, bound, _ = cases[mode]
        if mode == "serial":
            graph._slot_local_probes = False
        ready = perf_counter_ns()
        first = graph.submit(bound).observations()
        warm = perf_counter_ns()
        check(mode, first, 0)
        rows[mode] = dict(build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1e3, residency=[])
        times[mode] = []

    rng = random.Random(421)
    for batch in range(a.samples):
        rng.shuffle(modes)
        for mode in modes:
            graph, bound, _ = cases[mode]
            tickets = []
            begin = perf_counter_ns()
            for step in range(batch * a.rounds + 1, (batch + 1) * a.rounds + 1):
                capture = step % a.period == 0
                tail = graph.submit(bound, observations=capture)
                if capture:
                    tickets.append((step, tail))
            returned = perf_counter_ns()
            tail.wait()
            finished = perf_counter_ns()
            decoded = [(step, t.observations()) for step, t in reversed(tickets)]
            end = perf_counter_ns()
            times[mode].append(((returned - begin) / a.rounds, finished - returned,
                                (end - finished) / a.rounds, (end - begin) / a.rounds))
            for step, values in decoded:
                check(mode, values, step)
            if a.residency and batch + 1 in (1, 12, 60, a.samples // 2, a.samples):
                m = graph.execution_stats().memory
                rows[mode]["residency"].append((batch + 1, m.persistent_bytes, m.observation_arena_slots))

    for mode, (graph, bound, args) in cases.items():
        row = rows[mode]
        memory = graph.execution_stats().memory
        slots = graph._instance._observation_arena._slots
        delivered = 1 + (steps - 1) // a.period
        assert memory.observation_host_readback_bytes == delivered * 24
        assert memory.observation_materializations == delivered
        assert len(slots) <= memory.observation_arena_capacity
        local = sum(slot.get("probe_captures", 0) for slot in slots)
        assert sum(slot.get("probe_bytes", 0) for slot in slots) <= len(slots) * 4
        if mode == "reader":
            row["scratch"] = sum(slot.get("probe_reuses", 0) for slot in slots)
            assert memory.workspace_lane_acquisitions + local + row["scratch"] == steps
            assert local <= delivered and row["scratch"] <= steps - delivered
        if mode == "serial":
            assert not local
        samples = np.array(times[mode]) / 1e3
        cold = row["build_ms"] * 1000 + row["first_us"]
        row.update(submit_us=float(np.median(samples[:, 0])), tail_us=float(np.median(samples[:, 1])),
                   decode_us=float(np.median(samples[:, 2])), p50_us=float(np.median(samples[:, 3])),
                   p95_us=float(np.percentile(samples[:, 3], 95)), mean_us=float(samples[:, 3].mean()),
                   inclusive_us=float((cold + samples[:, 3].sum() * a.rounds) / steps),
                   slots=len(slots), local=local, waits=memory.internal_storage_waits,
                   slot_waits=memory.observation_arena_waits, known=memory.persistent_bytes,
                   public_bytes=4 if mode in ("public", "unrolled") else 0, delivered=delivered,
                   masked_batches=graph._control_policy.masked_batches if graph._control_policy else None)
        for step in range(steps, steps + len(schedule)):
            check(mode, graph.submit(bound).observations(), step)
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[step % len(schedule)][1])
        if a.hold:
            row["held"] = hold_exact(cases[mode], steps + len(schedule), a.hold,
                                     lambda values, step: check(mode, values, step))
        expected = np.array([refs[i % len(schedule)][0] for i in range(total)])
        if mode != "reader":
            expected[:, 3] = -1
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
        assert args["generation"][None] == total
    print(json.dumps(dict(config=vars(a), rows=rows), indent=2))


if __name__ == "__main__":
    main()
