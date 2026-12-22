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
    a = parser.parse_args()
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

    def check(mode, values, step):
        index = step % len(schedule)
        check_entry(values, mode, a.side, schedule[index])
        display = values["display"]
        assert display["generation"] == step
        assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[index][0]

    for mode in modes:
        start = perf_counter_ns()
        cases[mode] = build(mode, ops, a.side, a.budget, schedule, steps + len(schedule),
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
            assert memory.workspace_lane_acquisitions == steps and not local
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
        expected = np.array([refs[i % len(schedule)][0] for i in range(steps + len(schedule))])
        if mode != "reader":
            expected[:, 3] = -1
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
        assert args["generation"][None] == steps + len(schedule)
    print(json.dumps(dict(config=vars(a), rows=rows), indent=2))


if __name__ == "__main__":
    main()
