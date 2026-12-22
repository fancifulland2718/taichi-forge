"""A periodic display request followed by a burst of exact frontier records.

Each window must deliver the display generation and every subsequent exact
record. Eager waits for the display before the burst. Ticket treats the
display as one extra exact ticket and manages its delivery in application
code. Unrolled combines ticket retention with a fixed hand schedule. Auto
uses the normal requested / exact API and polls only at the end. Reader
adds a current device consumer to that graph. Run with --only to charge
each route separately for common kernel compilation.
"""
import argparse
import json
import random
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import build, check_entry, kernels, reference


def window(case, mode, length):
    graph, bound, _ = case
    manual = mode in ("ticket", "unrolled", "reader_ticket")
    start = perf_counter_ns()
    if manual:
        display = graph.submit(bound)
    else:
        graph.request_observation()
        display = graph.submit(bound, observations="requested")
    if mode == "eager":
        display.wait()
        sample = graph.poll_observations()
    tickets = [graph.submit(bound) for _ in range(length)]
    returned = perf_counter_ns()
    tickets[-1].wait()
    finished = perf_counter_ns()
    if manual:
        values = display.observations()
    else:
        if mode != "eager":
            sample = graph.poll_observations()
        assert sample is not None, (mode, graph.latest_observation_stats())
        assert sample.sequence == display.sequence and sample.workspace_lane == display.workspace_lane
        values = sample.values
    records = [ticket.observations() for ticket in reversed(tickets)]
    end = perf_counter_ns()
    steps = length + 1
    return (values, records, ((returned - start) / steps, finished - returned,
                              (end - finished) / steps, (end - start) / steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    parser.add_argument("--rounds", type=int, default=8, help="Exact records after each display")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--device-range", action="store_true")
    parser.add_argument("--late-history", action="store_true")
    parser.add_argument("--residency", action="store_true")
    schedules = dict(mixed=[0, 1, 2, 3, 4, 5, 6], short=[0, 3, 4], long=[1, 2, 1])
    parser.add_argument("--schedule", choices=schedules, default="mixed")
    modes = ["eager", "ticket", "auto", "unrolled", "reader", "reader_ticket"]
    parser.add_argument("--only", choices=modes)
    a = parser.parse_args()
    if min(a.rounds, a.samples, a.budget) < 1 or a.side < 4:
        parser.error("use positive counts and a side of at least four")
    if a.only:
        modes = [a.only]
    schedule = schedules[a.schedule]
    refs = [reference(a.side, a.budget, k) for k in schedule]
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    ops = kernels(a.side, a.device_range)
    cases, times, rows = {}, {}, {}
    width = a.rounds + 1
    steps = 1 + a.samples * width

    def check(values, step):
        index = step % len(schedule)
        check_entry(values, "probe", a.side, schedule[index])
        display = values["display"]
        assert display["generation"] == step
        assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[index][0]

    for mode in modes:
        start = perf_counter_ns()
        path = "reader" if mode.startswith("reader") else "unrolled" if mode == "unrolled" else "probe"
        cases[mode] = build(path, ops, a.side, a.budget, schedule, steps + len(schedule),
                            maskable=a.adaptive, early_history=not a.late_history, entry=True)
        graph, bound, _ = cases[mode]
        prepared = perf_counter_ns()
        first = graph.submit(bound).observations()
        warm = perf_counter_ns()
        check(first, 0)
        times[mode] = []
        rows[mode] = dict(build_ms=(prepared - start) / 1e6, first_us=(warm - prepared) / 1e3, residency=[])

    rng = random.Random(319)
    for batch in range(a.samples):
        rng.shuffle(modes)
        for mode in modes:
            display, exact, timing = window(cases[mode], mode, a.rounds)
            times[mode].append(timing)
            check(display, batch * width + 1)
            for i, values in enumerate(exact):
                check(values, (batch + 1) * width - i)
            if a.residency and batch + 1 in (1, 12, 60, a.samples // 2, a.samples):
                graph = cases[mode][0]
                mem = graph.execution_stats().memory
                rows[mode]["residency"].append((batch + 1, mem.persistent_bytes, mem.observation_arena_slots,
                                                graph.latest_observation_stats()["pending"]))

    for mode, (graph, bound, args) in cases.items():
        row = rows[mode]
        m = graph.execution_stats().memory
        samples = np.asarray(times[mode]) / 1e3
        cold = row["build_ms"] * 1000 + row["first_us"]
        latest = graph.latest_observation_stats()
        assert latest["delivered"] == (0 if mode in ("ticket", "unrolled", "reader_ticket") else a.samples)
        assert not (latest["pending"] or latest["request_pending"] or latest["skipped"])
        assert m.observation_host_readback_bytes == 24 * steps
        assert m.observation_materializations == steps
        assert m.observation_arena_slots <= m.observation_arena_capacity
        if mode.startswith("reader"):
            assert m.workspace_lane_acquisitions == steps
        row.update(submit_us=float(np.median(samples[:, 0])), tail_us=float(np.median(samples[:, 1])),
                   read_us=float(np.median(samples[:, 2])), p50_us=float(np.median(samples[:, 3])),
                   p95_us=float(np.percentile(samples[:, 3], 95)), mean_us=float(samples[:, 3].mean()),
                   inclusive_us=float((cold + samples[:, 3].sum() * width) / steps),
                   slots=m.observation_arena_slots, waits=m.internal_storage_waits, slot_waits=m.observation_arena_waits,
                   known=m.persistent_bytes, display=a.samples, exact=steps - a.samples, host=m.observation_host_readback_bytes,
                   masked=graph._control_policy.masked_batches if graph._control_policy else None)
        for step in range(steps, steps + len(schedule)):
            check(graph.submit(bound).observations(), step)
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[step % len(schedule)][1])
        expected = np.array([refs[i % len(schedule)][0] for i in range(steps + len(schedule))])
        if not mode.startswith("reader"):
            expected[:, 3] = -1
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
        assert args["generation"][None] == len(expected)
    print(json.dumps(dict(config=vars(a), rows=rows), indent=2))


if __name__ == "__main__":
    main()
