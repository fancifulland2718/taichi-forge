"""A periodic display request followed by a burst of exact frontier records.

Each window must deliver the display generation and every subsequent exact
record. Eager waits for the display before the burst. Ticket treats the
display as one extra exact ticket and manages its delivery in application
code. Unrolled combines ticket retention with a fixed hand schedule. Auto
uses the normal requested / exact API and polls only at the end. Reader
adds a current device consumer to that graph. Run with --only to charge
each route separately for common kernel compilation.

With --dual, the device writes its own history, every step has an exact
reader, and the display requests a rotating step from each window. Compare
the graph mailbox with routing one ticket by hand, including a hand-unrolled
control graph. Alternate the order of the two host reads.
"""
import argparse
import json
import random
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import build, check_entry, kernels, local_probe_count, reference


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


def dual_window(case, mode, length, batch):
    graph, bound, _ = case
    position = batch % length
    manual = mode != "reader"
    tickets = []
    start = perf_counter_ns()
    for i in range(length):
        if manual:
            ticket = graph.submit(bound)
            if i == position:
                display = ticket
        else:
            if i == position:
                graph.request_observation()
            ticket = graph.submit(bound, observations="exact_and_requested")
        tickets.append(ticket)
    returned = perf_counter_ns()
    tickets[-1].wait()
    finished = perf_counter_ns()
    if batch % 2:
        records = [ticket.observations() for ticket in reversed(tickets)]
    if manual:
        values = display.observations()
    else:
        sample = graph.poll_observations()
        assert sample is not None and sample.sequence == tickets[position].sequence
        assert sample.index == batch * length + position + 1
        values = sample.values
    if not batch % 2:
        records = [ticket.observations() for ticket in reversed(tickets)]
    end = perf_counter_ns()
    return (values, records, ((returned - start) / length, finished - returned,
                              (end - finished) / length, (end - start) / length))


def stopped_display(case, start, length, windows, check, *, dual=False):
    """Outside timing, change display demand while retaining every exact record."""
    graph, bound, _ = case
    before = graph.execution_stats().memory
    if not dual and length < before.observation_arena_capacity:
        raise ValueError("--stall needs at least one ring of exact records per window")
    initial = graph.latest_observation_stats()
    observed = None
    captures = 0
    storage = []
    for i in range(windows):
        step = start + i * (length if dual else length + 1)
        if i % 3 == 0:
            graph.request_observation()
        policy = "latest" if i % 3 == 1 else "requested"
        display = graph.submit(bound, observations="exact_and_" + policy if dual else policy)
        if i % 3 != 2:
            observed = (step, display.sequence, initial["submitted"] + i + 1)
            captures += 1
        records = [display] if dual else []
        records.extend(graph.submit(bound) for _ in range(length - len(records)))
        records[-1].wait()
        for j in reversed(range(length)):
            check(records[j].observations(), step + j + (0 if dual else 1))
        stats = graph.latest_observation_stats()
        assert stats["pending"] == 1 and not stats["request_pending"] and not stats["skipped"]
        assert stats["superseded"] - initial["superseded"] == captures - 1
        if i + 1 in (1, 12, 60, windows // 2, windows):
            m = graph.execution_stats().memory
            storage.append((i + 1, m.persistent_bytes, m.persistent_observation_bytes, m.observation_arena_slots))
    begin = perf_counter_ns()
    sample = graph.poll_observations()
    poll_us = (perf_counter_ns() - begin) / 1e3
    assert (sample.sequence, sample.index) == observed[1:]
    check(sample.values, observed[0])
    assert graph.poll_observations() is None
    after = graph.execution_stats().memory
    host = after.observation_host_readback_bytes - before.observation_host_readback_bytes
    assert host == 24 * (windows * length + (0 if dual else captures))
    assert storage[-1][2] == after.persistent_observation_bytes + 24
    return dict(captured=captures, exact=length * windows, last=observed[0], host=host,
                poll_us=poll_us, residency=storage, remaining=graph.latest_observation_stats()["pending"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    parser.add_argument("--rounds", type=int, default=8, help="Exact records per window, excluding the display step unless --dual")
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
    parser.add_argument("--dual", action="store_true", help="Also require exact records on display steps")
    dual_modes = ["reader", "reader_ticket", "reader_unrolled"]
    parser.add_argument("--only", choices=sorted(set(modes + dual_modes)))
    parser.add_argument("--stall", type=int, default=0,
                        help="Stop polling for N extra windows on --only auto or reader after timing")
    a = parser.parse_args()
    if a.dual:
        modes = dual_modes
    if a.only and a.only not in modes:
        parser.error(f"--only must be one of {modes} in this configuration")
    if a.stall < 0 or (a.stall and a.only not in ("auto", "reader")):
        parser.error("--stall requires --only auto or reader and a nonnegative count")
    if min(a.rounds, a.samples, a.budget) < 1 or a.side < 4:
        parser.error("use positive counts and a side of at least four")
    if a.only:
        modes = [a.only]
    schedule = schedules[a.schedule]
    refs = [reference(a.side, a.budget, k) for k in schedule]
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    ops = kernels(a.side, a.device_range)
    cases, times, rows = {}, {}, {}
    width = a.rounds if a.dual else a.rounds + 1
    steps = 1 + a.samples * width
    total = steps + len(schedule) + a.stall * width

    def check(values, step):
        index = step % len(schedule)
        check_entry(values, "probe", a.side, schedule[index])
        display = values["display"]
        assert display["generation"] == step
        assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[index][0]

    for mode in modes:
        start = perf_counter_ns()
        path = mode if mode in ("unrolled", "reader_unrolled") else "reader" if mode.startswith("reader") else "probe"
        cases[mode] = build(path, ops, a.side, a.budget, schedule, total,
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
            if a.dual:
                display, exact, timing = dual_window(cases[mode], mode, width, batch)
            else:
                display, exact, timing = window(cases[mode], mode, a.rounds)
            times[mode].append(timing)
            check(display, batch * width + 1 + (batch % width if a.dual else 0))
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
        assert latest["delivered"] == (0 if mode in ("ticket", "unrolled", "reader_ticket", "reader_unrolled") else a.samples)
        assert not (latest["pending"] or latest["request_pending"] or latest["skipped"])
        assert m.observation_host_readback_bytes == 24 * steps
        assert m.observation_materializations == steps
        assert m.observation_arena_slots <= m.observation_arena_capacity
        if mode.startswith("reader"):
            row["local"] = local_probe_count(graph)
            assert m.workspace_lane_acquisitions + row["local"] == steps
        row.update(submit_us=float(np.median(samples[:, 0])), tail_us=float(np.median(samples[:, 1])),
                   read_us=float(np.median(samples[:, 2])), p50_us=float(np.median(samples[:, 3])),
                   p95_us=float(np.percentile(samples[:, 3], 95)), mean_us=float(samples[:, 3].mean()),
                   inclusive_us=float((cold + samples[:, 3].sum() * width) / steps),
                   slots=m.observation_arena_slots, waits=m.internal_storage_waits, slot_waits=m.observation_arena_waits,
                   known=m.persistent_bytes, display=a.samples, exact=steps if a.dual else steps - a.samples, host=m.observation_host_readback_bytes,
                   masked=graph._control_policy.masked_batches if graph._control_policy else None)
        for step in range(steps, steps + len(schedule)):
            check(graph.submit(bound).observations(), step)
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[step % len(schedule)][1])
        if a.stall:
            row["stalled"] = stopped_display(cases[mode], steps + len(schedule), a.rounds, a.stall, check, dual=a.dual)
        expected = np.array([refs[i % len(schedule)][0] for i in range(total)])
        if not mode.startswith("reader"):
            expected[:, 3] = -1
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
        assert args["generation"][None] == len(expected)
    print(json.dumps(dict(config=vars(a), rows=rows), indent=2))


if __name__ == "__main__":
    main()
