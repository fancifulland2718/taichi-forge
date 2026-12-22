"""Vary display demand, exact retention and wait cadence on one binding.

Every route delivers the same generations. A request, when present, is
the first step of a window. The remaining steps are exact or disabled.
The current reader also publishes every reduction into device history.
Reader_shared disables rotation. Reader_attached keeps slot-local
scratch exclusive to captures. Use --only for independent cold costs.
"""
import argparse
import json
import random
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import build, check_entry, kernels, local_probe_count, reference


MANUAL_DISPLAY = ("ticket", "unrolled", "reader_ticket", "reader_unrolled")


def windows(cadence, count):
    rng = random.Random(249)
    full = (True,) * 8
    pulse = [(True, full), (False, full), (False, full)]
    cycle = [(True, (True,) * 4), (False, (True, False) * 4), (True, (False, False, True) * 4)]
    for n in range(count):
        phase = cadence
        if phase == "changes":
            phase = ("pulse", "cycle", "irregular", "pulse")[4 * n // count]
        if phase == "burst":
            # Keep a display and three exact records unread across twelve
            # more traversals. The last wait covers a step with no sample.
            yield phase, True, (True,) * 3 + (False,) * 12
        elif phase == "irregular":
            yield phase, bool(rng.randrange(2)), tuple(bool(rng.randrange(2)) for _ in range(rng.randint(4, 12)))
        elif phase == "steady":
            yield phase, True, full
        else:
            yield phase, *(pulse if phase == "pulse" else cycle)[n % 3]


def execute(case, mode, demand, exact):
    graph, bound, _ = case
    manual = mode in MANUAL_DISPLAY
    start = perf_counter_ns()
    if manual:
        display = graph.submit(bound, observations=demand)
    else:
        if demand:
            graph.request_observation()
        display = graph.submit(bound, observations="requested")
    held = []
    for pos, capture in enumerate(exact, 1):
        tail = graph.submit(bound, observations=capture)
        if capture:
            held.append((pos, tail))
    submitted = perf_counter_ns()
    tail.wait()
    finished = perf_counter_ns()
    results = [(pos, ticket.observations()) for pos, ticket in reversed(held)]
    if demand:
        if manual:
            values = display.observations()
        else:
            sample = graph.poll_observations()
            assert sample is not None and sample.sequence == display.sequence
            values = sample.values
        results.append((0, values))
    end = perf_counter_ns()
    return results, (submitted - start, finished - submitted, end - finished, end - start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    p.add_argument("--samples", type=int, default=144)
    p.add_argument("--cadence", choices=("steady", "pulse", "cycle", "irregular", "changes", "burst"), default="cycle")
    p.add_argument("--device-range", action="store_true")
    p.add_argument("--late-history", action="store_true")
    p.add_argument("--residency", action="store_true")
    schedules = dict(mixed=[0, 1, 2, 3, 4, 5, 6], short=[0, 3, 4], long=[1, 2, 1])
    p.add_argument("--schedule", choices=schedules, default="mixed")
    modes = ["conditional", "auto", "ticket", "unrolled", "reader", "reader_ticket"]
    p.add_argument("--readers", action="store_true",
                   help="Compare identical per-step history with private, public and hand-unrolled reductions")
    readers = ["reader", "reader_attached", "reader_shared", "reader_ticket", "reader_public", "reader_unrolled"]
    p.add_argument("--only", choices=sorted(set(modes + readers)))
    a = p.parse_args()
    if a.samples < 1:
        p.error("use positive samples")
    if a.readers:
        modes = readers
    if a.only:
        modes = [a.only]
    side, budget = 128, 16
    schedule = schedules[a.schedule]
    refs = [reference(side, budget, kind) for kind in schedule]
    plan = list(windows(a.cadence, a.samples))
    lengths = np.array([1 + len(exact) for _, _, exact in plan])
    displays = sum(display for _, display, _ in plan)
    records = 1 + sum(sum(exact) for _, _, exact in plan)
    steps = 1 + int(lengths.sum())
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    ops = kernels(side, a.device_range)
    cases, rows, times = {}, {}, {}

    def check(step, values):
        index = step % len(schedule)
        check_entry(values, "probe", side, schedule[index])
        result = values["display"]
        assert result["generation"] == step
        assert tuple(result[k] for k in ("depth", "active", "status", "total")) == refs[index][0]

    for mode in modes:
        start = perf_counter_ns()
        path = mode if mode in ("reader_public", "reader_unrolled", "unrolled") else (
            "reader" if mode.startswith("reader") else "probe"
        )
        cases[mode] = build(path, ops, side, budget, schedule, steps + len(schedule),
                            maskable=mode != "conditional", early_history=not a.late_history, entry=True)
        graph, bound, _ = cases[mode]
        if mode == "reader_shared":
            graph._slot_local_probes = False
        elif mode == "reader_attached":
            graph._reuse_idle_probes = False
        ready = perf_counter_ns()
        first = graph.submit(bound).observations()
        warm = perf_counter_ns()
        check(0, first)
        rows[mode] = dict(build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1e3, phases=[], residency=[])
        times[mode] = []
    rng = random.Random(127)
    step, begin = 1, 0
    for n, (phase, demand, exact) in enumerate(plan):
        rng.shuffle(modes)
        phase_end = n + 1 == a.samples or plan[n + 1][0] != phase
        for mode in modes:
            results, timing = execute(cases[mode], mode, demand, exact)
            times[mode].append(timing)
            assert len(results) == sum(exact) + demand
            for offset, values in results:
                check(step + offset, values)
            graph = cases[mode][0]
            if phase_end:
                policy = graph._control_policy
                costs = np.asarray(times[mode][begin:])[:, 3] / lengths[begin:n + 1] / 1000
                rows[mode]["phases"].append(dict(phase=phase, p50=float(np.median(costs)),
                    masked=policy.masked_batches if policy else 0, decisions=policy.decisions if policy else 0))
            if a.residency and (phase_end or n + 1 in (1, 12, 60, a.samples // 2)):
                memory = graph.execution_stats().memory
                rows[mode]["residency"].append((n + 1, memory.persistent_bytes, memory.observation_arena_slots,
                                                graph.latest_observation_stats()["pending"]))
        if phase_end:
            begin = n + 1
        step += 1 + len(exact)
    for mode, (graph, bound, args) in cases.items():
        m = graph.execution_stats().memory
        stats = graph.latest_observation_stats()
        assert not (stats["pending"] or stats["request_pending"] or stats["skipped"])
        if mode not in MANUAL_DISPLAY:
            assert stats["delivered"] == displays and stats["idle"] == a.samples - displays
        assert m.observation_host_readback_bytes == 24 * (records + displays)
        assert m.observation_materializations == records + displays
        assert m.observation_arena_slots <= m.observation_arena_capacity
        local = local_probe_count(graph)
        slots = graph._instance._observation_arena._slots
        scratch = sum(slot.get("probe_reuses", 0) for slot in slots)
        if mode in ("reader", "reader_ticket", "reader_shared", "reader_attached"):
            assert m.workspace_lane_acquisitions + local + scratch == steps
            assert local <= records + displays and scratch <= steps - records - displays
        if mode in ("reader_public", "reader_unrolled", "reader_shared"):
            assert not local
        if mode in ("reader_shared", "reader_attached") or a.arch == "cuda":
            assert not scratch
        row = rows[mode]
        row.update(local=local, scratch=scratch, leases=m.workspace_lane_acquisitions,
                   scratch_bytes=sum(slot.get("probe_bytes", 0) for slot in slots),
                   application_scalar_bytes=4 if "total" in args else 0)
        submit, tail, read, complete = np.asarray(times[mode]).T / 1000
        cold = row["build_ms"] * 1000 + row["first_us"]
        row.update(submit_us=float(np.median(submit / lengths)), tail_us=float(np.median(tail)),
                   read_us=float(np.median(read / lengths)), p50_us=float(np.median(complete / lengths)),
                   p95_us=float(np.percentile(complete / lengths, 95)), mean_us=float(complete.sum() / (steps - 1)),
                   inclusive_us=float((cold + complete.sum()) / steps), slots=m.observation_arena_slots,
                   waits=m.internal_storage_waits, slot_waits=m.observation_arena_waits, known=m.persistent_bytes,
                   host=m.observation_host_readback_bytes, masked=row["phases"][-1]["masked"])
        for i in range(steps, steps + len(schedule)):
            check(i, graph.submit(bound).observations())
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[i % len(schedule)][1])
        expected = np.array([refs[i % len(schedule)][0] for i in range(steps + len(schedule))])
        if not mode.startswith("reader"):
            expected[:, 3] = -1
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
        assert args["generation"][None] == len(expected)
    print(json.dumps(dict(config=vars(a), steps=steps, displays=displays, records=records, rows=rows), indent=2))


if __name__ == "__main__":
    main()
