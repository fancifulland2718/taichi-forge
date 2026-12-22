"""Vary display demand, exact retention and wait cadence on one binding.

Every route delivers the same generations. A request, when present, is
the first step of a window. The remaining steps are exact or disabled.
The current reader also publishes every reduction into device history.
Reader_shared disables rotation. Reader_attached keeps slot-local
scratch exclusive to captures. With --median a second device loop finds
the lower median distance of reached cells before the next traversal.
--median-rank also counts distances at or below that median for display,
reusing the reached count after its final reader. Reader_split allocates
a separate private count for comparison. --record-rank adds a device
history that requires the new count even without sampling.
Reader_staged explicitly copies the reduction before that loop. Use --only for independent cold costs.
"""
import argparse
import json
import random
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import S, V, build, check_entry, kernels, local_probe_count, preserve, reference


MANUAL_DISPLAY = ("ticket", "unrolled", "reader_ticket", "reader_unrolled")


@ti.kernel
def search_start(depth: S, lo: S, hi: S, turns: S):
    lo[None] = 0
    hi[None] = depth[None]
    turns[None] = 0


@ti.kernel
def search_condition(lo: S, hi: S, total: S, searching: S):
    searching[None] = int(total[None] > 0 and lo[None] < hi[None])


@ti.kernel
def bisect(distance: V, total: S, lo: S, hi: S, turns: S, below: S):
    below[None] = 0
    for i in distance:
        if lo[None] < hi[None] and distance[i] <= (lo[None] + hi[None]) // 2:
            below[None] += 1
    if lo[None] < hi[None]:
        mid = (lo[None] + hi[None]) // 2
        if 2 * below[None] < total[None]:
            lo[None] = mid + 1
        else:
            hi[None] = mid
        turns[None] += 1


@ti.kernel
def save_search(generation: S, lo: S, hi: S, turns: S, results: V):
    row = 3 * generation[None]
    results[row] = lo[None]
    results[row + 1] = hi[None]
    results[row + 2] = turns[None]


@ti.kernel
def measure_rank(distance: V, median: S, rank: S):
    rank[None] = 0
    for i in distance:
        if distance[i] <= median[None]:
            rank[None] += 1


@ti.kernel
def save_rank(generation: S, rank: S, ranks: V):
    ranks[generation[None]] = rank[None]


def median_search(mode, steps, budget, *, result_only=False, rank=False, record_rank=False):
    def append(builder, port, generation, distance, depth, total):
        lo, hi, turns, below = (port(k) for k in ("lo", "hi", "turns", "below"))
        builder.dispatch(search_start, depth, lo, hi, turns)
        reached = total
        if mode == "reader_staged":
            staged = port("staged")
            builder.dispatch(preserve, total, staged)
            total = staged
        args = (distance, total, lo, hi, turns, below)
        if mode == "reader_unrolled":
            for _ in range(budget.bit_length()):
                builder.dispatch(bisect, *args)
        else:
            searching = port("searching")
            condition, body = builder.create_sequential(), builder.create_sequential()
            condition.dispatch(search_condition, lo, hi, total, searching)
            body.dispatch(bisect, *args)
            builder.while_loop(condition, body, predicate=searching, counter=turns, name="median",
                               control_inputs=(lo, hi, total), carried_state=(lo, hi),
                               max_iterations=budget.bit_length())
        fields = (generation, lo, hi, turns) if result_only else (lo, hi, turns)
        if rank or record_rank:
            output = builder.private_ndarray("rank", ti.i32, ()) if mode == "reader_split" else reached
            builder.dispatch(measure_rank, distance, lo, output)
            fields += (output,)
        builder.observe(*fields, name="median")
        if record_rank:
            builder.dispatch(save_rank, generation, output, port("ranks", steps))
        builder.dispatch(save_search, generation, lo, hi, turns, port("medians", steps * 3))

    return append


def median_reference(ref):
    (depth, _, _, total), distances = ref
    median = int(np.sort(distances)[(total - 1) // 2]) if total else 0
    lo, hi, turns = 0, depth, 0
    while lo < hi:
        mid = (lo + hi) // 2
        if median > mid:
            lo = mid + 1
        else:
            hi = mid
        turns += 1
    return median, median, turns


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
    p.add_argument("--median", action="store_true", help="Follow BFS with a second dynamic distance search")
    p.add_argument("--record-rank", action="store_true",
                   help="Also retain the rank of every step in a device array")
    p.add_argument("--median-rank", action="store_true",
                   help="Count cells within the median distance after the search consumes the reached count")
    p.add_argument("--result-only", action="store_true",
                   help="Sample only the final search result and generation, retaining both device histories")
    p.add_argument("--late-history", action="store_true")
    p.add_argument("--residency", action="store_true")
    schedules = dict(mixed=[0, 1, 2, 3, 4, 5, 6], short=[0, 3, 4], long=[1, 2, 1])
    p.add_argument("--schedule", choices=schedules, default="mixed")
    modes = ["conditional", "auto", "ticket", "unrolled", "reader", "reader_ticket"]
    p.add_argument("--readers", action="store_true",
                   help="Compare identical per-step history with private, public and hand-unrolled reductions")
    readers = ["reader", "reader_attached", "reader_shared", "reader_ticket", "reader_public", "reader_unrolled"]
    p.add_argument("--only", choices=sorted(set(modes + readers + ["reader_staged", "reader_split"])))
    a = p.parse_args()
    if a.samples < 1:
        p.error("use positive samples")
    if a.record_rank:
        a.median_rank = True
    if a.median_rank:
        a.median = True
        readers.append("reader_split")
    elif a.only == "reader_split":
        p.error("reader_split requires --median-rank")
    if a.result_only and not a.median:
        p.error("--result-only requires --median")
    if a.only == "reader_staged" and not a.median:
        p.error("reader_staged requires --median")
    if a.median:
        if a.only and a.only not in readers + ["reader_staged"]:
            p.error("--median requires a reader")
        modes = ["reader", "reader_shared", "reader_staged", "reader_public", "reader_unrolled"]
        if a.median_rank:
            modes.append("reader_split")
    elif a.readers:
        modes = readers
    if a.only:
        modes = [a.only]
    side, budget = 128, 16
    schedule = schedules[a.schedule]
    refs = [reference(side, budget, kind) for kind in schedule]
    if a.median:
        medians = [median_reference(ref) for ref in refs]
        if a.median_rank:
            ranks = [np.count_nonzero(ref[1] <= median[0]) for ref, median in zip(refs, medians)]
    plan = list(windows(a.cadence, a.samples))
    lengths = np.array([1 + len(exact) for _, _, exact in plan])
    displays = sum(display for _, display, _ in plan)
    records = 1 + sum(sum(exact) for _, _, exact in plan)
    steps = 1 + int(lengths.sum())
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    ops = kernels(side, a.device_range)
    cases, rows, times = {}, {}, {}

    def check(step, values, mode):
        index = step % len(schedule)
        if a.median:
            assert tuple(values["median"][k] for k in ("lo", "hi", "turns")) == medians[index]
        if a.median_rank:
            key = "rank" if mode == "reader_split" else "total"
            assert values["median"][key] == ranks[index]
        if a.result_only:
            assert set(values) == {"median"} and values["median"]["generation"] == step
            return
        check_entry(values, "probe", side, schedule[index])
        result = values["display"]
        assert result["generation"] == step
        assert tuple(result[k] for k in ("depth", "active", "status", "total")) == refs[index][0]

    for mode in modes:
        start = perf_counter_ns()
        path = mode if mode in ("reader_public", "reader_unrolled", "unrolled") else (
            "reader" if mode.startswith("reader") else "probe"
        )
        capacity = steps + len(schedule)
        search = None
        if a.median:
            search = median_search(mode, capacity, budget, result_only=a.result_only,
                                   rank=a.median_rank, record_rank=a.record_rank)
        cases[mode] = build(path, ops, side, budget, schedule, capacity, after_reached=search,
                            maskable=mode != "conditional", early_history=not a.late_history,
                            entry=not a.result_only, sample_frontier=not a.result_only)
        graph, bound, _ = cases[mode]
        if mode == "reader_shared":
            graph._slot_local_probes = False
        elif mode == "reader_attached":
            graph._reuse_idle_probes = False
        ready = perf_counter_ns()
        first = graph.submit(bound).observations()
        warm = perf_counter_ns()
        check(0, first, mode)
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
                check(step + offset, values, mode)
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
        result_bytes = 16 if a.result_only else 36 if a.median else 24
        if a.median_rank:
            result_bytes += 4
        assert m.observation_host_readback_bytes == result_bytes * (records + displays)
        assert m.observation_materializations == records + displays
        assert m.observation_arena_slots <= m.observation_arena_capacity
        local = local_probe_count(graph)
        slots = graph._instance._observation_arena._slots
        scratch = sum(slot.get("probe_reuses", 0) for slot in slots)
        if mode in ("reader", "reader_split", "reader_staged", "reader_ticket", "reader_shared", "reader_attached"):
            assert m.workspace_lane_acquisitions + local + scratch == steps
            assert local <= records + displays and scratch <= steps - records - displays
        if mode in ("reader_public", "reader_unrolled", "reader_shared"):
            assert not local
        if mode in ("reader_shared", "reader_attached") or a.arch == "cuda":
            assert not scratch
        row = rows[mode]
        if a.median_rank and a.arch == "vulkan" and mode != "reader_unrolled":
            skipped = graph._instance._executable.last_skipped
            row["last_skips"] = sum(node.dispatch_count - (payload.dispatch_count if payload else 0)
                                    for node, payload in dict(skipped).items())
        row.update(local=local, scratch=scratch, leases=m.workspace_lane_acquisitions,
                   scratch_bytes=sum(slot.get("probe_bytes", 0) for slot in slots),
                   application_scalar_bytes=4 if "total" in args or "staged" in args else 0)
        submit, tail, read, complete = np.asarray(times[mode]).T / 1000
        cold = row["build_ms"] * 1000 + row["first_us"]
        row.update(submit_us=float(np.median(submit / lengths)), tail_us=float(np.median(tail)),
                   read_us=float(np.median(read / lengths)), p50_us=float(np.median(complete / lengths)),
                   p95_us=float(np.percentile(complete / lengths, 95)), mean_us=float(complete.sum() / (steps - 1)),
                   inclusive_us=float((cold + complete.sum()) / steps), slots=m.observation_arena_slots,
                   waits=m.internal_storage_waits, slot_waits=m.observation_arena_waits, known=m.persistent_bytes,
                   host=m.observation_host_readback_bytes, masked=row["phases"][-1]["masked"])
        for i in range(steps, steps + len(schedule)):
            check(i, graph.submit(bound).observations(), mode)
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[i % len(schedule)][1])
        expected = np.array([refs[i % len(schedule)][0] for i in range(steps + len(schedule))])
        if not mode.startswith("reader"):
            expected[:, 3] = -1
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
        if a.median:
            expected_search = [medians[i % len(schedule)] for i in range(len(expected))]
            np.testing.assert_array_equal(args["medians"].to_numpy().reshape(-1, 3), expected_search)
        if a.record_rank:
            np.testing.assert_array_equal(args["ranks"].to_numpy(), [ranks[i % len(schedule)] for i in range(len(expected))])
        assert args["generation"][None] == len(expected)
    print(json.dumps(dict(config=vars(a), steps=steps, displays=displays, records=records, rows=rows), indent=2))


if __name__ == "__main__":
    main()
