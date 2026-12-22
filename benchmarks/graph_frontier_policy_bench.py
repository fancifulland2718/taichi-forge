"""Compare CUDA scheduling policies for the same device-controlled BFS.

Each variant gets the same schedule and records every traversal. Only the
hand control unrolls levels itself. Include the cost of the first alternate
capture and all policy trials in the aggregate post-cold end-to-end mean.
"""
import argparse
import json
import os
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti
from graph_frontier_bench import batch, build, kernels, reference


def counters():
    stats = ti.runtime.stats()
    return dict(
        backend_submissions=stats.submission.graph_backend_submissions,
        completion_waits=stats.synchronization.completion_waits,
        completion_polls=stats.synchronization.completion_polls,
        backend_waits=stats.synchronization.backend_waits,
        program_syncs=stats.synchronization.program_syncs,
        captures=stats.graph.captures,
        recaptures=stats.graph.recaptures,
        replays=stats.graph.replays,
        fallbacks=stats.graph.ordinary_fallbacks,
        device_to_host_bytes=stats.transfer.device_to_host_bytes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--period", type=int, default=8)
    p.add_argument("--schedule", choices=("mixed", "short", "long", "phases"), default="mixed")
    p.add_argument("--reader", action="store_true")
    p.add_argument("--early-history", action="store_true",
                   help="Publish each traversal before computing the optional display total")
    p.add_argument("--device-range", action="store_true")
    p.add_argument("--counters", action="store_true",
                   help="Collect per-mode counter deltas in a separate run from timing comparisons")
    p.add_argument("--only", choices=("conditional", "auto", "latched", "hand", "retained"),
                   help="Run one mode without sharing first-use costs with other modes")
    a = p.parse_args()
    if min(a.budget, a.rounds, a.samples) < 1 or a.side < 4 or a.period < 0:
        p.error("use positive sizes, a side of at least four and a nonnegative period")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    patterns = dict(mixed=[0, 1, 2, 3, 4, 5, 6], short=[0, 3, 4], long=[1, 2, 1])
    if a.schedule == "phases":
        if a.samples % 3:
            p.error("phases requires three equal groups of batches")
        # No rebind, CPU progress query or change in the observer cadence.
        schedule = [0, 1]
        for name in ("short", "long", "short"):
            pattern = patterns[name]
            schedule.extend(pattern[i % len(pattern)] for i in range(a.rounds * (a.samples // 3)))
    else:
        schedule = patterns[a.schedule]
    fields = {k: reference(a.side, a.budget, k) for k in set(schedule)}
    refs = [fields[k] for k in schedule]
    ops = kernels(a.side, a.device_range)
    modes = ["conditional", "latched", "auto"]
    if not a.reader:
        modes.append("hand")
        if a.only == "retained":
            modes.append("retained")
    if a.only:
        if a.only not in modes:
            p.error("hand and retained controls have no mandatory reader")
        modes = [a.only]
    steps = 2 + a.rounds * a.samples
    rows, cases, times = {}, {}, {}
    for mode in modes:
        start = perf_counter_ns()
        with patch.dict(os.environ, TI_GRAPH_CUDA_FORCE_MASKED_CONTROL=str(int(mode == "latched"))):
            variant = "masked" if mode == "hand" else "reader" if a.reader else "probe"
            if mode == "retained":
                variant = "retained"
            case = build(variant, ops, a.side, a.budget, schedule, steps,
                         maskable=mode != "conditional", early_history=a.early_history)
        cases[mode] = case
        rows[mode] = dict(build_ms=(perf_counter_ns() - start) / 1e6)
        times[mode] = []
        if mode != "hand":
            route = case[0]._spec.structured_while_roots[0]._cuda_control_lowering
            assert route == ("cuda_masked_bounded_graph" if mode == "latched" else "cuda_conditional_graph")
        warm_start = perf_counter_ns()
        rows[mode]["cold_us"] = batch(case, 0, 1, -1, [])[1]
        rows[mode]["warm_us"] = batch(case, 1, 1, int(a.period > 0), [])[1]
        if a.period:
            assert case[0].poll_observations().values["display"]["generation"] == 1
        rows[mode]["warmup_us"] = (perf_counter_ns() - warm_start) / 1000

    rng = random.Random(457)
    for i in range(a.samples):
        rng.shuffle(modes)
        for mode in modes:
            marked = []
            if a.counters:
                before = counters()
            start = perf_counter_ns()
            timing = batch(cases[mode], 2 + i * a.rounds, a.rounds, a.period, marked)
            sample = cases[mode][0].poll_observations() if marked else None
            cycle = (perf_counter_ns() - start) / a.rounds / 1000
            if a.counters:
                # Only this variant is active between the two snapshots.
                totals = rows[mode].setdefault("counters", {})
                for key, value in counters().items():
                    if value is not None and before[key] is not None:
                        totals[key] = totals.get(key, 0) + value - before[key]
            times[mode].append((*timing, cycle))
            policy = cases[mode][0]._control_policy
            if policy is not None and policy.masked_batches:
                rows[mode].setdefault("first_masked_batch", i + 1)
                rows[mode].setdefault("first_masked_batch_ms", cycle * a.rounds / 1000)
            if marked:
                index, sequence = marked[-1]
                assert sample.sequence == sequence
                display = sample.values["display"]
                assert display["generation"] == index
                assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[index % len(refs)][0]

            if a.schedule == "phases" and (i + 1) % (a.samples // 3) == 0:
                phase = times[mode][-(a.samples // 3):]
                rows[mode].setdefault("phases", []).append(dict(
                    mean_us=float(np.mean([item[3] for item in phase])),
                    end_us=float(np.median([item[3] for item in phase[-8:]])),
                    decisions=policy.decisions if policy else None,
                    selected=policy.selected if policy else None,
                    masked_batches=policy.masked_batches if policy else None,
                ))

    expected = np.array([refs[i % len(refs)][0] for i in range(steps)])
    if not a.reader:
        expected[:, 3] = -1
    for mode, (graph, _, args) in cases.items():
        assert args["generation"][None] == steps
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), expected)
        np.testing.assert_array_equal(args["distance"].to_numpy(), refs[(steps - 1) % len(refs)][1])
        stats = graph.execution_stats()
        memory = stats.memory
        row = rows[mode]
        row["p50"], row["p95"] = np.percentile(times[mode], [50, 95], axis=0).tolist()
        cycles = np.asarray(times[mode])[:, 3]
        cold_us = 1000 * row["build_ms"] + row["warmup_us"]
        row.update(mean=float(cycles.mean()), last_half=float(np.median(cycles[len(cycles) // 2:])),
                   inclusive_us=float((cold_us + cycles.sum() * a.rounds) / steps),
                   worst_batch=int(cycles.argmax()) + 1,
                   worst_batch_ms=float(cycles.max() * a.rounds / 1000),
                   known=memory.persistent_bytes, host=memory.observation_host_readback_bytes,
                   waits=memory.internal_storage_waits, acquisitions=memory.workspace_lane_acquisitions,
                   paths=[s.last_path for s in stats.segments])
        row.update(graph.latest_observation_stats())
        policy = graph._control_policy
        if policy is not None:
            control = graph._spec.structured_while_roots[0]
            row["policy"] = dict(
                direct_predicate={
                    (f"capture_{key[1]}" if isinstance(key, tuple) else "idle" if key else "normal"):
                        cache._debug_graph_stats(False)["masked_direct_predicate"]
                    for key, cache in control._trial_masked_caches.items()
                },
                decisions=policy.decisions, masked_batches=policy.masked_batches,
                selected=policy.selected, disabled=policy.disabled,
                median_us=[cost / 1000 for cost in policy.costs],
            )
        assert row["pending"] == 0
    assert len({(r["host"], r["delivered"]) for r in rows.values()}) == 1
    print(json.dumps(dict(config=vars(a), rows=rows), indent=2))


if __name__ == "__main__":
    main()
