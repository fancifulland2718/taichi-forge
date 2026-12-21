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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--period", type=int, default=8)
    p.add_argument("--schedule", choices=("mixed", "short", "long"), default="mixed")
    p.add_argument("--reader", action="store_true")
    p.add_argument("--device-range", action="store_true")
    a = p.parse_args()
    if min(a.budget, a.rounds, a.samples) < 1 or a.side < 4 or a.period < 0:
        p.error("use positive sizes, a side of at least four and a nonnegative period")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    schedule = dict(mixed=[0, 1, 2, 3, 4, 5, 6], short=[0, 3, 4], long=[1, 2, 1])[a.schedule]
    refs = [reference(a.side, a.budget, kind) for kind in schedule]
    ops = kernels(a.side, a.device_range)
    modes = ["conditional", "latched", "auto"]
    if not a.reader:
        modes.append("hand")
    steps = 2 + a.rounds * a.samples
    rows, cases, times = {}, {}, {}
    for mode in modes:
        start = perf_counter_ns()
        with patch.dict(os.environ, TI_GRAPH_CUDA_FORCE_MASKED_CONTROL=str(int(mode == "latched"))):
            variant = "masked" if mode == "hand" else "reader" if a.reader else "probe"
            case = build(variant, ops, a.side, a.budget, schedule, steps, maskable=mode != "conditional")
        cases[mode] = case
        rows[mode] = dict(build_ms=(perf_counter_ns() - start) / 1e6)
        times[mode] = []
        if mode != "hand":
            route = case[0]._spec.structured_while_roots[0]._cuda_control_lowering
            assert route == ("cuda_masked_bounded_graph" if mode == "latched" else "cuda_conditional_graph")
        rows[mode]["cold_us"] = batch(case, 0, 1, -1, [])[1]
        rows[mode]["warm_us"] = batch(case, 1, 1, int(a.period > 0), [])[1]
        if a.period:
            assert case[0].poll_observations().values["display"]["generation"] == 1

    rng = random.Random(457)
    for i in range(a.samples):
        rng.shuffle(modes)
        for mode in modes:
            marked = []
            start = perf_counter_ns()
            timing = batch(cases[mode], 2 + i * a.rounds, a.rounds, a.period, marked)
            sample = cases[mode][0].poll_observations() if marked else None
            cycle = (perf_counter_ns() - start) / a.rounds / 1000
            times[mode].append((*timing, cycle))
            if marked:
                index, sequence = marked[-1]
                assert sample.sequence == sequence
                display = sample.values["display"]
                assert display["generation"] == index
                assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[index % len(refs)][0]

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
        row.update(mean=float(cycles.mean()), last_half=float(np.median(cycles[len(cycles) // 2:])),
                   known=memory.persistent_bytes, host=memory.observation_host_readback_bytes,
                   waits=memory.internal_storage_waits, acquisitions=memory.workspace_lane_acquisitions,
                   paths=[s.last_path for s in stats.segments])
        row.update(graph.latest_observation_stats())
        policy = graph._control_policy
        if policy is not None:
            row["policy"] = dict(
                decisions=policy.decisions, masked_batches=policy.masked_batches,
                selected=policy.selected, disabled=policy.disabled,
                median_us=[cost / 1000 for cost in policy.costs],
            )
        assert row["pending"] == 0
    assert len({(r["host"], r["delivered"]) for r in rows.values()}) == 1
    print(json.dumps(dict(config=vars(a), rows=rows), indent=2))


if __name__ == "__main__":
    main()
