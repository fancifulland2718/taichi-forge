"""Use each exact projection outcome to set the next load on the host.

Double the load up to 4096 on acceptance and quarter it on rejection.
The cap keeps long runs finite even if every solve converges. The host owns
one f32 input, so filling it and writing element zero have identical scope.
Compare the writers in separate runs. Each timed step includes submission,
exact readback, feedback and display polling. The final step has no successor.
Use one mode per process for setup and first use, multiple for interleaving.
"""

import argparse
import json
import random
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import taichi_forge as ti
from graph_loop_choice_controls import loop_comparison
from graph_projected_sampling_bench import Case
from graph_projected_solve_bench import DISPLAY_THRESHOLD, THRESHOLD, reference


def trajectory(size, steps):
    # The oracle can know future loads. The graph only receives one value.
    load = 1.0
    solutions = {}
    previous = np.full(size, -9, np.float32)
    total = active = share = 0
    events = [0, 0, 0]
    snapshots, counts = [], []
    for i in range(steps):
        if load not in solutions:
            solutions[load] = reference(load, size, 6)
        (_, _, rejected), x = solutions[load]
        events[rejected] += 1
        counts.append(total if rejected else -1)
        high = int(np.count_nonzero(x > np.float32(DISPLAY_THRESHOLD)))
        current = int(np.count_nonzero(x > np.float32(THRESHOLD)))
        trial = 10000 * high // max(1, current)
        if not rejected:
            previous, total, active, share = x, high, current, trial
        snapshots.append(dict(
            entry=dict(step=i, version=-3, sample=-2.0),
            trial=dict(step=i, share=trial),
            after=dict(step=i, share=share, delta=active - current),
            read=dict(step=i, version=-1 if rejected else i, sample=-1.0 if rejected else float(x[i % size])),
            done=dict(step=i + 1),
        ))
        load = load / 4 if rejected else min(4096.0, load * 2)
    return snapshots, counts, events, previous


def advance(case, i, writer, last):
    start = perf_counter_ns()
    if not case.g.request_observation():
        raise AssertionError("pending display request")
    ticket = case.g.submit(case.bound, observations="exact_and_requested")
    submitted = perf_counter_ns()
    current = ticket.observations()
    ready = perf_counter_ns()
    if not last:
        if current["read"]["version"] == i:
            case.load = min(4096.0, 2 * case.load)
        else:
            case.load *= 0.25
        if writer == "fill":
            case.data["loads"].fill(case.load)
        else:
            case.data["loads"][0] = case.load
    updated = perf_counter_ns()
    display = case.g.poll_observations()
    end = perf_counter_ns()
    case.costs.append((submitted - start, ready - submitted, updated - ready, end - updated, end - start))
    assert display.values == current
    return current


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    p.add_argument("--writer", choices=("fill", "index"), default="fill")
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--samples", type=int, default=240)
    modes = ("batchonly_ordered", "adaptive_ordered", "guarded_ordered")
    p.add_argument("--modes", nargs="+", choices=modes, default=modes)
    a = p.parse_args()
    if a.samples < 2 or a.size < 2 or a.size % 2 or a.size > np.iinfo(np.int32).max // 10000:
        p.error("use at least two samples and a positive even size with i32 basis points")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    steps = a.samples + 1
    expected, counts, events, field = trajectory(a.size, steps)
    options = SimpleNamespace(size=a.size, budget=6, reader="rejected", entry=True, trial=True,
                              fixed_thresholds=True, joint=True, ratio=True, active_change=True)
    cases = []
    for mode in a.modes:
        case = Case(options, mode, np.array([1], np.float32), steps)
        case.load = 1.0
        result = advance(case, 0, a.writer, False)
        assert result == expected[0]
        cases.append(case)
    rng = random.Random(23057)
    for i in range(1, steps):
        for case in rng.sample(cases, len(cases)):
            result = advance(case, i, a.writer, i == steps - 1)
            assert result == expected[i]

    for case in cases:
        d = case.data
        np.testing.assert_array_equal(d["counts"].to_numpy(), counts)
        np.testing.assert_array_equal(d["field"].to_numpy(), field)
        np.testing.assert_array_equal(d["events"].to_numpy(), events)
        np.testing.assert_array_equal(d["history"].to_numpy(), [item["read"]["version"] for item in expected])
        np.testing.assert_array_equal(d["readings"].to_numpy(), [item["read"]["sample"] for item in expected])
        assert d["step"][None] == steps and d["version"][None] == -3 and d["sample"][None] == -2
        stats = case.g.latest_observation_stats()
        assert stats["delivered"] == steps and not (stats["pending"] or stats["request_pending"])
        memory = case.g.execution_stats().memory
        assert memory.observation_host_readback_bytes == 48 * steps
        submit, exact, update, poll, whole = np.asarray(case.costs[1:]).T / 1000
        first = case.costs[0][-1] / 1000
        print(json.dumps(dict(
            config=vars(a), label=case.label, events=events, comparison=loop_comparison(case.g, case.bound),
            host=memory.observation_host_readback_bytes, build_ms=case.build_ms, first_us=first,
            median_submit_us=float(np.median(submit)), median_exact_us=float(np.median(exact)),
            median_update_us=float(np.median(update[:-1])), median_poll_us=float(np.median(poll)),
            mean_us=float(whole.mean()), p50_us=float(np.median(whole)),
            p95_us=float(np.percentile(whole, 95)), worst_us=float(whole.max()),
            inclusive_us=(case.build_ms * 1000 + first + whole.sum()) / steps,
        )))
        case.g.close()


if __name__ == "__main__":
    main()
