"""Drive rotating projection loads from their exact completed choices.

Each step consumes one load and shares the previously published field.
Only that load can change before its next use. Acceptances double it up
to 4096, rejections quarter it. No write follows the last use of a load.
The host can defer feedback through at most one traversal of the inputs.
Compare writers in separate runs. Device feedback updates the same
element after its last reader, before cleanup. Only this version can
omit the exact host reader. A requested display uses the last packet.
With --metric the device also records a derived value after every
publication decision, including steps with no host observation.
Use one mode per process for setup and first use. The canonical_ordered
control keeps the same trials but uses the original exclusive workspace.
Use percall_ordered to disable only prepared capture arguments.
Use ungrouped_ordered to keep one readback source per node and type.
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


@ti.kernel
def write_load(loads: ti.types.ndarray(ti.f32, ndim=1), index: ti.i32, value: ti.f32):
    loads[index] = value


def trajectory(size, steps, initial):
    # The oracle can know future loads. The graph only receives the initial array.
    loads = initial.copy()
    solutions = {}
    previous = np.full(size, -9, np.float32)
    total = active = share = 0
    events = [0, 0, 0]
    snapshots, counts = [], []
    for i in range(steps):
        lane = i % len(loads)
        load = float(loads[lane])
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
        if i + len(loads) < steps:
            loads[lane] = load / 4 if rejected else min(4096.0, load * 2)
    return snapshots, counts, events, previous, loads


def update_inputs(case, first, packets, steps, writer):
    # All graph uses of this array in the batch have completed. A kernel
    # write is ordered before the next solve on this same device stream.
    for i, packet in enumerate(packets, first):
        if i + len(case.loads) >= steps:
            break
        lane = i % len(case.loads)
        if packet["read"]["version"] == i:
            case.loads[lane] = min(4096.0, 2 * case.loads[lane])
        else:
            case.loads[lane] *= 0.25
        if writer == "kernel":
            write_load(case.data["loads"], lane, case.loads[lane])
        elif writer == "index":
            case.data["loads"][lane] = case.loads[lane]
        else:
            case.data["loads"].fill(case.loads[lane])


def advance(case, first, count, steps, args, expected):
    exact = args.readback == "exact"
    show = args.readback != "off"
    start = perf_counter_ns()
    tickets = []
    packets = []
    for _ in range(count - 1):
        if exact:
            tickets.append(case.g.submit(case.bound))
        else:
            case.g.submit(case.bound, observations=False)
    if show and not case.g.request_observation():
        raise AssertionError("pending display request")
    mode = "exact_and_requested" if exact else "requested" if show else False
    last = case.g.submit(case.bound, observations=mode)
    submitted = perf_counter_ns()
    if exact:
        # Wait on the tail first. Older tickets must still yield their own values.
        tail = last.observations()
        packets = [t.observations() for t in tickets] + [tail]
    else:
        last.wait()
    ready = perf_counter_ns()
    if args.writer != "device":
        assert exact
        update_inputs(case, first, packets, steps, args.writer)
    updated = perf_counter_ns()
    display = case.g.poll_observations() if show else None
    end = perf_counter_ns()
    case.costs.append((submitted - start, ready - submitted, updated - ready, end - updated, end - start))
    if show:
        assert display.values == expected[first + count - 1]
    if exact:
        assert packets == expected[first:first + count]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    p.add_argument("--writer", choices=("fill", "index", "kernel", "device"), default="fill")
    p.add_argument("--readback", choices=("exact", "display", "off"), default="exact")
    p.add_argument("--metric", choices=("share", "delta"))
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--samples", type=int, default=240)
    p.add_argument("--lanes", type=int, default=1, help="Number of rotating load values")
    p.add_argument("--rounds", type=int, default=1, help="Steps per measured batch")
    modes = ("batchonly_ordered", "adaptive_ordered", "guarded_ordered")
    p.add_argument("--modes", nargs="+", choices=("canonical_ordered", "percall_ordered", "ungrouped_ordered", *modes), default=modes)
    a = p.parse_args()
    if a.samples < 2 or a.size < 2 or a.size % 2 or a.size > np.iinfo(np.int32).max // 10000:
        p.error("use at least two samples and a positive even size with i32 basis points")
    if a.writer == "fill" and a.lanes != 1:
        p.error("fill replaces the whole input and requires exactly one load")
    if min(a.rounds, a.lanes) < 1:
        p.error("rounds and lanes must be positive")
    if a.writer != "device" and a.readback != "exact":
        p.error("host feedback needs every exact result")
    if a.writer != "device" and a.rounds > a.lanes:
        p.error("host feedback must arrive before the next use of each load")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    steps = a.samples * a.rounds + 1
    initial = np.resize(np.array([1, 4096, 0.25, 32, 0, 0.5, 128], np.float32), a.lanes)
    expected, counts, events, field, final = trajectory(a.size, steps, initial)
    options = SimpleNamespace(size=a.size, budget=6, reader="rejected", entry=True, trial=True,
                              fixed_thresholds=True, joint=True, ratio=True, active_change=True,
                              device_feedback=a.writer == "device", metric=a.metric)
    cases = []
    for mode in a.modes:
        # Disable only slot-local choice scratch before first use. Keep
        # recording, adaptive scheduling and every timed call identical.
        canonical = mode == "canonical_ordered"
        case = Case(options, "adaptive_ordered" if canonical else mode, initial, steps)
        if canonical:
            case.label = mode
            case.g._choice_probes = None
        if a.writer != "device":
            case.loads = initial.tolist()
        advance(case, 0, 1, steps, a, expected)
        cases.append(case)
    rng = random.Random(23057)
    for i in range(1, steps, a.rounds):
        for case in rng.sample(cases, len(cases)):
            advance(case, i, a.rounds, steps, a, expected)

    for case in cases:
        d = case.data
        np.testing.assert_array_equal(d["loads"].to_numpy(), final)
        np.testing.assert_array_equal(d["counts"].to_numpy(), counts)
        np.testing.assert_array_equal(d["field"].to_numpy(), field)
        np.testing.assert_array_equal(d["events"].to_numpy(), events)
        np.testing.assert_array_equal(d["history"].to_numpy(), [item["read"]["version"] for item in expected])
        if a.metric:
            np.testing.assert_array_equal(d["metrics"].to_numpy(), [item["after"][a.metric] for item in expected])
        np.testing.assert_array_equal(d["readings"].to_numpy(), [item["read"]["sample"] for item in expected])
        assert d["step"][None] == steps and d["version"][None] == -3 and d["sample"][None] == -2
        stats = case.g.latest_observation_stats()
        deliveries = 0 if a.readback == "off" else a.samples + 1
        assert stats["delivered"] == deliveries and not (stats["pending"] or stats["request_pending"])
        memory = case.g.execution_stats().memory
        assert memory.observation_host_readback_bytes == 48 * (steps if a.readback == "exact" else deliveries)
        submit, exact, update, poll, whole = np.asarray(case.costs[1:]).T / (1000 * a.rounds)
        active_batches = 0 if a.writer == "device" else max(0, a.samples - a.lanes // a.rounds)
        first = case.costs[0][-1] / 1000
        print(json.dumps(dict(
            config=vars(a), label=case.label, events=events, comparison=loop_comparison(case.g, case.bound),
            host=memory.observation_host_readback_bytes, build_ms=case.build_ms, first_us=first,
            known=memory.persistent_bytes, storage_waits=memory.internal_storage_waits,
            slots=memory.observation_arena_slots, slot_waits=memory.observation_arena_waits,
            local_outputs=sorted(case.g._choice_probes or ()),
            scratch_captures=sum(s.get("probe_captures", 0) for s in case.g._instance._observation_arena._slots),
            median_submit_us=float(np.median(submit)),
            median_exact_us=float(np.median(exact)) if a.readback == "exact" else None,
            median_completion_us=float(np.median(exact)),
            median_update_us=float(np.median(update[:active_batches])) if active_batches else 0.0,
            median_poll_us=float(np.median(poll)) if deliveries else 0.0,
            mean_us=float(whole.mean()), p50_us=float(np.median(whole)),
            p95_us=float(np.percentile(whole, 95)), worst_us=float(whole.max()),
            inclusive_us=(case.build_ms * 1000 + first + whole.sum() * a.rounds) / steps,
        )))
        case.g.close()


if __name__ == "__main__":
    main()
