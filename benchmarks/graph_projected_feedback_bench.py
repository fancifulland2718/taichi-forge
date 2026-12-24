"""Drive rotating projection loads from their exact completed choices.

Each step consumes one load and shares the previously published field.
Only that load can change before its next use. Acceptances double it up
to 4096, rejections quarter it. No write follows the last use of a load.
The host can defer feedback through at most one traversal of the inputs.
The batch writer sends the host's choices back in one launch. It changes
only loads with a subsequent use, including a partial final update.
Use --compare-host for a shuffled comparison that drains each update
inside its own timing interval. Separate runs measure ordered updates
without this extra synchronization. Device feedback updates the same
element after its last reader, before cleanup. Only this version can
omit the exact host reader. A requested display uses the last packet.
With --readback decisions the exact host reader needs only the ordered
accept/reject outcomes, never intermediate samples. Each tail packet
covers at most 31 steps and one visit per load. The display still gets
the complete requested step. Use exact for every intermediate packet.
With --metric the device also records a derived value after every
publication decision, including steps with no host observation.
Use one mode per process for setup and first use. The canonical_ordered
and canonical_guarded_ordered controls use the original exclusive workspace
with the same recordings as adaptive_ordered and guarded_ordered, respectively.
Use percall_ordered to disable only prepared capture arguments.
Use ungrouped_ordered to keep one readback source per node and type.
"""

import argparse
import json
import random
from itertools import product
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import taichi_forge as ti
from graph_loop_choice_controls import loop_comparison
from graph_loop_choice_controls import use_canonical_workspace
from graph_projected_sampling_bench import Case
from graph_projected_solve_bench import DISPLAY_THRESHOLD, THRESHOLD, reference


@ti.kernel
def write_load(loads: ti.types.ndarray(ti.f32, ndim=1), index: ti.i32, value: ti.f32):
    loads[index] = value


@ti.kernel
def update_batch(loads: ti.types.ndarray(ti.f32, ndim=1), first: ti.i32, count: ti.i32, accepted: ti.i32):
    # At most one update per lane. The host sends the oldest decision
    # in bit zero, excluding lanes whose final use has already passed.
    for offset in range(count):
        lane = (first + offset) % loads.shape[0]
        value = loads[lane]
        if (accepted >> offset) & 1:
            loads[lane] = ti.min(4096.0, value * 2)
        else:
            loads[lane] = value * 0.25


def trajectory(size, steps, initial, *, decisions=False, trial=True):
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
        if load < 0:
            rejected = 2  # The invalid arm has its own version and event.
        events[rejected] += 1
        counts.append(total if rejected else -1)
        high = int(np.count_nonzero(x > np.float32(DISPLAY_THRESHOLD)))
        current = int(np.count_nonzero(x > np.float32(THRESHOLD)))
        prior_active, prior_share = active, share
        candidate = 10000 * high // max(1, current)
        if not rejected:
            previous, total, active, share = x, high, current, candidate
        snapshots.append(dict(
            entry=dict(step=i, version=-3, sample=-2.0),
            after=dict(step=i, share=share, delta=active - (current if trial else prior_active)),
            read=dict(step=i, version=-rejected if rejected else i, sample=-1.0 if rejected else float(x[i % size])),
            done=dict(step=i + 1),
        ))
        if trial:
            snapshots[-1]["trial"] = dict(step=i, share=candidate)
        else:
            snapshots[-1]["before"] = dict(step=i, share=prior_share)
        if decisions:
            snapshots[-1]["done"]["decisions"] = sum(
                1 << age for age, item in enumerate(reversed(snapshots[-31:]))
                if item["read"]["version"] == i - age
            )
        if i + len(loads) < steps:
            loads[lane] = load / 4 if rejected else min(4096.0, load * 2)
    return snapshots, counts, events, previous, loads


def completed_choices(done, first, count, lanes):
    """Validate the exact interval before mutating any load."""
    if first < 0 or not 1 <= count <= min(31, lanes) or done["step"] != first + count:
        raise ValueError("feedback range does not match the completed decision window")
    word = done["decisions"]
    if not 0 <= word < 1 << 31:
        raise ValueError("invalid decision history")
    return [bool(word & (1 << bit)) for bit in reversed(range(count))]


def update_inputs(case, first, choices, steps, writer):
    # All graph uses of this array in the batch have completed. A kernel
    # write is ordered before the next solve on this same device stream.
    if writer == "batch":
        loads = case.data["loads"]
        lanes = loads.shape[0]
        if not 1 <= len(choices) <= min(lanes, 31):
            raise ValueError("batch must fit the decision mask and visit each load at most once")
        active = min(len(choices), steps - first - lanes)
        if active > 0:
            mask = sum(1 << i for i in range(active) if choices[i])
            update_batch(loads, first, active, mask)
        return
    for i, accepted in enumerate(choices, first):
        if i + len(case.loads) >= steps:
            break
        lane = i % len(case.loads)
        if accepted:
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
    decisions = args.readback == "decisions"
    show = args.readback != "off" and args.display_every and len(case.costs) % args.display_every == 0
    if count < 1 or (args.writer != "device" and count > args.lanes):
        raise ValueError("each load needs feedback before reuse")
    if (decisions or args.writer == "batch") and count > 31:
        raise ValueError("feedback window exceeds 31 decisions")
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
    if exact or decisions:
        mode = "exact_and_requested" if show else True
    else:
        mode = "requested" if show else False
    last = case.g.submit(case.bound, observations=mode)
    submitted = perf_counter_ns()
    if exact:
        # Wait on the tail first. Older tickets must still yield their own values.
        tail = last.observations()
        packets = [t.observations() for t in tickets] + [tail]
    elif decisions:
        tail = last.observations()
        choices = completed_choices(tail["done"], first, count, args.lanes)
    else:
        last.wait()
    ready = perf_counter_ns()
    if args.writer != "device":
        if exact:
            choices = [p["read"]["version"] == i for i, p in enumerate(packets, first)]
        update_inputs(case, first, choices, steps, args.writer)
        if args.compare_host:
            # No competing case can inherit the previous writer's work.
            ti.sync()
    updated = perf_counter_ns()
    display = case.g.poll_observations() if show else None
    end = perf_counter_ns()
    case.costs.append((submitted - start, ready - submitted, updated - ready, end - updated, end - start))
    if show:
        assert display.values == expected[first + count - 1]
    if exact:
        assert packets == expected[first:first + count]
    elif decisions:
        assert tail == expected[first + count - 1]
        assert choices == [expected[i]["read"]["version"] == i for i in range(first, first + count)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    p.add_argument("--writer", choices=("fill", "index", "kernel", "batch", "device"))
    p.add_argument("--readback", choices=("exact", "decisions", "display", "off"))
    p.add_argument("--compare-host", action="store_true", help="Cross both exact readers with scalar and batch updates")
    p.add_argument("--display-every", type=int, default=1, help="Request every Nth batch starting at setup, 0 disables")
    p.add_argument("--metric", choices=("share", "delta"))
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--samples", type=int, default=240)
    p.add_argument("--lanes", type=int, default=1, help="Number of rotating load values")
    p.add_argument("--rounds", type=int, default=1, help="Steps per measured batch")
    modes = ("batchonly_ordered", "adaptive_ordered", "guarded_ordered")
    canonical = {"canonical_ordered": "adaptive_ordered", "canonical_guarded_ordered": "guarded_ordered"}
    p.add_argument("--modes", nargs="+", choices=(*canonical, "percall_ordered", "ungrouped_ordered", *modes),
                   default=modes)
    a = p.parse_args()
    if a.compare_host and (a.writer or a.readback):
        p.error("--compare-host selects the writers and readbacks")
    a.writer = a.writer or ("batch" if a.compare_host else "fill")
    a.readback = a.readback or ("decisions" if a.compare_host else "exact")
    if a.samples < 2 or a.size < 2 or a.size % 2 or a.size > np.iinfo(np.int32).max // 10000:
        p.error("use at least two samples and a positive even size with i32 basis points")
    if a.writer == "fill" and a.lanes != 1:
        p.error("fill replaces the whole input and requires exactly one load")
    if min(a.rounds, a.lanes) < 1:
        p.error("rounds and lanes must be positive")
    if a.display_every < 0:
        p.error("display interval must be nonnegative")
    if a.writer != "device" and a.readback not in ("exact", "decisions"):
        p.error("host feedback needs exact results or exact decisions")
    decisions = a.readback == "decisions"
    if decisions and (a.writer == "device" or a.rounds > 31):
        p.error("decision history requires a host writer and at most 31 steps per batch")
    if a.writer == "batch" and a.rounds > 31:
        p.error("batch writer supports at most 31 decisions per launch")
    if a.writer != "device" and a.rounds > a.lanes:
        p.error("host feedback must arrive before the next use of each load")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    steps = a.samples * a.rounds + 1
    initial = np.resize(np.array([1, 4096, 0.25, 32, 0, 0.5, 128], np.float32), a.lanes)
    expected, counts, events, field, final = trajectory(a.size, steps, initial, decisions=decisions)
    configs = [a]
    full = expected
    if a.compare_host:
        configs = [argparse.Namespace(**{**vars(a), "writer": writer, "readback": readback})
                   for writer in ("kernel", "batch") for readback in ("exact", "decisions")]
        full = trajectory(a.size, steps, initial)[0]
    cases = []
    for config, mode in product(configs, a.modes):
        compact = config.readback == "decisions"
        reference_steps = expected if compact else full
        options = SimpleNamespace(size=a.size, budget=6, reader="rejected", entry=True, trial=True,
                                  fixed_thresholds=True, joint=True, ratio=True, active_change=True,
                                  device_feedback=config.writer == "device", metric=a.metric, decision_history=compact)
        case = Case(options, canonical.get(mode, mode), initial, steps)
        if mode in canonical:
            case.label = mode
            use_canonical_workspace(case.g)
        if config.writer not in ("device", "batch"):
            case.loads = initial.tolist()
        advance(case, 0, 1, steps, config, reference_steps)
        cases.append((case, config, reference_steps))
    rng = random.Random(23057)
    for i in range(1, steps, a.rounds):
        for case, config, reference_steps in rng.sample(cases, len(cases)):
            advance(case, i, a.rounds, steps, config, reference_steps)

    for case, config, reference_steps in cases:
        report(case, config, reference_steps, counts, events, field, final)


def report(case, a, expected, counts, events, field, final):
    steps = len(expected)
    decisions = a.readback == "decisions"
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
    deliveries = 0 if a.readback == "off" or not a.display_every else a.samples // a.display_every + 1
    assert stats["delivered"] == deliveries and not (stats["pending"] or stats["request_pending"])
    memory = case.g.execution_stats().memory
    arena = case.g._instance._observation_arena
    read_bytes = 52 * (a.samples + 1) if decisions else 48 * (steps if a.readback == "exact" else deliveries)
    assert memory.observation_host_readback_bytes == read_bytes
    submit, exact, update, poll, whole = np.asarray(case.costs[1:]).T / (1000 * a.rounds)
    active_batches = 0 if a.writer == "device" else max(0, a.samples - a.lanes // a.rounds)
    first = case.costs[0][-1] / 1000
    print(json.dumps(dict(
        config=vars(a), label=case.label, events=events, comparison=loop_comparison(case.g, case.bound),
        host=memory.observation_host_readback_bytes, delivered=deliveries, build_ms=case.build_ms, first_us=first,
        known=memory.persistent_bytes, storage_waits=memory.internal_storage_waits,
        slots=memory.observation_arena_slots, slot_waits=memory.observation_arena_waits,
        local_outputs=sorted(case.g._rotating_probes if case.g._slot_local_probes else case.g._choice_probes or ()),
        scratch_reuses=sum(s.get("probe_reuses", 0) for s in (*arena._slots, arena._next_probe)),
        argument_bytes=memory.persistent_argument_bytes, observation_bytes=memory.persistent_observation_bytes,
        scratch_captures=sum(s.get("probe_captures", 0) for s in case.g._instance._observation_arena._slots),
        median_submit_us=float(np.median(submit)),
        median_exact_us=float(np.median(exact)) if a.readback == "exact" or decisions else None,
        median_completion_us=float(np.median(exact)),
        median_update_us=float(np.median(update[:active_batches])) if active_batches else 0.0,
        median_poll_us=float(np.median(poll[a.display_every - 1::a.display_every])) if deliveries > 1 else 0.0,
        mean_us=float(whole.mean()), p50_us=float(np.median(whole)),
        p95_us=float(np.percentile(whole, 95)), worst_us=float(whole.max()),
        inclusive_us=(case.build_ms * 1000 + first + whole.sum() * a.rounds) / steps,
    )))
    case.g.close()


if __name__ == "__main__":
    main()
