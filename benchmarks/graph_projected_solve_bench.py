"""Compare an embedded projected red-black solve with a fused hand schedule.

Each step solves a nonnegative tridiagonal system with diagonal 2 and
off-diagonals -0.25. The condition has a visible check count, including the
initial and terminal checks. Only the hand variant inlines this condition
and tests the predicate in each sweep. Graph schedules the ordinary body
as a unit. The parent records each solve before the next initialization.

--snapshots consumes every exact result in reverse order within a batch.
The same step scalar changes between the two snapshots. Complete times
include decoding both snapshots. Segmented disables the inline recording
only, keeping the adaptive policy and the numerical kernels unchanged.
--coverage also records the number of components above a fixed threshold.
A device reader consumes that reduction after the first snapshot, before
the parent advances the step. The hand schedules own the scratch scalar.
--separate-display reports a different threshold to observers. It leaves
the history threshold and the per-step device consumer unchanged.
--reuse-coverage stores the first count in device history before overwriting
the same scalar with the display count. Compare with --separate-display.
--unobserved-tail adds more solves before waiting or reading any results.
Coverage and the other device records remain mandatory in that tail.
"""
import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti


S = ti.types.ndarray(ti.i32, ndim=0)
V = ti.types.ndarray(ti.i32, ndim=1)
X = ti.types.ndarray(ti.f32, ndim=1)
TOL = 2.0 ** -12
THRESHOLD = 0.0006
DISPLAY_THRESHOLD = 0.6


@ti.func
def check(changed: ti.template(), predicate: ti.template(), checks: ti.template()):
    predicate[None] = changed[None]
    checks[None] += 1


@ti.kernel
def initialize(x: X, loads: X, step: S, changed: S, predicate: S, checks: S, count: S, hand: ti.template()):
    count[None] = 0
    checks[None] = 0
    changed[None] = int(loads[step[None] % loads.shape[0]] > 0.0)
    for i in x:
        x[i] = 0.0
    if ti.static(hand):
        check(changed, predicate, checks)


@ti.kernel
def condition(changed: S, predicate: S, checks: S):
    check(changed, predicate, checks)


@ti.func
def relax(x: ti.template(), loads: ti.template(), step: ti.template(), changed: ti.template(),
          i: ti.i32, size: ti.template()):
    neighbors = 0.0
    if i > 0:
        neighbors += x[i - 1]
    if i + 1 < size:
        neighbors += x[i + 1]
    value = ti.max(0.0, 0.5 * loads[step[None] % loads.shape[0]] + 0.125 * neighbors)
    if ti.abs(value - x[i]) > TOL:
        ti.atomic_or(changed[None], 1)
    x[i] = value


@ti.kernel
def sweep(x: X, loads: X, step: S, changed: S, count: S, color: ti.template(), size: ti.template()):
    if ti.static(color == 0):
        changed[None] = 0
    for j in range(size // 2):
        relax(x, loads, step, changed, 2 * j + color, size)
    if ti.static(color == 1):
        count[None] += 1


@ti.kernel
def guarded_sweep(x: X, loads: X, step: S, changed: S, predicate: S, checks: S, count: S,
                  color: ti.template(), size: ti.template()):
    if ti.static(color == 0):
        if predicate[None]:
            changed[None] = 0
    for j in range(size // 2):
        if predicate[None]:
            relax(x, loads, step, changed, 2 * j + color, size)
    if ti.static(color == 1):
        if predicate[None]:
            count[None] += 1
            check(changed, predicate, checks)


@ti.kernel
def hand_block(x: X, loads: X, step: S, changed: S, predicate: S, checks: S, count: S,
               size: ti.template(), budget: ti.template()):
    # A specialized competitor. Fold even initialization and the first
    # condition into the one block, keeping every rendezvous uniform.
    ti.loop_config(block_dim=size // 2)
    for j in range(size // 2):
        x[2 * j] = 0.0
        x[2 * j + 1] = 0.0
        if j == 0:
            count[None] = 0
            checks[None] = 0
            changed[None] = int(loads[step[None] % loads.shape[0]] > 0.0)
            check(changed, predicate, checks)
        ti.simt.block.sync()
        turn = 0
        while turn < budget:
            if not ti.simt.block.sync_all_nonzero(predicate[None]):
                break
            if j == 0:
                changed[None] = 0
            ti.simt.block.sync()
            for color in ti.static(range(2)):
                relax(x, loads, step, changed, 2 * j + color, size)
                ti.simt.block.sync()
            if j == 0:
                count[None] += 1
                check(changed, predicate, checks)
            ti.simt.block.sync()
            turn += 1


@ti.kernel
def publish(step: S, predicate: S, checks: S, count: S, history: V, x: X, centers: X):
    i = step[None]
    history[3 * i] = count[None]
    history[3 * i + 1] = checks[None]
    history[3 * i + 2] = predicate[None]
    centers[i] = x[x.shape[0] // 2]
    step[None] += 1


@ti.kernel
def measure_coverage(x: X, above: S, threshold: ti.template()):
    above[None] = 0
    for i in x:
        if x[i] > threshold:
            above[None] += 1


@ti.kernel
def record_coverage(step: S, above: S, counts: V):
    counts[step[None]] = above[None]


def build(mode, size, loads, steps, budget, *, observed=False, after_publish=False, coverage=False,
          separate_display=False, reuse_coverage=False):
    args = {}

    def port(name, n=None, dtype=ti.i32):
        args[name] = ti.ndarray(dtype, shape=() if n is None else n)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=int(n is not None))

    step, changed, predicate, checks, count = (port(k) for k in ("step", "changed", "predicate", "checks", "count"))
    x, rhs = port("x", size, ti.f32), port("loads", 4, ti.f32)
    args["loads"].from_numpy(loads)
    args["step"].fill(0)
    parent = ti.graph.GraphBuilder()
    solve = parent.create_sequential()
    hand = mode == "hand"
    ports = (x, rhs, step, changed, predicate, checks, count)
    if mode == "hand_block":
        if size not in (64, 128, 256, 512) or ti.lang.impl.current_cfg().arch != ti.cuda:
            raise ValueError("The hand block solve requires one full CUDA block")
        solve.dispatch(hand_block, *ports, template_args={"size": size, "budget": budget})
    elif hand:
        solve.dispatch(initialize, *ports, template_args={"hand": True})
        for _ in range(budget):
            for color in range(2):
                solve.dispatch(guarded_sweep, *ports, template_args={"color": color, "size": size})
    else:
        solve.dispatch(initialize, *ports, template_args={"hand": False})
        body = parent.create_sequential()
        for color in range(2):
            body.dispatch(sweep, x, rhs, step, changed, count, template_args={"color": color, "size": size})
        cond = parent.create_sequential()
        cond.dispatch(condition, changed, predicate, checks)
        solve.while_loop(cond, body, predicate=predicate, counter=count, control_inputs=(changed, checks),
                         carried_state=(x, changed), max_iterations=budget, masked_execution=mode in ("auto", "public"))
    parent.append(solve)
    if coverage:
        above = port("above") if mode in ("hand", "hand_block", "public") else parent.private_ndarray("above", ti.i32, ())
        parent.dispatch(measure_coverage, x, above, template_args={"threshold": THRESHOLD})
        sample = above
        history = port("coverage", steps)
        if reuse_coverage:
            parent.dispatch(record_coverage, step, above, history)
        if separate_display or reuse_coverage:
            if not reuse_coverage:
                sample = parent.private_ndarray("hot", ti.i32, ())
            parent.dispatch(measure_coverage, x, sample, template_args={"threshold": DISPLAY_THRESHOLD})
        parent.observe(step, count, checks, predicate, sample, name="solve")
        if not reuse_coverage:
            parent.dispatch(record_coverage, step, above, history)
    elif observed:
        parent.observe(step, count, checks, predicate, name="solve")
    parent.dispatch(publish, step, predicate, checks, count, port("history", steps * 3), x,
                    port("centers", steps, ti.f32))
    if after_publish:
        parent.observe(step, name="published")
    graph = parent.compile()
    return graph, graph.bind(args), args


def reference(load, size, budget):
    x = np.zeros(size + 2, np.float32)
    active = load > 0
    count = 0
    while active and count < budget:
        active = False
        for color in (0, 1):
            i = np.arange(1 + color, size + 1, 2)
            v = np.maximum(0, 0.5 * load + 0.125 * (x[i - 1] + x[i + 1]))
            active |= bool(np.any(np.abs(v - x[i]) > TOL))
            x[i] = v
        count += 1
    return (count, count + 1, int(active)), x[1:-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="cuda")
    parser.add_argument("--unobserved-tail", type=int, default=0,
                        help="Additional steps without snapshots after each sampled batch")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--snapshots", action="store_true", help="Read every pre- and post-publication snapshot")
    parser.add_argument("--mixed", action="store_true",
                        help="Poll the first solve after consuming the other exact records in each batch")
    parser.add_argument("--dual", action="store_true",
                        help="Keep every exact solve and independently request a display from each batch")
    parser.add_argument("--rotate-display", action="store_true",
                        help="Move the displayed solve among the first three positions, retaining all other results")
    parser.add_argument("--coverage", action="store_true", help="Save a reduction in both the snapshot and device history")
    thresholds = parser.add_mutually_exclusive_group()
    thresholds.add_argument("--reuse-coverage", action="store_true",
                            help="Reuse the first reduction scalar after publishing to device history")
    thresholds.add_argument("--separate-display", action="store_true",
                            help="Keep coverage in device history and sample an independent higher threshold")
    parser.add_argument("--only", choices=("conditional", "auto", "hand", "hand_block", "segmented", "shared", "attached", "public"),
                        help="Run one route in isolation to include its own cold costs")
    parser.add_argument("--raw-first", action="store_true",
                        help="Submit the first solve with a dictionary before reusing the binding")
    a = parser.parse_args()
    if a.dual:
        a.mixed = True
    if a.rotate_display:
        if a.rounds < 4:
            parser.error("--rotate-display requires at least four solves")
        a.mixed = True
    if a.separate_display or a.reuse_coverage:
        a.coverage = True
    if a.coverage:
        a.snapshots = True
    if a.mixed:
        if a.rounds < 2:
            parser.error("--mixed requires at least two solves in a batch")
        a.snapshots = True
    if a.size < 2 or a.size % 2 or min(a.budget, a.samples, a.rounds) < 1:
        parser.error("use an even size and positive counts")
    if a.rotate_display and not a.dual:
        import os

        if int(os.environ.get("TI_GRAPH_OBSERVATION_SLOTS", "4")) < 3:
            parser.error("--rotate-display needs at least three slots for equal delivery")
    if a.unobserved_tail < 0 or (a.unobserved_tail and not a.snapshots):
        parser.error("--unobserved-tail requires snapshots and a non-negative length")
    if a.arch == "vulkan" and a.only in ("hand_block", "segmented"):
        parser.error("this control requires CUDA")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    from taichi_forge.graph._graph import _GraphExecutable, _cuda_structured_control_routes

    if a.arch == "cuda" and len(_cuda_structured_control_routes()) != 2:
        raise RuntimeError("This comparison requires both CUDA control routes")
    loads = np.array([-1, 1, 4096, 2.0 ** -10], np.float32)
    refs = [reference(load, a.size, a.budget) for load in loads]
    coverage = [np.count_nonzero(x > np.float32(THRESHOLD)) for _, x in refs]
    if a.separate_display or a.reuse_coverage:
        hot = [np.count_nonzero(x > np.float32(DISPLAY_THRESHOLD)) for _, x in refs]
    width = a.rounds + a.unobserved_tail
    steps = 1 + width * a.samples
    sampled = 1 + a.rounds * a.samples
    rows, cases, times = {}, {}, {}
    modes = [a.only] if a.only else ["conditional", "auto", "hand"]
    if a.snapshots and not a.only and a.arch == "cuda":
        modes.append("segmented")
    if a.only in ("shared", "attached", "public") and not a.coverage:
        parser.error("this storage comparison requires --coverage")
    if a.coverage and not a.only:
        modes.append("shared")
        if a.unobserved_tail:
            modes.extend(("attached", "public"))
        if a.arch == "cuda" and a.size in (64, 128, 256, 512):
            modes.append("hand_block")

    def check(values, index):
        result = values["solve"]
        assert result["step"] == index and values["published"]["step"] == index + 1
        assert tuple(result[k] for k in ("count", "checks", "predicate")) == refs[index % 4][0]
        if a.separate_display:
            assert "above" not in result and result["hot"] == hot[index % 4]
        elif a.reuse_coverage:
            assert "hot" not in result and result["above"] == hot[index % 4]
        elif a.coverage:
            assert result["above"] == coverage[index % 4]

    for mode in modes:
        start = perf_counter_ns()
        options = dict(observed=a.snapshots, after_publish=a.snapshots, coverage=a.coverage,
                       separate_display=a.separate_display, reuse_coverage=a.reuse_coverage)
        if mode == "segmented":
            with patch.object(_GraphExecutable, "prepare_probe_region"):
                cases[mode] = build("auto", a.size, loads, steps + len(loads), a.budget, **options)
        elif mode in ("shared", "attached"):
            cases[mode] = build("auto", a.size, loads, steps + len(loads), a.budget, **options)
            if mode == "shared":
                cases[mode][0]._slot_local_probes = False
            else:
                cases[mode][0]._reuse_idle_probes = False
        else:
            cases[mode] = build(mode, a.size, loads, steps + len(loads), a.budget, **options)
        g, bound, _ = cases[mode]
        ready = perf_counter_ns()
        first = g.submit(cases[mode][2] if a.raw_first else bound)
        first.wait()
        if a.snapshots:
            check(first.observations(), 0)
        rows[mode] = dict(build_ms=(ready - start) / 1e6, first_us=(perf_counter_ns() - ready) / 1e3)
        times[mode] = []
    rng = random.Random(64)
    for batch in range(a.samples):
        before_display = (0, 2, 1)[batch % 3] if a.rotate_display else 0
        rng.shuffle(modes)
        for mode in modes:
            g, bound, _ = cases[mode]
            start = perf_counter_ns()
            if a.snapshots:
                if a.dual:
                    tickets = []
                    for i in range(a.rounds):
                        if i == before_display:
                            g.request_observation()
                        tickets.append(g.submit(bound, observations="exact_and_requested"))
                elif a.mixed:
                    tickets = [g.submit(bound) for _ in range(before_display)]
                    g.request_observation()
                    display = g.submit(bound, observations="requested")
                    tickets.extend(g.submit(bound) for _ in range(a.rounds - before_display - 1))
                else:
                    tickets = [g.submit(bound) for _ in range(a.rounds)]
                last = tickets[-1]
                for _ in range(a.unobserved_tail):
                    last = g.submit(bound, observations=False)
            else:
                for _ in range(a.rounds):
                    last = g.submit(bound)
            returned = perf_counter_ns()
            last.wait()
            finished = perf_counter_ns()
            if a.snapshots:
                decoded = [ticket.observations() for ticket in reversed(tickets)]
                if a.mixed:
                    sample = g.poll_observations()
                    if a.dual:
                        assert sample is not None and sample.sequence == tickets[before_display].sequence
                        assert sample.index == batch * a.rounds + before_display + 1
                        assert sample.values == decoded[a.rounds - before_display - 1]
                    else:
                        assert sample is not None and sample.sequence == display.sequence and sample.index == batch + 1
                        decoded.insert(a.rounds - before_display - 1, sample.values)
            end = perf_counter_ns() if a.snapshots else finished
            times[mode].append(((returned - start) / width / 1e3, (end - start) / width / 1e3,
                                (finished - returned) / 1e3, (end - finished) / width / 1e3))
            if a.snapshots:
                for position, values in enumerate(decoded):
                    check(values, batch * width + a.rounds - position)
            if g._control_policy is not None and g._control_policy.masked_batches:
                rows[mode].setdefault("first_masked_batch", len(times[mode]))
                rows[mode].setdefault("first_masked_batch_ms", (end - start) / 1e6)
    for mode, (g, bound, args) in cases.items():
        assert args["step"][None] == steps
        np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 3)[:steps],
                                      [refs[i % 4][0] for i in range(steps)])
        np.testing.assert_array_equal(args["centers"].to_numpy()[:steps],
                                      [refs[i % 4][1][a.size // 2] for i in range(steps)])
        np.testing.assert_array_equal(args["x"].to_numpy(), refs[(steps - 1) % 4][1])
        submit, complete, tail, decode = np.array(times[mode]).T
        policy = g._control_policy
        stats = g.execution_stats()
        cold_us = 1000 * rows[mode]["build_ms"] + rows[mode]["first_us"]
        rows[mode].update(submit_us=float(np.median(submit)), mean_us=float(complete.mean()),
                          inclusive_us=float((cold_us + complete.sum() * width) / steps),
                          worst_batch_ms=float(complete.max() * width / 1000),
                          worst_batch=int(complete.argmax()) + 1,
                          p95_us=float(np.percentile(complete, 95)), last_half_us=float(np.median(complete[a.samples // 2:])),
                          masked_batches=policy.masked_batches if policy else None,
                          persistent_bytes=stats.memory.persistent_bytes, paths=[s.last_path for s in stats.segments])
        if a.snapshots:
            memory = stats.memory
            if a.mixed:
                latest = g.latest_observation_stats()
                assert latest["delivered"] == a.samples and not latest["pending"] and not latest["skipped"]
                rows[mode]["display"] = latest["delivered"]
                rows[mode]["exact"] = sampled if a.dual else sampled - a.samples
            if a.coverage:
                np.testing.assert_array_equal(args["coverage"].to_numpy()[:steps],
                                              [coverage[i % 4] for i in range(steps)])
                local = sum(slot.get("probe_captures", 0) for slot in g._instance._observation_arena._slots)
                scratch = sum(slot.get("probe_reuses", 0) for slot in g._instance._observation_arena._slots)
                uses = sampled if g._optional_snapshot_workspace else steps
                assert memory.workspace_lane_acquisitions + local + scratch == uses
                if a.separate_display or a.reuse_coverage:
                    if "above" not in args:
                        assert not g._optional_snapshot_workspace
                    # Both reductions belong to the parent. The embedded
                    # solve reports its own nested tuple of segments.
                    skips = sum(s.get("snapshot_producer_skips", 0) for s in g._graph_stats if isinstance(s, dict))
                    if mode == "auto" and a.separate_display:
                        assert skips == int(a.unobserved_tail > 0)
                    rows[mode]["last_skips"] = skips
                assert local <= sampled and scratch <= steps - sampled
                if mode in ("attached", "shared") or a.arch == "cuda":
                    assert not scratch
                if mode == "shared":
                    assert not local
                rows[mode].update(local=local, scratch=scratch, storage_waits=memory.internal_storage_waits,
                                  public_bytes=4 if "above" in args else 0)
            assert memory.observation_host_readback_bytes == (24 if a.coverage else 20) * sampled
            assert memory.observation_arena_slots <= memory.observation_arena_capacity
            rows[mode].update(p50_us=float(np.median(complete)), batch_tail_us=float(np.median(tail)),
                              decode_us=float(np.median(decode)), slots=memory.observation_arena_slots,
                              waits=memory.observation_arena_waits, host=memory.observation_host_readback_bytes)
        if policy is not None:
            control = g._spec.structured_while_roots[0]
            rows[mode]["direct_predicate"] = [
                cache._debug_graph_stats(False)["masked_direct_predicate"]
                for cache in control._trial_masked_caches.values()
            ]
        # A multiple of four timed solves can finish on the all-zero case.
        # Independently compare every component for each load outside timing.
        for i in range(steps, steps + len(loads)):
            ticket = g.submit(bound)
            ticket.wait()
            if a.snapshots:
                check(ticket.observations(), i)
            np.testing.assert_array_equal(args["x"].to_numpy(), refs[i % 4][1])
    print(json.dumps(dict(config=vars(a), terminal=[ref[0] for ref in refs], rows=rows), indent=2))


if __name__ == "__main__":
    main()
