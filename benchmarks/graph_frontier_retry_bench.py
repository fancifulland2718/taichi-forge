"""Use frontier coverage to schedule retries, then display a local distance band.

An unfinished traversal without overflow qualifies if it reached at least
one eighth of the grid. The selected arm records that step's reached count.
The optional scan then reuses the counter to count cells within two hops.
Compare a separate counter, forced retention, a second graph without the
display, predicated recording and a hand-unrolled pair on the same workload.
With --resume the next step continues an eligible queue on device before
advancing the seed cursor. The ordered modes keep the cursor and reached
count on one ordered stream with no other users. By default the band
counter is separate and exclusive. The reuse_ordered variants store the
band in the reached count after the retry decision, even with --history.
Public exposes the cursor and reused counter to the caller. It must
leave the final counter value available even on unsampled steps.
The segmented controls keep identical scans and record each segment
separately. Tail controls join only the work after the retry decision.
The unrolled pair uses two graphs. Keep the same bounded expansion and
guarded retry in one graph with unrolled_single (exclusive private state),
unrolled_ordered (private state on one ordered stream), or unrolled_public
(caller-owned state, including every visible write to the count).
The branch variants keep the expanded traversal but use Graph IF and the
ordinary record kernel instead of a specialized guarded retry write.
The loop variants keep Graph IF and put unguarded level kernels inside
Graph WHILE. They never opt in to speculative masked execution.

With --carry the seed decision reads the previous reached count directly.
Recompute it last, after the optional band scan on the same scalar. Split
uses a second counter. Pair shares the state across two graph entries.
Add --stream to omit the terminal audit log too, for fixed-size storage.
"""
import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti
from graph_frontier_bench import S, V, build, check_entry, is_seed, kernels, publish_level, reference, visit_neighbors
from taichi_forge.graph import _graph


@ti.kernel
def seed_or_resume(schedule: V, generation: S, distance: V, queue: V, counts: V, depth: S,
                   active: S, limit: S, status: S, cursor: S, retry: ti.types.ndarray(ti.i32),
                   side: ti.template(), carry: ti.template()):
    # Resumption preserves both halves of the queue and the depth parity.
    # The display may be absent or arbitrarily far behind.
    size = ti.static(side * side)
    restart = True
    if generation[None] == 0:
        cursor[None] = 0
    else:
        if ti.static(carry):
            restart = not qualifies(active, status, retry, (size + 7) // 8)
        else:
            restart = retry[generation[None] - 1] < 0
        if restart:
            cursor[None] += 1
    kind = schedule[cursor[None] % schedule.shape[0]]
    if restart:
        limit[None] = ti.select(kind == 4, 1, size)
        depth[None] = 0
        status[None] = 0
        counts[0] = 0
        counts[1] = 0
    for i in range(ti.select(restart, size, 0)):
        distance[i] = size
        if is_seed(kind, i, side):
            distance[i] = 0
            slot = ti.atomic_add(counts[0], 1)
            queue[slot] = i
    if restart:
        active[None] = counts[0]


@ti.func
def qualifies(active: ti.template(), status: ti.template(), total: ti.template(), minimum: ti.template()):
    return active[None] > 0 and status[None] == 0 and total[None] >= minimum


@ti.kernel
def decide(active: S, status: S, total: S, flag: S, minimum: ti.template()):
    flag[None] = int(qualifies(active, status, total, minimum))


@ti.kernel
def record(generation: S, total: S, retry: V):
    retry[generation[None]] = total[None]


@ti.kernel
def guarded(active: S, status: S, generation: S, total: S, retry: V, minimum: ti.template()):
    if qualifies(active, status, total, minimum):
        retry[generation[None]] = total[None]


@ti.kernel
def near(distance: V, total: S):
    total[None] = 0
    for i in distance:
        if distance[i] <= 2:
            total[None] += 1


def loop_body(side):
    # These kernels are only valid in the active arm of a device WHILE.
    # Publication unconditionally advances depth and swaps queue halves.
    @ti.kernel
    def expand(distance: V, queue: V, counts: V, depth: S, active: S, limit: S, status: S):
        for i in range(active[None]):
            visit_neighbors(distance, queue, counts, depth, limit, i, side)

    @ti.kernel
    def advance(counts: V, depth: S, active: S, limit: S, status: S):
        publish_level(counts, depth, active, limit, status)

    return expand, advance


def separate_band(mode, carry):
    return mode == "split" or (not carry and mode in ("ordered", "guarded_ordered"))


def make_case(a, ops, mode, schedule, steps, storage=None, *, maskable=False):
    sampled = storage is None
    if mode.startswith("loop_"):
        if maskable:
            raise ValueError("unguarded levels require an active WHILE iteration")
        ops = (*ops[:2], *loop_body(a.side))
        mode = {"loop_single": "direct", "loop_ordered": "reuse_ordered", "loop_public": "public"}[mode]
    minimum = (a.side**2 + 7) // 8

    ordered = mode in ("ordered", "guarded_ordered", "reuse_ordered", "guarded_reuse_ordered",
                       "unrolled_ordered", "branch_ordered")
    public = mode in ("public", "pair", "guarded_pair", "unrolled", "unrolled_public", "branch_public")
    log = None

    def start(b, port, *inputs):
        nonlocal log
        # A manual pair must share its cursor across both entry points.
        cursor = port("cursor") if public else b.private_ndarray("cursor", ti.i32, (), exclusive_submission=not ordered)
        if a.carry:
            log = port("total") if public else b.private_ndarray("total", ti.i32, (), exclusive_submission=not ordered)
        else:
            log = port("retry", steps)
        b.dispatch(seed_or_resume, *inputs, cursor, log, template_args=dict(side=a.side, carry=a.carry))
        return log if a.carry else None

    def plan(b, port, generation, distance, depth, total):
        active, status = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=0) for k in ("active", "status")]
        retry = port("retry", steps) if log is None else log
        if mode.startswith(("guarded", "unrolled")):
            b.dispatch(guarded, active, status, generation, total, retry, template_args=dict(minimum=minimum))
        else:
            flag = port("eligible")
            cond, yes = b.create_sequential(), b.create_sequential()
            cond.dispatch(decide, active, status, total, flag, template_args=dict(minimum=minimum))
            yes.dispatch(record, generation, total, retry)
            b.if_then_else(cond, yes, predicate=flag, control_inputs=(active, status, total))
        display(b, port, generation, distance, total)

    def display(b, port, generation, distance, total):
        if sampled or a.history:
            band = b.private_ndarray("band", ti.i32, ()) if separate_band(mode, a.carry) else total
            b.dispatch(near, distance, band)
            if sampled:
                b.observe(generation, band, name="near")
            if a.history:
                b.dispatch(record, generation, band, port("bands", steps))

    route = "public" if public else "probe"
    if mode.startswith(("unrolled", "branch_")):
        route = "unrolled" if public else "unrolled_private"
    elif mode == "block":
        route = "hand_block"
    g, bound, data = build(route, ops, a.side, a.budget, schedule, steps, early_history=True,
                           entry=sampled, sample_frontier=sampled, storage=storage, maskable=maskable,
                           start=start if a.resume else None, ordered_total=ordered, terminal_history=not a.stream,
                           before_reached=display if a.carry else None, after_reached=None if a.carry else plan)
    if sampled:
        if not a.carry:
            data["retry"].fill(-1)
        if a.history:
            data["bands"].fill(-1)
    return g, bound, data


class Case:
    def __init__(self, a, mode, ops, schedule, steps):
        self.label = mode
        # Same mask-safe loop. Isolate the terminal arm trial by allowing
        # the loop comparison alone at the same batch waits.
        conditional = mode.startswith("conditional_")
        loop_only = mode.startswith("looponly_")
        separate = mode.startswith("separate_")
        full_cycle = mode.startswith("fullcycle_")
        split_choice = mode.startswith("splitchoice_")
        adaptive = loop_only or separate or full_cycle or split_choice or mode.startswith("adaptive_")
        if conditional or adaptive:
            mode = mode.split("_", 1)[1]
        tail_only = mode.startswith("tail_")
        if tail_only:
            mode = mode[len("tail_"):]
        segmented = mode.startswith("segmented")
        if segmented:
            mode = "direct" if mode == "segmented" else mode[len("segmented_"):]
        self.mode = mode
        self.idle = None
        self.costs = []
        params = (a, ops, mode, schedule, steps)
        start = perf_counter_ns()
        if conditional:
            with patch.object(_graph, "_control_policy_for_submission", return_value=None):
                self.g, self.bound, self.data = make_case(*params, maskable=True)
        elif full_cycle:
            # Retain the same joined recording but always measure twelve cycles.
            with patch.object(_graph, "_RotatingChoicePolicy", _graph._ObservedControlPolicy):
                self.g, self.bound, self.data = make_case(*params, maskable=True)
        elif loop_only or separate:
            # Same policy, bindings and arms. Disable only the combined idle graph.
            with patch.object(_graph, "_masked_idle_choice", return_value=None):
                self.g, self.bound, self.data = make_case(*params, maskable=True)
        elif adaptive:
            self.g, self.bound, self.data = make_case(*params, maskable=True)
        elif segmented:
            with patch.object(_graph, "_decision_runs", return_value=()):
                self.g, self.bound, self.data = make_case(*params)
        elif tail_only:
            runs = _graph._decision_runs
            with patch.object(_graph, "_decision_runs", lambda nodes: _graph._decision_suffix(nodes, runs(nodes))):
                self.g, self.bound, self.data = make_case(*params)
        elif mode == "retained":
            with patch.object(_graph, "_optional_control_segments", return_value={}):
                self.g, self.bound, self.data = make_case(*params)
        else:
            self.g, self.bound, self.data = make_case(*params)
        if (split_choice or full_cycle) and self.g._control_policy is not None:
            # Prior recording: join only the masked WHILE, keep the
            # conditional WHILE and its terminal choice separate.
            joined = self.g._instance._executable._masked_idle_region
            if joined is not None:
                joined.join_conditional = False
        if loop_only and self.g._control_policy is not None:
            self.g._instance._executable._trial_decision = None
        if mode in ("pair", "guarded_pair", "unrolled"):
            self.idle, self.plain, _ = make_case(*params, storage=self.data)
        self.build_ms = (perf_counter_ns() - start) / 1e6

    def submit(self, sample):
        if sample:
            assert self.g.request_observation()
        elif self.idle is not None:
            return self.idle.submit(self.plain, observations=False)
        return self.g.submit(self.bound, observations="requested")

    def batch(self, a, start, count, pos, starts, refs, bands):
        begin = perf_counter_ns()
        for i in range(count):
            ticket = self.submit(i == pos)
        sent = perf_counter_ns()
        ticket.wait()
        done = perf_counter_ns()
        snap = self.g.poll_observations() if pos >= 0 else None
        end = perf_counter_ns()
        self.costs.append(((sent - begin) / count, done - sent, end - done, (end - begin) / count))
        if pos >= 0:
            step = start + pos
            j = step % len(refs)
            values = snap.values
            kind, incoming = starts[j]
            if incoming is None:
                check_entry(values, "probe", a.side, kind)
            else:
                assert values["entry"]["active"] == incoming
            assert values["display"]["generation"] == step
            assert tuple(values["display"][k] for k in ("depth", "active", "status", "total")) == refs[j][0]
            key = "band" if separate_band(self.mode, a.carry) else "total"
            assert values["near"] == {"generation": step, key: bands[j]}

    def verify(self, a, timed, refs, bands):
        graphs = (self.g, self.idle) if self.idle else (self.g,)
        memory = [g.execution_stats().memory for g in graphs]
        stats = self.g.latest_observation_stats()
        assert not (stats["pending"] or stats["request_pending"] or stats["skipped"])
        host = sum(m.observation_host_readback_bytes for m in memory)
        assert host == stats["delivered"] * 32 == (0 if a.off else a.samples + 1) * 32
        policy = self.g._control_policy
        # Inspect caches only after the last timed wait. A prepared trial
        # need not be the schedule selected for subsequent batches.
        arm_trial = any(getattr(n, "_trial_arm_cache", None) is not None for n in self.g._spec.structured_control_nodes)
        idle_choice = any(
            "terminal" in n._trial_masked_caches
            and n._trial_masked_caches["terminal"]._debug_graph_stats(False)["last_path"].startswith("cuda_masked_")
            for n in self.g._spec.structured_control_nodes if isinstance(n, _graph._CompiledWhileGraphNode)
        )
        joined_conditional = any(
            "terminal" in n._native_region_caches
            and n._native_region_caches["terminal"]._debug_graph_stats(False)["last_path"]
            in ("cuda_capture", "cuda_exact_replay", "cuda_patched_replay")
            for n in self.g._spec.structured_control_nodes if isinstance(n, _graph._CompiledWhileGraphNode)
        )
        comparison = dict(eligible=policy is not None, arm_trial=arm_trial or idle_choice, idle_choice=idle_choice,
                          joined_conditional=joined_conditional,
                          masked_batches=policy.masked_batches if policy else 0,
                          decisions=policy.decisions if policy else 0, disabled=bool(policy and policy.disabled),
                          period=len(policy._pattern) if policy else 0)
        counters = []
        state = self.data if self.idle or self.mode in ("public", "unrolled_public", "branch_public", "loop_public") else self.g._instance._fixed_runtime_args
        with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
            for i in range(timed, timed + len(refs)):
                before = ti.runtime.stats()
                q = _graph._queue_submission_snapshot()
                ticket = self.submit(False)
                after = ti.runtime.stats()
                r = _graph._queue_submission_snapshot()
                ticket.wait()
                terminal, field = refs[i % len(refs)]
                np.testing.assert_array_equal(self.data["distance"].to_numpy(), field)
                _, n, err, reached = terminal
                active = n > 0 and err == 0
                if "predicate" in self.data:
                    assert self.data["predicate"][None] == int(active)
                if "eligible" in self.data:
                    assert self.data["eligible"][None] == int(active and 8 * reached >= a.side**2)
                if a.carry:
                    actual = tuple(self.data[k][None] for k in ("depth", "active", "status"))
                    assert (*actual, state["total"][None]) == terminal
                elif self.mode in ("public", "unrolled_public", "branch_public", "loop_public"):
                    assert state["total"][None] == bands[i % len(refs)]
                counters.append((after.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                                 after.synchronization.backend_waits - before.synchronization.backend_waits,
                                 None if not q else r["queue_submit_calls"] - q["queue_submit_calls"],
                                 None if not q else r["submitted_command_buffers"] - q["submitted_command_buffers"]))
            assert not reads.call_count
        steps = timed + len(refs)
        assert self.data["generation"][None] == steps
        history = [refs[i % len(refs)][0] for i in range(steps)]
        if not a.stream:
            np.testing.assert_array_equal(self.data["history"].to_numpy().reshape(-1, 4),
                                          [(d, n, err, -1) for d, n, err, _ in history])
        retry = [t if n and not err and 8 * t >= a.side**2 else -1 for _, n, err, t in history]
        if not a.carry:
            np.testing.assert_array_equal(self.data["retry"].to_numpy(), retry)
        if a.resume:
            assert state["cursor"][None] == retry[:-1].count(-1)
        app_bytes = sum(4 * int(np.prod(value.shape)) for value in self.data.values())
        if a.history:
            np.testing.assert_array_equal(self.data["bands"].to_numpy(), [bands[i % len(refs)] for i in range(steps)])
        skips = sum(s.get("snapshot_producer_skips", 0) for s in graphs[-1]._graph_stats if isinstance(s, dict))
        submit, tail, poll, whole = np.array(self.costs[1:]).T / 1000
        first = self.costs[0][-1] / 1000
        captures = getattr(self.g._instance._executable, "captures", ())
        print(json.dumps(dict(config=vars(a), label=self.label, build_ms=self.build_ms, first_us=first,
                              comparison=comparison, mean_us=float(whole.mean()), worst_us=float(whole.max()),
                              joined=len(graphs[-1]._spec._idle_tail[0]), capture_runs=sum(len(c.members) for c in captures),
                              submit_us=float(np.median(submit)), tail_us=float(np.median(tail)),
                              poll_us=float(np.median(poll)), p50_us=float(np.median(whole)),
                              p95_us=float(np.percentile(whole, 95)), host=host, counters=counters,
                              inclusive_us=(self.build_ms * 1000 + first + whole.sum() * a.rounds) / timed,
                              storage_waits=sum(m.internal_storage_waits for m in memory),
                              acquisitions=sum(m.workspace_lane_acquisitions for m in memory),
                              known=sum(m.persistent_bytes for m in memory), app_bytes=app_bytes, omitted=skips,
                              retry=retry[:len(refs)], terminal=history[:len(refs)], bands=bands)))
        for g in graphs:
            g.close()


def reference_cycle(a, schedule):
    # Compute each resumed field independently from the original seed
    # and cumulative budget, without replaying the production queue.
    starts, refs = [], []
    for kind in schedule:
        limit, incoming = a.budget, None
        while True:
            starts.append((kind, incoming))
            refs.append(reference(a.side, limit, kind))
            _, incoming, overflow, total = refs[-1][0]
            if not a.resume or not incoming or overflow or 8 * total < a.side**2:
                break
            limit += a.budget
    return starts, refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    p.add_argument("--modes", nargs="+", default=["direct"],
                   choices=("direct", "retained", "split", "ordered", "pair", "guarded", "guarded_ordered",
                            "guarded_pair", "unrolled", "unrolled_single", "unrolled_ordered", "unrolled_public",
                            "loop_single", "loop_ordered", "loop_public",
                            "block", "segmented", "segmented_ordered", "branch_single", "branch_ordered", "branch_public",
                            "reuse_ordered", "segmented_reuse_ordered", "guarded_reuse_ordered",
                            "tail_direct", "tail_reuse_ordered", "public", "segmented_public",
                            "conditional_direct", "adaptive_direct", "conditional_reuse_ordered",
                            "adaptive_reuse_ordered", "looponly_reuse_ordered", "separate_reuse_ordered",
                            "splitchoice_reuse_ordered", "splitchoice_direct", "splitchoice_public",
                            "fullcycle_reuse_ordered", "fullcycle_direct", "fullcycle_public",
                            "separate_direct", "separate_public", "conditional_public", "adaptive_public"))
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--rounds", type=int, default=8)
    cadence = p.add_mutually_exclusive_group()
    cadence.add_argument("--off", action="store_true")
    cadence.add_argument("--fixed", action="store_true", help="Request on the first step of each batch")
    p.add_argument("--resume", action="store_true", help="Continue eligible queues before advancing the seed")
    p.add_argument("--carry", action="store_true", help="Resume from one count instead of a per-step retry log")
    p.add_argument("--stream", action="store_true", help="Omit the per-step terminal log with --carry")
    p.add_argument("--history", action="store_true", help="Also consume the near count on every step")
    a = p.parse_args()
    if a.stream and (not a.carry or a.history):
        p.error("--stream requires --carry without --history")
    if a.carry and any(mode.endswith("reuse_ordered") for mode in a.modes):
        p.error("--carry already reuses the count in ordered mode")
    if a.carry and any(mode.startswith("branch_") for mode in a.modes):
        p.error("branch modes require the retry decision without --carry")
    if a.carry and any(mode.startswith("guarded") for mode in a.modes):
        p.error("guarded log writes are inapplicable with --carry")
    if "block" in a.modes and not (a.carry and a.arch == "cuda" and 256 < a.side**2 <= 16384):
        p.error("block requires --carry, CUDA and 257 to 16384 cells")
    a.resume = a.resume or a.carry
    if a.side < 4 or min(a.budget, a.rounds, a.samples) < 1:
        p.error("expected side >= 4 and positive counts")
    ti.init(arch=getattr(ti, a.arch), offline_cache=False, enable_fallback=False)
    schedule = list(range(7))
    starts, refs = reference_cycle(a, schedule)
    bands = [int(np.count_nonzero(field <= 2)) for _, field in refs]
    ops = kernels(a.side, True)
    timed = 1 + a.samples * a.rounds
    cases = []
    for mode in a.modes:
        case = Case(a, mode, ops, schedule, timed + len(refs))
        case.batch(a, 0, 1, -1 if a.off else 0, starts, refs, bands)
        cases.append(case)
    rng = random.Random(430)
    for i in range(a.samples):
        pos = -1 if a.off else 0 if a.fixed else i % a.rounds
        for case in rng.sample(cases, len(cases)):
            case.batch(a, 1 + i * a.rounds, a.rounds, pos, starts, refs, bands)
    for case in cases:
        case.verify(a, timed, refs, bands)


if __name__ == "__main__":
    main()
