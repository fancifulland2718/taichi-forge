"""Use frontier coverage to schedule retries, then display a local distance band.

An unfinished traversal without overflow qualifies if it reached at least
one eighth of the grid. The selected arm records that step's reached count.
The optional scan then reuses the counter to count cells within two hops.
Compare a separate counter, forced retention, a second graph without the
display, predicated recording and a hand-unrolled pair on the same workload.
"""
import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti
from graph_frontier_bench import S, V, build, check_entry, kernels, reference
from taichi_forge.graph import _graph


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


def make_case(a, ops, mode, schedule, steps, storage=None):
    sampled = storage is None
    minimum = (a.side**2 + 7) // 8

    def plan(b, port, generation, distance, depth, total):
        active, status = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=0) for k in ("active", "status")]
        retry = port("retry", steps)
        if mode in ("guarded", "guarded_pair", "unrolled"):
            b.dispatch(guarded, active, status, generation, total, retry, template_args=dict(minimum=minimum))
        else:
            flag = port("eligible")
            cond, yes = b.create_sequential(), b.create_sequential()
            cond.dispatch(decide, active, status, total, flag, template_args=dict(minimum=minimum))
            yes.dispatch(record, generation, total, retry)
            b.if_then_else(cond, yes, predicate=flag, control_inputs=(active, status, total))
        if sampled or a.history:
            band = b.private_ndarray("band", ti.i32, ()) if mode == "split" else total
            b.dispatch(near, distance, band)
            if sampled:
                b.observe(generation, band, name="near")
            if a.history:
                b.dispatch(record, generation, band, port("bands", steps))

    route = "unrolled" if mode == "unrolled" else "public" if mode in ("pair", "guarded_pair") else "probe"
    g, bound, data = build(route, ops, a.side, a.budget, schedule, steps, early_history=True,
                           entry=sampled, sample_frontier=sampled, after_reached=plan, storage=storage)
    if sampled:
        data["retry"].fill(-1)
        if a.history:
            data["bands"].fill(-1)
    return g, bound, data


class Case:
    def __init__(self, a, mode, ops, schedule, steps):
        self.mode = mode
        self.idle = None
        self.costs = []
        params = (a, ops, mode, schedule, steps)
        start = perf_counter_ns()
        if mode == "retained":
            with patch.object(_graph, "_optional_control_segments", return_value={}):
                self.g, self.bound, self.data = make_case(*params)
        else:
            self.g, self.bound, self.data = make_case(*params)
        if mode in ("pair", "guarded_pair", "unrolled"):
            self.idle, self.plain, _ = make_case(*params, storage=self.data)
        self.build_ms = (perf_counter_ns() - start) / 1e6

    def submit(self, sample):
        if sample:
            assert self.g.request_observation()
        elif self.idle is not None:
            return self.idle.submit(self.plain, observations=False)
        return self.g.submit(self.bound, observations="requested")

    def batch(self, a, start, count, pos, schedule, refs, bands):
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
            j = step % len(schedule)
            values = snap.values
            check_entry(values, "probe", a.side, schedule[j])
            assert values["display"]["generation"] == step
            assert tuple(values["display"][k] for k in ("depth", "active", "status", "total")) == refs[j][0]
            key = "band" if self.mode == "split" else "total"
            assert values["near"] == {"generation": step, key: bands[j]}

    def verify(self, a, timed, refs, bands):
        graphs = (self.g, self.idle) if self.idle else (self.g,)
        memory = [g.execution_stats().memory for g in graphs]
        stats = self.g.latest_observation_stats()
        assert not (stats["pending"] or stats["request_pending"] or stats["skipped"])
        host = sum(m.observation_host_readback_bytes for m in memory)
        assert host == stats["delivered"] * 32 == (0 if a.off else a.samples + 1) * 32
        counters = []
        with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
            for i in range(timed, timed + len(refs)):
                before = ti.runtime.stats()
                q = _graph._queue_submission_snapshot()
                ticket = self.submit(False)
                after = ti.runtime.stats()
                r = _graph._queue_submission_snapshot()
                ticket.wait()
                np.testing.assert_array_equal(self.data["distance"].to_numpy(), refs[i % len(refs)][1])
                counters.append((after.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                                 after.synchronization.backend_waits - before.synchronization.backend_waits,
                                 None if not q else r["queue_submit_calls"] - q["queue_submit_calls"],
                                 None if not q else r["submitted_command_buffers"] - q["submitted_command_buffers"]))
            assert not reads.call_count
        steps = timed + len(refs)
        assert self.data["generation"][None] == steps
        history = [refs[i % len(refs)][0] for i in range(steps)]
        np.testing.assert_array_equal(self.data["history"].to_numpy().reshape(-1, 4),
                                      [(d, n, err, -1) for d, n, err, _ in history])
        retry = [t if n and not err and 8 * t >= a.side**2 else -1 for _, n, err, t in history]
        np.testing.assert_array_equal(self.data["retry"].to_numpy(), retry)
        if a.history:
            np.testing.assert_array_equal(self.data["bands"].to_numpy(), [bands[i % len(refs)] for i in range(steps)])
        skips = sum(s.get("snapshot_producer_skips", 0) for s in graphs[-1]._graph_stats if isinstance(s, dict))
        submit, tail, poll, whole = np.array(self.costs[1:]).T / 1000
        first = self.costs[0][-1] / 1000
        print(json.dumps(dict(config=vars(a), label=self.mode, build_ms=self.build_ms, first_us=first,
                              submit_us=float(np.median(submit)), tail_us=float(np.median(tail)),
                              poll_us=float(np.median(poll)), p50_us=float(np.median(whole)),
                              p95_us=float(np.percentile(whole, 95)), host=host, counters=counters,
                              inclusive_us=(self.build_ms * 1000 + first + whole.sum() * a.rounds) / timed,
                              storage_waits=sum(m.internal_storage_waits for m in memory),
                              known=sum(m.persistent_bytes for m in memory), omitted=skips,
                              retry=retry[:len(refs)], terminal=history[:len(refs)], bands=bands)))
        for g in graphs:
            g.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    p.add_argument("--modes", nargs="+", default=["direct"],
                   choices=("direct", "retained", "split", "pair", "guarded", "guarded_pair", "unrolled"))
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--off", action="store_true")
    p.add_argument("--history", action="store_true", help="Also consume the near count on every step")
    a = p.parse_args()
    if a.side < 4 or min(a.budget, a.rounds, a.samples) < 1:
        p.error("expected side >= 4 and positive counts")
    ti.init(arch=getattr(ti, a.arch), offline_cache=False, enable_fallback=False)
    schedule = list(range(7))
    refs = [reference(a.side, a.budget, k) for k in schedule]
    bands = [int(np.count_nonzero(field <= 2)) for _, field in refs]
    ops = kernels(a.side, True)
    timed = 1 + a.samples * a.rounds
    cases = []
    for mode in a.modes:
        case = Case(a, mode, ops, schedule, timed + len(refs))
        case.batch(a, 0, 1, -1 if a.off else 0, schedule, refs, bands)
        cases.append(case)
    rng = random.Random(430)
    for i in range(a.samples):
        pos = -1 if a.off else i % a.rounds
        for case in rng.sample(cases, len(cases)):
            case.batch(a, 1 + i * a.rounds, a.rounds, pos, schedule, refs, bands)
    for case in cases:
        case.verify(a, timed, refs, bands)


if __name__ == "__main__":
    main()
