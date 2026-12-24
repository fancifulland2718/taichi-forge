"""Compare display-only counting with two graphs on one frontier state.

Run one mode per fresh process. Every step traverses, records terminal
state, conditionally publishes, reads the committed field and clears its
version. A request samples the incoming queue, reached count and consumer
together. --history additionally needs the reached count on every step.
Retained forces the original unfiltered payload. Pair explicitly maintains
a second direct graph without the reduction. Unrolled pairs hand schedules.
"""
import argparse
import json
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import check_entry, reference
from graph_frontier_commit_bench import make_case
from taichi_forge.graph import _graph


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), default="vulkan")
    p.add_argument("--mode", choices=("direct", "retained", "pair", "hand", "unrolled"), default="direct")
    p.add_argument("--history", action="store_true")
    p.add_argument("--off", action="store_true")
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--rounds", type=int, default=8)
    a = p.parse_args()
    if a.side < 4 or min(a.budget, a.samples, a.rounds) < 1:
        p.error("expected a side of at least four and positive counts")
    if a.mode == "pair" and a.history:
        p.error("a required count cannot be dropped on unsampled steps")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    schedule = [0, 1, 2, 3, 4, 5, 6]
    refs = [reference(a.side, a.budget, k) for k in schedule]
    n = len(schedule)
    timed = 1 + a.samples * a.rounds
    steps = timed + n
    log, history = [], []
    for i in range(steps):
        (depth, active, status, count), field = refs[i % n]
        version = -2 if status else -1 if active else i
        log.append((version, -1 if version < 0 else int(field[i % field.size])))
        history.append((depth, active, status, count if a.history else -1))

    def check(snapshot, step):
        values = snapshot.values
        check_entry(values, "reader", a.side, schedule[step % n])
        assert values["display"]["generation"] == step
        assert tuple(values["display"][k] for k in ("depth", "active", "status", "total")) == refs[step % n][0]
        assert values["consumer"] == dict(generation=step, version=log[step][0], sample=log[step][1])

    mode = a.mode if a.mode in ("hand", "unrolled") else "direct"
    params = (mode, a.side, a.budget, schedule, steps)
    start = perf_counter_ns()
    if a.mode == "retained":
        with patch.object(_graph, "_optional_control_segments", return_value={}):
            g, bound, args = make_case(*params, count_consumer="history" if a.history else "display")
    else:
        g, bound, args = make_case(*params, count_consumer="history" if a.history else "display")
    pair = a.mode in ("pair", "unrolled") and not a.history
    if pair:
        idle, idle_bound, _ = make_case(*params, count_consumer="none", storage=args)
    args["field"].fill(-7)
    ready = perf_counter_ns()

    def submit(sample):
        if sample:
            if not g.request_observation():
                raise AssertionError('display request already pending')
        elif pair:
            return idle.submit(idle_bound, observations=False)
        return g.submit(bound, observations="requested")

    submit(not a.off).wait()
    first = None if a.off else g.poll_observations()
    warm = perf_counter_ns()
    if not a.off:
        check(first, 0)
    costs = []
    for batch in range(a.samples):
        position = -1 if a.off else batch % a.rounds
        begin = perf_counter_ns()
        for i in range(a.rounds):
            ticket = submit(i == position)
        returned = perf_counter_ns()
        ticket.wait()
        finished = perf_counter_ns()
        sample = None if a.off else g.poll_observations()
        end = perf_counter_ns()
        costs.append(((returned - begin) / a.rounds, finished - returned,
                      end - finished, (end - begin) / a.rounds))
        if not a.off:
            check(sample, 1 + batch * a.rounds + position)
    submit_us, tail, poll, whole = np.asarray(costs).T / 1000
    graphs = (g, idle) if pair else (g,)
    memory = [graph.execution_stats().memory for graph in graphs]
    stats = g.latest_observation_stats()
    assert not (stats["pending"] or stats["skipped"] or stats["request_pending"])
    assert stats["delivered"] == (0 if a.off else a.samples + 1)
    host = sum(m.observation_host_readback_bytes for m in memory)
    assert host == stats["delivered"] * 36

    previous = np.full(a.side ** 2, -7, np.int32)
    for i in range(timed):
        if log[i][0] >= 0:
            previous = refs[i % n][1]
    np.testing.assert_array_equal(args["field"].to_numpy(), previous)
    counters = []
    with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
        for i in range(timed, steps):
            before = ti.runtime.stats()
            q = _graph._queue_submission_snapshot()
            ticket = submit(False)
            after = ti.runtime.stats()
            r = _graph._queue_submission_snapshot()
            ticket.wait()
            counters.append((after.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                             after.synchronization.backend_waits - before.synchronization.backend_waits,
                             None if not q else r["queue_submit_calls"] - q["queue_submit_calls"],
                             None if not q else r["submitted_command_buffers"] - q["submitted_command_buffers"]))
            if log[i][0] >= 0:
                previous = refs[i % n][1]
            np.testing.assert_array_equal(args["field"].to_numpy(), previous)
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[i % n][1])
        assert not reads.call_count
    assert args["generation"][None] == steps and args["version"][None] == args["sample"][None] == -3
    np.testing.assert_array_equal(args["log"].to_numpy().reshape(-1, 2), log)
    np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), history)
    print(json.dumps(dict(config=vars(a), build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1e3,
                          submit_us=float(np.median(submit_us)), tail_us=float(np.median(tail)),
                          poll_us=float(np.median(poll)), p50_us=float(np.median(whole)),
                          p95_us=float(np.percentile(whole, 95)),
                          inclusive_us=((warm - start) / 1000 + whole.sum() * a.rounds) / timed,
                          known=sum(m.persistent_bytes for m in memory), display=stats["delivered"], host=host,
                          storage_waits=sum(m.internal_storage_waits for m in memory),
                          slots=sum(m.observation_arena_slots for m in memory), reads=reads.call_count,
                          graphs=len(graphs), counters=counters)))
    for graph in graphs:
        graph.close()


if __name__ == "__main__":
    main()
