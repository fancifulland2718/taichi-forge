"""Commit a distance field only after a completed grid traversal.

A device reader must receive either this step's field or an explicit error.
Keep the preceding committed field intact on overflow or budget exhaustion.
Compare a mixed serial/range switch with handwritten guarded publication,
fully unrolled traversal, and synchronous host selection in fresh processes.
Direct uses the final queue length itself as a nonzero rejection condition.
Direct_bound supplies the reached-cell reduction workspace. Direct_shared
holds the same private reduction on a single allocation for comparison.
"""
import argparse
import json
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti

from graph_frontier_boundary_bench import measure_batches
from graph_frontier_bench import S, V, build, check_entry, kernels, reference
from taichi_forge.graph import _graph


@ti.func
def outcome(active: ti.template(), status: ti.template()):
    return ti.select(status[None] != 0, 2, int(active[None] != 0))


@ti.kernel
def classify(active: S, status: S, reason: S):
    reason[None] = outcome(active, status)


@ti.kernel
def commit(distance: V, field: V):
    for i in distance:
        field[i] = distance[i]


@ti.kernel
def publish(generation: S, version: S):
    version[None] = generation[None]


@ti.kernel
def reject(version: S, code: ti.template()):
    version[None] = code


@ti.kernel
def reject_frontier(status: S, version: S):
    version[None] = -1 - status[None]


@ti.kernel
def guarded(active: S, status: S, generation: S, distance: V, field: V, version: S):
    for i in distance:
        reason = outcome(active, status)
        if reason == 0:
            field[i] = distance[i]
        if i == 0:
            version[None] = ti.select(reason == 0, generation[None], -reason)


@ti.kernel
def read_current(generation: S, field: V, version: S, sample: S):
    sample[None] = -1
    if version[None] == generation[None]:
        sample[None] = field[generation[None] % field.shape[0]]


@ti.kernel
def consume(generation: S, version: S, sample: S, log: V):
    log[2 * generation[None]] = version[None]
    log[2 * generation[None] + 1] = sample[None]
    version[None] = -3
    sample[None] = -3


def make_case(mode, side, budget, schedule, steps, *, count_consumer="history", storage=None):
    direct = mode in ("direct", "direct_bound")
    field = version = None

    def wrap(builder, traversal, port, generation, distance, active, status):
        # All schedules have positive capacity. Even on overflow the
        # clipped queue is nonempty. Only an empty queue may publish.
        nonlocal field, version
        field, version = port("field", side * side), port("version")
        failed, done = builder.create_sequential(), builder.create_sequential()
        failed.dispatch(reject_frontier, status, version)
        done.dispatch(commit, distance, field)
        done.dispatch(publish, generation, version)
        builder.if_then_else(traversal, failed, predicate=active, else_region=done, name="reject_unfinished")

    def classify_and_commit(builder, port, generation, distance):
        nonlocal field, version
        active, status = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in ("active", "status")]
        field, version = port("field", side * side), port("version")
        if mode in ("hand", "unrolled"):
            builder.dispatch(guarded, active, status, generation, distance, field, version)
        else:
            reason = port("reason") if mode == "public" else builder.private_ndarray("reason", ti.i32, ())
            cond, done, limited, overflow = [builder.create_sequential() for _ in range(4)]
            cond.dispatch(classify, active, status, reason)
            done.dispatch(commit, distance, field)
            done.dispatch(publish, generation, version)
            limited.dispatch(reject, version, template_args={"code": -1})
            overflow.dispatch(reject, version, template_args={"code": -2})
            builder.switch(cond, [done, limited, overflow], selector=reason, control_inputs=(active, status),
                           lowering_mode="auto" if mode == "public" else mode, name="commit_if_complete")

    def append(builder, port, generation, distance, depth, total):
        if not direct:
            classify_and_commit(builder, port, generation, distance)
        sample = port("sample")
        builder.dispatch(read_current, generation, field, version, sample)
        if count_consumer != "none":
            builder.observe(generation, version, sample, name="consumer")
        builder.dispatch(consume, generation, version, sample, port("log", 2 * steps))

    route = "reader_unrolled" if mode == "unrolled" else "reader"
    if mode == "direct_bound":
        route = "reader_public"
    if count_consumer == "display":
        route = {"reader": "probe", "reader_public": "public", "reader_unrolled": "unrolled"}[route]
    elif count_consumer == "none":
        route = "hand" if mode == "unrolled" else "control"
    elif count_consumer != "history":
        raise ValueError("unknown reached-count consumer")
    return build(route, kernels(side, True), side, budget, schedule, steps,
                 early_history=True, entry=True, after_reached=append, wrap_traversal=wrap if direct else None,
                 storage=storage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="vulkan")
    parser.add_argument("--mode", choices=("auto", "direct", "direct_bound", "direct_shared", "public",
                                      "shared", "portable", "native_required", "hand", "unrolled"), default="auto")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--samples", type=int, default=64)
    schedules = dict(mixed=[0, 1, 2, 3, 4, 5, 6], accepted=[0, 3, 5], limited=[1, 2, 4])
    parser.add_argument("--schedule", choices=schedules, default="mixed")
    a = parser.parse_args()
    if a.side < 4 or min(a.rounds, a.samples, a.budget) < 1:
        parser.error("Use side >= 4 and positive counts")
    if a.mode == "portable":
        a.sync = True
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    schedule = schedules[a.schedule]
    refs = [reference(a.side, a.budget, kind) for kind in schedule]
    n = len(schedule)
    steps = 1 + a.samples * a.rounds + n
    expected = []
    for step in range(steps):
        (_, active, status, _), field = refs[step % n]
        version = -2 if status else -1 if active else step
        expected.append((version, -1 if version < 0 else int(field[step % field.size])))

    def check(record, step):
        check_entry(record, "reader", a.side, schedule[step % n])
        assert record["display"]["generation"] == step
        assert tuple(record["display"][k] for k in ("depth", "active", "status", "total")) == refs[step % n][0]
        version, sample = expected[step]
        assert record["consumer"] == dict(generation=step, version=version, sample=sample)

    start = perf_counter_ns()
    baseline = {"shared": "auto", "direct_shared": "direct"}
    graph, bound, args = make_case(baseline.get(a.mode, a.mode), a.side, a.budget, schedule, steps)
    if a.mode in baseline:
        graph._slot_local_probes = graph._reuse_idle_probes = False
    args["field"].fill(-7)
    ready = perf_counter_ns()

    def once():
        if a.sync:
            graph.run(bound)
            return graph.latest_observations()
        return graph.submit(bound).observations()

    first = once()
    warm = perf_counter_ns()
    check(first, 0)
    submit, tail, read, whole = measure_batches(a, graph, bound, once, check)
    m = graph.execution_stats().memory
    timed = steps - n
    assert m.observation_host_readback_bytes == 36 * timed
    # Separate counter window. Disable observations and verify each commit
    # (including preservation on both rejection paths) after completion.
    previous = np.full(a.side**2, -7, np.int32)
    for i in range(timed):
        if expected[i][0] >= 0:
            previous = refs[i % n][1]
    np.testing.assert_array_equal(args["field"].to_numpy(), previous)
    counters = []
    with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
        for step in range(timed, steps):
            if a.sync:
                check(once(), step)
            else:
                before = ti.runtime.stats()
                q = _graph._queue_submission_snapshot()
                ticket = graph.submit(bound, observations=False)
                submitted = ti.runtime.stats()
                after = _graph._queue_submission_snapshot()
                ticket.wait()
                counters.append((submitted.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                                 submitted.synchronization.backend_waits - before.synchronization.backend_waits,
                                 None if not q else after["queue_submit_calls"] - q["queue_submit_calls"],
                                 None if not q else after["submitted_command_buffers"] - q["submitted_command_buffers"]))
            if expected[step][0] >= 0:
                previous = refs[step % n][1]
            np.testing.assert_array_equal(args["field"].to_numpy(), previous)
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[step % n][1])
        if not a.sync:
            assert not reads.call_count
    assert args["generation"][None] == steps and args["version"][None] == args["sample"][None] == -3
    np.testing.assert_array_equal(args["log"].to_numpy().reshape(-1, 2), expected)
    np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), [refs[i % n][0] for i in range(steps)])
    print(json.dumps(dict(config=vars(a), build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1e3,
                          submit_us=None if a.sync else float(np.median(submit)),
                          tail_us=None if a.sync else float(np.median(tail)),
                          read_us=None if a.sync else float(np.median(read)),
                          p50_us=float(np.median(whole)), p95_us=float(np.percentile(whole, 95)),
                          inclusive_us=((warm - start) / 1000 + whole.sum() * a.rounds) / timed,
                          exact=timed, display=a.samples, host=m.observation_host_readback_bytes,
                          local=graph._slot_local_probes, known=m.persistent_bytes, slots=m.observation_arena_slots,
                          slot_waits=m.observation_arena_waits, storage_waits=m.internal_storage_waits,
                          reads=reads.call_count, counters=counters, accepted=sum(v >= 0 for v, _ in expected[:timed]))))
    graph.close()


if __name__ == "__main__":
    main()
