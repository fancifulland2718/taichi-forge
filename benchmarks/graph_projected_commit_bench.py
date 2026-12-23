"""A projected solve as the condition for committing the current field.

Direct selection uses the existing changed flag (-1 invalid, 0 accepted,
1 unfinished). Compare a separate classifier, explicit split and hand guards.
Use --device-only to keep the same consumers but omit all host snapshots.
Only a successful solve publishes a field. A rejected step must leave the
previous field intact and must not sample it as a new solution.
"""
import argparse
import json
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti

from graph_frontier_boundary_bench import measure_batches
from graph_projected_solve_bench import (
    DISPLAY_THRESHOLD, THRESHOLD, S, V, X, measure_coverage, record_coverage, reference,
)
from graph_projected_terminal_bench import record_solve
from taichi_forge.graph import _graph


@ti.func
def reason(loads: ti.template(), step: ti.template(), predicate: ti.template()):
    return ti.select(loads[step[None] % loads.shape[0]] < 0, -1, predicate[None])


@ti.func
def initialize_checked(x: ti.template(), loads: ti.template(), step: ti.template(),
                       changed: ti.template(), predicate: ti.template()):
    # Keep an invalid load distinct from a converged zero-load solve.
    load = loads[step[None] % loads.shape[0]]
    changed[None] = int(load > 0) - int(load < 0)
    predicate[None] = int(changed[None] > 0)
    for i in x:
        x[i] = 0.0


@ti.kernel
def start_checked(x: X, loads: X, step: S, changed: S, predicate: S):
    initialize_checked(x, loads, step, changed, predicate)


@ti.kernel
def start_checked_counted(x: X, loads: X, step: S, changed: S, predicate: S, count: S):
    count[None] = 0
    initialize_checked(x, loads, step, changed, predicate)


@ti.kernel
def pending(changed: S, predicate: S):
    predicate[None] = int(changed[None] > 0)


@ti.kernel
def classify_terminal(changed: S, predicate: S, selector: S):
    selector[None] = ti.select(changed[None] < 0, -1, predicate[None])


@ti.kernel
def classify(loads: X, step: S, predicate: S, selector: S):
    selector[None] = reason(loads, step, predicate)


@ti.kernel
def publish(x: X, field: X):
    for i in field:
        field[i] = x[i]


@ti.func
def mark(step: ti.template(), version: ti.template(), events: ti.template(), code: ti.i32):
    version[None] = -code
    if code == 0:
        version[None] = step[None]
    events[code] += 1


@ti.kernel
def stamp(step: S, version: S, events: V, code: ti.template()):
    mark(step, version, events, code)


@ti.kernel
def guarded_publish(loads: X, step: S, predicate: S, x: X, field: X, version: S, events: V):
    choice = reason(loads, step, predicate)
    mark(step, version, events, ti.select(choice < 0, 2, choice))
    for i in field:
        if version[None] == step[None]:
            field[i] = x[i]


@ti.func
def prior_count(step: ti.template(), above: ti.template()):
    # The initial field is below both thresholds. Never load scratch
    # before the first publication, even on a rejected first solve.
    value = 0
    if step[None] > 0:
        value = above[None]
    return value


@ti.kernel
def record_prior(step: S, above: S, counts: V):
    counts[step[None]] = prior_count(step, above)


@ti.kernel
def guarded_record(step: S, version: S, above: S, counts: V, accepted: ti.template(), trial: ti.template()):
    if (version[None] == step[None]) == accepted:
        if ti.static(trial):
            counts[step[None]] = prior_count(step, above)
        else:
            counts[step[None]] = above[None]


@ti.kernel
def consume(step: S, version: S, field: X, sample: ti.types.ndarray(ti.f32, 0)):
    sample[None] = -1.0
    if version[None] == step[None]:
        sample[None] = field[step[None] % field.shape[0]]


@ti.func
def record_and_clear(step: ti.template(), version: ti.template(), sample: ti.template(),
                     history: ti.template(), readings: ti.template()):
    history[step[None]] = version[None]
    readings[step[None]] = sample[None]
    version[None] = -3
    sample[None] = -2.0
    step[None] += 1


@ti.kernel
def finish(step: S, version: S, sample: ti.types.ndarray(ti.f32, 0), history: V, readings: X):
    record_and_clear(step, version, sample, history, readings)


@ti.kernel
def finish_with_decisions(step: S, version: S, sample: ti.types.ndarray(ti.f32, 0), history: V, readings: X,
                          decisions: S):
    # The host needs only acceptance. Keep the most recent 31 outcomes
    # in order across batch boundaries, without signed overflow.
    accepted = int(version[None] == step[None])
    decisions[None] = (decisions[None] & 0x3fffffff) * 2 + accepted
    record_and_clear(step, version, sample, history, readings)


@ti.kernel
def finish_with_feedback(step: S, version: S, sample: ti.types.ndarray(ti.f32, 0), history: V, readings: X, loads: X):
    # Only the current lane has been consumed. Its last use has no successor.
    i = step[None]
    if i + loads.shape[0] < history.shape[0]:
        lane = i % loads.shape[0]
        value = loads[lane]
        loads[lane] = ti.min(4096.0, 2.0 * value) if version[None] == i else 0.25 * value
    record_and_clear(step, version, sample, history, readings)


@ti.kernel
def fraction(above: S, active: S, share: S):
    share[None] = (10000 * above[None]) // ti.max(1, active[None])


@ti.func
def count_both(field: ti.template(), above: ti.template(), active: ti.template()):
    above[None] = 0
    active[None] = 0
    for i in field:
        if field[i] > DISPLAY_THRESHOLD:
            above[None] += 1
        if field[i] > THRESHOLD:
            active[None] += 1


@ti.kernel
def histogram(field: X, above: S, active: S):
    count_both(field, above, active)


@ti.kernel
def fused_fraction(field: X, above: S, active: S, share: S):
    count_both(field, above, active)
    share[None] = (10000 * above[None]) // ti.max(1, active[None])


@ti.kernel
def count_above(field: X, above: S, threshold: ti.f32):
    above[None] = 0
    for i in field:
        if field[i] > threshold:
            above[None] += 1


@ti.kernel
def count_pair(field: X, above: S, active: S, high: ti.f32, low: ti.f32):
    above[None] = 0
    active[None] = 0
    for i in field:
        if field[i] > high:
            above[None] += 1
        if field[i] > low:
            active[None] += 1


@ti.kernel
def active_difference(initial: S, final: S, delta: S):
    delta[None] = final[None] - initial[None]


def build(mode, size, loads, steps, budget, storage="private", *, coverage=False, reader=None,
          shared=None, public_count=False, ratio=False, joint=False, fused=False, fixed_thresholds=False,
          active_change=False, entry=False, split_count=False, ordered_counts=None, trial=False, maskable=False,
          device_feedback=False, metric=None, decision_history=False):
    args = {} if shared is None else shared

    def port(name, length=None, dtype=ti.i32):
        if shared is None:
            args[name] = ti.ndarray(dtype, shape=() if length is None else length)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=int(length is not None))

    b = ti.graph.GraphBuilder()
    step, changed, predicate, version = (port(n) for n in ("step", "changed", "predicate", "version"))
    x, field, rhs = port("x", size, ti.f32), port("field", size, ti.f32), port("loads", len(loads), ti.f32)
    events = port("events", 3)
    if shared is None:
        args["loads"].from_numpy(loads)
        args["field"].fill(-9.0)
        args["step"].fill(0)
        args["events"].fill(0)

    sample = port("sample", dtype=ti.f32)
    if entry and coverage:
        # Before any work the previous step must already be retired.
        args["version"].fill(-3)
        args["sample"].fill(-2.0)
        b.observe(step, version, sample, name="entry")

    if fixed_thresholds and (coverage or reader):
        high = b.private_scalar("high", ti.f32, DISPLAY_THRESHOLD)
        if coverage and ratio:
            low = b.private_scalar("low", ti.f32, THRESHOLD)

    conditional = reader in ("accepted", "rejected")
    if conditional:
        counts = port("counts", steps)
        if shared is None:
            args["counts"].fill(-1)

    def sample_field(stage, source):
        required = "after" if trial else "before"
        if not coverage and reader != stage and not (conditional and stage == required):
            return
        above = counter
        if split_count and stage != required:
            above = b.private_ndarray("candidate" if trial else "published", ti.i32, ())
        if coverage and ratio:
            active = initial if active_change and stage != "after" else final
        if coverage and fused:
            b.dispatch(fused_fraction, source, above, active, share)
        elif fixed_thresholds:
            if coverage and joint:
                b.dispatch(count_pair, source, above, active, high, low)
            else:
                b.dispatch(count_above, source, above, high)
                if coverage and ratio:
                    b.dispatch(count_above, source, active, low)
        elif coverage and joint:
            b.dispatch(histogram, source, above, active)
        else:
            b.dispatch(measure_coverage, source, above, template_args={"threshold": DISPLAY_THRESHOLD})
            if coverage and ratio:
                b.dispatch(measure_coverage, source, active, template_args={"threshold": THRESHOLD})
        if coverage and ratio and not fused:
            b.dispatch(fraction, above, active, share)
        if coverage and active_change and stage == "after":
            delta = b.private_ndarray("delta", ti.i32, ())
            b.dispatch(active_difference, initial, final, delta)
            b.observe(step, share, delta, name=stage)
            if metric:
                # This reader must see the published value even without a display.
                b.dispatch(record_coverage, step, share if metric == "share" else delta, port("metrics", steps))
        elif coverage:
            b.observe(step, share if ratio else above, name=stage)
        if reader == stage:
            b.dispatch(record_coverage, step, above, port("counts", steps))

    # This benchmark has one producer on one ordered device queue. Only
    # explicitly selected private counts opt out of exclusive submission.
    # Derived display values retain their default completion requirement.
    def raw(name):
        ordered = ordered_counts == "raw" or (ordered_counts == "high" and name == "above")
        return b.private_ndarray(name, ti.i32, (), exclusive_submission=not ordered)

    if coverage or reader:
        counter = port("above") if public_count else raw("above")
    if coverage and ratio:
        if active_change:
            initial = raw("initial")
        final = raw("active")
        share = b.private_ndarray("share", ti.i32, ())
    if not trial:
        sample_field("before", field)

    checked = mode in ("direct", "ordered", "split", "portable")
    entry = start_checked_counted if maskable else start_checked
    options = dict(entry=entry, check=pending) if checked else {}
    sweeps = "guarded" if mode == "branch" else mode
    solve = record_solve(b, sweeps, size, budget, port, x, rhs, step, changed, predicate, maskable=maskable, **options)
    if mode in ("hand", "guarded", "block"):
        b.append(solve)
        b.dispatch(guarded_publish, rhs, step, predicate, x, field, version, events)
        if conditional:
            b.dispatch(guarded_record, step, version, counter, counts,
                       template_args=dict(accepted=reader == "accepted", trial=trial))
    else:
        if mode in ("split", "branch"):
            b.append(solve)
            solve = b.create_sequential()
        selector = changed
        if mode == "branch":
            # Keep the same guarded sweeps. Use a single device choice for
            # publication, the event stamp and the conditional count reader.
            selector = port("selector") if public_count else raw("selector")
            solve.dispatch(classify, rhs, step, predicate, selector)
        elif mode != "direct":
            selector = b.private_ndarray("selector", ti.i32, ()) if storage != "bound" else port("selector")
            if storage == "indexed":
                solve.dispatch(classify, rhs, step, predicate, selector)
            else:
                solve.dispatch(classify_terminal, changed, predicate, selector)
        arms = [b.create_sequential() for _ in range(3)]
        arms[0].dispatch(publish, x, field)
        for code, arm in enumerate(arms):
            arm.dispatch(stamp, step, version, events, template_args=dict(code=code))
            if conditional and (code == 0) == (reader == "accepted"):
                arm.dispatch(record_prior if trial else record_coverage, step, counter, counts)
        b.switch(solve, arms[:2], selector=selector, default_region=arms[2],
                 lowering_mode="portable" if mode == "portable" else "auto")
    if trial:
        sample_field("trial", x)
    sample_field("after", field)
    b.dispatch(consume, step, version, field, sample)
    b.observe(step, version, sample, name="read")
    outputs = (step, version, sample, port("history", steps), port("readings", steps, ti.f32))
    if decision_history:
        decisions = port("decisions")
        if shared is None:
            args["decisions"].fill(0)
        b.dispatch(finish_with_decisions, *outputs, decisions)
        b.observe(step, decisions, name="done")
    else:
        if device_feedback:
            b.dispatch(finish_with_feedback, *outputs, rhs)
        else:
            b.dispatch(finish, *outputs)
        b.observe(step, name="done")
    graph = b.compile()
    return graph, graph.bind(args), args


def measure_device_batches(a, graph, bound):
    costs = []
    for _ in range(a.samples):
        begin = perf_counter_ns()
        for _ in range(a.rounds):
            ticket = graph.submit(bound, observations=False)
        returned = perf_counter_ns()
        ticket.wait()
        end = perf_counter_ns()
        costs.append(((returned - begin) / a.rounds, end - returned, 0, (end - begin) / a.rounds))
    assert graph.poll_observations() is None
    return np.asarray(costs).T / 1000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), default="vulkan")
    p.add_argument("--mode", choices=("direct", "ordered", "split", "hand", "guarded", "block", "portable"), default="ordered")
    p.add_argument("--schedule", choices=("mixed", "accepted", "limited"), default="mixed")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--budget", type=int, default=6)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--storage", choices=("private", "bound", "indexed"), default="private")
    p.add_argument("--device-only", action="store_true")
    a = p.parse_args()
    if a.device_only and a.mode == "portable":
        p.error("device-only requires asynchronous submission")
    if a.storage != "private" and a.mode not in ("ordered", "split", "portable"):
        p.error("storage comparisons require an explicit classifier")
    if min(a.samples, a.rounds, a.size) < 1 or a.size % 2 or a.budget < 0:
        p.error("use an even positive size, positive samples and rounds, and a nonnegative budget")
    if a.mode == "block" and (a.arch != "cuda" or a.size not in (64, 128, 256, 512)):
        p.error("the block solver requires CUDA and a single full block")
    a.sync = a.mode == "portable"
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    loads = np.array(dict(mixed=[-1, 1, 4096, 2.0 ** -10, 0, 2048, 0.5],
                          accepted=[0, 0.5, 1], limited=[4096, 2048, -1])[a.schedule], np.float32)
    refs = [reference(load, a.size, a.budget) for load in loads]
    n = len(loads)
    timed = 1 + a.samples * a.rounds
    steps = timed + n
    versions, samples, fields = [], [], []
    previous = np.full(a.size, -9, np.float32)
    counts = [0, 0, 0]
    for i in range(steps):
        row, x = refs[i % n]
        code = 2 if loads[i % n] < 0 else row[2]
        counts[code] += 1
        if not code:
            previous = x
        fields.append(previous)
        versions.append(-code if code else i)
        samples.append(-1.0 if code else float(x[i % a.size]))

    def check(v, i):
        assert v["read"] == dict(step=i, version=versions[i], sample=samples[i])
        assert v["done"] == dict(step=i + 1)

    start = perf_counter_ns()
    graph, bound, args = build(a.mode, a.size, loads, steps, a.budget, a.storage)
    ready = perf_counter_ns()

    def once():
        if a.sync:
            graph.run(bound)
            return graph.latest_observations()
        return graph.submit(bound).observations()

    if a.device_only:
        graph.submit(bound, observations=False).wait()
        warm = perf_counter_ns()
        submit, tail, read, whole = measure_device_batches(a, graph, bound)
    else:
        first = once()
        warm = perf_counter_ns()
        check(first, 0)
        submit, tail, read, whole = measure_batches(a, graph, bound, once, check)
    m = graph.execution_stats().memory
    exact = 0 if a.device_only else timed
    assert m.observation_host_readback_bytes == exact * 16
    delivery = []
    with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
        for step in range(timed, steps):
            if a.sync:
                check(once(), step)
            else:
                before = ti.runtime.stats()
                queue = _graph._queue_submission_snapshot()
                ticket = graph.submit(bound, observations=not a.device_only)
                sent = ti.runtime.stats()
                after = _graph._queue_submission_snapshot()
                if a.device_only:
                    ticket.wait()
                else:
                    check(ticket.observations(), step)
                delivery.append((sent.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                                 sent.synchronization.backend_waits - before.synchronization.backend_waits,
                                 ti.runtime.stats().synchronization.backend_waits - sent.synchronization.backend_waits,
                                 None if not queue else after["queue_submit_calls"] - queue["queue_submit_calls"],
                                 None if not queue else after["submitted_command_buffers"] - queue["submitted_command_buffers"]))
            np.testing.assert_array_equal(args["field"].to_numpy(), fields[step])
            np.testing.assert_array_equal(args["x"].to_numpy(), refs[step % n][1])
        if not a.sync:
            assert reads.call_count == 0
    assert args["step"][None] == steps and args["version"][None] == -3 and args["sample"][None] == -2.0
    np.testing.assert_array_equal(args["history"].to_numpy(), versions)
    np.testing.assert_array_equal(args["readings"].to_numpy(), samples)
    np.testing.assert_array_equal(args["events"].to_numpy(), counts)
    print(json.dumps(dict(config=vars(a), build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1e3,
                          submit_us=None if a.sync else float(np.median(submit)),
                          tail_us=None if a.sync else float(np.median(tail)),
                          decode_us=None if a.sync else float(np.median(read)),
                          p50_us=float(np.median(whole)), p95_us=float(np.percentile(whole, 95)),
                          inclusive_us=((warm - start) / 1000 + whole.sum() * a.rounds) / timed,
                          known=m.persistent_bytes, slot_waits=m.observation_arena_waits,
                          storage_waits=m.internal_storage_waits, reads=reads.call_count, delivery=delivery,
                          exact=exact, display=0 if a.device_only else a.samples,
                          host=m.observation_host_readback_bytes, events=counts)))
    graph.close()


if __name__ == "__main__":
    main()
