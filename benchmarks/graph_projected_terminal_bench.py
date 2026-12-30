"""Compare terminal-only delivery for a projected red-black solve.

Use the final predicate to accept a sample, reject an unfinished solve, and
clear the state. Compare the same records with an application-maintained
counter, fixed guarded sweeps, and the specialized CUDA block solver.
The diagnostic window checks actual iterations separately from ordinary
submissions. Run one route per process to charge each its own preparation.
"""
import argparse
import json
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti

from graph_frontier_boundary_bench import measure_batches
from graph_projected_solve_bench import S, V, X, hand_block, reference, relax, sweep
from taichi_forge.graph import _graph


@ti.func
def initialize(x: ti.template(), loads: ti.template(), step: ti.template(), changed: ti.template(),
               predicate: ti.template()):
    changed[None] = int(loads[step[None] % loads.shape[0]] > 0)
    predicate[None] = changed[None]
    for i in x:
        x[i] = 0.0


@ti.kernel
def start(x: X, loads: X, step: S, changed: S, predicate: S):
    initialize(x, loads, step, changed, predicate)


@ti.kernel
def start_counted(x: X, loads: X, step: S, changed: S, predicate: S, count: S):
    count[None] = 0
    initialize(x, loads, step, changed, predicate)


@ti.kernel
def check_change(changed: S, predicate: S):
    predicate[None] = changed[None]


@ti.kernel
def update(x: X, loads: X, step: S, changed: S, predicate: S, color: ti.template(),
           size: ti.template(), guarded: ti.template()):
    if ti.static(color == 0):
        if ti.static(guarded):
            if predicate[None]:
                changed[None] = 0
        else:
            changed[None] = 0
    # A zero template size selects the bound domain. Include the last red
    # element when a domain has an odd number of unknowns.
    for j in range((x.shape[0] + 1 - color) // 2 if ti.static(size == 0) else size // 2):
        if ti.static(guarded):
            if predicate[None]:
                relax(x, loads, step, changed, 2 * j + color, x.shape[0] if ti.static(size == 0) else size)
        else:
            relax(x, loads, step, changed, 2 * j + color, x.shape[0] if ti.static(size == 0) else size)
    if ti.static(guarded and color == 1):
        predicate[None] = changed[None]


@ti.kernel
def sample_center(x: X, predicate: S, sample: ti.types.ndarray(ti.f32, 0)):
    sample[None] = -1.0
    if predicate[None] == 0:
        sample[None] = x[x.shape[0] // 2]


@ti.kernel
def publish(step: S, predicate: S, sample: ti.types.ndarray(ti.f32, 0), states: V, centers: X):
    states[step[None]] = predicate[None]
    centers[step[None]] = sample[None]
    sample[None] = -2.0
    predicate[None] = -1
    step[None] += 1


def record_solve(
    b, mode, size, budget, port, x, rhs, step, changed, predicate, *,
    entry=start, check=check_change, maskable=False, group_size=1, chunk_size=None, first_chunk="auto",
):
    if group_size < 1 or (group_size != 1 and mode != "predicate"):
        raise ValueError("grouped sweeps require predicate mode and a positive group size")
    solve = b.create_sequential()
    if mode == "block":
        solve.dispatch(hand_block, x, rhs, step, changed, predicate, port("checks"), port("count"),
                       template_args=dict(size=size, budget=budget))
    else:
        body = b.create_sequential()
        count = None
        if mode == "counted" or maskable:
            count = port("count")
            solve.dispatch(entry if maskable else start_counted, x, rhs, step, changed, predicate, count)
        else:
            solve.dispatch(entry, x, rhs, step, changed, predicate)
        for color in range(2):
            if count is not None:
                body.dispatch(sweep, x, rhs, step, changed, count, template_args=dict(color=color, size=size))
            else:
                body.dispatch(update, x, rhs, step, changed, predicate,
                              template_args=dict(color=color, size=size, guarded=mode == "guarded" or group_size > 1))
        if mode == "guarded":
            for _ in range(budget):
                solve.append(body)
        else:
            condition = b.create_sequential()
            condition.dispatch(check, changed, predicate)
            # Only the outer check is amortized. The two colors still update
            # the predicate after every sweep. Never round up the solve budget.
            group_size = min(group_size, max(1, budget))
            groups, tail = divmod(budget, group_size)
            region = body
            if group_size > 1:
                region = b.create_sequential()
                for _ in range(group_size):
                    region.append(body)
            solve.while_loop(condition, region, predicate=predicate, control_inputs=(changed,),
                             carried_state=(x, changed), max_iterations=groups, counter=count, masked_execution=maskable,
                             chunk_size=chunk_size, vulkan_first_chunk_strategy=first_chunk,
                             lowering_mode="portable" if mode == "portable" else "auto")
            for _ in range(tail):
                solve.append(body)
    return solve


def build(mode, size, loads, steps, budget, group_size=1, chunk_size=None, first_chunk="auto"):
    args = {}

    def port(name, length=None, dtype=ti.i32):
        args[name] = ti.ndarray(dtype, shape=() if length is None else length)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=int(length is not None))

    b = ti.graph.GraphBuilder()
    step, changed, predicate = (port(k) for k in ("step", "changed", "predicate"))
    x, rhs = port("x", size, ti.f32), port("loads", len(loads), ti.f32)
    args["loads"].from_numpy(loads)
    args["step"].fill(0)
    solve = record_solve(b, mode, size, budget, port, x, rhs, step, changed, predicate,
                         group_size=group_size, chunk_size=chunk_size, first_chunk=first_chunk)
    b.append(solve)
    sample = port("sample", dtype=ti.f32)
    b.dispatch(sample_center, x, predicate, sample)
    b.observe(step, predicate, sample, name="solve")
    b.dispatch(publish, step, predicate, sample, port("states", steps), port("centers", steps, ti.f32))
    b.observe(step, name="published")
    graph = b.compile()
    return graph, graph.bind(args), args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="vulkan")
    parser.add_argument("--mode", choices=("predicate", "counted", "portable", "guarded", "block"), default="predicate")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=1,
                        help="Guard this many sweeps per outer predicate check")
    parser.add_argument("--chunk-size", type=int, help="Outer groups per Vulkan control chunk (1 to 64)")
    parser.add_argument("--first-chunk", choices=("auto", "compact", "coarse_conditional"), default="auto")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--schedule", choices=("short", "mixed"), default="short",
                        help="Use mixed for a seven-load cycle that rotates across eight-step batches")
    a = parser.parse_args()
    if a.group_size < 1 or (a.group_size != 1 and a.mode != "predicate"):
        parser.error("--group-size must be positive and grouping requires predicate mode")
    if a.chunk_size is not None or a.first_chunk != "auto":
        if a.mode != "predicate" or a.arch != "vulkan" or a.sync:
            parser.error("chunk options require asynchronous Vulkan predicate mode")
        if a.chunk_size is not None and not 1 <= a.chunk_size <= 64:
            parser.error("--chunk-size must be between 1 and 64")
        groups = a.budget // min(a.group_size, max(1, a.budget))
        if groups > 8 * (a.chunk_size or 64):
            parser.error("Vulkan compound submission supports up to eight chunks")
    if a.mode == "portable":
        a.sync = True
    if min(a.samples, a.rounds, a.size) < 1 or a.size % 2 or a.budget < 0:
        parser.error("use an even positive size, positive samples and rounds, and a nonnegative budget")
    if a.mode == "block" and (a.arch != "cuda" or a.size not in (64, 128, 256, 512)):
        parser.error("the block solver requires CUDA and a single full block")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    schedule = [-1, 1, 4096, 2.0 ** -10]
    if a.schedule == "mixed":
        schedule.extend([0, 2048, 0.5])
    loads = np.array(schedule, np.float32)
    refs = [reference(load, a.size, a.budget) for load in loads]
    centers = [-1.0 if row[2] else float(x[a.size // 2]) for row, x in refs]
    timed = 1 + a.samples * a.rounds
    n = len(loads)
    steps = timed + 2 * n

    def check(values, step):
        assert values["published"]["step"] == step + 1
        assert values["solve"] == dict(step=step, predicate=refs[step % n][0][2], sample=centers[step % n])

    start_ns = perf_counter_ns()
    graph, bound, args = build(a.mode, a.size, loads, steps, a.budget, a.group_size, a.chunk_size, a.first_chunk)
    ready = perf_counter_ns()

    def once():
        if a.sync:
            graph.run(bound)
            return graph.latest_observations()
        return graph.submit(bound).observations()

    first = once()
    warm = perf_counter_ns()
    check(first, 0)
    # Include every batch, including backpressure on a full replay ring.
    # Take counter snapshots outside the timed region.
    queue_start = _graph._queue_submission_snapshot()
    waits_start = ti.runtime.stats().synchronization.backend_waits
    submit, tail, read, whole = measure_batches(a, graph, bound, once, check)
    waits_end = ti.runtime.stats().synchronization.backend_waits
    queue_end = _graph._queue_submission_snapshot()
    batch_totals = {}
    if waits_start is not None and waits_end is not None:
        batch_totals["backend_waits"] = waits_end - waits_start
    if queue_start and queue_end:
        for key in ("queue_submit_calls", "submitted_command_buffers"):
            batch_totals[key] = queue_end[key] - queue_start[key]
    m = graph.execution_stats().memory
    assert m.observation_host_readback_bytes == 16 * timed
    # Count control reads separately. Check that the complete numerical
    # field agrees even when the following consumer rejected that solve.
    delivery = []
    with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
        for step in range(timed, timed + n):
            if a.sync:
                check(once(), step)
            else:
                before = ti.runtime.stats()
                queue = _graph._queue_submission_snapshot()
                ticket = graph.submit(bound)
                submitted = ti.runtime.stats()
                after = _graph._queue_submission_snapshot()
                check(ticket.observations(), step)
                finished = ti.runtime.stats()
                delivery.append(dict(
                    submissions=submitted.submission.graph_backend_submissions - before.submission.graph_backend_submissions,
                    submit_waits=submitted.synchronization.backend_waits - before.synchronization.backend_waits,
                    read_waits=finished.synchronization.backend_waits - submitted.synchronization.backend_waits,
                    queue_calls=None if not queue else after["queue_submit_calls"] - queue["queue_submit_calls"],
                    buffers=None if not queue else after["submitted_command_buffers"] - queue["submitted_command_buffers"],
                ))
            if "count" in args:
                assert args["count"][None] == refs[step % n][0][0]
            np.testing.assert_array_equal(args["x"].to_numpy(), refs[step % n][1])
        if not a.sync:
            assert reads.call_count == 0
    group = min(a.group_size, max(1, a.budget))
    outer_budget = a.budget - a.budget % group
    outer_refs = refs if outer_budget == a.budget else [reference(load, a.size, outer_budget) for load in loads]
    counters = []
    skipped_chunks = []
    for step in range(timed + n, steps):
        if a.sync:
            check(once(), step)
            continue
        measure = a.mode in ("predicate", "counted")
        ticket = graph.submit(bound, telemetry="summary" if measure else False, observations=False)
        ticket.wait()
        if measure:
            region, = ticket.telemetry().regions
            sweeps, _, still_active = outer_refs[step % n][0]
            assert region.logical_iterations == (sweeps + group - 1) // group
            assert region.terminal_predicate == still_active
            counters.append((region.logical_iterations, region.encoded_iterations))
            skipped_chunks.append(region.coarse_skipped_chunk_count)
    assert args["step"][None] == steps and args["predicate"][None] == -1 and args["sample"][None] == -2.0
    np.testing.assert_array_equal(args["states"].to_numpy(), [refs[i % n][0][2] for i in range(steps)])
    np.testing.assert_array_equal(args["centers"].to_numpy(), [centers[i % n] for i in range(steps)])
    print(json.dumps(dict(config=vars(a), build_ms=(ready - start_ns) / 1e6, first_us=(warm - ready) / 1e3,
                          submit_us=None if a.sync else float(np.median(submit)),
                          tail_us=None if a.sync else float(np.median(tail)),
                          decode_us=None if a.sync else float(np.median(read)),
                          p50_us=float(np.median(whole)), p95_us=float(np.percentile(whole, 95)),
                          inclusive_us=((warm - start_ns) / 1000 + whole.sum() * a.rounds) / timed,
                          known=m.persistent_bytes, slot_waits=m.observation_arena_waits,
                          storage_waits=m.internal_storage_waits, reads=reads.call_count, telemetry=counters,
                          skipped_chunks=skipped_chunks, batch_totals=batch_totals, delivery=delivery,
                          exact=timed, display=a.samples, host=m.observation_host_readback_bytes)))
    graph.close()


if __name__ == "__main__":
    main()
