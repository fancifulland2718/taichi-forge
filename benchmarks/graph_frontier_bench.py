"""Level-synchronous grid BFS with a device schedule and two consumers.

The solver records every terminal state. An optional display counts reached
cells before the next traversal resets them. A second exact reader makes
that reduction mandatory. The masked control unrolls the same level kernels.
Shared retains probe elision but uses one exclusive scalar across captures.
With --entry, also sample the incoming frontier before expansion overwrites
it. Manual saves that scalar in a separate application buffer. Split reader
keeps both snapshots and the live consumer on the original segmented path.
Use --rounds 4 --period 1 to fill the default ring before every poll.
Inclusive cost covers build, warm-up and all timed cycles. The first case
also pays for common kernel compilation.
Each p50/p95 vector reports submission and completion per traversal, wait
per batch and full cycle per traversal including the final display poll, in
microseconds. The dedicated device window disables capture. Level slots are
the loop domains for logically executed levels. Unrolled slots additionally
include masked steps after overflow. Neither counts physical GPU threads.
"""
import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti
from taichi_forge.graph import _graph
from taichi_forge.graph._graph import _queue_submission_snapshot

S = ti.types.ndarray(ti.i32, ndim=0)
V = ti.types.ndarray(ti.i32, ndim=1)


@ti.kernel
def reached(distance: V, total: S):
    total[None] = 0
    for i in distance:
        if distance[i] < distance.shape[0]:
            total[None] += 1


@ti.kernel
def preserve(active: S, incoming: S):
    incoming[None] = active[None]


@ti.kernel
def save(total: S, generation: S, history: V):
    history[4 * generation[None] + 3] = total[None]


@ti.func
def write_history(generation: S, depth: S, active: S, status: S, history: V):
    row = 4 * generation[None]
    history[row] = depth[None]
    history[row + 1] = active[None]
    history[row + 2] = status[None]


@ti.kernel
def publish(generation: S, depth: S, active: S, status: S, history: V):
    write_history(generation, depth, active, status, history)


@ti.kernel
def tick(generation: S):
    generation[None] += 1


@ti.kernel
def finish(generation: S, depth: S, active: S, status: S, history: V):
    write_history(generation, depth, active, status, history)
    generation[None] += 1


@ti.func
def visit_neighbors(distance: ti.template(), queue: ti.template(), counts: ti.template(),
                    depth: ti.template(), limit: ti.template(), i: ti.i32, side: ti.template()):
    size = ti.static(side * side)
    current = depth[None] % 2
    node = queue[size * current + i]
    x, y = node // side, node % side
    for dx, dy in ti.static(((1, 0), (-1, 0), (0, 1), (0, -1))):
        if 0 <= x + dx < side and 0 <= y + dy < side:
            adjacent = (x + dx) * side + y + dy
            if ti.atomic_min(distance[adjacent], depth[None] + 1) == size:
                slot = ti.atomic_add(counts[1 - current], 1)
                if slot < limit[None]:
                    queue[size * (1 - current) + slot] = adjacent


@ti.func
def publish_level(counts: ti.template(), depth: ti.template(), active: ti.template(),
                  limit: ti.template(), status: ti.template()):
    current = depth[None] % 2
    counts[current] = 0
    n = counts[1 - current]
    active[None] = ti.min(n, limit[None])
    status[None] = ti.cast(n > limit[None], ti.i32)
    depth[None] += 1


@ti.kernel
def hand_block(distance: V, queue: V, counts: V, depth: S, active: S, limit: S, status: S,
               side: ti.template(), budget: ti.template(), width: ti.template()):
    # Specialized schedule for this bounded queue. The test and the
    # publication are inlined; every lane reaches both barrier sites.
    ti.loop_config(block_dim=width)
    for lane in range(width):
        turn = 0
        while turn < budget:
            live = active[None]
            if not ti.simt.block.sync_all_nonzero(int(live > 0 and status[None] == 0)):
                break
            i = lane
            while i < live:
                visit_neighbors(distance, queue, counts, depth, limit, i, side)
                i += width
            ti.simt.block.sync()
            if lane == 0:
                publish_level(counts, depth, active, limit, status)
            ti.simt.block.sync()
            turn += 1


@ti.func
def is_seed(kind: ti.i32, i: ti.i32, side: ti.template()):
    return (kind == 3 or (kind == 2 and i % side == side // 2)
            or (kind == 5 and i % side % 8 == 0)
            or (kind == 6 and i % side % 8 == 0 and i // side % 8 == 0)
            or ((kind == 1 or kind == 4) and i == (side // 2) * (side + 1)))


def kernels(side, dynamic_range=False):
    size = side * side

    @ti.kernel
    def init(schedule: V, generation: S, distance: V, queue: V, counts: V,
             depth: S, active: S, limit: S, status: S):
        # 0 empty, 1 point, 2 stripe, 3 all cells, 4 point with capacity one.
        # 5 periodic stripes and 6 periodic points converge at different depths.
        kind = schedule[generation[None] % schedule.shape[0]]
        limit[None] = ti.select(kind == 4, 1, size)
        depth[None] = 0
        status[None] = 0
        counts[0] = 0
        counts[1] = 0
        for i in range(size):
            distance[i] = size
            if is_seed(kind, i, side):
                distance[i] = 0
                slot = ti.atomic_add(counts[0], 1)
                queue[slot] = i
        active[None] = counts[0]

    @ti.kernel
    def test(active: S, status: S, predicate: S):
        predicate[None] = ti.cast(active[None] > 0 and status[None] == 0, ti.i32)

    @ti.kernel
    def expand(distance: V, queue: V, counts: V, depth: S, active: S, limit: S, status: S):
        for i in range(active[None] if ti.static(dynamic_range) else size):
            if i < active[None] and status[None] == 0:
                visit_neighbors(distance, queue, counts, depth, limit, i, side)

    @ti.kernel
    def advance(counts: V, depth: S, active: S, limit: S, status: S):
        if active[None] > 0 and status[None] == 0:
            publish_level(counts, depth, active, limit, status)

    return init, test, expand, advance


def local_probe_count(graph):
    slots = graph._instance._observation_arena._slots
    return sum(slot.get("probe_captures", 0) for slot in slots)


def build(mode, ops, side, budget, schedule, steps, *, maskable=False, early_history=False, entry=False,
          after_reached=None, sample_frontier=True, wrap_traversal=None, storage=None,
          start=None, ordered_total=False, before_reached=None, terminal_history=True):
    init, test, expand, advance = ops
    builder = ti.graph.GraphBuilder()
    args = {}

    def port(name, length=None):
        args[name] = (ti.ndarray(ti.i32, shape=() if length is None else length)
                      if storage is None else storage[name])
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=int(length is not None))

    plan = port("schedule", len(schedule))
    generation, depth, active, limit, status = (port(key) for key in ("generation", "depth", "active", "limit", "status"))
    size = side * side
    distance, queue, counts = port("distance", size), port("queue", size * 2), port("counts", 2)
    history = port("history", steps * 4) if terminal_history else None
    if storage is None:
        args["schedule"].from_numpy(np.array(schedule, np.int32))
        args["generation"].fill(0)
        if terminal_history:
            args["history"].fill(-1)
    total = None
    if start is None:
        builder.dispatch(init, plan, generation, distance, queue, counts, depth, active, limit, status)
    else:
        total = start(builder, port, plan, generation, distance, queue, counts, depth, active, limit, status)

    manual = mode == "manual"
    if manual:
        incoming = port("incoming")
        builder.dispatch(preserve, active, incoming)
    elif entry and mode not in ("hand", "control"):
        builder.observe(active, name="entry")

    def level(sequence):
        sequence.dispatch(expand, distance, queue, counts, depth, active, limit, status)
        sequence.dispatch(advance, counts, depth, active, limit, status)

    if mode == "hand_block":
        if ti.lang.impl.current_cfg().arch != ti.cuda or not 256 < size <= 16384:
            raise ValueError("The hand frontier block requires CUDA and 257 to 16384 cells")
        builder.dispatch(hand_block, distance, queue, counts, depth, active, limit, status,
                         template_args={"side": side, "budget": budget, "width": 512 if size > 4096 else 256})
    elif mode in ("hand", "masked", "unrolled", "reader_unrolled", "unrolled_private"):
        for _ in range(budget):
            level(builder)
    else:
        predicate = port("predicate")
        condition = builder.create_sequential()
        condition.dispatch(test, active, status, predicate)
        body = builder.create_sequential()
        level(body)
        traversal = builder.create_sequential() if wrap_traversal else builder
        traversal.while_loop(
            condition, body, predicate=predicate, max_iterations=budget, counter=depth,
            control_inputs=(active, status), carried_state=(distance, queue, counts, active, status),
            name="frontier", masked_execution=maskable,
        )
        if wrap_traversal:
            wrap_traversal(builder, traversal, port, generation, distance, active, status)
    if early_history and terminal_history:
        # A mandatory writer shares the segment with a sampled reduction.
        builder.dispatch(publish, generation, depth, active, status, history)
    if mode not in ("hand", "control"):
        if total is None:
            if mode in ("public", "unrolled", "reader_public", "reader_unrolled"):
                total = port("total")
            else:
                total = builder.private_ndarray("total", ti.i32, (), exclusive_submission=not ordered_total)
        if before_reached is not None:
            before_reached(builder, port, generation, distance, total)
        builder.dispatch(reached, distance, total)
        extra = (incoming,) if manual else ()
        if sample_frontier:
            builder.observe(generation, depth, active, status, total, *extra, name="display")
        if mode in ("reader", "split_reader", "reader_public", "reader_unrolled"):
            builder.dispatch(save, total, generation, history)
    # A manually split nonsampling graph still needs its field consumer.
    if after_reached is not None:
        after_reached(builder, port, generation, distance, depth, total)
    if early_history or not terminal_history:
        builder.dispatch(tick, generation)
    else:
        builder.dispatch(finish, generation, depth, active, status, history)
    if mode == "retained":
        # Same control graph and exclusive storage, prior scheduling policy.
        with patch.object(_graph, "_optional_control_segments", return_value={}):
            graph = builder.compile()
    elif mode in ("shared", "split_reader"):
        # Keep idle elision, but serialize every accepted display on one scalar.
        with patch.object(_graph._GraphExecutable, "prepare_probe_region"):
            graph = builder.compile()
        graph._slot_local_probes = False
    else:
        graph = builder.compile()
    return graph, graph.bind(args), args

def check_entry(values, mode, side, kind):
    count = (side + 7) // 8
    expected = [0, 1, side, side**2, 1, side * count, count**2][kind]
    actual = values["display"]["incoming"] if mode == "manual" else values["entry"]["active"]
    assert actual == expected, (mode, kind, actual, expected)


def reference(side, budget, kind):
    x, y = np.indices((side, side))
    d = np.abs(y - side // 2)
    if kind in (1, 4):
        d += np.abs(x - side // 2)
    elif kind in (5, 6):
        def nearest(z):
            lower = z % 8
            return np.where(z - lower + 8 < side, np.minimum(lower, 8 - lower), lower)

        d = nearest(y)
        if kind == 6:
            d += nearest(x)
    elif kind == 3:
        d.fill(0)
    elif kind == 0:
        d.fill(side * side)
    depth = 0 if kind == 0 else 1 if kind == 4 else min(int(d.max()) + 1, budget)
    n = int(np.count_nonzero(d == depth))
    return (depth, min(n, 1) if kind == 4 else n, int(kind == 4), int((d <= depth).sum())), np.where(
        d <= depth, d, side * side
    ).reshape(-1)


def batch(case, start, length, period, samples):
    graph, bound, _ = case
    begin = perf_counter_ns()
    for index in range(start, start + length):
        capture = period > 0 and index % period == 0
        if capture:
            graph.request_observation()
        ticket = graph.submit(bound, observations="requested" if period >= 0 else False)
        if capture:
            samples.append((index, ticket.sequence))
    returned = perf_counter_ns()
    ticket.wait()
    complete = perf_counter_ns()
    return ((returned - begin) / length / 1000, (complete - begin) / length / 1000, (complete - returned) / 1000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--early-history", action="store_true",
                   help="Publish each traversal before computing the optional display total")
    p.add_argument("--residency", action="store_true", help="Inspect owned storage after selected drained batches")
    p.add_argument("--adaptive", action="store_true", help="Opt in to CUDA masked control trials")
    p.add_argument("--entry", action="store_true", help="Observe the initial and terminal frontier in one step")
    p.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--period", type=int, default=8)
    p.add_argument("--schedule", choices=("mixed", "short", "long"), default="mixed")
    p.add_argument("--device-range", action="store_true", help="Read the expansion bound from the active frontier")
    a = p.parse_args()
    if a.side < 4 or min(a.samples, a.rounds, a.budget) < 1 or a.period < 0:
        p.error("use positive sizes, a side of at least four and a nonnegative period")
    # Odd periods keep the default display cadence from sampling only empty traversals.
    schedule = dict(mixed=[0, 1, 2, 3, 4, 5, 6], short=[0, 3, 4], long=[1, 2, 1])[a.schedule]
    refs = [reference(a.side, a.budget, k) for k in schedule]
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    ops = kernels(a.side, a.device_range)
    modes = ["hand", "control", "masked", "probe", "shared", "retained", "reader"]
    if a.entry:
        modes.extend(("manual", "split_reader"))
    cases, times, rows = {}, {}, {}
    delivered = {mode: [] for mode in modes}
    steps = 2 + a.samples * a.rounds
    for mode in modes:
        start = perf_counter_ns()
        cases[mode] = build(mode, ops, a.side, a.budget, schedule, steps + len(schedule) + 1,
                            early_history=a.early_history, entry=a.entry, maskable=a.adaptive)
        rows[mode] = dict(build_ms=(perf_counter_ns() - start) / 1e6)
        times[mode] = []
        warm_start = perf_counter_ns()
        rows[mode]["cold_us"] = batch(cases[mode], 0, 1, -1, [])[1]
        capture = mode not in ("hand", "control") and a.period > 0
        duration = batch(cases[mode], 1, 1, 1 if capture else -1, [])[1]
        if capture:
            rows[mode]["first_capture_us"] = duration
            first = cases[mode][0].poll_observations()
            assert first.values["display"]["generation"] == 1
            if a.entry:
                check_entry(first.values, mode, a.side, schedule[1])
        rows[mode]["warm_us"] = (perf_counter_ns() - warm_start) / 1000
    rng = random.Random(217)
    for n in range(a.samples):
        rng.shuffle(modes)
        for mode in modes:
            marked = []
            period = -1 if mode in ("hand", "control") else a.period
            begin = perf_counter_ns()
            timing = batch(cases[mode], 2 + n * a.rounds, a.rounds, period, marked)
            sample = cases[mode][0].poll_observations() if marked else None
            drained = (perf_counter_ns() - begin) / a.rounds / 1000
            times[mode].append((*timing, drained))
            if a.residency and n + 1 in (1, 12, 60, a.samples // 2, a.samples):
                graph = cases[mode][0]
                memory = graph.execution_stats().memory
                state = graph.latest_observation_stats()
                rows[mode].setdefault("residency", []).append(dict(
                    batch=n + 1, known=memory.persistent_bytes, arguments=memory.persistent_argument_bytes,
                    observations=memory.persistent_observation_bytes, slots=memory.observation_arena_slots,
                    pending=state["pending"], captured=state["delivered"] + state["superseded"] + state["pending"],
                ))
            if marked:
                # The comparison requires identical last samples. Fail the
                # run if the observer fell behind on either implementation.
                generation, sequence = marked[-1]
                assert sample.sequence == sequence
                display = sample.values["display"]
                if a.entry:
                    check_entry(sample.values, mode, a.side, schedule[generation % len(schedule)])
                delivered[mode].append(generation)
                assert display["generation"] == generation
                assert tuple(display[key] for key in ("depth", "active", "status", "total")) == refs[generation % len(refs)][0]

    for mode, (graph, bound, args) in cases.items():
        row = rows[mode]
        row["p50"], row["p95"] = np.percentile(times[mode], (50, 95), axis=0).tolist()
        cycles = np.asarray(times[mode])[:, 3]
        row["mean_us"] = float(cycles.mean())
        row["inclusive_us"] = float((row["build_ms"] * 1000 + row["warm_us"] + cycles.sum() * a.rounds) / steps)
        row["first_batch_ms"] = float(cycles[0] * a.rounds / 1000)
        stats = graph.execution_stats()
        policy = graph._control_policy
        if policy is not None:
            row.update(decisions=policy.decisions, masked_batches=policy.masked_batches,
                       selected=policy.selected, disabled=policy.disabled)
        m = stats.memory
        row.update(path=stats.execution_path, leases=m.workspace_lane_acquisitions, waits=m.internal_storage_waits,
                   slots=m.observation_arena_slots, host=m.observation_host_readback_bytes, known=m.persistent_bytes)
        if mode not in ("hand", "control"):
            row.update(graph.latest_observation_stats())
            assert delivered[mode] == delivered["masked"]
            row["displayed_kinds"] = sorted({schedule[i % len(schedule)] for i in delivered[mode]})
            assert row["host"] == (24 if a.entry else 20) * row["delivered"]
            if a.entry:
                assert not row["skipped"] and not row["pending"] and not row["request_pending"]
            if mode in ("reader", "split_reader", "retained"):
                row["local_captures"] = local_probe_count(graph)
                slots = graph._instance._observation_arena._slots
                row["scratch"] = sum(slot.get("probe_reuses", 0) for slot in slots)
                assert m.workspace_lane_acquisitions + row["local_captures"] + row["scratch"] == steps
                assert row["local_captures"] <= row["delivered"] + row["superseded"]
            elif mode in ("probe", "masked", "shared", "manual"):
                assert row["pending"] == 0
                slots = graph._instance._observation_arena._slots
                row["local_bytes"] = sum(slot.get("probe_bytes", 0) for slot in slots)
                row["local_captures"] = sum(slot.get("probe_captures", 0) for slot in slots)
                assert row["local_bytes"] <= 4 * len(slots)
                if mode == "shared":
                    assert not row["local_bytes"] and not row["local_captures"]
                assert m.workspace_lane_acquisitions + row["local_captures"] == row["delivered"] + row["superseded"]
        assert args["generation"][None] == steps
        # Dedicated counter window. Validate the entire distance field after each shape.
        before = ti.runtime.stats()
        start = before.synchronization.backend_waits
        queue = _queue_submission_snapshot()
        ticket = graph.submit(bound, observations=False)
        returned = ti.runtime.stats().synchronization.backend_waits
        ticket.wait()
        finished = ti.runtime.stats()
        ended = finished.synchronization.backend_waits
        row["backend_submissions"] = (
            finished.submission.graph_backend_submissions - before.submission.graph_backend_submissions
        )
        row["ordinary_fallbacks"] = finished.graph.ordinary_fallbacks - before.graph.ordinary_fallbacks
        row["idle_paths"] = [s.last_path for s in graph.execution_stats().segments]
        if a.arch == "cuda" and mode not in ("hand", "masked"):
            row["control_lowering"] = graph._spec.structured_while_roots[0]._cuda_control_lowering
        after = _queue_submission_snapshot()
        if queue is not None:
            row["queue"] = {key: after[key] - value for key, value in queue.items()}
        if None not in (start, returned, ended):
            row.update(submit_waits=returned - start, tail_waits=ended - returned)
        for generation in range(steps + 1, steps + len(schedule) + 1):
            ref, field = refs[generation % len(refs)]
            capture = generation == steps + 1 and mode not in ("hand", "control")
            if capture:
                graph.request_observation()
                before = ti.runtime.stats().submission.graph_backend_submissions
                ticket = graph.submit(bound, observations="requested")
                row["capture_submissions"] = ti.runtime.stats().submission.graph_backend_submissions - before
            else:
                ticket = graph.submit(bound, observations=mode not in ("hand", "control"))
            ticket.wait()
            np.testing.assert_array_equal(args["distance"].to_numpy(), field)
            if mode not in ("hand", "control"):
                if capture:
                    sample = graph.poll_observations()
                    assert sample.sequence == ticket.sequence
                    values = sample.values
                else:
                    values = ticket.observations()
                if a.entry:
                    check_entry(values, mode, a.side, schedule[generation % len(schedule)])
                display = values["display"]
                assert display["generation"] == generation
                assert tuple(display[key] for key in ("depth", "active", "status", "total")) == ref
        records = args["history"].to_numpy().reshape(-1, 4)
        expected = np.array([refs[i % len(refs)][0] for i in range(len(records))])
        if mode not in ("reader", "split_reader"):
            expected[:, 3] = -1
        np.testing.assert_array_equal(records, expected)
    work = []
    for kind, (terminal, _) in zip(schedule, refs):
        depth, active, status, _ = terminal
        # Each reached cell except the unexpanded terminal frontier was
        # processed once. On overflow the sole expanded point is the seed.
        useful = 1 if status else terminal[3] - active
        logical = useful if a.device_range else depth * a.side**2
        extra = (a.budget - depth) * (active if a.device_range else a.side**2)
        work.append(dict(kind=kind, depth=depth, active=active, overflow=status,
                         expanded=useful, level_slots=logical, unrolled_slots=logical + extra))
    print(json.dumps(dict(config=vars(a), work=work, rows=rows), indent=2))


if __name__ == "__main__":
    main()
