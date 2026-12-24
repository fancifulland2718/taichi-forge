"""Measure a device-selected boundary extraction after a grid traversal.

Mark visited cells and find their exposed edges only for a partial traversal.
The full and empty cases clear the previous edges. The hand baseline fuses
the neighbor tests into a single distance pass. Shared forces the original
single reduction workspace for the same branch. Unrolled also expands the
traversal. Portable uses synchronous host branch selection. Compare that
route to --sync on the other modes, and charge each process its own setup.
"""
import argparse
import json
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi_forge as ti

from graph_frontier_bench import S, V, build, check_entry, kernels, reference
from taichi_forge.graph import _graph


@ti.kernel
def classify(total: S, distance: V, partial: S):
    partial[None] = int(0 < total[None] < distance.shape[0])


@ti.kernel
def mark(distance: V, visited: V):
    ti.loop_config(block_dim=64)
    for i in distance:
        visited[i] = int(distance[i] < distance.shape[0])


@ti.func
def exposed(field: ti.template(), i: ti.i32, side: ti.template(), unseen: ti.template()):
    count = 0
    if field[i] != unseen:
        for dx, dy in ti.static(((0, 1), (1, 0), (0, -1), (-1, 0))):
            if 0 <= i // side + dx < side and 0 <= i % side + dy < side:
                count += int(field[i + dx * side + dy] == unseen)
    return count


@ti.kernel
def outline(visited: V, edges: V, side: ti.template()):
    ti.loop_config(block_dim=128)
    for i in edges:
        edges[i] = exposed(visited, i, side, 0)


@ti.kernel
def clear(edges: V):
    for i in edges:
        edges[i] = 0


@ti.kernel
def direct(distance: V, edges: V, total: S, side: ti.template()):
    for i in edges:
        count = 0
        if 0 < total[None] < distance.shape[0]:
            count = exposed(distance, i, side, side * side)
        edges[i] = count


@ti.kernel
def reduce_edges(edges: V, length: S):
    length[None] = 0
    for i in edges:
        length[None] += edges[i]


@ti.kernel
def store(length: S, generation: S, lengths: V):
    lengths[generation[None]] = length[None]
    length[None] = -1


def boundary(distance, side):
    hit = (distance.reshape(side, side) < side * side).astype(np.int32)
    result = np.zeros_like(hit)
    for axis in (0, 1):
        a, b = np.moveaxis(hit, axis, 0), np.moveaxis(result, axis, 0)
        b[1:] += a[1:] * (1 - a[:-1])
        b[:-1] += a[:-1] * (1 - a[1:])
    return result.ravel()


def make_case(mode, side, budget, schedule, steps):
    def append(builder, port, generation, distance, depth, total):
        edges = port("edges", side * side)
        if mode in ("hand", "unrolled"):
            builder.dispatch(direct, distance, edges, total, template_args={"side": side})
        else:
            visited = port("visited", side * side)
            partial = port("partial")
            condition, yes, no = [builder.create_sequential() for _ in range(3)]
            condition.dispatch(classify, total, distance, partial)
            yes.dispatch(mark, distance, visited)
            yes.dispatch(outline, visited, edges, template_args={"side": side})
            no.dispatch(clear, edges)
            builder.if_then_else(condition, yes, predicate=partial, control_inputs=(total,),
                                 else_region=no, lowering_mode=mode, name="partial_boundary")
        length = port("length")
        builder.dispatch(reduce_edges, edges, length)
        builder.observe(generation, length, name="boundary")
        builder.dispatch(store, length, generation, port("lengths", steps))

    return build("reader_unrolled" if mode == "unrolled" else "reader", kernels(side, True),
                 side, budget, schedule, steps, early_history=True, entry=True, after_reached=append)


def measure_batches(a, graph, bound, once, check):
    """Time exact history and one rotating requested display per batch."""
    costs = []
    for batch in range(a.samples):
        position = batch % a.rounds
        tickets, records = [], []
        begin = perf_counter_ns()
        if a.sync:
            for _ in range(a.rounds):
                records.append(once())
            returned = finished = perf_counter_ns()
            sample = {k: dict(v) for k, v in records[position].items()}
        else:
            for i in range(a.rounds):
                if i == position:
                    graph.request_observation()
                tickets.append(graph.submit(bound, observations="exact_and_requested"))
            returned = perf_counter_ns()
            tickets[-1].wait()
            finished = perf_counter_ns()
            records = [ticket.observations() for ticket in tickets]
            snapshot = graph.poll_observations()
            assert snapshot is not None and snapshot.sequence == tickets[position].sequence
            sample = snapshot.values
        end = perf_counter_ns()
        costs.append(((returned - begin) / a.rounds, finished - returned,
                      (end - finished) / a.rounds, (end - begin) / a.rounds))
        assert sample == records[position]
        for i, record in enumerate(records):
            check(record, 1 + batch * a.rounds + i)

    stats = graph.latest_observation_stats()
    assert not (stats["skipped"] or stats["pending"] or stats["request_pending"])
    assert stats["delivered"] == (0 if a.sync else a.samples)
    return np.asarray(costs).T / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "shared", "hand", "unrolled", "portable"), default="auto")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--samples", type=int, default=64)
    schedules = dict(mixed=[0, 1, 2, 3, 4, 5, 6], clear=[0, 3, 5], partial=[1, 2, 4])
    parser.add_argument("--schedule", choices=schedules, default="mixed")
    a = parser.parse_args()
    if a.side < 4 or min(a.rounds, a.samples, a.budget) < 1:
        parser.error("Use side >= 4 and positive counts")
    if a.mode == "portable":
        a.sync = True
    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
    schedule = schedules[a.schedule]
    refs = [reference(a.side, a.budget, kind) for kind in schedule]
    outlines = [boundary(distance, a.side) for _, distance in refs]
    lengths = [int(row.sum()) for row in outlines]
    n = len(schedule)
    timed = a.samples * a.rounds
    steps = 1 + timed + n

    def check(values, step):
        j = step % n
        check_entry(values, "reader", a.side, schedule[j])
        display = values["display"]
        assert display["generation"] == step
        assert tuple(display[k] for k in ("depth", "active", "status", "total")) == refs[j][0]
        assert values["boundary"] == {"generation": step, "length": lengths[j]}

    start = perf_counter_ns()
    route = "auto" if a.mode == "shared" else a.mode
    graph, bound, args = make_case(route, a.side, a.budget, schedule, steps)
    if a.mode == "shared":
        graph._slot_local_probes = graph._reuse_idle_probes = False
    ready = perf_counter_ns()

    def once():
        if not a.sync:
            return graph.submit(bound).observations()
        graph.run(bound)
        return graph.latest_observations()

    first = once()
    warm = perf_counter_ns()
    check(first, 0)
    submit, tail, read, whole = measure_batches(a, graph, bound, once, check)
    m = graph.execution_stats().memory
    assert m.observation_host_readback_bytes == 32 * (timed + 1)
    # Isolate accounting from timings. Host selection reads are distinct
    # from the final readback needed to deliver the requested records.
    with patch.object(_graph, "_control_scalar_values", wraps=_graph._control_scalar_values) as reads:
        for step in range(1 + timed, steps):
            check(once(), step)
            np.testing.assert_array_equal(args["edges"].to_numpy(), outlines[step % n])
            np.testing.assert_array_equal(args["distance"].to_numpy(), refs[step % n][1])
        control_reads = reads.call_count
    if not a.sync:
        assert not control_reads
    assert args["generation"][None] == steps and args["length"][None] == -1
    np.testing.assert_array_equal(args["lengths"].to_numpy(), [lengths[i % n] for i in range(steps)])
    np.testing.assert_array_equal(args["history"].to_numpy().reshape(-1, 4), [refs[i % n][0] for i in range(steps)])
    print(json.dumps(dict(config=vars(a), build_ms=(ready - start) / 1e6, first_us=(warm - ready) / 1e3,
                          submit_us=None if a.sync else float(np.median(submit)),
                          tail_us=None if a.sync else float(np.median(tail)),
                          read_us=None if a.sync else float(np.median(read)),
                          p50_us=float(np.median(whole)), p95_us=float(np.percentile(whole, 95)),
                          inclusive_us=((warm - start) / 1000 + whole.sum() * a.rounds) / (timed + 1),
                          exact=timed + 1, display=a.samples, host=m.observation_host_readback_bytes,
                          known=m.persistent_bytes, slots=m.observation_arena_slots,
                          local=graph._slot_local_probes, extra_array_bytes=args["edges"].shape[0] * 4 * (
                              2 if "visited" in args else 1),
                          slot_waits=m.observation_arena_waits, storage_waits=m.internal_storage_waits,
                          reads=control_reads, schedule_lengths=lengths)))
    graph.close()


if __name__ == "__main__":
    main()
