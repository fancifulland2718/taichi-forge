"""MPM probe liveness under fixed observation schedules.

Use --period 0 for a stopped consumer, 1 for every step, or 8 for
sparse reads. All observed cases retain the same exact generations.
The hand baseline always omits the probe and cannot serve a reader.
Use the original 128 grid with the replay kernels' fixed time step. A
finer grid can become unstable even when clamped positions agree.
Use --backlog to keep all exact tickets while a new request is pending.
The additional 172 steps with three slots follow the numerical comparison.
Resource counters cover known Graph allocations, excluding driver memory.
"""

import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import taichi_forge as ti
from taichi_forge.graph import _graph
from graph_mpm_replay_bench import _make_arrays, _make_kernels


@ti.kernel
def measure(
    velocity: ti.types.ndarray(ndim=2),
    mass: ti.types.ndarray(ndim=2),
    total: ti.types.ndarray(ti.f32, ndim=0),
    vertical: ti.types.ndarray(ti.f32, ndim=0),
):
    total[None] = 0.0
    vertical[None] = 0.0
    for i, j in mass:
        if mass[i, j] > 0:
            ti.atomic_add(total[None], mass[i, j])
            ti.atomic_add(vertical[None], velocity[i, j].y * mass[i, j])


@ti.kernel
def use_mass(total: ti.types.ndarray(ti.f32, ndim=0), history: ti.types.ndarray(ti.f32, ndim=0)):
    history[None] += total[None]


@ti.kernel
def advance(step: ti.types.ndarray(ti.i32, ndim=0)):
    step[None] += 1


def build(mode, kernels, particles, size):
    init, clear, p2g, update, g2p, _, _ = kernels
    arrays = _make_arrays(ti, particles, size)
    init(*arrays[:4])
    clear(*arrays[4:6])
    args = dict(zip(("x", "v", "C", "J", "velocity", "mass"), arrays[:6]))
    builder = ti.graph.GraphBuilder()

    def port(name, dtype=ti.f32, rank=0):
        if rank == 0:
            args[name] = ti.ndarray(dtype, shape=())
            args[name].fill(0)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=rank)

    vec = ti.types.vector(2, ti.f32)
    state = (port("x", vec, 1), port("v", vec, 1), port("C", ti.types.matrix(2, 2, ti.f32), 1), port("J", ti.f32, 1))
    grid = (port("velocity", vec, 2), port("mass", ti.f32, 2))
    step = port("step", ti.i32)
    builder.dispatch(p2g, *state, *grid)
    builder.dispatch(update, *grid)
    builder.dispatch(g2p, *state, grid[0])
    builder.dispatch(advance, step)
    if mode != "hand":
        if mode == "public":
            total, vertical = port("total"), port("vertical")
        else:
            # Keep the default exclusive lifetime for all mutable storage.
            total, vertical = (
                builder.private_ndarray(name, ti.f32, ())
                for name in ("total", "vertical")
            )
        builder.dispatch(measure, *grid, total, vertical)
        builder.observe(step, total, vertical, name="probe")
        if mode == "reader":
            builder.dispatch(use_mass, total, port("history"))
    builder.dispatch(clear, *grid)
    if mode == "retained":
        # Same graph, private storage and exclusive policy, without pruning.
        with patch.object(_graph, "_snapshot_only_dispatches", return_value=set()):
            graph = builder.compile()
    else:
        graph = builder.compile()
    return graph, graph.bind(args), args


def batch(case, start, length, period, collected, requested=False):
    graph, binding, _ = case
    begin = perf_counter_ns()
    for index in range(start, start + length):
        read = bool(period and index % period == 0)
        if requested and read:
            graph.request_observation()
        ticket = graph.submit(binding, observations="requested" if requested else read)
        if read:
            if requested:
                ticket.wait()
                sample = graph.poll_observations()
                assert sample.sequence == ticket.sequence
                values = sample.values["probe"]
            else:
                values = ticket.observations()["probe"]
            assert values["step"] == index
            collected.append((values["total"], values["vertical"]))
    submitted = perf_counter_ns()
    ticket.wait()
    end = perf_counter_ns()
    return [(submitted - begin) / 1000 / length, (end - begin) / 1000 / length, (end - submitted) / 1000]


def diagnose(graph, binding, policy):
    before = _graph._queue_submission_snapshot()
    waits = ti.runtime.stats().synchronization.backend_waits
    ticket = graph.submit(binding, observations=policy)
    returned = ti.runtime.stats().synchronization.backend_waits
    ticket.wait()
    complete = ti.runtime.stats().synchronization.backend_waits
    after = _graph._queue_submission_snapshot()
    counters = {}
    if before is not None and after is not None:
        counters.update({key: after[key] - value for key, value in before.items()})
    if None not in (waits, returned, complete):
        counters.update(submit_waits=returned - waits, tail_waits=complete - returned)
    return ticket, counters


def backlog(case, steps, expected):
    """Hold every exact result while a display request remains pending."""
    graph, binding, args = case
    capacity = graph.execution_stats().memory.observation_arena_capacity
    held = []
    for _ in range(capacity):
        held.append(graph.submit(binding))
        held[-1].wait()
    graph.request_observation()
    windows = []
    previous = graph.execution_stats().memory
    for length in (8, 32, 64, 64):
        before = ti.runtime.stats().graph
        start = perf_counter_ns()
        for _ in range(length):
            last = graph.submit(binding, observations="requested")
        returned = perf_counter_ns()
        after = ti.runtime.stats().graph
        queued = graph.execution_stats().memory
        last.wait()
        stats = graph.latest_observation_stats()
        assert stats["request_pending"] and stats["pending"] == 0
        assert queued.observation_arena_slots == capacity
        assert queued.observation_arena_waits == previous.observation_arena_waits
        assert queued.observation_host_readback_bytes == previous.observation_host_readback_bytes
        windows.append(dict(
            steps=length, return_us=(returned - start) / 1000 / length,
            argument_bytes=queued.persistent_argument_bytes,
            snapshot_bytes=queued.persistent_observation_bytes,
            known_bytes=queued.persistent_bytes,
            saturation=after.replay_slot_saturation_fallbacks - before.replay_slot_saturation_fallbacks,
            fallbacks=after.ordinary_fallbacks - before.ordinary_fallbacks,
            acquisitions=queued.workspace_lane_acquisitions - previous.workspace_lane_acquisitions,
            waits=queued.internal_storage_waits - previous.internal_storage_waits,
        ))
        previous = queued

    # Free just one slot. The outstanding request should capture the next
    # generation while the remaining exact tickets still own older results.
    start = perf_counter_ns()
    first = held[0].observations()["probe"]
    released = perf_counter_ns()
    fresh = graph.submit(binding, observations="requested")
    fresh.wait()
    sample = graph.poll_observations()
    end = perf_counter_ns()
    final_step = steps + capacity + sum(w["steps"] for w in windows) + 1
    assert sample.sequence == fresh.sequence
    assert sample.values["probe"]["step"] == args["step"][None] == final_step
    assert not graph.latest_observation_stats()["request_pending"]
    originals = [first] + [ticket.observations()["probe"] for ticket in held[1:]]
    assert [old["step"] for old in originals] == list(range(steps + 1, steps + capacity + 1))
    results = originals + [sample.values["probe"]]
    np.testing.assert_allclose([v["total"] for v in results], expected, rtol=2e-4)
    assert np.isfinite([v["vertical"] for v in results]).all()
    for name in ("mass", "velocity"):
        assert not args[name].to_numpy().any()
    for name in ("v", "C", "J", "x"):
        assert np.isfinite(args[name].to_numpy()).all()
    return dict(slots=capacity, windows=windows, drain_us=(released - start) / 1000,
                recovery_us=(end - released) / 1000, generation=final_step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--period", type=int, default=8)
    parser.add_argument("--requested", action="store_true", help="Arm demand on the same exact schedule")
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--backlog", action="store_true", help="Stress pending demand with every exact slot held")
    opts = parser.parse_args()
    if opts.grid < 80 or opts.period < 0 or min(opts.rounds, opts.samples, opts.particles) < 1:
        parser.error("use a grid of at least 80, a nonnegative period and positive counts")
    ti.init(arch=getattr(ti, opts.arch), enable_fallback=False, offline_cache=False)
    kernels = _make_kernels(ti, opts.particles, opts.grid)
    modes = ["hand", "public", "retained", "private", "reader"]
    warm_steps = 1 + int(opts.period > 0)
    warmed = {}
    rows, cases, samples, values = {}, {}, {}, {}
    for mode in modes:
        begin = perf_counter_ns()
        cases[mode] = build(mode, kernels, opts.particles, opts.grid)
        rows[mode] = {"build_ms": (perf_counter_ns() - begin) / 1e6}
        samples[mode], values[mode] = [], []
        rows[mode]["cold_us"] = batch(cases[mode], 1, 1, 0, values[mode])[1]
        if opts.period:
            first = []
            duration = batch(
                cases[mode], 2, 1, 0 if mode == "hand" else 1, first,
                requested=opts.requested and mode != "hand",
            )[1]
            if mode != "hand":
                rows[mode]["first_capture_us"] = duration
                if mode == "public":
                    baseline = first
                np.testing.assert_allclose(first, baseline, rtol=2e-4, atol=1e-5)
        warmed[mode] = cases[mode][0].execution_stats().memory
    rng = random.Random(123)
    for iteration in range(opts.samples):
        rng.shuffle(modes)
        for mode in modes:
            period = 0 if mode == "hand" else opts.period
            samples[mode].append(batch(
                cases[mode], warm_steps + 1 + iteration * opts.rounds, opts.rounds, period, values[mode],
                requested=opts.requested and mode != "hand",
            ))
    steps = warm_steps + opts.samples * opts.rounds
    expected = opts.particles * (0.5 / opts.grid) ** 2
    reference = cases["hand"][2]["x"].to_numpy()
    for mode, (graph, binding, args) in cases.items():
        row = rows[mode]
        row["p50_return_complete_tail_us"], row["p95_return_complete_tail_us"] = np.percentile(
            samples[mode], (50, 95), axis=0
        ).tolist()
        assert args["step"][None] == steps
        for name in ("mass", "velocity"):
            assert not np.count_nonzero(args[name].to_numpy())
        # Clamped coordinates alone can hide a divergent step.
        for name in ("v", "C", "J"):
            if not np.isfinite(args[name].to_numpy()).all():
                raise ValueError(f"Non-finite MPM {name} in {mode} at grid {opts.grid}")
        position = args["x"].to_numpy()
        assert np.isfinite(position).all()
        np.testing.assert_allclose(position, reference, atol=1e-4, rtol=0)
        row["max_abs"] = float(np.max(np.abs(position - reference)))
        if mode == "reader":
            np.testing.assert_allclose(args["history"][None], expected * steps, rtol=2e-4)
        if mode == "public":
            np.testing.assert_allclose(args["total"][None], expected, rtol=2e-4)
        if mode != "hand":
            assert np.isfinite(values[mode]).all()
            np.testing.assert_allclose(values[mode], values["public"], rtol=2e-4, atol=1e-5)
        memory = graph.execution_stats().memory
        previous = warmed[mode]
        if mode != "hand":
            expected_count = steps // opts.period - warm_steps // opts.period if opts.period else 0
            assert len(values[mode]) == expected_count
        row.update(samples=len(values[mode]), host_bytes=memory.observation_host_readback_bytes - previous.observation_host_readback_bytes,
                   waits=memory.observation_arena_waits - previous.observation_arena_waits, persistent_bytes=memory.persistent_bytes,
                   internal_waits=memory.internal_storage_waits - previous.internal_storage_waits, internal_reuses=memory.internal_storage_reuses - previous.internal_storage_reuses,
                   workspace_acquisitions=memory.workspace_lane_acquisitions - previous.workspace_lane_acquisitions)
        assert row["host_bytes"] == 12 * len(values[mode])
        # Separate diagnostic window. Check both paths on the same executable.
        _, row["idle_window"] = diagnose(graph, binding, False)
        row["idle_tasks"] = graph.execution_stats().compiled_task_count
        if mode in ("private", "retained"):
            combined = memory.observation_arena_capacity <= 4
            acquired = len(values[mode]) if mode == "private" and combined else steps - warm_steps
            assert row["workspace_acquisitions"] == acquired
        if mode != "hand":
            graph.request_observation()
            ticket, row["capture_window"] = diagnose(graph, binding, "requested")
            sample = graph.poll_observations()
            assert sample.sequence == ticket.sequence and sample.values["probe"]["step"] == steps + 2
            np.testing.assert_allclose(sample.values["probe"]["total"], expected, rtol=2e-4)
            row["capture_tasks"] = graph.execution_stats().compiled_task_count
    if opts.backlog:
        for mode in ("retained", "private", "reader"):
            result = backlog(cases[mode], steps + 2, expected)
            rows[mode]["backlog"] = result
            idle = mode == "private" and result["slots"] <= 4
            for window in result["windows"]:
                assert window["acquisitions"] == (0 if idle else window["steps"])
        reference = cases["retained"][2]["x"].to_numpy()
        for mode in ("private", "reader"):
            np.testing.assert_allclose(cases[mode][2]["x"].to_numpy(), reference, atol=1e-4, rtol=0)
        final_step = rows["reader"]["backlog"]["generation"]
        np.testing.assert_allclose(cases["reader"][2]["history"][None], expected * final_step, rtol=2e-4)
    print(json.dumps({"config": vars(opts), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
