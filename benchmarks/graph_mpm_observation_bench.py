"""Last grid reader and bounded observations in the Graph MPM replay workload.

Run next to graph_mpm_replay_bench.py. The probe reduces mass and vertical
momentum after G2P. Compare reading the live grid before clearing it with
copying the grid, clearing it and reading the copy. Producer time includes
consumer work inside the loop (each ticket in exact, polling every eight
steps in slow, no polling until the end in latest and snapshot). The
hold_last control drops all but the newest exact ticket by hand. The
before_clear and disabled cases put the observation between probe and
clear, with and without a consumer on the same recording topology. The
segmented controls keep the same commands and bypass inline recording.
Requested arms one capture every eight steps; idle never arms one until
recovery. Fixed and fixed_segmented retain the same exact generation at
the start of each eight-step group and consume it at the end of the group. The producer still computes all probe values. Completion
time includes a final ticket wait. Tail time is per batch, not per step.
Post-batch drain and recovery measurements follow the final wait, outside
the steady-state window. Recovery includes a new step, its wait and poll.
"""

import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import taichi_forge as ti
from taichi_forge.graph._graph import _ObservationReplay, _queue_submission_snapshot
from graph_mpm_replay_bench import _make_arrays, _make_kernels


@ti.kernel
def probe(
    velocity: ti.types.ndarray(ndim=2),
    mass: ti.types.ndarray(ndim=2),
    total: ti.types.ndarray(ti.f32, ndim=0),
    vertical: ti.types.ndarray(ti.f32, ndim=0),
    generation: ti.types.ndarray(ti.i32, ndim=0),
):
    total[None] = 0.0
    vertical[None] = 0.0
    generation[None] += 1
    for i, j in mass:
        if mass[i, j] > 0:
            ti.atomic_add(total[None], mass[i, j])
            ti.atomic_add(vertical[None], velocity[i, j].y * mass[i, j])


@ti.kernel
def snapshot(
    velocity: ti.types.ndarray(ndim=2),
    mass: ti.types.ndarray(ndim=2),
    saved_v: ti.types.ndarray(ndim=2),
    saved_m: ti.types.ndarray(ndim=2),
):
    for i, j in mass:
        saved_v[i, j] = velocity[i, j]
        saved_m[i, j] = mass[i, j]


def grid_step(kernels, particles, size):
    init, clear, p2g, update, g2p, _, _ = kernels
    arrays = _make_arrays(ti, particles, size)
    init(*arrays[:4])
    clear(*arrays[4:6])
    bindings = dict(zip(("x", "v", "C", "J", "velocity", "mass"), arrays[:6]))

    def port(key, dtype=ti.f32, rank=0):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, dtype=dtype, ndim=rank)

    vec = ti.types.vector(2, ti.f32)
    state = (port("x", vec, 1), port("v", vec, 1), port("C", ti.types.matrix(2, 2, ti.f32), 1), port("J", ti.f32, 1))
    grid = (port("velocity", vec, 2), port("mass", ti.f32, 2))
    builder = ti.graph.GraphBuilder()
    builder.dispatch(p2g, *state, *grid)
    builder.dispatch(update, *grid)
    builder.dispatch(g2p, *state, grid[0])
    return builder, bindings, port, grid, clear


def build(mode, kernels, particles, size):
    builder, bindings, port, grid, clear = grid_step(kernels, particles, size)
    vec = ti.types.vector(2, ti.f32)
    if mode == "snapshot":
        saved = (port("saved_v", vec, 2), port("saved_m", ti.f32, 2))
        bindings["saved_v"] = ti.Vector.ndarray(2, ti.f32, shape=(size, size))
        bindings["saved_m"] = ti.ndarray(ti.f32, shape=(size, size))
        builder.dispatch(snapshot, *grid, *saved)
        builder.dispatch(clear, *grid)
    else:
        saved = grid
    if mode != "off":
        readings = (port("total"), port("vertical"), port("generation", ti.i32))
        for name, dtype in (("total", ti.f32), ("vertical", ti.f32), ("generation", ti.i32)):
            bindings[name] = ti.ndarray(dtype, shape=())
        builder.dispatch(probe, *saved, *readings)
    if mode in (
        "before_clear", "disabled", "segmented", "segmented_off",
        "requested", "idle", "fixed", "fixed_segmented",
    ):
        builder.observe(*readings, name="probe")
    if mode != "snapshot":
        builder.dispatch(clear, *grid)
    if mode in ("exact", "hold_last", "slow", "latest", "snapshot"):
        builder.observe(*readings, name="probe")
    if mode in ("segmented", "segmented_off", "fixed_segmented"):
        with patch.object(_ObservationReplay, "try_create", return_value=None):
            graph = builder.compile()
    else:
        graph = builder.compile()
    progress = [0, 0] if mode in ("fixed", "fixed_segmented") else []
    return graph, graph.bind(bindings), bindings, progress


def run(case, mode, rounds):
    graph, binding, _, retained = case
    start = perf_counter_ns()
    for step in range(rounds):
        if mode in ("off", "manual"):
            ticket = graph.submit(binding)
        elif mode in ("disabled", "segmented_off"):
            ticket = graph.submit(binding, observations=False)
        elif mode in ("fixed", "fixed_segmented"):
            capture = step % 8 == 0
            ticket = graph.submit(binding, observations=capture)
            if capture:
                saved = ticket
                generation = retained[0] + step + 1
            if step % 8 == 7 or step + 1 == rounds:
                result = saved.observations()["probe"]
                assert result["generation"] == generation
                assert np.isfinite(result["vertical"]) and result["total"] > 0
                retained[1] += 1
        elif mode == "hold_last":
            ticket = graph.submit(binding)
            retained[:] = [ticket]
        elif mode == "exact":
            ticket = graph.submit(binding)
            ticket.observations()
        else:
            if mode == "requested" and step % 8 == 0:
                graph.request_observation()
            policy = "requested" if mode in ("requested", "idle") else "latest"
            ticket = graph.submit(binding, observations=policy)
            if mode in ("slow", "requested") and step % 8 == 7:
                sample = graph.poll_observations()
                if sample is not None:
                    assert sample.values["probe"]["generation"] == sample.index
    end = perf_counter_ns()
    ticket.wait()
    done = perf_counter_ns()
    if mode in ("fixed", "fixed_segmented"):
        retained[0] += rounds
    return [(end - start) / 1000 / rounds, (done - start) / 1000 / rounds, (done - end) / 1000]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--particles", type=int, default=4096)
    p.add_argument("--grid", type=int, default=128)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="vulkan")
    args = p.parse_args()
    if min(args.rounds, args.samples, args.particles) < 1 or args.grid < 80:
        p.error("choose positive counts and a grid side of at least 80")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    kernels = _make_kernels(ti, args.particles, args.grid)
    modes = [
        "off", "manual", "exact", "hold_last", "slow", "latest", "snapshot",
        "before_clear", "disabled", "segmented", "segmented_off", "requested", "idle",
        "fixed", "fixed_segmented",
    ]
    cases, build_ms = {}, {}
    for mode in modes:
        start = perf_counter_ns()
        cases[mode] = build(mode, kernels, args.particles, args.grid)
        build_ms[mode] = (perf_counter_ns() - start) / 1e6
    samples = {mode: [] for mode in modes}
    cold = {mode: run(cases[mode], mode, 1)[1] for mode in modes}
    rng = random.Random(123)
    for _ in range(args.samples):
        rng.shuffle(modes)
        for mode in modes:
            samples[mode].append(run(cases[mode], mode, args.rounds))
    steps = 1 + args.rounds * args.samples
    rows = {}
    expected_mass = args.particles * (0.5 / args.grid) ** 2
    for mode, (graph, _, arrays, retained) in cases.items():
        row = rows[mode] = {
            "build_ms": build_ms[mode],
            "cold_us": cold[mode],
            "p50_producer_complete_tail_us": np.median(samples[mode], axis=0).tolist(),
            "p95_producer_complete_tail_us": np.percentile(samples[mode], 95, axis=0).tolist(),
            "extra_grid_bytes": args.grid**2 * 12 if mode == "snapshot" else 0,
        }
        stats = graph.execution_stats()
        memory = stats.memory
        row.update(
            execution_path=stats.execution_path,
            segments=stats.cgraph_segment_count,
            compiled_tasks=stats.compiled_task_count,
        )
        if mode in ("disabled", "segmented_off", "idle"):
            assert memory.observation_arena_slots == 0
        if mode == "idle":
            row.update(graph.latest_observation_stats())
            assert row["idle"] == steps and row["pending"] == 0
        row.update(
            slots=memory.observation_arena_slots,
            observation_bytes=memory.persistent_observation_bytes,
            persistent_bytes=memory.persistent_bytes,
            waits=memory.observation_arena_waits,
            host_bytes_before_drain=memory.observation_host_readback_bytes,
        )
        if mode in ("fixed", "fixed_segmented"):
            assert retained == [steps, 1 + args.samples * ((args.rounds + 7) // 8)]
            row["exact_samples"] = retained[1]
            assert memory.observation_host_readback_bytes == 12 * retained[1]
        if mode == "hold_last":
            start = perf_counter_ns()
            observed = retained.pop().observations()["probe"]
            row["drain_us"] = (perf_counter_ns() - start) / 1000
            assert observed["generation"] == steps
            np.testing.assert_allclose(observed["total"], expected_mass, rtol=2e-4)
        if mode in ("latest", "slow", "snapshot", "before_clear", "segmented", "requested"):
            row["pending_before_drain"] = graph.latest_observation_stats()["pending"]
            start = perf_counter_ns()
            sample = graph.poll_observations()
            row["drain_us"] = (perf_counter_ns() - start) / 1000
            if sample is None:
                assert mode in ("slow", "requested")
            else:
                observed = sample.values["probe"]
                assert observed["generation"] == sample.index
                np.testing.assert_allclose(observed["total"], expected_mass, rtol=2e-4)
                row["received"] = sample.index
                row["lag_steps"] = steps - sample.index
            row.update(graph.latest_observation_stats())
            assert row["pending"] == 0 and row["delivered"] > 0
            assert row["waits"] == 0
            if mode == "requested":
                captures = row["delivered"] + row["superseded"]
                assert 0 < captures <= 1 + args.samples * ((args.rounds + 7) // 8)
        row["host_bytes_after_drain"] = graph.execution_stats().memory.observation_host_readback_bytes
        if mode != "off":
            assert arrays["generation"][None] == steps
            np.testing.assert_allclose(arrays["total"][None], expected_mass, rtol=2e-4)
            row["vertical"] = float(arrays["vertical"][None])
            assert np.isfinite(row["vertical"])
        for name in ("velocity", "mass"):
            assert np.count_nonzero(arrays[name].to_numpy()) == 0
        for name in ("v", "C", "J"):
            if not np.isfinite(arrays[name].to_numpy()).all():
                raise ValueError(f"Non-finite MPM {name} in {mode} at grid {args.grid}")
        x = arrays["x"].to_numpy()
        reference = cases["off"][2]["x"].to_numpy()
        assert np.isfinite(x).all()
        row["position_max_abs"] = float(np.max(np.abs(x - reference)))
        np.testing.assert_allclose(x, reference, atol=1e-4, rtol=0)
    np.testing.assert_allclose(rows["latest"]["vertical"], rows["snapshot"]["vertical"], atol=1e-4)
    # Do this only after comparing final states at the same physics step.
    for mode in ("slow", "latest", "snapshot", "before_clear", "segmented", "requested", "idle"):
        graph, binding, _, _ = cases[mode]
        policy = "requested" if mode in ("requested", "idle") else "latest"
        start = perf_counter_ns()
        if policy == "requested":
            graph.request_observation()
        ticket = graph.submit(binding, observations=policy)
        ticket.wait()
        fresh = graph.poll_observations()
        rows[mode]["recovery_us"] = (perf_counter_ns() - start) / 1000
        assert fresh is not None and fresh.sequence == ticket.sequence
        assert fresh.values["probe"]["generation"] == fresh.index == steps + 1
        np.testing.assert_allclose(fresh.values["probe"]["total"], expected_mass, rtol=2e-4)
        assert graph.latest_observation_stats()["pending"] == 0
        assert graph.execution_stats().memory.observation_arena_waits == 0
    # A separate device window after timing and numerical validation. Compare
    # matching capture decisions, not just the number of user tickets.
    for mode in ("before_clear", "segmented", "disabled", "segmented_off", "requested", "idle"):
        graph, binding, _, _ = cases[mode]
        policy = {
            "before_clear": "latest", "segmented": "latest",
            "requested": "requested", "idle": "requested",
        }.get(mode, False)
        if mode == "requested":
            graph.request_observation()
        before = _queue_submission_snapshot()
        waits = ti.runtime.stats().synchronization.backend_waits
        ticket = graph.submit(binding, observations=policy)
        returned = ti.runtime.stats().synchronization.backend_waits
        ticket.wait()
        complete = ti.runtime.stats().synchronization.backend_waits
        after = _queue_submission_snapshot()
        if before is not None and after is not None:
            rows[mode]["device_window"] = {key: after[key] - value for key, value in before.items()}
        if None not in (waits, returned, complete):
            rows[mode].update(submit_waits=returned - waits, tail_waits=complete - returned)
        sample = graph.poll_observations()
        if mode in ("before_clear", "segmented", "requested"):
            assert sample.sequence == ticket.sequence
            assert sample.values["probe"]["generation"] == steps + 2
        else:
            assert sample is None
    print(json.dumps(dict(config=vars(args), rows=rows), indent=2))


if __name__ == "__main__":
    main()
