"""Drive a bounded displacement estimate from the last live MPM grid reader.

The particle step keeps its original dt. Estimate how many dyadic intervals
would keep advection over 1/60 s below half a cell at the measured speed.
This diagnostic is not a stability criterion. Store every estimate on device,
and compare exact and delayed samples against that history after clearing.
The p50 and p95 arrays report submit per step, tail per batch, decode per
step and full time per step in microseconds. Use --only for cold costs.
"""
import argparse
import json
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti

from graph_mpm_observation_bench import grid_step
from graph_mpm_replay_bench import _make_kernels

S = ti.types.ndarray(ti.i32, ndim=0)
V = ti.types.ndarray(ti.i32, ndim=1)
SCALE = 1024
BUDGET = 6


@ti.kernel
def grid_peak(velocity: ti.types.ndarray(ndim=2), mass: ti.types.ndarray(ndim=2), peak: S):
    peak[None] = 0
    for i, j in mass:
        if mass[i, j] > 0:
            speed = ti.max(ti.abs(velocity[i, j].x), ti.abs(velocity[i, j].y))
            ti.atomic_max(peak[None], ti.cast(ti.ceil(speed * SCALE), ti.i32))


@ti.kernel
def begin(peak: S, step: S, history: V, level: S):
    history[3 * step[None]] = peak[None]
    level[None] = 0


@ti.func
def too_far(peak, level, size):
    return int(peak * size > ((30 * SCALE) << level))


@ti.kernel
def condition(peak: S, level: S, more: S, size: ti.template()):
    more[None] = too_far(peak[None], level[None], size)


@ti.kernel
def halve(level: S):
    level[None] += 1


@ti.kernel
def serial(peak: S, level: S, more: S, size: ti.template()):
    while level[None] < BUDGET and too_far(peak[None], level[None], size):
        level[None] += 1
    more[None] = too_far(peak[None], level[None], size)


@ti.kernel
def finish(step: S, level: S, more: S, history: V):
    history[3 * step[None] + 1] = level[None]
    history[3 * step[None] + 2] = more[None]
    step[None] += 1


def build(mode, kernels, particles, size, steps, *, result_only=False):
    builder, bindings, port, grid, clear = grid_step(kernels, particles, size)

    def integer(name, length=None):
        bindings[name] = ti.ndarray(ti.i32, shape=() if length is None else length)
        return port(name, ti.i32, int(length is not None))

    step, level, more = (integer(name) for name in ("step", "level", "more"))
    bindings["step"].fill(0)
    history = integer("history", steps * 3)
    peak = integer("peak") if mode in ("public", "serial") else builder.private_ndarray("peak", ti.i32, ())
    builder.dispatch(grid_peak, *grid, peak)
    builder.dispatch(begin, peak, step, history, level)
    builder.dispatch(clear, *grid)
    if mode == "serial":
        builder.dispatch(serial, peak, level, more, template_args={"size": size})
    else:
        cond, body = builder.create_sequential(), builder.create_sequential()
        cond.dispatch(condition, peak, level, more, template_args={"size": size})
        body.dispatch(halve, level)
        builder.while_loop(cond, body, predicate=more, counter=level, max_iterations=BUDGET,
                           control_inputs=(peak, level), carried_state=(level,), name="interval")
    if result_only:
        builder.observe(step, level, more, name="motion")
    else:
        builder.observe(step, peak, level, more, name="motion")
    builder.dispatch(finish, step, level, more, history)
    graph = builder.compile()
    if mode == "shared":
        graph._slot_local_probes = False
    return graph, graph.bind(bindings), bindings


def run(case, samples, rounds):
    graph, bound, _ = case
    start = perf_counter_ns()
    first = graph.submit(bound).observations()["motion"]
    cold_us = (perf_counter_ns() - start) / 1000
    records = [(0, first)]
    times = []
    for batch in range(samples):
        start = perf_counter_ns()
        graph.request_observation()
        display = graph.submit(bound, observations="requested")
        held = []
        for i in range(1, rounds):
            tail = graph.submit(bound, observations=i < 3)
            if i < 3:
                held.append(tail)
        submitted = perf_counter_ns()
        tail.wait()
        ready = perf_counter_ns()
        exact = [t.observations()["motion"] for t in reversed(held)]
        sample = graph.poll_observations()
        done = perf_counter_ns()
        assert sample is not None and display.sequence == sample.sequence
        offset = batch * rounds + 1
        records.extend([(offset, sample.values["motion"]), (offset + 1, exact[1]), (offset + 2, exact[0])])
        times.append(((submitted - start) / rounds, ready - submitted, (done - ready) / rounds, (done - start) / rounds))
    return records, np.array(times) / 1000, cold_us


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--particles", type=int, default=4096)
    p.add_argument("--grid", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--result-only", action="store_true", help="Keep the grid peak in device history only")
    p.add_argument("--only", choices=("auto", "shared", "public", "serial"))
    a = p.parse_args()
    if a.rounds < 3 or a.samples < 1 or a.grid < 80 or a.particles < 1:
        p.error("use at least three steps, positive samples and particles and a grid of at least 80")
    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
    kernels = _make_kernels(ti, a.particles, a.grid)
    steps = 1 + a.samples * a.rounds
    rows = {}
    for mode in ([a.only] if a.only else ["auto", "shared", "public", "serial"]):
        start = perf_counter_ns()
        case = build(mode, kernels, a.particles, a.grid, steps, result_only=a.result_only)
        build_ms = (perf_counter_ns() - start) / 1e6
        g, _, args = case
        records, times, cold_us = run(case, a.samples, a.rounds)
        assert args["step"][None] == steps
        for key in ("velocity", "mass"):
            assert not np.count_nonzero(args[key].to_numpy())
        for key in ("x", "v", "C", "J"):
            assert np.isfinite(args[key].to_numpy()).all()
        history = args["history"].to_numpy().reshape(-1, 3)
        fields = ("level", "more") if a.result_only else ("peak", "level", "more")
        for i, values in records:
            assert values["step"] == i and set(values) == {"step", *fields}
            assert tuple(values[k] for k in fields) == tuple(history[i, -len(fields):])
        for peak, level, more in history.tolist():
            assert peak > 0
            want = 0
            while want < BUDGET and peak * a.grid > (30 * SCALE) * (2 ** want):
                want += 1
            assert level == want and more == int(peak * a.grid > (30 * SCALE) * (2 ** want))
        stats = g.execution_stats().memory
        assert stats.observation_host_readback_bytes == (12 if a.result_only else 16) * len(records)
        assert g.latest_observation_stats()["pending"] == 0
        slots = g._instance._observation_arena._slots
        local = sum(slot.get("probe_captures", 0) for slot in slots)
        scratch = sum(slot.get("probe_reuses", 0) for slot in slots)
        assert stats.workspace_lane_acquisitions + local + scratch == steps
        if mode != "auto":
            assert not (local or scratch)
        rows[mode] = dict(build_ms=build_ms, cold_us=cold_us, p50=np.median(times, axis=0).tolist(),
                          p95=np.percentile(times, 95, axis=0).tolist(),
                          inclusive_us=(build_ms * 1000 + cold_us + times[:, 3].sum() * a.rounds) / steps,
                          persistent=stats.persistent_bytes, host=stats.observation_host_readback_bytes,
                          slots=len(slots), storage_waits=stats.internal_storage_waits, waits=stats.observation_arena_waits,
                          local=local, scratch=scratch, levels=np.unique(history[:, 1]).tolist(),
                          peaks=np.unique(history[:, 0]).size)
        g.close()

        # Outside timing, validate quantization against the live next grid.
        _, clear, p2g, update, *_ = kernels
        grid = (args["velocity"], args["mass"])
        p2g(args["x"], args["v"], args["C"], args["J"], *grid)
        update(*grid)
        peak = ti.ndarray(ti.i32, shape=())
        grid_peak(*grid, peak)
        live = args["velocity"].to_numpy()[args["mass"].to_numpy() > 0]
        assert peak[None] == int(np.ceil(np.abs(live).max() * SCALE))
        clear(*grid)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
