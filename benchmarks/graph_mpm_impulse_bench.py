"""Observe the change in vertical momentum through the MPM grid update.

The grid stores momentum before normalization and velocity afterwards.
Reuse the mass scalar across two joint reductions but retain both momenta.
Compare a single graph, separate mass scalars, a shared pair of hand-built
graphs, an always-executed graph and caller-owned counters. Every route
is checked against the same sampled records and optional current-step
history. Independent P2G runs can fail the componentwise affine check.
Report all routes before failing so a public rerun stays visible.
"""
import argparse
import json
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import taichi_forge as ti
from graph_mpm_probe_bench import advance, measure, save_velocity
from graph_mpm_replay_bench import _make_arrays, _make_kernels
from taichi_forge.graph import _graph

S = ti.types.ndarray(ti.f32, ndim=0)


@ti.kernel
def incoming(velocity: ti.types.ndarray(ndim=2), mass: ti.types.ndarray(ndim=2), total: S, momentum: S):
    total[None] = 0.0
    momentum[None] = 0.0
    for i, j in mass:
        if mass[i, j] > 0:
            ti.atomic_add(total[None], mass[i, j])
            ti.atomic_add(momentum[None], velocity[i, j].y)


@ti.kernel
def change(before: S, after: S, total: S, delta: S):
    delta[None] = 0.0
    if total[None] > 0:
        delta[None] = (after[None] - before[None]) / total[None]


def affine_mismatches(result, expected):
    return int(np.count_nonzero(~np.isclose(result, expected, rtol=2e-4, atol=1e-4)))


def check_affine_rows(rows):
    failed = {name: row["C_mismatches"] for name, row in rows.items() if row["C_mismatches"]}
    if failed:
        raise AssertionError(f"MPM C component mismatches (atol=1e-4, rtol=2e-4): {failed}")


def build(a, kernels, mode, steps, shared=None, *, grid_ready=False):
    init, clear, p2g, update, g2p, _, _ = kernels
    b = ti.graph.GraphBuilder()
    display = shared is None
    if display:
        arrays = _make_arrays(ti, a.particles, 128)
        init(*arrays[:4])
        clear(*arrays[4:6])
        data = dict(zip(("x", "v", "C", "J", "velocity", "mass"), arrays[:6]))
        data["step"] = ti.ndarray(ti.i32, shape=())
        data["step"].fill(0)
        if a.reader:
            data["trace"] = ti.ndarray(ti.f32, shape=steps + 2)
            data["trace"].fill(float("nan"))
    else:
        data = shared

    def port(key, dtype=ti.f32, rank=0):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, dtype, ndim=rank)

    def scalar(key):
        if mode not in ("public", "pair"):
            return b.private_ndarray(key, ti.f32, ())
        if key not in data:
            data[key] = ti.ndarray(ti.f32, shape=())
        return port(key)

    vec = ti.types.vector(2, ti.f32)
    state = port("x", vec, 1), port("v", vec, 1), port("C", ti.types.matrix(2, 2, ti.f32), 1), port("J", rank=1)
    grid = port("velocity", vec, 2), port("mass", rank=2)
    step = port("step", ti.i32)
    # The isolation test supplies the same post-P2G grid to both paths.
    # Every timed route runs its own P2G.
    if not grid_ready:
        b.dispatch(p2g, *state, *grid)
    b.dispatch(advance, step)
    if display or a.reader:
        total = scalar("total")
    if display or a.reader in ("before", "delta"):
        before = scalar("before")
        initial = scalar("initial") if mode == "split" else total
        b.dispatch(incoming, *grid, initial, before)
        if display:
            b.observe(step, initial, before, name="entry")
    b.dispatch(update, *grid)
    b.dispatch(g2p, *state, grid[0])
    if display or a.reader in ("after", "delta"):
        after = scalar("after")
        b.dispatch(measure, *grid, total, after)
    if display or a.reader == "delta":
        delta = scalar("delta")
        b.dispatch(change, before, after, total, delta)
    if display:
        b.observe(step, total, after, delta, name="exit")
    if a.reader:
        # Read even the incoming value after the second reduction.
        source = before if a.reader == "before" else after if a.reader == "after" else delta
        b.dispatch(save_velocity, step, source, port("trace", rank=1))
    b.dispatch(clear, *grid)
    if mode == "retained":
        with patch.object(_graph, "_snapshot_only_dispatches", return_value=set()):
            graph = b.compile()
    else:
        graph = b.compile()
    inputs = {k: data[k] for k in graph._spec.runtime_arg_names if k in data}
    return graph, graph.bind(inputs), data


class Case:
    def __init__(self, a, kernels, mode, steps):
        start = perf_counter_ns()
        self.g, self.bound, self.data = build(a, kernels, mode, steps)
        self.idle, self.plain = None, None
        if mode == "pair":
            self.idle, self.plain, _ = build(a, kernels, mode, steps, self.data)
        self.build_ms = (perf_counter_ns() - start) / 1e6
        self.samples = []
        self.timing = []
        self.sequence = 0

    def batch(self, count, position):
        start = perf_counter_ns()
        for i in range(count):
            if i == position:
                assert self.g.request_observation()
                t = self.g.submit(self.bound, observations="requested")
            elif self.idle is not None:
                t = self.idle.submit(self.plain, observations=False)
            else:
                t = self.g.submit(self.bound, observations="requested")
        sent = perf_counter_ns()
        t.wait()
        done = perf_counter_ns()
        sample = self.g.poll_observations() if position >= 0 else None
        end = perf_counter_ns()
        self.timing.append(((sent - start) / count, done - sent, end - done, (end - start) / count))
        if position >= 0:
            old, new = sample.values["entry"], sample.values["exit"]
            assert old["step"] == new["step"] == self.sequence + position + 1
            self.samples.append((old.get("initial", old.get("total")), new["total"],
                                 old["before"], new["after"], new["delta"]))
        self.sequence += count

    def verify(self, a, reference, steps):
        assert self.data["step"][None] == steps
        for key in ("mass", "velocity"):
            assert not self.data[key].to_numpy().any()
        errors = {}
        for key in ("x", "v", "C", "J"):
            result = self.data[key].to_numpy()
            assert np.isfinite(result).all()
            # P2G uses floating atomics. Near-zero affine components can
            # change sign across two runs of even the public reference.
            expected = reference.data[key].to_numpy()
            errors[key] = float(np.max(np.abs(result - expected)))
            if key == "C":
                mismatches = affine_mismatches(result, expected)
                relative = np.linalg.norm(result - expected) / max(np.linalg.norm(expected), 1e-10)
                assert relative < 1e-3 and errors[key] < 0.005, (relative, errors)
            else:
                np.testing.assert_allclose(result, expected, rtol=0, atol=1e-4)
        records = np.asarray(self.samples)
        assert np.isfinite(records).all()
        np.testing.assert_allclose(records, reference.samples, rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(records[:, :2], a.particles * (0.5 / 128) ** 2, rtol=2e-4)
        np.testing.assert_allclose(records[:, 4], (records[:, 3] - records[:, 2]) / records[:, 1], atol=1e-7)
        if a.reader:
            trace = self.data["trace"].to_numpy()[:steps]
            assert np.isfinite(trace).all()
            np.testing.assert_allclose(trace, reference.data["trace"].to_numpy()[:steps], rtol=2e-4, atol=2e-5)
        memory = [g.execution_stats().memory for g in (self.g, self.idle) if g is not None]
        host = sum(m.observation_host_readback_bytes for m in memory)
        assert host == 28 * len(records) and len(records) == 1 + (0 if a.off else a.samples)
        first = self.timing[0][-1] / 1000
        submit, tail, poll, whole = np.asarray(self.timing[1:]).T / 1000
        return dict(build_ms=self.build_ms, first_us=first, submit_us=float(np.median(submit)),
                    tail_us=float(np.median(tail)), poll_us=float(np.median(poll)),
                    p50_us=float(np.median(whole)), p95_us=float(np.percentile(whole, 95)),
                    inclusive_us=(self.build_ms * 1000 + first + whole.sum() * a.rounds) / steps,
                    host=host, known=sum(m.persistent_bytes for m in memory),
                    waits=sum(m.internal_storage_waits for m in memory), delta=float(records[-1, 4]),
                    errors=errors, C_mismatches=mismatches,
                    delta_error=float(np.max(np.abs(records[:, 4] - np.asarray(reference.samples)[:, 4]))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    p.add_argument("--particles", type=int, default=4096)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--reader", choices=("before", "after", "delta"))
    p.add_argument("--off", action="store_true", help="Stop display after the first step")
    a = p.parse_args()
    if min(a.particles, a.samples, a.rounds) <= 0:
        p.error("positive counts required")
    ti.init(arch=getattr(ti, a.arch), enable_fallback=False, offline_cache=False)
    kernels = _make_kernels(ti, a.particles, 128)
    steps = 1 + a.samples * a.rounds
    modes = ["public", "single", "split", "pair", "retained", "repeat"]
    cases = {}
    for mode in modes:
        case = cases[mode] = Case(a, kernels, "public" if mode == "repeat" else mode, steps)
        case.batch(1, 0)
    rng = random.Random(421)
    for index in range(a.samples):
        for mode in rng.sample(modes, len(modes)):
            cases[mode].batch(a.rounds, -1 if a.off else index % a.rounds)
    rows = {name: c.verify(a, cases["public"], steps) for name, c in cases.items()}
    for name, c in cases.items():
        g, bound = (c.idle, c.plain) if c.idle else (c.g, c.bound)
        before = ti.runtime.stats().submission.graph_backend_submissions
        t = g.submit(bound, observations=False)
        rows[name]["submissions"] = ti.runtime.stats().submission.graph_backend_submissions - before
        t.wait()
        rows[name]["omitted"] = sum(s.get("snapshot_producer_skips", 0) for s in g._graph_stats if isinstance(s, dict))
        c.sequence += 1
        c.batch(1, 0)
        np.testing.assert_allclose(c.samples[-1], cases["public"].samples[-1], rtol=2e-4, atol=2e-5)
        c.g.close()
        if c.idle:
            c.idle.close()
    print(json.dumps(dict(config=vars(a), steps=steps, rows=rows)), flush=True)
    check_affine_rows(rows)


if __name__ == "__main__":
    main()
