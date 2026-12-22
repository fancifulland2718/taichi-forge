"""Run produce and consume in separate interpreters with the same arguments.

python benchmarks/graph_observed_aot_bench.py produce cuda /tmp/mpm
python -I benchmarks/graph_observed_aot_bench.py consume cuda /tmp/mpm

Use a fresh destination for each export. Only the first process needs Forge.
The manual scheduler gets the very same capture, plus an independently built
unobserved hand plan. It never has to construct a capture inside the timer.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import struct
import sys
from time import perf_counter_ns

import numpy as np


def us(start):
    return (perf_counter_ns() - start) / 1000


def produce(args):
    from unittest.mock import patch

    import taichi_forge as ti
    from taichi_forge.graph import _graph
    from graph_mpm_probe_bench import _make_kernels, build

    args.path.mkdir(parents=True)
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    kernels = _make_kernels(ti, 4096, 128)
    module = ti.aot.Module()
    steps = 2 + args.samples * args.rounds
    times = {}
    for mode in ("hand", "private", "reader", "trace", "retained"):
        start = perf_counter_ns()
        graph, binding, inputs = build(mode, kernels, 4096, 128, mean=True, trace_steps=steps if mode == "trace" else 0)
        ti.sync()
        times[mode + "_build"] = us(start)
        start = perf_counter_ns()
        if mode == "hand":
            module.add_execution_plan(mode, graph)
        elif mode == "retained":
            with patch.object(_graph, "_snapshot_only_dispatches", return_value=set()):
                module.add_observed_graph(mode, graph)
        else:
            module.add_observed_graph(mode, graph)
        times[mode + "_export"] = us(start)
        if mode == "trace":
            np.savez(args.path / "seed.npz", **{k: v.to_numpy() for k, v in inputs.items()})
            for i in range(1, steps + 1):
                ticket = graph.submit(binding, observations=i == 2)
                if i == 2:
                    assert ticket.observations()["probe"]["step"] == i
            ticket.wait()
            np.savez(args.path / "jit.npz", **{k: inputs[k].to_numpy() for k in ("x", "trace")})
    start = perf_counter_ns()
    module.save(str(args.path / "module"))
    times["save"] = us(start)
    print(json.dumps(dict(times_us=times, bytes=sum(f.stat().st_size for f in (args.path / "module").rglob("*") if f.is_file()))))


def consume(args):
    from taichi_forge_runtime import _native
    from taichi_forge_runtime.aot import Runtime, WorkspaceLease, WorkspaceBusyError

    with ExitStack() as scope:
        start = perf_counter_ns()
        rt = scope.enter_context(Runtime(args.arch))
        module = scope.enter_context(rt.load_module(str(args.path / "module")))
        report = dict(runtime=str(_native.loaded_path()), load_us=us(start))
        seed = scope.enter_context(np.load(args.path / "seed.npz"))
        jit = scope.enter_context(np.load(args.path / "jit.npz"))
        cases = {}
        modes = ["manual", "private", "reader", "trace", "retained"]
        if args.reverse:
            modes[0], modes[1] = modes[1], modes[0]
        for mode in modes:
            state = {}
            for name in module.execution_plan("hand" if mode == "manual" else mode).argument_names:
                value = seed[name] if name != "history" else np.zeros((), np.float32)
                rank = {"x": 1, "v": 1, "C": 1, "velocity": 2}.get(name, value.ndim)
                array = rt.ndarray("i32" if name == "step" else "f32", value.shape[:rank], element_shape=value.shape[rank:])
                array.from_numpy(value)
                state[name] = array
            start = perf_counter_ns()
            if mode == "manual":
                hand = scope.enter_context(module.prepare_execution("hand", state))
                pool = scope.enter_context(module.prepare_workspace_pool(
                    "private.observed", 3, arguments=state,
                    arrays={"probe.step": dict(dtype="i32", shape=(1,)), "probe.f32": dict(dtype="f32", shape=(2,))},
                ))
                hand.initialize()
                pool.initialize()

                def submit(observations):
                    return pool.acquire().submit() if observations else hand.submit()

                run = None
            else:
                run = scope.enter_context(module.prepare_observed_graph(mode, state, capacity=3))
                submit = run.submit
            report[mode] = dict(prepare_us=us(start), info=run.info if run else dict(payload=hand.info, snapshots=pool.info))
            cases[mode] = (state, submit, run, [], [])

        def batch(mode, first, count, period):
            _, submit, run, results, _ = cases[mode]
            start = perf_counter_ns()
            for step in range(first, first + count):
                capture = bool(period and step % period == 0)
                ticket = submit(observations=capture)
                if capture:
                    if run is None:
                        ticket.wait()
                        arrays = ticket.arrays
                        results.append((*struct.unpack("=i", arrays["probe.step"].read()),
                                        *struct.unpack("=ff", arrays["probe.f32"].read())))
                    else:
                        snapshot = run.read(ticket)
                        results.append((snapshot["probe.step"], snapshot["probe.total"], snapshot["probe.vertical"]))
                if step != first + count - 1:
                    ticket.close()
            returned = perf_counter_ns()
            ticket.wait()
            ticket.close()
            return [(returned - start) / 1000 / count, us(start) / count, us(returned)]

        for mode in modes:
            report[mode]["cold_us"] = batch(mode, 1, 1, 0)[1]
            report[mode]["first_capture_us"] = batch(mode, 2, 1, 1)[1]
        rng = random.Random(123)
        for i in range(args.samples):
            rng.shuffle(modes)
            for mode in modes:
                cases[mode][-1].append(batch(mode, 3 + i * args.rounds, args.rounds, args.period))
        steps = 2 + args.samples * args.rounds
        expected = 4096 * (0.5 / 128) ** 2
        observed = [2] + [i for i in range(3, steps + 1) if args.period and i % args.period == 0]
        trace = jit["trace"][:steps]
        assert np.ptp(trace) > 0
        for mode, (state, _, run, results, samples) in cases.items():
            row = report[mode]
            row["p50_p95_return_complete_tail_us"] = np.percentile(samples, [50, 95], axis=0).tolist()
            row["mean_us"] = float(np.mean(samples, axis=0)[1])
            assert state["step"].to_numpy().item() == steps
            assert not state["velocity"].to_numpy().any() and not state["mass"].to_numpy().any()
            assert all(np.isfinite(state[k].to_numpy()).all() for k in ("x", "v", "J", "C"))
            np.testing.assert_allclose(state["x"].to_numpy(), jit["x"], rtol=0, atol=1e-4)
            ids, totals, velocities = np.asarray(results).T
            np.testing.assert_array_equal(ids, observed)
            np.testing.assert_allclose(totals, expected, rtol=2e-4)
            np.testing.assert_allclose(velocities, trace[ids.astype(int) - 1], rtol=2e-4, atol=1e-5)
            if mode == "reader":
                np.testing.assert_allclose(state["history"].to_numpy(), expected * steps, rtol=2e-4)
            if mode == "trace":
                actual = state["trace"].to_numpy()[:steps]
                np.testing.assert_allclose(actual, trace, rtol=2e-4, atol=1e-5)
                row["max_trace_error"] = float(np.max(np.abs(actual - trace)))

        state, submit, run, _, _ = cases["reader"]
        held = [submit(observations=True) for _ in range(3)]
        try:
            submit(observations=True)
        except WorkspaceBusyError:
            pass
        else:
            raise AssertionError("Saturation admitted an exact step")
        run.request_observation()
        run.request_observation()
        start = perf_counter_ns()
        for _ in range(168):
            ticket = submit(observations="requested")
            assert not isinstance(ticket, WorkspaceLease)
        ticket.wait()
        report["saturated_us"] = us(start) / 168
        assert run.info["requested"] and run.info["snapshots"]["available"] == 0
        start = perf_counter_ns()
        assert run.read(held[0])["probe.step"] == steps + 1
        held[0].release()
        report["release_us"] = us(start)
        start = perf_counter_ns()
        fresh = submit(observations="requested")
        fresh.wait()
        report["recovery_us"] = us(start)
        assert not run.info["requested"]
        for delta, lease in zip((2, 3, 172), (*held[1:], fresh)):
            values = run.read(lease)
            assert values["probe.step"] == steps + delta
            np.testing.assert_allclose(values["probe.total"], expected, rtol=2e-4)
            lease.release()
        np.testing.assert_allclose(state["history"].to_numpy(), expected * (steps + 172), rtol=2e-4)
        assert run.info["snapshots"]["available"] == 3
        assert "taichi_forge" not in sys.modules
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("produce", "consume"))
    parser.add_argument("arch", choices=("cuda", "vulkan"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--samples", type=int, default=18)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--period", type=int, default=8)
    parser.add_argument("--reverse", action="store_true", help="Prepare generated plans before the manual control")
    options = parser.parse_args()
    if options.samples < 1 or options.rounds < 1 or options.period < 0:
        parser.error("Use positive samples and rounds, and a nonnegative period")
    (produce if options.action == "produce" else consume)(options)
