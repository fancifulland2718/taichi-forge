"""Replay the device BFS schedule with delayed AOT snapshot consumption.

Run produce and consume in separate processes with the same backend and path.
The output directory also holds the analytical reference used by consume.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import numpy as np


def produce(arch, path):
    import taichi_forge as ti
    from graph_frontier_bench import build, kernels, reference

    path.mkdir(parents=True)
    ti.init(arch=getattr(ti, arch), offline_cache=False, enable_fallback=False)
    ops = kernels(128)
    module = ti.aot.Module()
    schedule = list(range(7))
    for mode in ("probe", "reader", "masked", "control", "hand"):
        graph, _, _ = build(mode, ops, 128, 16, schedule, 512, early_history=True)
        if mode in ("control", "hand"):
            module.add_execution_plan(mode, graph)
        else:
            module.add_observed_graph(mode, graph)
    module.save(str(path / "module"))
    history, distance = zip(*(reference(128, 16, k) for k in schedule))
    np.savez(path / "expected.npz", history=history, distance=distance)


def consume(arch, path):
    from taichi_forge_runtime.aot import Runtime

    with ExitStack() as scope:
        refs = scope.enter_context(np.load(path / "expected.npz"))
        modes = ["probe", "reader", "masked", "control", "hand"]
        cases = {}
        rt = scope.enter_context(Runtime(arch))
        module = scope.enter_context(rt.load_module(str(path / "module")))
        shapes = dict(schedule=(7,), distance=(128**2,), queue=(2 * 128**2,), counts=(2,), history=(4 * 512,))
        for mode in modes:
            state = {}
            for name in module.execution_plan(mode).argument_names:
                array = rt.ndarray("i32", shapes.get(name, ()))
                if name == "schedule":
                    array.from_numpy(np.arange(7, dtype=np.int32))
                else:
                    array.fill(-1 if name == "history" else 0)
                state[name] = array
            if mode in ("control", "hand"):
                run = module.prepare_execution(mode, state)
            else:
                run = module.prepare_observed_graph(mode, state, capacity=3)
            cases[mode] = scope.enter_context(run), state, []
            print(mode, run.info)
        rng = random.Random(0)
        for i in range(19):
            rng.shuffle(modes)
            for mode in modes:
                run, state, samples = cases[mode]
                observed = mode not in ("control", "hand")
                begin = perf_counter_ns()
                held = []
                for j in range(i * 16, i * 16 + 16):
                    if observed and j % 8 == 0:
                        ticket = run.submit(observations=True)
                        held.append((j, ticket))
                    else:
                        ticket = run.submit()
                ticket.wait()
                waited = perf_counter_ns()
                values = []
                for j, ticket in held:
                    keys = ("generation", "depth", "active", "status", "total")
                    display = run.read(ticket)
                    values.append((j, [display["display." + key] for key in keys]))
                    ticket.release()
                end = perf_counter_ns()
                if i:
                    samples.append([(waited - begin) / 16000, (end - begin) / 16000])
                for j, row in values:
                    np.testing.assert_array_equal(row, [j, *refs["history"][j % 7]])
        for mode, (run, state, samples) in cases.items():
            for j in range(304, 311):
                run.submit().wait()
                np.testing.assert_array_equal(state["distance"].to_numpy(), refs["distance"][j % 7])
            actual = state["history"].to_numpy().reshape(-1, 4)[:311]
            expected = refs["history"][np.arange(311) % 7].copy()
            if mode != "reader":
                expected[:, 3] = -1
            np.testing.assert_array_equal(actual, expected)
            assert state["generation"].to_numpy() == 311
            print(mode, "p50/p95 completion and drain us", np.percentile(samples, (50, 95), axis=0).tolist())
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("produce", "consume"))
    parser.add_argument("arch", choices=("cuda", "vulkan"))
    parser.add_argument("path", type=Path)
    options = parser.parse_args()
    (produce if options.action == "produce" else consume)(options.arch, options.path)
