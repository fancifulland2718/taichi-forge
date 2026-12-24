"""Compare coalesced MPM displays before the in-place grid clear.

Every step requests a display. Each batch consumes only the final generation.
The public case uses caller-owned scalar storage. Shared restores the old
single private workspace. Trial overrides only the CUDA cost preference.
Reader consumes mass on every step. Timings in
microseconds cover return, completion, batch tail and completion plus poll.
"""
import argparse
import json
from unittest.mock import patch
import random
from time import perf_counter_ns

import numpy as np

import taichi_forge as ti
from taichi_forge.graph import _graph
from graph_mpm_probe_bench import backlog, build
from graph_mpm_replay_bench import _make_kernels


def display(case, length, generation, values):
    graph, binding, _ = case
    start = perf_counter_ns()
    for _ in range(length):
        ticket = graph.submit(binding, observations="latest")
    returned = perf_counter_ns()
    ticket.wait()
    finished = perf_counter_ns()
    sample = graph.poll_observations()
    end = perf_counter_ns()
    assert sample.sequence == ticket.sequence
    probe = sample.values["probe"]
    assert probe["step"] == generation
    values.append((probe["total"], probe["vertical"]))
    scale = length * 1000
    return ((returned - start) / scale, (finished - start) / scale,
            (finished - returned) / 1000, (end - start) / scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--backlog", action="store_true")
    opts = parser.parse_args()
    if min(opts.samples, opts.rounds, opts.particles) < 1:
        parser.error("use positive counts")
    ti.init(arch=getattr(ti, opts.arch), enable_fallback=False, offline_cache=False)
    kernels = _make_kernels(ti, opts.particles, 128)
    modes = ["public", "shared", "private", "reader"]
    if opts.arch == "cuda":
        modes.append("trial")
    cases, rows, times, values = {}, {}, {}, {}
    for mode in modes:
        start = perf_counter_ns()
        if mode == "trial":
            with patch.object(_graph, "_prefer_slot_local_probes", return_value=True):
                cases[mode] = build(mode, kernels, opts.particles, 128, mean=True)
        else:
            cases[mode] = build(mode, kernels, opts.particles, 128, mean=True)
        graph = cases[mode][0]
        if mode == "shared":
            graph._slot_local_probes = False
        built = perf_counter_ns()
        if opts.rounds > graph.execution_stats().memory.observation_arena_capacity:
            parser.error("the equal-delivery comparison needs at least one slot per round")
        times[mode], values[mode] = [], []
        cold = display(cases[mode], 1, 1, values[mode])
        rows[mode] = dict(build_ms=(built - start) / 1e6, cold_us=cold[3])

    rng = random.Random(109)
    for index in range(opts.samples):
        rng.shuffle(modes)
        for mode in modes:
            timing = display(cases[mode], opts.rounds, 1 + (index + 1) * opts.rounds, values[mode])
            times[mode].append(timing)

    steps = 1 + opts.samples * opts.rounds
    mass = opts.particles * (0.5 / 128) ** 2
    reference = cases["public"][2]["x"].to_numpy()
    for mode, (graph, _, args) in cases.items():
        row = rows[mode]
        row["p50"], row["p95"] = np.percentile(times[mode], [50, 95], axis=0).tolist()
        cycles = np.asarray(times[mode])[:, 3]
        memory = graph.execution_stats().memory
        slots = graph._instance._observation_arena._slots
        row.update(graph.latest_observation_stats())
        row.update(mean_us=float(cycles.mean()), first_batch_ms=float(cycles[0] * opts.rounds / 1000),
                   inclusive_us=float((row["build_ms"] * 1000 + row["cold_us"] + cycles.sum() * opts.rounds) / steps),
                   known=memory.persistent_bytes, host=memory.observation_host_readback_bytes,
                   waits=memory.internal_storage_waits, leases=memory.workspace_lane_acquisitions,
                   local_captures=sum(slot.get("probe_captures", 0) for slot in slots),
                   local_bytes=sum(slot.get("probe_bytes", 0) for slot in slots))
        assert row["submitted"] == steps and row["delivered"] == opts.samples + 1
        assert row["pending"] == row["skipped"] == memory.observation_arena_waits == 0
        assert row["host"] == 12 * row["delivered"]
        assert row["leases"] + row["local_captures"] == steps
        rotate = mode == "trial" or (mode == "private" and opts.arch == "vulkan")
        assert row["local_bytes"] <= (12 * opts.rounds if rotate else 0)
        assert args["step"][None] == steps
        assert np.isfinite(values[mode]).all()
        np.testing.assert_allclose(values[mode], values["public"], rtol=2e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(values[mode])[:, 0], mass, rtol=2e-4)
        if mode == "reader":
            np.testing.assert_allclose(args["history"][None], steps * mass, rtol=2e-4)
        for key in ("x", "v", "C", "J"):
            assert np.isfinite(args[key].to_numpy()).all()
        for key in ("velocity", "mass"):
            assert not args[key].to_numpy().any()
        np.testing.assert_allclose(args["x"].to_numpy(), reference, atol=1e-4, rtol=0)
        row["max_abs"] = float(np.max(np.abs(args["x"].to_numpy() - reference)))

    if opts.backlog:
        for mode in ("private", "reader"):
            result = backlog(cases[mode], steps, mass)
            for window in result["windows"]:
                assert window["acquisitions"] == (0 if mode == "private" else window["steps"])
            rows[mode]["backlog"] = result
        args = cases["reader"][2]
        np.testing.assert_allclose(args["history"][None], rows["reader"]["backlog"]["generation"] * mass, rtol=2e-4)
        np.testing.assert_allclose(args["x"].to_numpy(), cases["private"][2]["x"].to_numpy(), atol=1e-4, rtol=0)
    print(json.dumps(dict(config=vars(opts), rows=rows), indent=2))


if __name__ == "__main__":
    main()
