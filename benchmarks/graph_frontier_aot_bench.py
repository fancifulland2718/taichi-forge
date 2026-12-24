"""Replay BFS or an embedded projected solve with delayed AOT snapshots.

Run produce and consume in separate processes with the same backend and path.
Use --compare during CUDA frontier export to allow batch-based schedule selection.
The same module can replay different --schedule values without re-export.
Each batch defaults to 16 steps. Use --batch-size 1 --period 1 for a
current snapshot on every step. After timing, run all seven inputs once more
and compare their entire distance fields with the analytical reference.
Use --baseline PATH at consumption to interleave a prior export of the same workload.
Use --workload solve at export to reuse the projected solver's JIT definition
and compare all four solutions against the NumPy reference instead.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import numpy as np


def produce(arch, path, compare=False, side=128, artifact=None, sm=None, workload="frontier", block_hand=False):
    import taichi_forge as ti

    path.mkdir(parents=True)
    ti.init(arch=getattr(ti, arch), offline_cache=False, enable_fallback=False)
    begin = perf_counter_ns()
    caps = [ti.DeviceCapability.cuda_compute_capability(sm)] if sm else []
    module = ti.aot.Module(artifact_format=artifact, caps=caps)
    if workload == "solve":
        from graph_projected_solve_bench import build, reference

        loads = np.array([-1, 1, 4096, 2.0 ** -10], np.float32)
        modes = ["conditional", "auto", "hand"]
        if block_hand:
            modes.append("hand_block")
        for mode in modes:
            graph, _, _ = build(mode, side, loads, 512, 8, observed=True)
            module.add_observed_graph(mode, graph)
    else:
        from graph_frontier_bench import build, kernels, reference

        ops = kernels(side)
        schedule = list(range(7))
        modes = ["probe", "reader", "masked", "control", "hand"]
        if block_hand:
            modes.append("hand_block")
        for mode in modes:
            graph, _, _ = build(mode, ops, side, 16, schedule, 512, early_history=True,
                                maskable=compare and mode in ("probe", "reader"))
            if mode in ("control", "hand"):
                module.add_execution_plan(mode, graph)
            else:
                module.add_observed_graph(mode, graph)
    module.save(str(path / "module"))
    stats = dict(export_ms=(perf_counter_ns() - begin) / 1e6,
                 bytes=sum(f.stat().st_size for f in (path / "module").rglob("*") if f.is_file()),
                 plans=len(module._execution_plans), kernels=len(module._exported_kernels))
    if artifact in ("cuda-cubin", "cuda-ptx"):
        # Count compiled entry points once per artifact. Gate-v1 loops
        # additionally launch a latch. Guarded ordinary iterations do not.
        metadata = json.loads((path / "module" / "aot_metadata.json").read_bytes())
        for key, prefix in (("gated", "__forge_aot_gated_kernel_"),
                            ("guarded", "__forge_aot_guarded_iteration_"),
                            ("block_while", "__forge_aot_block_while_")):
            code = [item["value"] for item in metadata["cuda_artifacts"] if item["key"].startswith(prefix)]
            stats[key + "_code_bytes"] = sum(item["size"] for item in code)
            stats[key + "_task_entries"] = sum(len(item["entry_names"]) for item in code)
    print(json.dumps(stats))
    if workload == "solve":
        history, solutions = zip(*(reference(load, side, 8) for load in loads))
        np.savez(path / "expected.npz", history=history, solutions=solutions, loads=loads)
        return
    history, distance = zip(*(reference(side, 16, k) for k in schedule))
    np.savez(path / "expected.npz", history=history, distance=distance)


def _inputs(schedule, batches, batch_size):
    patterns = dict(mixed=range(7), short=(0, 3, 4), long=(1, 2), empty=(0,), full=(3,), overflow=(4,))
    names = ("long", "empty", "mixed") if schedule == "shift" else (schedule,)
    groups = np.array_split(np.arange(batches), len(names))
    kinds = [np.resize(patterns[name], batch_size * len(group)) for name, group in zip(names, groups)]
    return np.concatenate([*kinds, np.arange(7)]).astype(np.int32), groups


def consume(arch, path, schedule="mixed", batches=19, period=8, reverse=False, batch_size=16, only=None,
            baseline=None):
    from taichi_forge_runtime.aot import Runtime

    with ExitStack() as scope:
        refs = scope.enter_context(np.load(path / "expected.npz"))
        solve = "solutions" in refs
        history = refs["history"]
        if solve:
            if schedule != "mixed":
                raise ValueError("The projected solver uses a fixed four-load cycle")
            modes = ["conditional", "auto", "hand"]
            kinds = np.arange(batches * batch_size + 4) % 4
            groups = [np.arange(batches)]
            solutions = refs["solutions"]
            size = solutions.shape[1]
            shapes = dict(x=(size,), loads=(4,), centers=kinds.shape, history=(3 * len(kinds),))
            keys = ("solve.step", "solve.count", "solve.checks", "solve.predicate")
            budget = 8
        else:
            modes = ["probe", "reader", "masked", "control", "hand"]
            kinds, groups = _inputs(schedule, batches, batch_size)
            distance = refs["distance"]
            size = distance.shape[1]
            shapes = dict(schedule=kinds.shape, distance=(size,), queue=(2 * size,), counts=(2,),
                          history=(4 * len(kinds),))
            keys = ("display.generation", "display.depth", "display.active", "display.status", "display.total")
            budget = 16
        if b"execution:hand_block" in (path / "module" / "__content__").read_bytes().splitlines():
            modes.append("hand_block")
        unobserved = set() if solve else {"control", "hand"}
        if only is not None:
            if only not in modes:
                raise ValueError(f"Choose one of {modes} for this module")
            modes = [only]
        cases, reports = {}, {}
        work = {}
        if not solve:
            # Reference work, independent of which path is actually recorded.
            # Overflow stops after expanding the seed. At budget exhaustion
            # the newly discovered last frontier is not processed.
            expanded = (distance < history[:, :1]).sum(axis=1)
            chosen = kinds[:batches * batch_size]
            work = dict(expanded_items=int(expanded[chosen].sum()),
                        fixed_scan_items=int(size * history[chosen, 0].sum()))
        begin = perf_counter_ns()
        rt = scope.enter_context(Runtime(arch))
        module = scope.enter_context(rt.load_module(str(path / "module")))
        if baseline is not None:
            if only is not None:
                raise ValueError("Use independent processes for isolated first-use costs")
            target = "auto" if solve else "probe"
            with np.load(baseline / "expected.npz") as prior:
                if set(prior.files) != set(refs.files):
                    raise ValueError("Expected matching workload inputs")
                for key in refs.files:
                    np.testing.assert_array_equal(prior[key], refs[key])
            previous = scope.enter_context(rt.load_module(str(baseline / "module")))
            for name in (target, target + ".observed"):
                if previous.execution_plan(name).to_json() != module.execution_plan(name).to_json():
                    raise ValueError("Expected identical public plans")
            modes.append("baseline")
        print(json.dumps(dict(load_ms=(perf_counter_ns() - begin) / 1e6, schedule=schedule,
                              logical_levels=int(history[kinds[:batches * batch_size], 0].sum()),
                              unrolled_levels=batches * batch_size * budget, **work)))
        for mode in reversed(modes) if reverse else modes:
            state = {}
            owner, entry = (previous, target) if mode == "baseline" else (module, mode)
            for name in owner.execution_plan(entry).argument_names:
                dtype = "f32" if name in ("x", "loads", "centers") else "i32"
                array = rt.ndarray(dtype, shapes.get(name, ()))
                if name == "schedule":
                    array.from_numpy(kinds)
                elif name == "loads":
                    array.from_numpy(refs["loads"])
                else:
                    array.fill(-1 if name == "history" else 0)
                state[name] = array
            begin = perf_counter_ns()
            if mode in unobserved:
                run = owner.prepare_execution(entry, state)
            else:
                run = owner.prepare_observed_graph(entry, state, capacity=3)
            cases[mode] = scope.enter_context(run), state, []
            reports[mode] = dict(prepare_ms=(perf_counter_ns() - begin) / 1e6, info=run.info)
        rng = random.Random(0)
        for i in range(batches):
            rng.shuffle(modes)
            for mode in modes:
                run, state, samples = cases[mode]
                observed = mode not in unobserved
                begin = perf_counter_ns()
                held = []
                for j in range(i * batch_size, (i + 1) * batch_size):
                    if observed and period and j % period == 0:
                        ticket = run.submit(observations=True)
                        held.append((j, ticket))
                    else:
                        ticket = run.submit()
                returned = perf_counter_ns()
                ticket.wait()
                waited = perf_counter_ns()
                values = []
                for j, ticket in held:
                    display = run.read(ticket)
                    values.append((j, [display[key] for key in keys]))
                    ticket.release()
                end = perf_counter_ns()
                # Measure the normal path before inspecting any result or diagnostics.
                samples.append([(t - begin) / (batch_size * 1000) for t in (returned, waited, end)])
                for j, row in values:
                    np.testing.assert_array_equal(row, [j, *history[kinds[j]]])
        for mode, (run, state, samples) in cases.items():
            report = reports[mode]
            report["cold_us"] = samples[0]
            report["submit_complete_read_us_p50_p95"] = np.percentile(samples[1:], (50, 95), axis=0).tolist()
            report["mean_us"] = float(np.mean(samples, axis=0)[2])
            report["prepare_and_replay_ms"] = report["prepare_ms"] + report["mean_us"] * batches * batch_size / 1000
            report["phases_us"] = [float(np.median(np.asarray(samples)[group, 2])) for group in groups]
            report["last_us"] = float(np.median(np.asarray(samples)[-6:, 2]))
            policy = getattr(run, "_policy", None)
            if policy is not None:
                report["control"] = dict(decisions=policy.decisions, selected=policy.selected, costs_ns=policy.costs,
                                         masked_batches=policy.masked_batches, alternate=run._alternate.info)
            if mode not in unobserved:
                captures = len(range(0, batches * batch_size, period)) if period else 0
                payloads = run.info["payload"]["launches"]
                if policy is not None:
                    payloads += report["control"]["alternate"]["launches"]
                slots = run._pool._slots
                original = sum(slot.call.info["launches"] for slot in slots)
                report["masked_captures"] = sum(
                    slot.alternate.info["launches"] for slot in slots if getattr(slot, "alternate", None) is not None
                )
                assert original + report["masked_captures"] == captures
                assert payloads + captures == batches * batch_size
                assert run.info["snapshots"]["available"] == 3
            if solve:
                for j in range(len(kinds) - 4, len(kinds)):
                    run.submit().wait()
                    np.testing.assert_array_equal(state["x"].to_numpy(), solutions[kinds[j]])
                np.testing.assert_array_equal(state["history"].to_numpy().reshape(-1, 3), history[kinds])
                np.testing.assert_array_equal(state["centers"].to_numpy(), solutions[kinds, size // 2])
                assert state["step"].to_numpy() == len(kinds)
                continue
            for j in range(len(kinds) - 7, len(kinds)):
                run.submit().wait()
                np.testing.assert_array_equal(state["distance"].to_numpy(), distance[kinds[j]])
            actual = state["history"].to_numpy().reshape(-1, 4)
            expected = history[kinds].copy()
            if mode != "reader":
                expected[:, 3] = -1
            np.testing.assert_array_equal(actual, expected)
            assert state["generation"].to_numpy() == len(kinds)
        if baseline is not None:
            # Compare like-numbered batches after first use, including
            # route selection and changes in per-step sampling cost.
            delta = np.asarray(cases["baseline"][2][1:]) - np.asarray(cases[target][2][1:])
            reports[target]["paired_us_saved_p50"] = np.median(delta, axis=0).tolist()
            reports[target]["faster_batches"] = int(np.count_nonzero(delta[:, 2] > 0))
        print(json.dumps(reports))
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("produce", "consume"))
    parser.add_argument("arch", choices=("cuda", "vulkan"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--compare", action="store_true", help="Allow masked trials on eligible observed loops at export")
    parser.add_argument("--block-hand", action="store_true",
                        help="Also export a specialized CUDA block schedule for the solver or frontier")
    parser.add_argument("--side", type=int, default=128, help="Export grid dimension")
    parser.add_argument("--schedule", choices=("mixed", "short", "long", "empty", "full", "overflow", "shift"), default="mixed")
    parser.add_argument("--batches", type=int, default=19)
    parser.add_argument("--period", type=int, choices=(0, 1, 2, 4, 8, 16), default=8)
    parser.add_argument("--baseline", type=Path, help="Interleave a matching exported auto or probe plan")
    parser.add_argument("--only", help="Prepare and replay just one case to isolate first-use costs")
    parser.add_argument("--reverse", action="store_true", help="Prepare the hand control first")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--workload", choices=("frontier", "solve"), default="frontier",
                        help="Select export workload. The solve always includes conditional, auto and hand cases")
    parser.add_argument("--artifact", choices=("cuda-ptx", "cuda-cubin"))
    parser.add_argument("--sm", type=int, help="CUDA compute capability for device code")
    options = parser.parse_args()
    if options.period and options.batch_size > 3 * options.period:
        parser.error("At most three captures can be held until a batch finishes")
    if options.side < 4 or options.batches < 3:
        parser.error("Use a side of at least four and at least three batches")
    if options.block_hand:
        if options.action != "produce" or options.arch != "cuda":
            parser.error("--block-hand requires CUDA export")
        if options.workload == "solve" and options.side not in (64, 128, 256, 512):
            parser.error("Use solve side 64, 128, 256 or 512 for --block-hand")
        if options.workload == "frontier" and not 16 < options.side <= 128:
            parser.error("Use frontier side 17 to 128 for --block-hand")
    if options.action == "produce":
        if options.workload == "solve" and options.side % 2:
            parser.error("Use an even size for the projected solve")
        produce(options.arch, options.path, options.compare, options.side, options.artifact, options.sm,
                options.workload, options.block_hand)
    else:
        consume(options.arch, options.path, options.schedule, options.batches,
                options.period, options.reverse, options.batch_size, options.only, options.baseline)
