"""Read an old completed MPM result while a later series is still running.

Use graph_observed_aot_bench.py produce first. This process only needs the
runtime and the deployment directory. One sample followed by a batch of
steps is a window. --independent uses a second particle state for the tail.
--expose takes the public array references before submitting later work.
--defer makes read() the first wait for the sampled step. Compare both the
time until the reader returns and the whole window including final completion.
The cold row contains read, remaining wait and amortized step microseconds,
then two flags indicating unfinished work before and after the read.
"""

import argparse
from contextlib import ExitStack
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from taichi_forge_runtime.aot import Runtime


def measure(arch, path, windows, length, expose, independent, defer):
    with ExitStack() as scope:
        seed = scope.enter_context(np.load(path / "seed.npz"))
        trace = scope.enter_context(np.load(path / "jit.npz"))["trace"]
        steps = windows * (length + 1)
        if windows < 2 or length < 1 or steps > len(trace) or not np.isfinite(trace[:steps]).all():
            raise ValueError("Use a reference trace covering every step")
        runtime = scope.enter_context(Runtime(arch))
        module = scope.enter_context(runtime.load_module(str(path / "module")))

        def make_state():
            state = {}
            for name in module.execution_plan("trace").argument_names:
                value = seed[name]
                rank = {"x": 1, "v": 1, "C": 1, "velocity": 2}.get(name, value.ndim)
                array = runtime.ndarray("i32" if name == "step" else "f32", value.shape[:rank],
                                        element_shape=value.shape[rank:])
                array.from_numpy(value)
                state[name] = array
            return state

        state = make_state()
        other = make_state() if independent else None
        start = perf_counter_ns()
        run = scope.enter_context(module.prepare_observed_graph("trace", state, capacity=2))
        prepare = (perf_counter_ns() - start) / 1000
        follow = scope.enter_context(module.prepare_execution("trace", other)) if independent else run
        if independent:
            follow.initialize()
        rows = []
        for i in range(windows):
            begin = perf_counter_ns()
            held = run.submit(observations=True)
            if not defer:
                held.wait()
            if expose:
                assert held.arrays
            for _ in range(length):
                tail = follow.submit()
            before = tail.done()
            read = perf_counter_ns()
            old = run.read(held)
            returned = perf_counter_ns()
            after = tail.done()
            held.release()
            tail.wait()
            end = perf_counter_ns()
            step = i + 1 if independent else i * (length + 1) + 1
            assert old["probe.step"] == step
            np.testing.assert_allclose(old["probe.total"], 0.0625, rtol=2e-4)
            np.testing.assert_allclose(old["probe.vertical"], trace[step - 1], rtol=2e-4, atol=1e-5)
            rows.append([(returned - read) / 1000, (end - returned) / 1000, (end - begin) / 1000 / (length + 1),
                         int(not before), int(not after)])
        errors = []
        checks = [(state, windows), (other, windows * length)] if independent else [(state, steps)]
        for arrays, count in checks:
            actual = arrays["trace"].to_numpy()[:count]
            np.testing.assert_allclose(actual, trace[:count], rtol=2e-4, atol=1e-5)
            errors.append(float(np.max(np.abs(actual - trace[:count]))))
            assert arrays["step"].to_numpy() == count
            assert not arrays["mass"].to_numpy().any() and not arrays["velocity"].to_numpy().any()
        assert "taichi_forge" not in sys.modules
        print(json.dumps(dict(
            arch=arch, exposed=expose, independent=independent, deferred=defer,
            prepare_us=prepare, slots=run.info["snapshots"],
            cold=rows[0], windows=windows - 1, tail=length,
            read_wait_step_us_p50_p95=np.percentile(np.asarray(rows[1:])[:, :3], [50, 95], axis=0).tolist(),
            pending_before_after=np.sum(np.asarray(rows[1:])[:, 3:], axis=0).tolist(),
            max_error=max(errors),
        )))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cuda", "vulkan"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--windows", type=int, default=11)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--expose", action="store_true")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--defer", action="store_true")
    args = parser.parse_args()
    measure(args.arch, args.path, args.windows, args.length, args.expose, args.independent, args.defer)
