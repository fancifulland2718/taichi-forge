"""Replay step_parameters archives with the Runtime wheel and standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import Runtime, Scalar


def read(buffer):
    return array("f", buffer.read()).tolist()


def submit(call, values):
    with call.submit(values=values) as ticket:
        values.clear()  # Accepted submissions own their snapshot.
        ticket.wait()


def batch(runtime, path):
    with runtime.load_module(path) as module:
        plan = module.execution_plan("batch")
        x, y = (runtime.ndarray("f32", 72) for _ in range(2))
        x.write(array("f", range(1, 145, 2)))
        state = runtime.ndarray("f32", 5)
        state.write(array("f", [0] * 5))
        args = dict(n=0, gain=Scalar("f32", 0), bias=0.25, x=x, y=y, state=state)
        with plan.prepare(module, args, mutable_parameters=("n", "gain")) as call:
            call.initialize()
            totals = []
            frames = ((33, 0.5), (0, -0.25), (70, -0.25), (1, 2.0), (33, 0.5))
            for launch, (raw, gain) in enumerate(frames, 1):
                if launch == 4:
                    before = state.read(), y.read()
                    for bad in (dict(n=1, gain=True), dict(n=1, gain="1"), dict(n=1, gain=1e100),
                                dict(n=1), dict(n=1, gain=0.5, bias=1), dict(n=1 << 31, gain=0.5)):
                        try:
                            call.submit(values=bad)
                        except (TypeError, ValueError, OverflowError):
                            continue
                        raise AssertionError(bad)
                    assert call.info["launches"] == 3 and (state.read(), y.read()) == before
                submit(call, dict(gain=gain, n=raw))
                n = min(max(raw, 0), 65)
                assert read(y) == [gain * (2 * i + 1) + 0.25 if i < n else -777.0 for i in range(72)]
                result = read(state)
                assert result == [gain * n * n + 0.25 * n, gain, 0.25, n, launch], result
                totals.append(result[0])
            assert call.info["launches"] == 5
            print(runtime.arch, "batch", totals, call.info)
        for item in (x, y, state):
            item.close()


def doubles(runtime, path):
    with runtime.load_module(path) as module:
        plan = module.execution_plan("double")
        out, other = (runtime.ndarray("f32", 3) for _ in range(2))
        args = dict(weight=Scalar("f64", 0), marker=12345, gain=0.5, out=out)
        with plan.prepare(module, args, mutable_parameters=("weight", "gain")) as call, plan.prepare(
            module, dict(args, out=other), mutable_parameters=("weight",)
        ) as peer:
            call.initialize()
            peer.initialize()
            values = dict(gain=0.5, weight=1.0 + 2**-30)
            with call.submit(values=values) as first:
                values["weight"] = -2.0
                with peer.submit(values=dict(weight=values["weight"])) as second:
                    second.wait()
                first.wait()
            result = read(out)
            assert result == [2**-30, 12345, 0.5], result
            assert read(other) == [-3.0, 12345, 0.5]
            for gain in (-0.0, float("inf"), float("nan")):
                submit(call, dict(gain=gain, weight=1.0 - 2**-30))
                residual, marker, actual = read(out)
                assert residual == -(2**-30) and marker == 12345
                if math.isnan(gain):
                    assert math.isnan(actual)
                else:
                    assert actual == gain and math.copysign(1.0, actual) == math.copysign(1.0, gain)
            assert read(other) == [-3.0, 12345, 0.5]
            print(runtime.arch, "double residual", result, call.info)
        out.close()
        other.close()


def main(arch, batch_path, double_path=None):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        modes = runtime.execution_control_capabilities()
        print(arch, sorted(modes))
        assert "ordinary_parameters_f32" in modes
        batch(runtime, batch_path)
        if double_path:
            if "ordinary_parameters_f64" not in modes:
                raise RuntimeError("This runtime does not advertise ordinary f64 parameters")
            doubles(runtime, double_path)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
