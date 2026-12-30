"""Standalone Runtime check, with no frontend or NumPy dependency."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import Runtime


def inputs():
    return [2.**-26, -2.**-26, 0., 0.125, math.inf, -math.inf, math.nan, -0.125] * 16


def check(values):
    for i, step in enumerate(inputs()):
        exact = (0. if i % 8 == 0 else 1.) + 13 * step
        accepted = math.isfinite(exact) and abs(exact) <= 1.5
        target = exact if accepted else 1.
        value = array("f", [target])[0]
        rest = target - value
        begin = i // 32 * 32
        live = range(begin, min(begin + 32, 77))
        expected = [value, -value, rest, -rest, int(accepted), sum(live), len(live),
                    begin if live else 2.**31, -begin if live else -math.inf]
        actual = values[9 * i:9 * (i + 1)]
        assert actual == expected, (i, actual, expected)


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime, runtime.load_module(path) as module:
        src = runtime.ndarray("f32", (128,))
        dst = runtime.ndarray("f32", (128, 9))
        src.write(array("f", inputs()))
        with module.execution_plan("block").prepare(module, dict(src=src, dst=dst)) as call:
            with call.submit() as ticket:
                ticket.wait()
            values = array("f")
            values.frombytes(dst.read())
            check(values.tolist())
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
