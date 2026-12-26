"""Consume keyed selections with only the standalone Runtime installed."""

import array
import math
import os
import sys

from taichi_forge_runtime.aot import Runtime
from aot_scan_probe import read, reject


def _points(runtime, module, name):
    plan = module.execution_plan(name)
    arrays = {
        key: runtime.ndarray(dtype, size)
        for key, dtype, size in (
            ("requested", "i32", 1),
            ("points", "i32", 7),
            ("ids", "i32", 4),
            ("keys", "i32", 7),
            ("gaps", "f32", 7),
            ("state", "i32", 2),
            ("output", "f32", 4),
            ("indices", "i32", 4),
        )
    }
    points = [101, 305, 208, 502, 409, 703, 812]
    arrays["points"].write(array.array("i", points))
    reject(lambda: plan.prepare(module, dict(arrays, indices=runtime.ndarray("i32", 3))))
    reject(lambda: plan.prepare(module, dict(arrays, state=runtime.ndarray("i32", 1))))
    full = [1, 0, 3, -1] if name == "max" else [4, 0, 3, -1]
    short = {"fixed_min": [4, -1, -1, 2], "min": [1, -1, -1, 2], "max": [1, -1, -1, 0]}[name]
    with plan.prepare(module, arrays) as call:
        print("EXECUTION", name, call.info["execution_kind"])
        for n, expected in ((7, full), (4, short), (0, [-1] * 4), (9, full)):
            if name == "fixed_min" and n == 0:
                continue
            arrays["requested"].write(array.array("i", [n]))
            with call.submit() as ticket:
                ticket.wait()
            indices, values, ids, state = (read(arrays[key]) for key in ("indices", "output", "ids", "state"))
            assert indices == expected, indices
            assert ids == [points[i] if i >= 0 else -1 for i in expected], ids
            assert state == [min(n, 7), int(n > 7)], state
            data = [6, 4, 1, math.nan, -2, -99, -88] if n == 4 else [1, 4, 1, 7, -2, -99, -88]
            for i, value in zip(expected, values, strict=True):
                assert value == data[i] if i >= 0 else math.isnan(value), values
            print("READ", name, values, indices, ids, state)


def _integer(runtime, module):
    plan = module.execution_plan("integer")
    arrays = {k: runtime.ndarray("i32", 2) for k in ("keys", "values", "output", "indices", "state")}
    for left, right in (
        ("keys", "indices"),
        ("values", "indices"),
        ("indices", "output"),
        ("state", "output"),
        ("keys", "state"),
    ):
        reject(lambda: plan.prepare(module, dict(arrays, **{left: arrays[right]})))
    with plan.prepare(module, arrays) as call:
        arrays["keys"].write(array.array("i", [1, 0]))
        arrays["values"].write(array.array("i", [2**31 - 1, -9]))
        for n in (1, 0, 2):
            arrays["state"].write(array.array("i", [n, 1]))
            call()
            assert read(arrays["output"]) == [-9 if n == 2 else 2**31 - 1, 2**31 - 1]
            assert read(arrays["indices"]) == [1 if n == 2 else -1, 0 if n else -1]
            assert read(arrays["state"]) == [n, 1]


def main(arch, archive, integer=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            for name in ("fixed_min", "min", "max"):
                _points(runtime, module, name)
        if integer:
            with runtime.load_module(integer) as module:
                _integer(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
