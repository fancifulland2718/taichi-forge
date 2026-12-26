"""Standalone Runtime replay with no producer DSL or device offset binding."""

import array
import json
import math
import os
import sys

from taichi_forge_runtime.aot import Runtime
from aot_scan_probe import read, reject


def _points(runtime, module, op):
    plan = module.execution_plan(op)
    doc = json.loads(plan.to_json())
    (offsets,) = [resource for resource in doc["resources"] if "initial_data" in resource]
    assert offsets["shape"] == [4] and offsets["dtype"] == "i32"
    arrays = {
        name: runtime.ndarray(dtype, count)
        for name, dtype, count in (
            ("heights", "f32", 6),
            ("values", "f32", 6),
            ("points", "i32", 6),
            ("ids", "i32", 4),
            ("whole", "f32", 1),
            ("origin", "i32", 1),
            ("segments", "f32", 3),
            ("origins", "i32", 3),
        )
    }
    points = [101, 305, 208, 502, 409, 703]
    arrays["points"].write(array.array("i", points))
    reject(lambda: plan.prepare(module, dict(arrays, origins=runtime.ndarray("i32", 2))))
    nan = float("nan")
    with plan.prepare(module, arrays) as call:
        print("EXECUTION", op, call.info["execution_kind"])
        for data, low, high in (
            ([14, 11, 11, 17, 8, 15], [4, 1, -1, 4], [3, 0, -1, 3]),
            ([14, 16, 11, nan, nan, nan], [2, 2, -1, -1], [1, 1, -1, -1]),
            ([nan] * 6, [-1] * 4, [-1] * 4),
        ):
            arrays["heights"].write(array.array("f", data))
            with call.submit() as ticket:
                ticket.wait()
            expected = low if op == "min" else high
            indices = read(arrays["origin"]) + read(arrays["origins"])
            values = read(arrays["whole"]) + read(arrays["segments"])
            ids = read(arrays["ids"])
            assert indices == expected, indices
            assert ids == [points[i] if i >= 0 else -1 for i in expected], ids
            for i, value in zip(expected, values, strict=True):
                assert value == data[i] - 10 if i >= 0 else math.isnan(value), values
            print("READ", op, values, indices, ids)


def _striped(runtime, module):
    plan = module.execution_plan("striped")
    arrays = {name: runtime.ndarray("i32", n) for name, n in (("v", 98), ("r", 1), ("i", 1))}
    arrays.update(data=runtime.ndarray("i32", 98), spans=runtime.ndarray("i32", 3), origins=runtime.ndarray("i32", 3))
    reject(lambda: plan.prepare(module, dict(arrays, origins=arrays["spans"])))
    reject(lambda: plan.prepare(module, dict(arrays, i=arrays["r"])))
    reject(lambda: plan.prepare(module, dict(arrays, i=arrays["v"])))
    reject(lambda: plan.prepare(module, dict(arrays, v=runtime.ndarray("i32", 96))))
    with plan.prepare(module, arrays) as call:
        for winner in (3, 96):
            data = [7] * 97 + [-100]
            data[winner] = -9
            if winner == 3:
                data[4] = -9
            arrays["v"].write(array.array("i", data))
            data[:3] = [2**31 - 1] * 3
            arrays["data"].write(array.array("i", data))
            call()
            assert read(arrays["i"]) == [winner] and read(arrays["r"]) == [-9]
            assert read(arrays["spans"]) == [2**31 - 1, 2**31 - 1, -9]
            assert read(arrays["origins"]) == [0, -1, winner]


def main(arch, archive, striped=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            for op in ("min", "max"):
                _points(runtime, module, op)
        if striped:
            with runtime.load_module(striped) as module:
                _striped(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
