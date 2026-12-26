"""Consume mutable segmented scans without the compiler or NumPy."""

import array
import os
import sys

from taichi_forge_runtime.aot import Runtime
from aot_scan_probe import read, reject


def _allocate(runtime, module):
    plan = module.execution_plan("allocate")
    args = {
        name: runtime.ndarray("i32", n)
        for name, n in (
            ("keys", 7),
            ("offsets", 5),
            ("order", 7),
            ("requests", 7),
            ("counts", 7),
            ("starts", 7),
            ("totals", 4),
            ("status", 1),
            ("points", 7),
            ("records", 20),
            ("sums", 4),
            ("source", 2),
            ("target", 2),
            ("size", 1),
        )
    }
    args["points"].write(array.array("i", [101, 305, 208, 502, 409, 703, 812]))
    reject(lambda: plan.prepare(module, dict(args, starts=args["counts"])))
    reject(lambda: plan.prepare(module, dict(args, totals=runtime.ndarray("i32", 3))))
    reject(lambda: plan.prepare(module, dict(args, offsets=runtime.ndarray("i32", 4))))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "allocate", call.info["execution_kind"])
        for n, first, error in (
            (7, 2, 0),
            (4, 2, 0),
            (0, 2, 0),
            (7, 3, 4),
            (7, -1, 4),
            (7, 2**31 - 1, 4),
            (9, 2, 1),
            (7, 2, 0),
        ):
            args["size"].write(array.array("i", [n]))
            args["requests"].write(array.array("i", [first, 1, 3, 4, 2, 9, 9]))
            with call.submit() as ticket:
                ticket.wait()
            order = [1, 4, 0, 2, 3] if n >= 7 else [3, 0, 2] if n == 4 else []
            state = read(args["target"])
            assert read(args["source"]) == [min(n, 7), int(n > 7)]
            assert state == [len(order), int(n > 7)]
            assert read(args["order"])[: len(order)] == order
            rows = [[], [], [], []]
            starts = []
            if not error and n == 7:
                starts = [0, 1, 0, 2, 0]
                rows = [[305, 409, 409], [101, 101, 208, 208, 208], [502] * 4, []]
            elif n == 4:
                starts = [0, 0, 2]
                rows = [[], [], [502] * 4, [101, 101, 208, 208, 208]]
            assert read(args["status"]) == [error]
            assert read(args["starts"]) == starts + [0] * (7 - len(starts))
            assert read(args["totals"]) == list(map(len, rows))
            assert read(args["records"]) == [v for row in rows for v in row + [-1] * (5 - len(row))]
            assert read(args["sums"]) == list(map(sum, rows))
            print("READ", state, error, read(args["starts"]), read(args["totals"]), read(args["sums"]))


def _direct(runtime, module):
    plan = module.execution_plan("inclusive")
    args = {name: runtime.ndarray("u32", n) for name, n in (("values", 4), ("output", 4), ("totals", 3))}
    args.update(offsets=runtime.ndarray("i32", 4), status=runtime.ndarray("i32", 1), state=runtime.ndarray("i32", 2))
    reject(lambda: plan.prepare(module, dict(args, output=args["values"])))
    with plan.prepare(module, args) as call:
        full = [0, 2, 2, 4]
        high = 2**32 - 1
        for offsets, state, value, error in (
            (full, [4, 0], 1, 0),
            ([1, 2, 2, 4], [4, 0], 1, 2),
            ([0, 3, 2, 4], [4, 0], 1, 2),
            ([0, 2, 2, 2**31 - 1], [4, 0], 1, 2),
            (full, [3, 0], 1, 2),
            (full, [5, 0], 1, 1),
            (full, [-1, 0], 1, 1),
            (full, [4, 1], 1, 1),
            (full, [4, 0], high, 3),
            ([0, 0, 0, 2], [2, 0], high - 1, 0),
        ):
            args["values"].write(array.array("I", [value, 1, 9, 3]))
            args["offsets"].write(array.array("i", offsets))
            args["state"].write(array.array("i", state))
            call()
            assert read(args["state"]) == state and read(args["offsets"]) == offsets
            assert read(args["status"]) == [error]
            expected = [0] * 4 if error else [1, 2, 9, 12] if state[0] == 4 else [high - 1, high, 0, 0]
            assert read(args["output"]) == expected
            assert read(args["totals"]) == ([0] * 3 if error else [2, 0, 12] if state[0] == 4 else [0, 0, high])


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _allocate(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _direct(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
