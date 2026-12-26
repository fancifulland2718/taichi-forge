"""Replay stable expansion on the standalone Runtime, without the compiler or NumPy."""

import array
import os
import sys

from taichi_forge_runtime.aot import Runtime
from aot_scan_probe import read, reject


def _expand(runtime, module):
    plan = module.execution_plan("expand")
    args = {
        name: runtime.ndarray("i32", n)
        for name, n in (
            ("keys", 7),
            ("item_groups", 5),
            ("order", 7),
            ("requests", 7),
            ("counts", 7),
            ("offsets", 8),
            ("status", 1),
            ("sources", 13),
            ("ordinals", 13),
            ("points", 7),
            ("record_groups", 5),
            ("ids", 13),
            ("tags", 13),
            ("prefix", 13),
            ("sums", 4),
            ("scan_status", 1),
            ("source", 2),
            ("items", 2),
            ("records", 2),
            ("size", 1),
        )
    }
    points = [101, 305, 208, 502, 409, 703, 812]
    args["points"].write(array.array("i", points))
    reject(lambda: plan.prepare(module, dict(args, sources=args["ordinals"])))
    reject(lambda: plan.prepare(module, dict(args, records=args["items"])))
    reject(lambda: plan.prepare(module, dict(args, ordinals=runtime.ndarray("i32", 12))))
    reject(lambda: plan.prepare(module, dict(args, counts=runtime.ndarray("u32", 7))))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "expand", call.info["execution_kind"])
        for n, first, error in (
            (7, 2, 0),
            (7, 3, 0),
            (7, 4, 3),
            (4, 2, 0),
            (0, 2, 0),
            (7, 0, 0),
            (7, -1, 2),
            (7, 2**31 - 1, 3),
            (9, 2, 1),
            (7, 2, 0),
        ):
            requests = [first, 1, 3, 4, 2, 9, 9]
            args["size"].write(array.array("i", [n]))
            args["requests"].write(array.array("i", requests))
            with call.submit() as ticket:
                ticket.wait()

            order = [1, 4, 0, 2, 3] if n >= 7 else [3, 0, 2] if n == 4 else []
            groups = [0, 2, 4, 5, 5] if n >= 7 else [0, 0, 0, 1, 3] if n == 4 else [0] * 5
            assert read(args["source"]) == [min(n, 7), int(n > 7)]
            assert read(args["items"]) == [len(order), int(n > 7)]
            assert read(args["order"])[: len(order)] == order
            assert read(args["item_groups"]) == groups
            assert read(args["counts"])[: len(order)] == [requests[i] for i in order]
            assert read(args["status"]) == [error]
            offsets = [0]
            sources, ordinals, ids, tags = [], [], [], []
            for pos, i in enumerate(order):
                if not error:
                    for j in range(requests[i]):
                        sources.append(pos)
                        ordinals.append(j)
                        ids.append(points[i])
                        tags.append(points[i] * 10 + j)
                offsets.append(len(ids))
            boundaries = [offsets[g] for g in groups]
            assert read(args["records"]) == [len(ids), int(error != 0)]
            assert read(args["offsets"]) == offsets + [len(ids)] * (8 - len(offsets))
            assert read(args["record_groups"]) == boundaries
            for name, expected in (("sources", sources), ("ordinals", ordinals), ("ids", ids), ("tags", tags)):
                assert read(args[name]) == expected + [-1] * (13 - len(ids))

            sums = []
            prefix = []
            for lo, hi in zip(boundaries, boundaries[1:]):
                sums.append(sum(ids[lo:hi]))
                prefix.extend(sum(ids[lo:i]) for i in range(lo, hi))
            assert read(args["scan_status"]) == [int(error != 0)]
            assert read(args["prefix"]) == prefix + [0] * (13 - len(ids))
            assert read(args["sums"]) == sums
            print("READ", n, first, error, offsets, boundaries, sums)


def _direct(runtime, module):
    plan = module.execution_plan("ranges")
    args = {
        name: runtime.ndarray("i32", n)
        for name, n in (
            ("counts", 3),
            ("offsets", 4),
            ("input_state", 2),
            ("output_state", 2),
            ("status", 1),
        )
    }
    reject(lambda: plan.prepare(module, dict(args, output_state=args["input_state"])))
    reject(lambda: plan.prepare(module, dict(args, offsets=runtime.ndarray("i32", 3))))
    with plan.prepare(module, args) as call:
        for state, value, error in (
            ([3, 0], 1, 0),
            ([3, 0], 2, 3),
            ([3, 0], 2**31 - 1, 3),
            ([3, 0], -1, 2),
            ([4, 0], 1, 1),
            ([-1, 0], 1, 1),
            ([1, 1], 1, 1),
            ([1, 0], -1, 0),
            ([3, 0], 1, 0),
        ):
            args["input_state"].write(array.array("i", state))
            args["counts"].write(array.array("i", [1, value, 0]))
            call()
            assert read(args["input_state"]) == state
            assert read(args["counts"]) == [1, value, 0]
            assert read(args["status"]) == [error]
            expected = [0] * 4 if error else [0, 1, 1, 1] if state[0] == 1 else [0, 1, 2, 2]
            assert read(args["offsets"]) == expected
            assert read(args["output_state"]) == [expected[-1], int(error != 0)]


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _expand(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _direct(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
