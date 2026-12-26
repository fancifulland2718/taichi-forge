"""Replay stable segment selection and consume original tags without the compiler."""

import array
from math import nan
import os
import sys

from taichi_forge_runtime.aot import Runtime

if __package__:
    from .aot_scan_probe import read, reject
else:
    from aot_scan_probe import read, reject


def check_frame(name, data, largest):
    error = {"too_many": 3, "upstream": 1}.get(name, 0)
    assert data["selection_status"] == [error]
    assert data["scan_status"] == [int(error != 0)]
    assert data["status"] == [3 if name == "upstream" else 0]
    if name == "short":
        assert data["records"] == [9, 0] and data["record_groups"] == [0, 0, 0, 4, 9]
    elif name in ("empty", "upstream"):
        assert data["records"] == [0, int(name == "upstream")] and data["record_groups"] == [0] * 5
    else:
        assert data["records"] == [13, 0] and data["record_groups"] == [0, 3, 9, 13, 13]
    if name in ("full", "recovered"):
        indices = [0, 1, 3, 8] if largest else [1, 2, 6, 4]
        groups = [0, 2, 4, 4, 4]
        tags = [3050, 4090, 1010, 2082] if largest else [4090, 4091, 2080, 1011]
    elif name == "changed":
        indices = [1, 4, 3, 9] if largest else [1, 3, 4, 9]
        groups = [0, 1, 3, 4, 4]
        tags = [4090, 1011, 1010, 5020] if largest else [4090, 1010, 1011, 5020]
    elif name == "short":
        indices = [3, 0, 8, 4] if largest else [1, 2, 6, 4]
        groups = [0, 0, 0, 2, 4]
        tags = [5023, 5020, 2082, 1010] if largest else [5021, 5022, 2080, 1010]
    else:
        assert name in ("empty", "too_many", "upstream")
        indices, groups, tags = [-1] * 4, [0] * 5, [-1] * 4
    assert data["selected"] == [groups[-1], int(error != 0)]
    assert data["indices"] == indices
    assert data["selected_groups"] == groups
    assert data["selected_tags"] == tags
    assert data["sums"] == [sum(tags[a:b]) for a, b in zip(groups, groups[1:])]
    prefix = [0] * 4
    for a, b in zip(groups, groups[1:]):
        for i in range(a, b):
            prefix[i] = sum(tags[a:i])
    assert data["prefix"] == prefix


def _chain(runtime, module, largest):
    plan = module.execution_plan("select_records")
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
            ("source", 2),
            ("items", 2),
            ("records", 2),
            ("size", 1),
            ("indices", 4),
            ("selected_groups", 5),
            ("selected", 2),
            ("selection_status", 1),
            ("selected_tags", 4),
            ("prefix", 4),
            ("sums", 4),
            ("scan_status", 1),
        )
    }
    args["scores"] = runtime.ndarray("f32", 13)
    args["points"].write(array.array("i", [101, 305, 208, 502, 409, 703, 812]))
    reject(lambda: plan.prepare(module, dict(args, selected_groups=args["record_groups"])))
    reject(lambda: plan.prepare(module, dict(args, selected=args["records"])))
    reject(lambda: plan.prepare(module, dict(args, indices=runtime.ndarray("i32", 3))))
    reject(lambda: plan.prepare(module, dict(args, scores=runtime.ndarray("i32", 13))))
    base = [3, 1, 1, 5, 2, 2, 1, nan, 4, nan, nan, nan, nan]
    changed = [nan, 2, nan, -0.0, 0.0, nan, nan, nan, nan, float("inf"), nan, nan, nan]
    with plan.prepare(module, args) as call:
        print("EXECUTION", "largest" if largest else "smallest", call.info["execution_kind"])
        for name, n, first, scores in (
            ("full", 7, 3, base),
            ("changed", 7, 3, changed),
            ("short", 4, 2, base),
            ("empty", 0, 3, base),
            ("too_many", 7, 3, base[:-1] + [7]),
            ("upstream", 7, 4, base),
            ("recovered", 7, 3, base),
        ):
            args["size"].write(array.array("i", [n]))
            args["requests"].write(array.array("i", [first, 1, 3, 4, 2, 9, 9]))
            raw = array.array("f", scores)
            args["scores"].write(raw)
            with call.submit() as ticket:
                ticket.wait()
            assert args["scores"].read() == raw.tobytes()
            data = {
                key: read(args[key])
                for key in (
                    "records",
                    "record_groups",
                    "status",
                    "indices",
                    "selected_groups",
                    "selected",
                    "selection_status",
                    "selected_tags",
                    "prefix",
                    "sums",
                    "scan_status",
                )
            }
            check_frame(name, data, largest)
            print(
                "READ",
                name,
                data["selection_status"],
                data["indices"],
                data["selected_groups"],
                data["selected_tags"],
                data["sums"],
            )


def _direct(runtime, module, dtype):
    plan = module.execution_plan("topk_" + dtype)
    args = {
        name: runtime.ndarray("i32", n)
        for name, n in (
            ("offsets", 3),
            ("indices", 4),
            ("output_offsets", 3),
            ("input_state", 2),
            ("output_state", 2),
            ("status", 1),
        )
    }
    args["scores"] = runtime.ndarray(dtype, 6)
    high = 2**31 - 1 if dtype == "i32" else 2**32 - 1
    low = -(2**31) if dtype == "i32" else 0
    values = [low, high, 1, high, low, high]
    args["scores"].write(array.array("i" if dtype == "i32" else "I", values))
    reject(lambda: plan.prepare(module, dict(args, output_offsets=args["offsets"])))
    with plan.prepare(module, args) as call:
        for state, ends, error in (
            ([5, 0], [0, 4, 5], 0),
            ([6, 0], [0, 4, 6], 3),
            ([7, 0], [0, 4, 7], 1),
            ([5, 1], [0, 4, 5], 1),
            ([-1, 0], [0, 4, 5], 1),
            ([5, 0], [0, -1, 5], 2),
            ([5, 0], [0, 2**31 - 1, 5], 2),
            ([5, 0], [0, 4, 4], 2),
            ([5, 0], [1, 4, 5], 2),
            ([2, 0], [0, 0, 2], 0),
            ([5, 0], [0, 4, 5], 0),
        ):
            args["input_state"].write(array.array("i", state))
            args["offsets"].write(array.array("i", ends))
            call()
            assert read(args["input_state"]) == state
            assert read(args["offsets"]) == ends
            assert read(args["scores"]) == values
            assert read(args["status"]) == [error]
            winners = [] if error else [1, 0] if state[0] == 2 else [1, 3, 2, 4]
            assert read(args["indices"]) == winners + [-1] * (4 - len(winners))
            assert read(args["output_offsets"]) == ([0] * 3 if error else [0, 0, 2] if state[0] == 2 else [0, 3, 4])
            assert read(args["output_state"]) == [len(winners), int(error != 0)]


def main(arch, archive, largest_archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        for largest, path in ((False, archive), (True, largest_archive)):
            with runtime.load_module(path) as module:
                _chain(runtime, module, largest)
        if direct:
            with runtime.load_module(direct) as module:
                for dtype in ("i32", "u32"):
                    _direct(runtime, module, dtype)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
