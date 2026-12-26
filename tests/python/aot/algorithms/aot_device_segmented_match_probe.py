"""Exercise history transfer and independent matching without the compiler or NumPy."""

import array
import os
import sys

from taichi_forge_runtime.aot import Runtime

if __package__:
    from .aot_scan_probe import read, reject
else:
    from aot_scan_probe import read, reject


def check_frame(name, data):
    error = {"duplicate": 4, "overflow": 1}.get(name, 0)
    ids = [10, 50, 40, 40, 70]
    groups = [0, 3, 4, 5, 5]
    history = [101, 1, 401, 441, 1]
    if name == "short":
        ids, groups, history = [40, 50, 40, 70], [0, 2, 3, 4, 4], [402, 2, 442, 2]
    elif name == "empty":
        ids, groups, history = [], [0] * 5, []
    elif name == "new":
        ids, groups, history = [-1, 40], [0, 1, 2, 2, 2], [1, 1]
    else:
        assert name in ("full", "duplicate", "overflow")
    assert data["status"] == [error]
    current = [10, 10, 40] if name == "duplicate" else ids
    assert data["current_state"] == [len(current), int(name == "overflow")]
    assert data["current_offsets"] == ([0, 2, 3, 3, 3] if name == "duplicate" else groups)
    assert data["current_ids"] == current + [0] * (6 - len(current))
    # On rejection the saved IDs, boundaries and history still belong to "full".
    assert data["previous_state"] == [len(ids), 0]
    assert data["previous_offsets"] == groups
    assert data["previous_ids"] == ids + [0] * (7 - len(ids))
    assert data["history"] == history + [0] * (7 - len(history))
    forward, reverse, values, exited = [], [], [], []
    if name == "full":
        forward, reverse = [1, -1, 0, 3, -1], [2, 0, -1, 3, -1]
        values, exited = [100, 0, 400, 440, 0], [2, 4]
    elif name == "short":
        forward, reverse = [2, 1, 3, 4], [-1, 1, 0, 2, 3]
        values, exited = [401, 1, 441, 1], [0]
    elif name == "empty":
        exited = [0, 1, 2, 3]
    assert data["current_to_previous"] == forward + [-1] * (6 - len(forward))
    assert data["previous_to_current"] == reverse + [-1] * (7 - len(reverse))
    assert data["inherited"] == values + [0] * (6 - len(values))
    assert data["updated"] == ([0] * 6 if error else history + [0] * (6 - len(history)))
    assert data["exited"] == [int(i in exited) for i in range(7)]


def _history(runtime, module):
    plan = module.execution_plan("history")
    args = {
        key: runtime.ndarray("i32", n)
        for key, n in (
            ("keys", 6),
            ("ids", 6),
            ("order", 6),
            ("current_ids", 6),
            ("current_offsets", 5),
            ("previous_ids", 7),
            ("previous_offsets", 5),
            ("history", 7),
            ("current_to_previous", 6),
            ("previous_to_current", 7),
            ("status", 1),
            ("inherited", 6),
            ("updated", 6),
            ("exited", 7),
            ("source_state", 2),
            ("previous_state", 2),
            ("current_state", 2),
        )
    }
    for key, values in dict(
        previous_ids=[40, 10, 20, 40, 70, 0, 0],
        previous_offsets=[0, 2, 4, 4, 5],
        history=[400, 100, 200, 440, 700, 0, 0],
        previous_state=[5, 0],
    ).items():
        args[key].write(array.array("i", values))
    reject(lambda: plan.prepare(module, dict(args, previous_offsets=args["current_offsets"])))
    reject(lambda: plan.prepare(module, dict(args, current_to_previous=args["current_ids"])))
    reject(lambda: plan.prepare(module, dict(args, previous_state=args["current_state"])))
    reject(lambda: plan.prepare(module, dict(args, previous_to_current=runtime.ndarray("i32", 6))))
    reject(lambda: plan.prepare(module, dict(args, current_ids=runtime.ndarray("u32", 6))))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "history", call.info["execution_kind"])
        for name, n, keys, ids in (
            ("full", 5, [0, 1, 0, 2, 0, -1], [10, 40, 50, 70, 40, 0]),
            ("duplicate", 3, [0, 1, 0, 2, 0, -1], [10, 40, 10, 70, 40, 0]),
            ("overflow", 7, [0, 1, 0, 2, 0, -1], [10, 40, 50, 70, 40, 0]),
            ("short", 4, [0, 2, 0, 1, 0, 0], [40, 70, 50, 40, 99, 99]),
            ("empty", 0, [0] * 6, [77] * 6),
            ("new", 2, [0, 1, 0, 0, 0, 0], [-1, 40, 0, 0, 0, 0]),
        ):
            args["source_state"].write(array.array("i", [min(n, 6), int(n > 6)]))
            args["keys"].write(array.array("i", keys))
            args["ids"].write(array.array("i", ids))
            with call.submit() as ticket:
                ticket.wait()
            data = {k: read(v) for k, v in args.items() if k not in ("keys", "ids", "order")}
            check_frame(name, data)
            print(
                "READ",
                name,
                data["status"],
                data["current_to_previous"],
                data["previous_to_current"],
                data["inherited"],
                data["history"],
            )


def _direct(runtime, module):
    plan = module.execution_plan("match")
    args = {
        key: runtime.ndarray("i32", n)
        for key, n in (
            ("previous_ids", 3),
            ("previous_offsets", 3),
            ("current_ids", 4),
            ("current_offsets", 3),
            ("current_to_previous", 4),
            ("previous_to_current", 3),
            ("status", 1),
            ("previous_state", 2),
            ("current_state", 2),
        )
    }
    reject(lambda: plan.prepare(module, dict(args, previous_to_current=args["previous_ids"])))
    hi, lo = 2**31 - 1, -(2**31)
    p, c = [3, 0], [4, 0]
    x, y = [0, 2, 3], [0, 2, 4]
    valid = (p, x, c, y, 0)
    with plan.prepare(module, args) as call:
        for ps, a, cs, b, error in (
            valid,
            ([4, 0], [0, 2, 4], c, y, 1),
            (p, x, [-1, 0], y, 1),
            ([3, 1], x, c, y, 1),
            (p, x, [4, 1], y, 1),
            (p, [0, hi, 3], c, y, 2),
            (p, x, c, [0, -1, 4], 2),
            (p, [1, 2, 3], c, y, 2),
            (p, x, c, [0, 2, 3], 2),
            (p, [0, 3, 3], c, y, 3),
            (p, x, c, [0, 4, 4], 4),
            valid,
        ):
            inputs = dict(
                previous_state=ps,
                previous_offsets=a,
                current_state=cs,
                current_offsets=b,
                previous_ids=[hi, -1, hi],
                current_ids=[-1, hi, lo, hi],
            )
            for key, data in inputs.items():
                args[key].write(array.array("i", data))
            call()
            for key, data in inputs.items():
                assert read(args[key]) == data
            assert read(args["status"]) == [error]
            assert read(args["current_to_previous"]) == ([-1] * 4 if error else [1, 0, -1, 2])
            assert read(args["previous_to_current"]) == ([-1] * 3 if error else [1, 0, 3])


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _history(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _direct(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
