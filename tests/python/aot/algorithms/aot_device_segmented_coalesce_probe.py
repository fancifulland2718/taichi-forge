"""Exercise sparse sums and history updates without the compiler or NumPy."""

import array
import os
import sys

from taichi_forge_runtime.aot import Runtime

if __package__:
    from .aot_scan_probe import read, reject
else:
    from aot_scan_probe import read, reject


def check_frame(name, data):
    error = {"capacity": 3, "overflow": 1, "length": 1, "offsets": 2}.get(name, 0)
    assert data["status"] == [error]
    assert data["match_status"] == [int(error != 0)]
    ids = [40, -1, 10, 40, 7, -1]
    offsets = [0, 3, 3, 5, 6]
    history = [407, 3, 107, 468, 83, 19]
    counts, sums = [2, 1, 1, 2, 1, 1], [7, 3, 7, 28, 13, 19]
    inverse = [0, 1, 0, 2, 3, 4, 3, 5]
    match = [1, -1, 0, 3, 2, -1]
    if name == "recover":
        ids, offsets, history = [10, 40, 40], [0, 2, 2, 3, 3], [109, 415, 475]
        counts, sums, inverse, match = [1, 2, 1], [2, 8, 7], [0, 1, 1, 2], [2, 0, 3]
    elif name == "empty":
        ids, offsets, history = [], [0] * 5, []
        counts, sums, inverse, match = [], [], [], []
    elif name == "restart":
        ids, offsets, history = [40], [0, 1, 1, 1, 1], [2]
        counts, sums, inverse, match = [1], [2], [0], [-1]
    else:
        assert name == "full" or error
    assert data["previous_state"] == [len(ids), 0]
    assert data["previous_ids"] == ids + [0] * (6 - len(ids))
    assert data["previous_offsets"] == offsets
    assert data["history"] == history + [0] * (6 - len(history))

    # Failed frames retain the last complete snapshot but expose no results.
    if error:
        ids, offsets, history = [], [0] * 5, []
        counts, sums, inverse, match = [], [], [], []
        assert data["previous_to_current"] == [-1] * 6
    assert data["output_state"] == [len(ids), int(error != 0)]
    assert data["output_offsets"] == offsets
    for key, expected in (("unique_ids", ids), ("counts", counts), ("sums", sums), ("updated", history)):
        assert data[key] == expected + [0] * (6 - len(expected))
    assert data["current_to_previous"] == match + [-1] * (6 - len(match))
    assert data["inverse"] == inverse + [-1] * (8 - len(inverse))
    assert data["returned"] == [history[i] for i in inverse] + [0] * (8 - len(inverse))


def _inputs():
    ids = [40, -1, 40, 10, 40, 7, 40, -1]
    offsets = [0, 4, 4, 7, 8]
    values = [2, 3, 5, 7, 11, 13, 17, 19]
    return (
        ("full", [8, 0], offsets, ids),
        ("capacity", [8, 0], offsets, ids[:6] + [41, -1]),
        ("overflow", [8, 1], offsets, ids),
        ("length", [-1, 0], offsets, ids),
        ("offsets", [8, 0], [0, 4, 3, 7, 8], ids),
        ("recover", [4, 0], [0, 3, 3, 4, 4], [10, 40, 40, 40] + [0] * 4),
        ("empty", [0, 0], [0] * 5, ids),
        ("restart", [1, 0], [0, 1, 1, 1, 1], ids),
    ), values


def _history(runtime, module):
    plan = module.execution_plan("contributions")
    args = {
        key: runtime.ndarray("i32", n)
        for key, n in (
            ("ids", 8),
            ("offsets", 5),
            ("values", 8),
            ("unique_ids", 6),
            ("output_offsets", 5),
            ("counts", 6),
            ("sums", 6),
            ("inverse", 8),
            ("status", 1),
            ("previous_ids", 6),
            ("previous_offsets", 5),
            ("history", 6),
            ("current_to_previous", 6),
            ("previous_to_current", 6),
            ("match_status", 1),
            ("updated", 6),
            ("returned", 8),
            ("input_state", 2),
            ("output_state", 2),
            ("previous_state", 2),
        )
    }
    frames, values = _inputs()
    for key, items in dict(
        previous_ids=[10, 40, 7, 40, 0, 0],
        previous_offsets=[0, 2, 2, 4, 4],
        history=[100, 400, 70, 440, 0, 0],
        previous_state=[4, 0],
        values=values,
    ).items():
        args[key].write(array.array("i", items))
    reject(lambda: plan.prepare(module, dict(args, offsets=args["output_offsets"])))
    reject(lambda: plan.prepare(module, dict(args, ids=args["inverse"])))
    reject(lambda: plan.prepare(module, dict(args, sums=args["counts"])))
    reject(lambda: plan.prepare(module, dict(args, input_state=args["output_state"])))
    reject(lambda: plan.prepare(module, dict(args, inverse=runtime.ndarray("i32", 6))))
    reject(lambda: plan.prepare(module, dict(args, values=runtime.ndarray("u32", 8))))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "contributions", call.info["execution_kind"])
        for name, state, offsets, ids in frames:
            for key, items in dict(input_state=state, offsets=offsets, ids=ids).items():
                args[key].write(array.array("i", items))
            with call.submit() as ticket:
                ticket.wait()
            data = {k: read(v) for k, v in args.items()}
            check_frame(name, data)
            assert data["ids"] == ids and data["values"] == values
            assert data["input_state"] == state and data["offsets"] == offsets
            print("READ", name, data["status"], data["sums"], data["history"], data["returned"])


def float_cases():
    # A left fold in f32 loses 1 before cancellation. A wider sum would keep it.
    valid = [2**24, 0.75, 1, -0.25, -(2**24), 1.25]
    for values, error in (
        (valid, 0),
        (valid[:-1] + [float("nan")], 4),
        ([float("inf")] + valid[1:], 4),
        ([-float("inf")] + valid[1:], 4),
        ([3e38, 0, 3e38, 0, 0, 0], 4),
        (valid, 0),
    ):
        yield values, error


def check_float(data, error):
    assert data["status"] == [error]
    assert data["output_state"] == ([0, 1] if error else [3, 0])
    assert data["output_offsets"] == ([0, 0, 0] if error else [0, 2, 3])
    assert data["unique_ids"] == ([0] * 3 if error else [-1, 42, -1])
    assert data["counts"] == ([0] * 3 if error else [3, 2, 1])
    assert data["sums"] == ([0] * 3 if error else [0, 0.5, 1.25])
    assert data["inverse"] == ([-1] * 6 if error else [0, 1, 0, 1, 0, 2])


def _direct(runtime, module):
    plan = module.execution_plan("float")
    args = {
        key: runtime.ndarray("i32", n)
        for key, n in (
            ("ids", 6),
            ("offsets", 3),
            ("unique_ids", 3),
            ("output_offsets", 3),
            ("counts", 3),
            ("inverse", 6),
            ("status", 1),
            ("input_state", 2),
            ("output_state", 2),
        )
    }
    args.update(values=runtime.ndarray("f32", 6), sums=runtime.ndarray("f32", 3))
    args["ids"].write(array.array("i", [-1, 42, -1, 42, -1, -1]))
    args["offsets"].write(array.array("i", [0, 5, 6]))
    args["input_state"].write(array.array("i", [6, 0]))
    reject(lambda: plan.prepare(module, dict(args, sums=runtime.ndarray("i32", 3))))
    with plan.prepare(module, args) as call:
        for values, error in float_cases():
            args["values"].write(array.array("f", values))
            call()
            data = {k: read(v) for k, v in args.items()}
            check_float(data, error)
            print("READ", "float", error, data["sums"])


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
