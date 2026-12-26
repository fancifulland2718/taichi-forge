"""Consume the device partition and its winning point IDs with Runtime alone."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def check_frame(raw, data):
    valid = raw in (7, 4)
    error = int(raw == 9)
    assert data["sum_status"] == data["max_status"] == [error]
    if raw == 4:
        order, offsets = [3, 0, 2], [0, 0, 0, 1, 3]
    elif raw == 0:
        order, offsets = [], [0] * 5
    else:
        order, offsets = [1, 4, 0, 2, 3], [0, 2, 4, 5, 5]
    assert data["order"][:len(order)] == order and data["offsets"] == offsets
    assert data["target"] == [len(order), error]
    weights = [1.5, 3.25, 1.5, -2, 4, 99, 88]
    points = [101, 305, 208, 502, 409, 703, 812]
    for g, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        row = [weights[i] for i in order[begin:end]] if valid else []
        assert data["sums"][g] == sum(row)
        if row:
            assert data["peaks"][g] == max(row)
            slot = begin + row.index(max(row))
            assert data["slots"][g] == slot and data["ids"][g] == points[order[slot]]
        else:
            assert math.isnan(data["peaks"][g])
            assert data["slots"][g] == data["ids"][g] == -1


def reject(operation):
    try:
        operation()
    except (AotError, RuntimeError, TypeError, ValueError):
        return
    raise AssertionError("Invalid binding was accepted")


def bindings(runtime):
    args = {name: runtime.ndarray("i32", n) for name, n in (
        ("size", 1), ("keys", 7), ("offsets", 5), ("order", 7), ("points", 7), ("slots", 4),
        ("ids", 4), ("source", 2), ("target", 2), ("sum_status", 1), ("max_status", 1),
    )}
    args.update({key: runtime.ndarray("f32", n) for key, n in (
        ("weights", 7), ("values", 7), ("sums", 4), ("peaks", 4)
    )})
    args["weights"].write(array("f", [1.5, 3.25, 1.5, -2, 4, 99, 88]))
    args["points"].write(array("i", [101, 305, 208, 502, 409, 703, 812]))
    args["values"].write(array("f", [999] * 7))
    return args


def result(args):
    keys = ("target", "offsets", "order", "sums", "peaks", "slots", "ids", "sum_status", "max_status")
    return {k: array("f" if k in ("sums", "peaks") else "i", args[k].read()).tolist() for k in keys}


def buckets(runtime, module):
    plan = module.execution_plan("buckets")
    args, other = bindings(runtime), bindings(runtime)
    args["slots"].write(array("i", [42] * 4))
    for bad in (dict(slots=runtime.ndarray("i32", 3)), dict(peaks=runtime.ndarray("i32", 4)),
                dict(target=runtime.ndarray("i32", 1)), dict(offsets=runtime.ndarray("i32", 4))):
        reject(lambda: plan.prepare(module, dict(args, **bad)))
    assert array("i", args["slots"].read()).tolist() == [42] * 4
    other["size"].write(array("i", [7]))
    with plan.prepare(module, args) as call, plan.prepare(module, other) as peer:
        for raw in (7, 4, 0, 9, 4):
            args["size"].write(array("i", [raw]))
            with call.submit() as ticket:
                if raw == 9:
                    with peer.submit() as second:
                        second.wait()
                ticket.wait()
            data = result(args)
            check_frame(raw, data)
            print(raw, data["sums"], data["slots"], data["ids"], data["max_status"])
        assert call.info["launches"] == 5
        print(runtime.arch, "buckets", call.info)
        check_frame(7, result(other))
        args["values"].close()
        reject(call.submit)
        peer()
        check_frame(7, result(other))


def direct(runtime, module):
    plan = module.execution_plan("min")
    args = {k: runtime.ndarray("i32", n) for k, n in (
        ("values", 5), ("offsets", 4), ("state", 2), ("output", 3), ("indices", 3), ("status", 1)
    )}
    reject(lambda: plan.prepare(module, dict(args, output=args["indices"])))
    hi, lo = 2**31 - 1, -(2**31)
    args["values"].write(array("i", [hi, hi, 3, 3, lo]))
    with plan.prepare(module, args) as call:
        full = [0, 2, 2, 4]
        for state, offsets, error in (
            ([4, 0], full, 0), ([4, 0], [0, 2, hi, 4], 2), ([4, 0], [0, 3, 2, 4], 2),
            ([4, 0], [0, -1, 2, 4], 2), ([3, 0], full, 2), ([6, 0], full, 1),
            ([4, 1], full, 1), ([0, 0], [0] * 4, 0), ([4, 0], full, 0),
        ):
            args["state"].write(array("i", state))
            args["offsets"].write(array("i", offsets))
            original = [args[k].read() for k in ("values", "offsets", "state")]
            call()
            assert original == [args[k].read() for k in ("values", "offsets", "state")]
            assert array("i", args["status"].read()).tolist() == [error]
            live = not error and state[0]
            assert array("i", args["indices"].read()).tolist() == ([0, -1, 2] if live else [-1] * 3)
            assert array("i", args["output"].read()).tolist() == ([hi, hi, 3] if live else [hi] * 3)
        print(runtime.arch, "min", call.info)


def double_sum(runtime, module):
    args = dict(values=runtime.ndarray("f64", 3), offsets=runtime.ndarray("i32", 2),
                state=runtime.ndarray("i32", 2), output=runtime.ndarray("f64", 1), status=runtime.ndarray("i32", 1))
    args["values"].write(array("d", [1 + 2**-33, -1, 99]))
    with module.prepare_execution("double", args) as call:
        for n, expected in ((2, 2**-33), (0, 0), (1, 1 + 2**-33)):
            args["state"].write(array("i", [n, 0]))
            args["offsets"].write(array("i", [0, n]))
            call()
            assert array("i", args["status"].read())[0] == 0
            assert array("d", args["output"].read())[0] == expected


def main(arch, archive, direct_path=None, double_path=None):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        with runtime.load_module(archive) as module:
            buckets(runtime, module)
        if direct_path:
            with runtime.load_module(direct_path) as module:
                direct(runtime, module)
        if double_path:
            with runtime.load_module(double_path) as module:
                double_sum(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
