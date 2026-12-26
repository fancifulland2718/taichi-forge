"""Check gathered IDs, weights and device consumers without the frontend."""

from array import array
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime

POINTS = [101, 305, 208, 502, 409, 703, 812]
WEIGHTS = [1.5, 3.25, 1.5, -2, 4, 99, 88]


def read(buffer, code="i"):
    return array(code, buffer.read()).tolist()


def check_frame(raw, data):
    error = int(raw == 9)
    order = {7: [1, 4, 0, 2, 3], 4: [3, 0, 2], 0: [], 9: [1, 4, 0, 2, 3]}[raw]
    assert data["order"][:len(order)] == order and data["selected"] == [len(order), error]
    live = [] if error else order
    assert data["packed"] == [len(live), error]
    assert data["status"] == data["sum_status"] == data["max_status"] == [error]
    assert data["packed_ids"] == [POINTS[i] for i in live] + [0] * (7 - len(live))
    assert data["values"] == [WEIGHTS[i] for i in live] + [0] * (7 - len(live))
    if raw == 7:
        assert data["sums"] == [7.25, 3, -2, 0] and data["slots"] == [1, 2, 4, -1]
        assert data["winners"] == [409, 101, 502, -1]
    elif raw == 4:
        assert data["sums"] == [0, 0, -2, 3] and data["slots"] == [-1, -1, 0, 1]
        assert data["winners"] == [-1, -1, 502, 101]
    else:
        assert data["sums"] == [0] * 4 and data["slots"] == data["winners"] == [-1] * 4


def reject(operation):
    try:
        operation()
    except (AotError, RuntimeError, ValueError, TypeError):
        return
    raise AssertionError("Invalid binding was accepted")


def bindings(runtime):
    args = {key: runtime.ndarray("i32", n) for key, n in (
        ("source", 2), ("selected", 2), ("packed", 2), ("size", 1), ("keys", 7),
        ("offsets", 5), ("order", 7), ("points", 7), ("packed_ids", 7), ("slots", 4),
        ("winners", 4), ("status", 1), ("sum_status", 1), ("max_status", 1),
    )}
    args.update({key: runtime.ndarray("f32", n) for key, n in (
        ("weights", 7), ("values", 7), ("sums", 4), ("peaks", 4),
    )})
    args["points"].write(array("i", POINTS))
    args["weights"].write(array("f", WEIGHTS))
    return args


def results(args):
    return {key: read(args[key], "f" if key in ("values", "sums") else "i") for key in (
        "packed", "selected", "order", "status", "packed_ids", "values", "slots", "winners",
        "sums", "sum_status", "max_status",
    )}


def buckets(runtime, module):
    plan = module.execution_plan("gather")
    args, other = bindings(runtime), bindings(runtime)
    args["packed_ids"].write(array("i", [42] * 7))
    for bad in (
        dict(points=args["packed_ids"]), dict(order=args["packed_ids"]), dict(weights=args["values"]),
        dict(packed=args["source"]), dict(selected=args["packed"]), dict(values=runtime.ndarray("f32", 6)),
        dict(order=runtime.ndarray("i32", 6)), dict(points=runtime.ndarray("f32", 7)),
        dict(status=runtime.ndarray("i32", 2)),
    ):
        reject(lambda: plan.prepare(module, dict(args, **bad)))
    assert read(args["packed_ids"]) == [42] * 7
    other["size"].write(array("i", [7]))
    with plan.prepare(module, args) as call, plan.prepare(module, other) as peer:
        for raw in (7, 4, 0, 9, 4):
            args["size"].write(array("i", [raw]))
            with call.submit() as ticket:
                if raw == 9:
                    with peer.submit() as second:
                        second.wait()
                ticket.wait()
            data = results(args)
            check_frame(raw, data)
            print(raw, data["packed_ids"], data["sums"], data["winners"], data["packed"])
        assert call.info["launches"] == 5
        print(runtime.arch, "gather", call.info)
        check_frame(7, results(other))
        args["weights"].close()
        reject(call.submit)
        peer()
        check_frame(7, results(other))


def direct(runtime, module):
    args = {key: runtime.ndarray("i32", n) for key, n in (
        ("ids", 7), ("indices", 4), ("order", 4), ("status", 1), ("n", 2), ("m", 2), ("r", 2),
    )}
    args.update(weights=runtime.ndarray("f32", 7), values=runtime.ndarray("f32", 4))
    args["ids"].write(array("i", POINTS))
    args["weights"].write(array("f", WEIGHTS))
    with module.prepare_execution("direct", args) as call:
        table = [3, 0, 3, 4]
        for n, m, indices, error in (
            ([4, 0], [3, 0], table, 0), ([4, 0], [4, 0], table, 2),
            ([4, 0], [3, 0], [3, 0, -1, 4], 2), ([0, 0], [0, 0], table, 0),
            ([4, 1], [0, 0], table, 1), ([4, 0], [3, 1], table, 1),
            ([8, 0], [3, 0], table, 1), ([4, 0], [5, 0], table, 1),
            ([2, 0], [4, 0], [1, 1, 0, 1], 0), ([4, 0], [3, 0], table, 0),
        ):
            for key, value in (("n", n), ("m", m), ("indices", indices)):
                args[key].write(array("i", value))
            inputs = ("n", "m", "indices", "ids", "weights")
            original = [args[k].read() for k in inputs]
            call()
            assert original == [args[k].read() for k in inputs]
            active = [] if error else indices[:m[0]]
            assert read(args["status"]) == [error] and read(args["r"]) == [len(active), int(bool(error))]
            assert read(args["order"]) == [POINTS[i] for i in active] + [0] * (4 - len(active))
            assert read(args["values"], "f") == [WEIGHTS[i] for i in active] + [0] * (4 - len(active))
        print(runtime.arch, "direct", call.info)


def wide(runtime, module):
    args = {key: runtime.ndarray("i32", n) for key, n in (
        ("indices", 4), ("status", 1), ("n", 2), ("m", 2), ("r", 2),
    )}
    args.update(ids=runtime.ndarray("u64", 7), order=runtime.ndarray("u64", 4),
                weights=runtime.ndarray("f64", 7), values=runtime.ndarray("f64", 4))
    args["n"].write(array("i", [2, 0]))
    args["m"].write(array("i", [3, 0]))
    args["indices"].write(array("i", [1, 0, 1, -1]))
    high, precise = 2**64 - 1, 1 + 2**-33
    args["ids"].write(array("Q", [5, high] + [99] * 5))
    args["weights"].write(array("d", [-0.0, precise] + [99] * 5))
    with module.prepare_execution("direct", args) as call:
        call()
        assert read(args["order"], "Q") == [high, 5, high, 0]
        assert args["values"].read() == array("d", [precise, -0.0, precise, 0.0]).tobytes()
        assert read(args["status"]) == [0] and read(args["r"]) == [3, 0]


def main(arch, archive, direct_path=None, wide_path=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            buckets(runtime, module)
        if direct_path:
            with runtime.load_module(direct_path) as module:
                direct(runtime, module)
        if wide_path:
            with runtime.load_module(wide_path) as module:
                wide(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
