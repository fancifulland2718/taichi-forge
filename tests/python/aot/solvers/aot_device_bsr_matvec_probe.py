"""Recompute block products in an independent process with just the Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


FRAMES = ("base", "bad_column", "changed", "empty", "overflow", "base")
FLOATS = ("blocks", "x", "y", "z", "w", "atw")
INPUTS = ("rows", "cols", "blocks", "x", "w", "request")


def check_frame(frame, data):
    error = {"bad_column": 3, "bad_rows": 2, "overflow": 1, "nan": 4, "product": 4}.get(frame, 0)
    assert data["forward"] == [error] and data["normal"] == [5 if error else 0]
    assert data["adjoint"] == [4 if frame == "bad_w" else error]
    count = data["request"][0]
    assert data["state"] == [min(6, count), int(count > 6)]
    if frame in ("base", "bad_w"):
        y = [5, 7, 0, 0, 5, 8]
        z = [10, 21, 2, 17, -4, 30, 11, 5, -8]
        atw = [4, -3, -3, 0, -5, 2, 7, -1, -3] if frame == "base" else [0]*9
    elif frame == "changed":
        y = [0, 0, 12, -1, 3, 5]
        z = [6, 15, 2, 0, 0, 0, 13, 24, 47]
        atw = [-2, 9, 4, 0, 0, 0, -1, 8, 21]
    else:
        y, z, atw = [0]*6, [0]*9, [0]*9
    assert data["y"] == y and data["z"] == z and data["atw"] == atw, (frame, data)
    if frame in ("base", "changed"):
        lhs = sum(a*b for a, b in zip(y, data["w"], strict=True))
        rhs = sum(a*b for a, b in zip(data["x"], atw, strict=True))
        assert lhs == rhs == (22 if frame == "base" else 55)


def inputs(frame):
    data = dict(
        request=[5], rows=[0, 3, 3, 5], cols=[1, 0, 1, 1, 2, -1],
        blocks=[1, 2, 0, -1, 0, 1, 2, 0, -1, 0, 3, 1, 0, -1, 1, 2, 1, 0,
                1, 0, 2, 0, -2, 1, -1, 1, 0, 2, 0, -1] + [math.nan]*6,
        x=[1, 2, -1, 0, -1, 3, 2, 1, 1], w=[2, -1, 4, 5, -1, 3],
    )
    if frame == "bad_column":
        data["rows"][-1] = data["request"][0] = 6
    elif frame == "changed":
        data.update(request=[2], rows=[0, 0, 1, 2])
        data["cols"][:2] = [2, 0]
        data["blocks"][2] = 4
        data["x"][7] = 3
    elif frame == "empty":
        data.update(request=[0], rows=[0]*4)
    elif frame == "overflow":
        data["request"][0] = 7
    elif frame == "bad_rows":
        data["rows"][1] = 2**31 - 1
    elif frame == "nan":
        data["blocks"][28] = math.nan
    elif frame == "product":
        # Last block in row 2 multiplies both x[2,0] and w[2,1] by this entry.
        data["blocks"][27] = 3e38
    elif frame == "bad_w":
        data["w"][-1] = math.inf
    else:
        assert frame == "base"
    return data


def reject(plan, module, args, key, value, reason):
    bad = dict(args, **{key: value})

    def snapshot():
        return [a.read() for a in (*args.values(), value)]

    before = snapshot()
    try:
        with plan.prepare(module, bad):
            raise AssertionError(f"accepted invalid {key}")
    except AotError as exc:
        assert exc.code == -4 and key in str(exc) and reason in str(exc), str(exc)
        print("REJECT", exc)
    assert snapshot() == before


def products(runtime, module):
    plan = module.execution_plan("products")
    args = {}
    for key, size, axes in (
        ("request", 1, ()), ("rows", 4, ()), ("cols", 6, ()), ("blocks", 6, (2, 3)), ("state", 2, ()),
        ("x", 3, (3,)), ("y", 3, (2,)), ("z", 3, (3,)), ("w", 3, (2,)), ("atw", 3, (3,)),
        ("forward", 1, ()), ("normal", 1, ()), ("adjoint", 1, ()),
    ):
        a = args[key] = runtime.ndarray("f32" if key in FLOATS else "i32", size, element_shape=axes)
        a.write(array("f" if key in FLOATS else "i", [42]*(size*math.prod(axes))))
    with plan.prepare(module, args) as call:
        reject(plan, module, args, "blocks", runtime.ndarray("f32", 6, element_shape=(3, 2)), "element_shape")
        reject(plan, module, args, "x", runtime.ndarray("f32", 2, element_shape=(3,)), "exact_shape")
        reject(plan, module, args, "normal", args["forward"], "disjoint")
        for frame in (*FRAMES[:-1], "bad_rows", "nan", "product", "bad_w", "base"):
            for key, values in inputs(frame).items():
                args[key].write(array("f" if key in FLOATS else "i", values))
            before = [args[k].read() for k in INPUTS]
            with call.submit() as ticket:
                ticket.wait()
            assert before == [args[k].read() for k in INPUTS]
            data = {k: array("f" if k in FLOATS else "i", a.read()).tolist() for k, a in args.items()}
            check_frame(frame, data)
            print("FRAME", frame, data["forward"], data["normal"], data["adjoint"], data["z"])
        print("PLAN", runtime.arch, "products", call.info)


DELTA = 2**-33
SQUARE = [1, DELTA, -1, 0, 2, 0, 0, 0, 3]


def square(runtime, module):
    args = {k: runtime.ndarray("i32", n) for k, n in (
        ("rows", 2), ("cols", 1), ("state", 2), ("forward", 1), ("normal", 1),
    )}
    args["blocks"] = runtime.ndarray("f64", 1, element_shape=(3, 3))
    for name in ("x", "y", "z"):
        args[name] = runtime.ndarray("f64", 1, element_shape=(3,))
    for key, data in (("rows", [0, 1]), ("cols", [0]), ("state", [1, 0])):
        args[key].write(array("i", data))
    args["blocks"].write(array("d", SQUARE))
    args["x"].write(array("d", [1, 1, 1]))
    with module.prepare_execution("square", args) as call:
        call()
        assert all(array("i", args[k].read())[0] == 0 for k in ("forward", "normal"))
        assert array("d", args["y"].read()).tolist() == [DELTA, 2, 3]
        assert array("d", args["z"].read()).tolist() == [DELTA, 4, 9-DELTA]
        print("PLAN", runtime.arch, "square", call.info)


def fused(runtime, module):
    n = 2048
    args = {key: runtime.ndarray("i32", size) for key, size in (
        ("rows", n + 1), ("cols", 2 * n), ("state", 2), ("product", 1), ("residual", 1)
    )}
    for key, size, axes, initial in (
        ("blocks", 2 * n, (2, 3), 1), ("x", n, (3,), 2), ("rhs", n, (2,), 16),
        ("y", n, (2,), 8), ("r", n, (2,), 0),
    ):
        args[key] = runtime.ndarray("f32", size, element_shape=axes)
        args[key].write(array("f", [initial]) * (size * math.prod(axes)))
    args["rows"].write(array("i", range(0, 2 * n + 1, 2)))
    args["state"].write(array("i", [2 * n, 0]))
    with module.prepare_execution("fused", args) as call:
        for invalid in (False, True, False):
            cols = array("i", (i // 2 for i in range(2 * n)))
            if invalid:
                cols[-1] = -1
            args["cols"].write(cols)
            args["y"].write(array("f", [8]) * (2 * n))
            call()
            assert array("i", args["product"].read())[0] == (3 if invalid else 0)
            assert array("i", args["residual"].read())[0] == (5 if invalid else 0)
            for key, value in (("y", 20), ("r", 4)):
                assert array("f", args[key].read()) == array("f", [0 if invalid else value]) * (2 * n)


def main(arch, path, wide=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        if path == "--fused":
            with runtime.load_module(wide) as module:
                fused(runtime, module)
        else:
            with runtime.load_module(path) as module:
                products(runtime, module)
            if wide:
                with runtime.load_module(wide) as module:
                    square(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
