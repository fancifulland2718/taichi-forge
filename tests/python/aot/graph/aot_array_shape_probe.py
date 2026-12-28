"""Replay each archive with the standalone Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def snapshot(args):
    return {k: v.read() for k, v in args.items() if hasattr(v, "read")}


def reject(plan, module, args, name, value, reason):
    bad = dict(args, **{name: value})
    before = snapshot(args), snapshot(bad)
    try:
        with plan.prepare(module, bad):
            raise AssertionError(f"Unexpectedly accepted {name}")
    except AotError as exc:
        assert exc.code == -4 and name in str(exc) and reason in str(exc), str(exc)
        print("REJECT", exc)
    assert before == (snapshot(args), snapshot(bad))


def launch(call, **values):
    with call.submit(**values) as ticket:
        ticket.wait()


def reactions(runtime, module):
    plan = module.execution_plan("reactions")

    def allocate(size):
        indices = dict(src=24, dst=24, assembled=3, labels=18, forest=18, limit=3, status=3,
                       info=6, fixed=18, counts=6, request=9)
        floats = dict(weights=24, loads=18, potential=18, residual=18, removed=18, work=180, flux=24,
                      balance=18, prescribed=18, conductance=18, external=18, exchange=18, support=18, injections=size)
        values = dict(
            request=[1, 6, 4, 1, 2, 1, 1, 2, 1], limit=[16, 4, 0], assembled=[0]*3,
            src=[0, 1, 2, 3] + [-1]*4 + [0] + [-1]*7 + [0] + [-1]*7,
            dst=[1, 2, 3, 4] + [-1]*4 + [1] + [-1]*7 + [1] + [-1]*7,
            weights=[1, 1, 2, 1] + [0]*4 + [1] + [0]*7 + [1] + [0]*7,
            loads=[1, 2, 0, 3, -1, 0, 3, -1] + [0]*4 + [1] + [0]*5,
            fixed=[1] + [0]*11 + [1, 1] + [0]*4, prescribed=[4] + [0]*11 + [5, 1] + [0]*4,
            conductance=[0]*7 + [2] + [0]*10, external=[0]*7 + [1] + [0]*10,
        )
        args = {}
        for k, n in {**indices, **floats}.items():
            args[k] = runtime.ndarray("i32" if k in indices else "f32", n)
            args[k].write(array("i" if k in indices else "f", values.get(k, [42]*n)))
        return args

    def run(call, args, size):
        args["injections"].write(array("f", [42]*size))
        launch(call)
        assert array("i", args["status"].read()).tolist() == [0, 0, 0]
        for key, expected in (
            ("support", [-5] + [0]*11 + [3, -4] + [0]*4),
            ("injections", [-5] + [0]*11 + [-1] + [0]*5),
        ):
            actual = array("f", args[key].read())
            assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(actual[:18], expected, strict=True))
        assert actual[18:].tolist() == [42]*(size-18)
        print("SUM", size, actual[:18:6].tolist(), "tail", actual[18:].tolist())

    a, b = allocate(18), allocate(23)
    with plan.prepare(module, a) as first:
        run(first, a, 18)
        saved = snapshot(a)
        short = runtime.ndarray("f32", 17)
        short.write(array("f", [-3]*17))
        reject(plan, module, b, "injections", short, "minimum_shape=[18]")
        for alias in ("support", "potential"):
            reject(plan, module, b, "injections", b[alias], "disjoint")
        reject(plan, module, b, "support", runtime.ndarray("f32", 19), "exact_shape=[18]")
        with plan.prepare(module, b) as other:
            run(other, b, 23)
        assert snapshot(a) == saved
        idle = snapshot(b)
        run(first, a, 18)
        assert snapshot(b) == idle
        print("PLAN", runtime.arch, "reactions", first.info)


def bounded(runtime, module):
    plan = module.execution_plan("batch")

    def allocate(nx, ny, tag):
        args = {k: runtime.ndarray("i32", n) for k, n in (("x", nx), ("y", ny), ("state", 4))}
        args["x"].write(array("i", range(1, 2*nx, 2)))
        args["y"].write(array("i", [-3]*ny))
        args["state"].write(array("i", [0]*4))
        return dict(args, n=0, tag=tag)

    def run(call, args, raw, frame, ny):
        launch(call, values={"n": raw})
        n = min(65, max(0, raw))
        expected = [2*n*n, n, args["tag"], frame]
        assert array("i", args["state"].read()).tolist() == expected
        assert array("i", args["y"].read()).tolist() == [2*i+1+n if i < n else -7 for i in range(ny)]
        print("BATCH", raw, expected)

    a, b = allocate(65, 65, 11), allocate(72, 80, 12)
    with plan.prepare(module, a, mutable_parameters=("n",)) as first:
        run(first, a, 33, 1, 65)
        for key, size, reason in (("x", 64, "minimum_shape=[65]"), ("y", 64, "minimum_shape=[65]"),
                                  ("state", 5, "exact_shape=[4]"), ("state", 3, "exact_shape=[4]")):
            reject(plan, module, b, key, runtime.ndarray("i32", size), reason)
        retired = runtime.ndarray("i32", 65)
        retired.close()
        saved = snapshot(a)
        try:
            with plan.prepare(module, dict(a, x=retired)):
                raise AssertionError("admitted closed x")
        except RuntimeError as exc:
            assert "'x'" in str(exc) and "minimum_shape=[65]" in str(exc) and "closed" in str(exc)
        assert snapshot(a) == saved
        with plan.prepare(module, b, mutable_parameters=("n",)) as other:
            run(other, b, 0, 1, 80)
            run(other, b, 70, 2, 80)
        assert saved == snapshot(a)
        idle = snapshot(b)
        run(first, a, 70, 2, 65)
        assert idle == snapshot(b)
        print("PLAN", runtime.arch, "batch", first.info)


def tile(runtime, module):
    plan = module.execution_plan("tile")
    args = {k: runtime.ndarray("i32", size) for k, size in (("source", (2, 3)), ("marker", 4), ("out", 6))}
    args["source"].write(array("i", range(6)))
    args["marker"].write(array("i", [-3]*4))
    args["out"].write(array("i", [-3]*6))
    with plan.prepare(module, args) as first:
        for shape in ((3, 2), (1, 6)):
            reject(plan, module, args, "source", runtime.ndarray("i32", shape), "minimum_shape=[2, 3]")
        wide = runtime.ndarray("i32", (2, 4))
        wide.write(array("i", range(8)))
        with plan.prepare(module, dict(args, source=wide)) as other:
            launch(other)
            assert array("i", args["out"].read()).tolist() == [0, 1, 2, 4, 5, 6]
        launch(first)
        assert array("i", args["out"].read()).tolist() == list(range(6))
        print("PLAN", runtime.arch, "tile", first.info)


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime, runtime.load_module(path) as module:
        reactions(runtime, module)
        bounded(runtime, module)
        tile(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
