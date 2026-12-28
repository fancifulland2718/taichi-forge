"""Replay each archive with the standalone Runtime and the standard library."""

from array import array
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


def particles(runtime, module):
    plan = module.execution_plan("particles")

    def allocate(n, shift):
        def tensor(shape, values, size=n):
            result = runtime.ndarray("f32", size, element_shape=shape)
            result.write(array("f", values))
            return result

        v = tensor((2,), [1+shift, -1, -2, 3] + [42]*(2*n-4))
        C = tensor((2, 2), [1, 2, 3, 4, 0, 2, -1, 3] + [0]*(4*n-8))
        mid = tensor((2,), [42]*(2*n))
        offsets = tensor((2,), [2, -1, 1, 2], 2)
        frame = runtime.ndarray("i32", 1)
        frame.write(array("i", [0]))
        return dict(v=v, C=C, mid=mid, offsets=offsets, dst=v, frame=frame)

    def run(call, args, count, mid, dst, n):
        launch(call)
        assert array("i", args["frame"].read()).tolist() == [count]
        for key, head in (("mid", mid), ("dst", dst)):
            assert array("f", args[key].read()).tolist() == head + [42]*(2*n-4)
        print("AFFINE", n, count, mid, dst)

    a, b = allocate(2, 0), allocate(5, 5)
    with plan.prepare(module, a) as first:
        run(first, a, 1, [1, 1, 2, 8], [3, -2, 18, 2], 2)
        saved = snapshot(a)
        for key, dtype, n, shape, reason in (
            ("C", "f32", 2, (4,), "element_shape=[2, 2], got [4]"),
            ("C", "i32", 2, (2, 2), "f32"),
            ("C", "f32", 1, (2, 2), "minimum_shape=[2]"),
            ("offsets", "f32", 3, (2,), "exact_shape=[2]"),
            ("v", "f32", 2, (3,), "element_shape=[2], got [3]"),
        ):
            reject(plan, module, a, key, runtime.ndarray(dtype, n, element_shape=shape), reason)
        for key in ("v", "offsets"):
            reject(plan, module, a, "mid", a[key], "disjoint")
        with plan.prepare(module, b) as other:
            run(other, b, 1, [6, 1, 2, 8], [8, -17, 18, 2], 5)
        assert snapshot(a) == saved
        idle = snapshot(b)
        run(first, a, 2, [3, 0, 22, 7], [3, -9, 36, -59], 2)
        assert snapshot(b) == idle
        print("PLAN", runtime.arch, "particles", first.info)


def tile(runtime, module):
    plan = module.execution_plan("tile")

    def grid(width):
        value = runtime.ndarray("i32", (2, width), element_shape=(3,))
        value.write(array("i", range(6*width)))
        return value

    def run(call, width):
        launch(call)
        values = array("i", args["samples"].read()).tolist()
        assert values == list(range(9)) + list(range(3*width, 3*width+9))
        print("TILE", width, values[::3])

    args = dict(frame=runtime.ndarray("i32", 1), grid=grid(3), samples=runtime.ndarray("i32", 6, element_shape=(3,)))
    args["frame"].write(array("i", [0]))
    args["samples"].write(array("i", [-3]*18))
    with plan.prepare(module, args) as first:
        run(first, 3)
        reject(plan, module, args, "grid", runtime.ndarray("i32", (3, 2), element_shape=(3,)), "minimum_shape=[2, 3]")
        reject(plan, module, args, "samples", runtime.ndarray("i32", 7, element_shape=(3,)), "exact_shape=[6]")
        with plan.prepare(module, dict(args, grid=grid(4))) as other:
            run(other, 4)
        run(first, 3)
        assert array("i", args["frame"].read()).tolist() == [3]
        print("PLAN", runtime.arch, "tile", first.info)


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime, runtime.load_module(path) as module:
        particles(runtime, module)
        tile(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
