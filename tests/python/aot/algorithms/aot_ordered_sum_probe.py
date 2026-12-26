"""Check an ordered accumulation graph with the standalone Runtime only."""

from array import array
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


EPS = 2**-33
VALUES = [1, 99, EPS, -3, 88, -1]
KEYS = [2, -1, 2, 0, 4, 2]


def expected(step, initial=10):
    before = min(step, 2)
    after = min(step + 1, 2)
    return dict(
        accumulated=[initial - 3 * after, 11, 12 + after * EPS, 13],
        groups=[-3, 0, EPS, 0] if step < 2 else [0] * 4,
        previous=[initial - 3 * before, 11, 12 + before * EPS, 13],
    )


def bindings(runtime, initial):
    args = dict(values=runtime.ndarray("f64", 6), keys=runtime.ndarray("i32", 6))
    args.update({name: runtime.ndarray("f64", 4) for name in ("accumulated", "groups", "previous")})
    args["values"].write(array("d", VALUES))
    args["keys"].write(array("i", KEYS))
    args["accumulated"].write(array("d", [initial, 11, 12, 13]))
    for name in ("groups", "previous"):
        args[name].write(array("d", [42] * 4))
    return args


def check(args, step, initial=10):
    for name, values in expected(step, initial).items():
        actual = array("d", args[name].read()).tolist()
        assert actual == values, (name, step, actual, values)
    assert args["values"].read() == array("d", VALUES).tobytes()
    assert args["keys"].read() == array("i", KEYS if step < 2 else [-1] * 6).tobytes()


def reject(operation):
    try:
        operation()
    except (AotError, RuntimeError, TypeError, ValueError):
        return
    raise AssertionError("Unsafe ordered binding was accepted")


def replay(runtime, module):
    plan = module.execution_plan("ordered")
    args, other = bindings(runtime, 10), bindings(runtime, 30)
    original = {k: a.read() for k, a in args.items()}
    for bad in (dict(keys=runtime.ndarray("i32", 5)), dict(values=runtime.ndarray("f32", 6)),
                dict(accumulated=runtime.ndarray("f64", 5)), dict(groups=runtime.ndarray("f64", 3))):
        reject(lambda: plan.prepare(module, dict(args, **bad)))

    # Overlapping views with individually valid shapes must fail before launch.
    parent = runtime.ndarray("f64", 12)
    for output in ("accumulated", "groups"):
        resources = [
            dict(kind="ndarray_view", name="values", array="parent", offset=1, shape=[6]),
            dict(kind="ndarray_view", name=output, array="parent", offset=5, shape=[4]),
        ]
        views = plan.with_argument_resources(resources)
        ports = {k: a for k, a in args.items() if k not in ("values", output)}
        reject(lambda: views.prepare(module, dict(ports, parent=parent)))

    # Exact-size views into larger allocations preserve the surrounding data.
    padded = bindings(runtime, 10)
    resources = []
    for output in ("accumulated", "groups"):
        name = output + "_parent"
        padded[name] = runtime.ndarray("f64", 6)
        payload = array("d", padded.pop(output).read()).tolist()
        padded[name].write(array("d", [77, *payload, 88]))
        resources.append(dict(kind="ndarray_view", name=output, array=name, offset=1, shape=[4]))
    with plan.with_argument_resources(resources).prepare(module, padded) as call:
        call()
        for output in ("accumulated", "groups"):
            actual = array("d", padded[output + "_parent"].read()).tolist()
            assert actual == [77, *expected(0)[output], 88]

    with plan.prepare(module, args) as first, plan.prepare(module, other) as peer:
        assert original == {k: a.read() for k, a in args.items()}
        for step in range(3):
            if step == 2:
                args["keys"].write(array("i", [-1] * 6))
            with first.submit() as ticket:
                if step == 0:
                    with peer.submit() as second:
                        second.wait()
                ticket.wait()
            check(args, step)
            print(step, expected(step))
        check(other, 0, 30)
        assert first.info["launches"] == 3 and first.info["workspace_bytes"] == 0
        print(runtime.arch, "ordered", first.info)
        args["values"].close()
        reject(first.submit)
        peer.submit().close()
        peer.close()
        runtime.wait()
        check(other, 1, 30)


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            assert caps.get("spirv_has_float64") and caps.get("spirv_has_int64")
            print("Vulkan device", index, "f64 atomic add", bool(caps.get("spirv_has_atomic_float64_add")))
        with runtime.load_module(path) as module:
            replay(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
