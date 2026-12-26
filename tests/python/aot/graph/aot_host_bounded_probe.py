"""Standalone consumer for examples/graph/host_bounded.py. No frontend or NumPy."""

from array import array
from contextlib import contextmanager
import json
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime, Scalar


@contextmanager
def rejected(*errors):
    try:
        yield
    except errors:
        return
    raise AssertionError("Expected rejection")


def frame(runtime):
    args = {key: runtime.ndarray("i32", size) for key, size in (("x", 72), ("y", 72), ("state", 4))}
    args["x"].write(array("i", range(1, 144, 2)))
    args["state"].write(array("i", [0] * 4))
    return dict(args, tag=70, n=Scalar("i32", 70))


def check(args, raw, launches):
    n = min(max(raw, 0), 65)
    state = array("i", args["state"].read()).tolist()
    assert state == [2 * n * n, n, 70, launches], (raw, state)
    y = array("i", args["y"].read()).tolist()
    assert y == [2 * i + 1 + n if i < n else -7 for i in range(72)], (raw, y)
    return state[0]


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        module = runtime.load_module(path)
        plan = module.execution_plan("batch")
        document = json.loads(plan.to_json())
        assert document["version"] == 30
        assert [c for c in document["constraints"] if c["kind"] == "bounded_count"] == [
            dict(kind="bounded_count", count="n", capacity=65)
        ]
        fixed, args = frame(runtime), frame(runtime)
        invalid = (False, 3.5, -0x80000001, 0x80000000)
        with plan.prepare(module, fixed) as constant:
            constant()
            assert check(fixed, 70, 1) == 8450
            print(arch, "fixed", constant.info)
            for bad in (*invalid, Scalar("u32", 1), Scalar("i32", True), Scalar("i32", 1 << 32)):
                with rejected(TypeError, ValueError):
                    plan.prepare(module, dict(fixed, n=bad))
            check(fixed, 70, 1)
            with plan.prepare(module, args, mutable_parameters=("n",)) as call:
                call.initialize()
                sums = []
                for launch, raw in enumerate((33, 0, -1, 70, 1, 33, -0x80000000, 0x7FFFFFFF), 1):
                    if launch == 5:
                        for bad in (*({"n": v} for v in invalid), {}, {"n": 1, "tag": 0}):
                            with rejected(TypeError, ValueError):
                                call.submit(values=bad)
                        assert call.info["launches"] == 4
                        check(args, 70, 4)
                    values = {"n": raw}
                    with call.submit(values=values) as ticket:
                        values["n"] = 19
                        ticket.wait()
                    sums.append(check(args, raw, launch))
                assert call.info["launches"] == len(sums)
                print(arch, "mutable", call.info, sums)
                args["x"].close()  # Retires this binding, leaving its peer live.
                with rejected(AotError, RuntimeError):
                    call.submit(values={"n": 1})
                check(args, 0x7FFFFFFF, 8)
            with rejected(RuntimeError):
                call.submit(values={"n": 1})
            check(fixed, 70, 1)
            constant()
            check(fixed, 70, 2)
        for group in (fixed, args):
            for key in ("x", "y", "state"):
                group[key].close()
        module.close()
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules
    print(arch, "recovery, isolation, lifetime OK")


if __name__ == "__main__":
    main(*sys.argv[1:])
