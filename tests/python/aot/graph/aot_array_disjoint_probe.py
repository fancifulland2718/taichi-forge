"""Replay plans with only the standard library and the standalone Runtime."""

from array import array
from copy import copy
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def snapshot(buffers):
    return {key: buf.read() for key, buf in buffers.items()}


def rejected(module, plan, buffers, target, source):
    before = snapshot(buffers)
    alias = copy(buffers[source])
    assert alias is not buffers[source]
    try:
        with plan.prepare(module, dict(buffers, **{target: alias})):
            raise AssertionError(f"shared storage admitted: {source} and {target}")
    except AotError as exc:
        assert "disjoint" in str(exc) and source in str(exc) and target in str(exc), str(exc)
        print("REJECT", exc)
    assert before == snapshot(buffers)


def replay(runtime, module, name):
    plan = module.execution_plan(name)
    if name == "rotate":
        indices, floats = dict(a=4, b=4, marker=4), {}
        conflicts = (("b", "a"), ("c", "b"), ("c", "marker"))
    else:
        output = "totals" if name == "fixed" else "injections"
        indices = dict(src=24, dst=24, assembled=3, labels=18, forest=18, limit=3, status=3,
                       info=6, fixed=18, counts=6, request=9)
        floats = dict(weights=24, loads=18, potential=18, residual=18, removed=18, work=180, flux=24,
                      balance=18, prescribed=18, conductance=18, external=18, exchange=18, support=18)
        floats[output] = 18
        conflicts = ((output, "support"), (output, "potential"), ("support", "exchange"))

    def allocate():
        buffers = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
        buffers.update({k: runtime.ndarray("f32", n) for k, n in floats.items()})
        for k, n in {**indices, **floats}.items():
            buffers[k].write(array("i" if k in indices else "f", [42]*n))
        if name == "rotate":
            buffers["c"] = buffers["a"]
        return buffers

    def submit(call, buffers, shift):
        if name == "rotate":
            values = dict(a=[v + shift for v in (2, 5, 7, 11)])
            rotated = values["a"][1:] + values["a"][:1]
            expected = dict(b=rotated, c=[v*2+1 for v in rotated], marker=[40, 41, 42, 43])
        else:
            values = dict(
                request=[1, 6, 4, 1, 2, 1, 1, 2, 1], limit=[16, 4, 0], assembled=[0]*3,
                src=[0, 1, 2, 3] + [-1]*4 + [0] + [-1]*7 + [0] + [-1]*7,
                dst=[1, 2, 3, 4] + [-1]*4 + [1] + [-1]*7 + [1] + [-1]*7,
                weights=[1, 1, 2, 1] + [0]*4 + [1] + [0]*7 + [1] + [0]*7,
                loads=[1+shift, 2, 0, 3, -1, 0, 3, -1] + [0]*4 + [1] + [0]*5,
                fixed=[1] + [0]*11 + [1, 1] + [0]*4, prescribed=[4] + [0]*11 + [5, 1] + [0]*4,
                conductance=[0]*7 + [2] + [0]*10, external=[0]*7 + [1] + [0]*10,
            )
            expected = dict(status=[0]*3, support=[-5-shift] + [0]*11 + [3, -4] + [0]*4)
            expected[output] = [-5-shift] + [0]*11 + [-1] + [0]*5
        for key, items in values.items():
            buffers[key].write(array("f" if key in floats else "i", items))
        with call.submit() as ticket:
            ticket.wait()
        for key, wanted in expected.items():
            actual = array("f" if key in floats else "i")
            actual.frombytes(buffers[key].read())
            assert len(actual) == len(wanted)
            assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(actual, wanted)), (key, actual)
            if key == ("c" if name == "rotate" else output):
                print("RESULT", name, shift, actual.tolist() if name == "rotate" else actual.tolist()[::6])

    first, second = allocate(), allocate()
    with plan.prepare(module, first) as call:
        submit(call, first, 0)
        for target, source in conflicts:
            trial = dict(second, c=runtime.ndarray("i32", 4)) if source == "a" else second
            rejected(module, plan, trial, target, source)
        old = snapshot(first)
        with plan.prepare(module, second) as rebound:
            submit(rebound, second, 2)
        assert old == snapshot(first)
        other = snapshot(second)
        submit(call, first, 1)
        assert other == snapshot(second)
        assert call.info["launches"] == 2
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, mode="example"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime, runtime.load_module(path) as module:
        replay(runtime, module, "rotate")
        replay(runtime, module, "reactions")
        if mode == "all":
            replay(runtime, module, "fixed")
            invalid = runtime.ndarray("i32", 4)
            invalid.close()
            buffers = {k: runtime.ndarray("i32", 4) for k in ("a", "b", "marker")}
            before = snapshot(buffers)
            try:
                with module.execution_plan("rotate").prepare(module, dict(buffers, c=invalid)):
                    raise AssertionError("admitted closed storage")
            except RuntimeError as exc:
                assert "'c'" in str(exc) and "closed" in str(exc), str(exc)
            assert before == snapshot(buffers)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
