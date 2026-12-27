"""Standard-library references and standalone Runtime checks for mutable CSR blocks."""

from array import array
from itertools import product
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHAPES = {
    "observe": dict(
        rows=(12,), cols=(12,), weights=(12,), shapes=(4,), counts=(4,), offsets=(10,), indices=(12,),
        values=(12,), states=(4,), assembly=(2,), loads=(2, 3, 2), mix=(2, 2), x=(2, 3, 2),
        y=(2, 4, 2), z=(2, 3, 2), forward=(2,), adjoint=(2,),
    ),
    "single": dict(
        offsets=(5,), indices=(6,), values=(6,), state=(2,), x=(3, 2), y=(4, 2), z=(3, 2),
        forward=(1,), adjoint=(1,),
    ),
}


def storage(key, dtype):
    if key in ("weights", "values", "x", "y", "z", "loads", "mix"):
        return dtype, "f" if dtype == "f32" else "d"
    return "i32", "i"


def observe_cases(dtype):
    # Last words of each COO slot are poison. Start with a duplicate at (0,0).
    inputs = dict(
        rows=[2, 0, 2, 0, 0, -1, 0, 2, 1, -1, -1, -1],
        cols=[1, 0, 2, 2, 0, -1, 1, 0, 0, -1, -1, -1],
        weights=[3, 1.5, 1, -1, 0.5, math.nan, 2, -1, 3, math.nan, math.nan, math.nan],
        shapes=[4, 3, 3, 2], counts=[5, 0, 3, 0],
        loads=[1, 1, -2, 3, 3, -4, 2, 1, 3, 2, 0, 0], mix=[1, 1, 0, 1],
    )
    yield "initial", inputs, (0, 0, 0)
    edit = dict(inputs, counts=[4, 0, 3, 0], rows=[1] + inputs["rows"][1:],
                weights=[3, 2.5] + inputs["weights"][2:], loads=[2] + inputs["loads"][1:])
    yield "edit", edit, (0, 0, 0)
    eps = 2**-32 if dtype == "f64" else 0
    yield "precision", dict(inputs, weights=[3, 1.5 + eps] + inputs["weights"][2:]), (0, 0, 0)
    yield "reshape", dict(inputs, shapes=[2, 2, 3, 2], rows=[1, 0] + inputs["rows"][2:],
                          counts=[2, 0, 3, 0], loads=inputs["loads"][:4] + [math.nan, 0] + inputs["loads"][6:]), (0, 0, 0)
    yield "empty", dict(inputs, counts=[0, 0, 3, 0]), (0, 0, 0)
    yield "disabled", dict(inputs, shapes=[0, 0, 3, 2], counts=[-1, 1, 3, 0]), (6, 6, 6)
    yield "overflow", dict(inputs, counts=[5, 1, 3, 0]), (4, 5, 5)
    yield "bad_column", dict(inputs, cols=[3] + inputs["cols"][1:]), (2, 5, 5)
    yield "bad_load", dict(inputs, loads=[1, math.inf] + inputs["loads"][2:]), (0, 2, 5)
    yield "recover", inputs, (0, 0, 0)


def single_cases(dtype):
    # Repeated entries are not coalesced here. Each participates in both directions.
    inputs = dict(
        offsets=[0, 3, 3, 5, 5], indices=[0, 2, 0, 1, 2, -1], values=[1.5, -1, 0.5, 3, 1, math.nan],
        state=[5, 0], x=[1, 2, -2, 1, 3, -1],
    )
    yield "initial", inputs, (0, 0)
    yield "fraction", dict(inputs, offsets=[0, 1, 2, 2, 2], indices=[2, 2, -1, -1, -1, -1],
                            state=[2, 0], x=[math.nan, 1, math.inf, 2, 1/7, -2/7]), (0, 0)
    yield "count", dict(inputs, state=[7, 0]), (1, 5)
    yield "overflow", dict(inputs, state=[5, 1]), (1, 5)
    yield "offsets", dict(inputs, offsets=[0, 4, 2, 5, 5]), (2, 5)
    yield "column", dict(inputs, indices=[0, 3, 0, 1, 2, -1]), (3, 5)
    yield "operand", dict(inputs, x=[1, math.nan] + inputs["x"][2:]), (4, 5)
    yield "empty", dict(inputs, offsets=[0] * 5, state=[0, 0]), (0, 0)
    yield "recover", inputs, (0, 0)


CASES = dict(observe=observe_cases, single=single_cases)


def expected_block(entries, x):
    # Evaluate the quadratic form independently of the computed forward block.
    y = [math.fsum(v * x[2*j+c] for i, j, v in entries if i == r)
         for r, c in product(range(4), range(2))]
    z = [math.fsum(a * b * x[2*k+c] for i, j, a in entries if j == r
                   for h, k, b in entries if i == h)
         for r, c in product(range(3), range(2))]
    return y, z


def check(name, label, dtype, data, codes):
    batch = name == "observe"
    errors = {"y": 0.0, "z": 0.0}
    for p in range(2 if batch else 1):
        if batch:
            assert data["assembly"][p] == (codes[0] if p == 0 else 0)
        assert data["forward"][p] == (codes[-2] if p == 0 else 0)
        assert data["adjoint"][p] == (codes[-1] if p == 0 else 0)
        if p == 0 and codes[-2]:
            assert data["y"][:8] == [0] * 8 and data["z"][:6] == [0] * 6
            continue
        if batch:
            entries = [(data["rows"][j], data["cols"][j], data["weights"][j])
                       for j in range(6*p, 6*p + data["counts"][2*p])]
            loads = data["loads"][6*p:6*p+6]
            x = [math.fsum(loads[2*i+k] * data["mix"][2*k+c] for k in range(2))
                 for i, c in product(range(data["shapes"][2*p+1]), range(2))]
            assert data["x"][6*p:6*p+len(x)] == x
            assert data["states"][2*p:2*p+2] == [len({(i, j) for i, j, _ in entries}), 0]
        else:
            entries = [(i, data["indices"][j], data["values"][j])
                       for i in range(4) for j in range(data["offsets"][i], data["offsets"][i+1])]
            x = data["x"]
        for key, ref in zip(("y", "z"), expected_block(entries, x)):
            actual = data[key][p*len(ref):(p+1)*len(ref)]
            assert len(actual) == len(ref) and all(map(math.isfinite, actual))
            errors[key] = max(errors[key], max(abs(a - b) for a, b in zip(actual, ref)))
    assert max(errors.values()) <= (1e-6 if dtype == "f32" else 1e-13), (label, dtype, errors)
    if label == "initial":
        assert data["y"][:8] == [-1, 5, 0, 0, -3, 2, 0, 0]
        assert data["z"][:6] == [-2, 10, -9, 6, -2, -3]
    if label == "precision":
        assert data["y"][0] == -1 + (2**-32 if dtype == "f64" else 0)
    print("CHECK", name, label, dtype, errors)
    return errors


def replay(runtime, module, name, dtype):
    plan = module.execution_plan(name)
    shapes = SHAPES[name]
    a = {k: runtime.ndarray(storage(k, dtype)[0], shape) for k, shape in shapes.items()}
    for k, shape in shapes.items():
        a[k].write(array(storage(k, dtype)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    other = "f32" if dtype == "f64" else "f64"
    invalid = [
        dict(adjoint=a["forward"]), dict(y=runtime.ndarray(other, shapes["y"])),
        dict(x=runtime.ndarray(dtype, shapes["x"][:-2] + (2, 3))),
        dict(z=runtime.ndarray(dtype, shapes["z"][:-1] + (1,))),
        dict(offsets=runtime.ndarray("i32", (3,))),
    ]
    if name == "observe":
        invalid.extend([dict(states=a["shapes"]), dict(x=a["loads"]), dict(forward=a["assembly"])])
    else:
        invalid.append(dict(state=runtime.ndarray("i32", (1,))))
    for replacement in invalid:
        try:
            with plan.prepare(module, dict(a, **replacement)):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible CSR bindings")

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        frames = list(CASES[name](dtype))
        for label, inputs, codes in frames:
            for k, values in inputs.items():
                a[k].write(array(storage(k, dtype)[1], values))
            saved = {k: a[k].read() for k in inputs}
            with call.submit() as ticket:
                ticket.wait()
            assert all(a[k].read() == v for k, v in saved.items())
            data = {}
            for k, buf in a.items():
                values = array(storage(k, dtype)[1])
                values.frombytes(buf.read())
                data[k] = values.tolist()
            check(name, label, dtype, data, codes)
        assert call.info["launches"] == len(frames)
        assert call.info["dispatch_count"] == (4 if name == "observe" else 2)
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f64", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in CASES if mode == "all" else ("observe",):
                replay(runtime, module, name, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
