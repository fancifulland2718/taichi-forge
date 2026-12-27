"""Reconstruct both operator actions from original COO data using only the Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INDICES = dict(raw_rows=7, raw_cols=7, rows=4, columns=6, assembled=1, prior=1, limit=1, status=1, steps=1,
               verified=1, source=2, states=2)
VECTORS = dict(contributions=7, values=6, b=3, seed=3, x=3, workspace=25, residual=3, product=3)


def slot(n, entries, b, solution, *, seed=None, limit=64, codes=(0, 0), steps=None):
    count = len(entries)
    data = dict(
        orders=[n], source=[count, 0], prior=[0], limit=[limit],
        raw_rows=[i for i, _, _ in entries] + [-1] * (7 - count),
        raw_cols=[j for _, j, _ in entries] + [2**31 - 1] * (7 - count),
        contributions=[v for _, _, v in entries] + [math.inf] * (7 - count),
        b=b + [math.inf] * (3 - n), seed=(seed or [0] * n) + [math.inf] * (3 - n),
    )
    return data, (solution, codes, steps)


def cases(single, transpose):
    def frame(label, first, second):
        if single:
            return label, {k: v for k, v in first[0].items() if k != "orders"}, (first[1],)
        return label, {k: first[0][k] + second[0][k] for k in first[0]}, (first[1], second[1])

    def cycle(limit=64, factor=1):
        # For P(x,y,z)=(z,x,y), the transpose swaps the last two coordinates.
        entries = [(1, 0, 0.5), (2, 2, 1), (0, 0, 1), (2, 1, 0.5), (0, 2, 0.25), (1, 1, 1), (0, 2, 0.25)]
        num, den = {2: ([20, -8, 0], 21), 3: ([188, -88, 32], 189)}.get(limit, ([8, -4, 2], 9))
        target = [factor * v / den for v in num]
        if transpose:
            target[1], target[2] = target[2], target[1]
        limited = limit in (2, 3)
        return slot(3, entries, [factor, 0, 0], target, limit=limit,
                    codes=(0, int(limited)), steps=limit if limited else None)

    # Embed the rotation in a fixed order-three single system.
    extra = [0] if single else []
    turn = [(0, 1, -1), (1, 0, 1)] + ([(2, 2, 1)] if single else [])
    rhs = [1, 0] + extra
    exact = [0, 1 if transpose else -1] + extra
    n = len(rhs)
    one = slot(n, turn, rhs, [0] * n, limit=1, codes=(0, 1), steps=1)
    two = slot(n, turn, rhs, exact, limit=2, steps=2)
    warm = slot(n, turn, rhs, exact, seed=exact, limit=0, steps=0)
    bad = dict(two[0], prior=[4]), (None, (5, 5), 0)
    yield frame("one", one, cycle())
    yield frame("two", cycle(2), two)
    yield frame("three", cycle(3), two)
    yield frame("solve", two, cycle())
    yield frame("warm", warm, cycle())
    yield frame("rhs", cycle(factor=2), two)
    if not single:
        yield frame("exchange", cycle(), two)
        yield frame("shrink", slot(1, [(0, 0, -2)], [6], [-3], steps=1), one)
        yield frame("disabled", slot(0, [], [], None, codes=(6, 6), steps=0), cycle())
        yield frame("overflow", (dict(two[0], source=[2, 1]), (None, (4, 5), 0)), two)
    yield frame("upstream", bad, cycle())
    yield frame("recover", two, cycle())


def check(label, data, refs, out, dtype, transpose):
    eps = 3e-5 if dtype == "f32" else 3e-12
    tol = 1e-5 if dtype == "f32" else 1e-12
    errors = [0.0] * 4

    def compare(index, a, b):
        delta = abs(a - b)
        assert delta < eps, (label, index, a, b)
        errors[index] = max(errors[index], delta)

    for s, (expected, (assembly, code), steps) in enumerate(refs):
        n = data["orders"][s] if "orders" in data else 3
        vec = slice(3*s, 3*s+3)
        x, residual, product = (out[k][vec] for k in ("x", "residual", "product"))
        assert out["assembled"][s] == assembly and out["status"][s] == code, (label, s, out)
        assert out["verified"][s] == (6 if code == 6 else 5 if code else 0)
        assert 0 <= out["steps"][s] <= data["limit"][s]
        if steps is not None:
            assert out["steps"][s] == steps
        if code:
            assert product == [0] * 3
        if assembly:
            assert x == residual == [0] * 3
            continue
        assert x[n:] == residual[n:] == product[n:] == [0] * (3 - n)
        entries = range(7*s, 7*s + data["source"][2*s])
        rows, cols = data["raw_rows"], data["raw_cols"]
        if transpose:
            rows, cols = cols, rows
        actual = []
        for i in range(n):
            compare(0, x[i], expected[i])
            ax = math.fsum(data["contributions"][k] * x[cols[k]] for k in entries if rows[k] == i)
            r = data["b"][3*s+i] - ax
            actual.append(r)
            compare(1, residual[i], r)
            if not code:
                compare(2, r, 0)
                compare(3, product[i], ax)
        if code == 0:
            assert math.hypot(*residual) <= tol and math.hypot(*actual) < eps
        else:
            assert math.hypot(*actual) > tol
            if label == "two":
                target = [1, 4, -2] if transpose else [1, -2, 4]
                for r, v in zip(residual, target):
                    compare(1, r, v / 21)
            elif label == "three":
                compare(1, math.hypot(*residual), math.sqrt(45) / 63)
            else:
                assert residual == [1, 0, 0]
    print("CHECK", label, dtype, *errors, out["status"], out["verified"], out["steps"],
          out["x"], out["residual"], out["product"])


def replay(runtime, module, dtype, single, transpose):
    name = ("single_" if single else "") + ("transpose" if transpose else "forward")
    plan = module.execution_plan(name)
    slots = 1 if single else 2
    indices, vectors = ({k: n * slots for k, n in d.items()} for d in (INDICES, VECTORS))
    if not single:
        indices["orders"] = slots
    a = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
    a.update({k: runtime.ndarray(dtype, n) for k, n in vectors.items()})
    fmt = "d" if dtype == "f64" else "f"
    for key, size in {**indices, **vectors}.items():
        a[key].write(array("i" if key in indices else fmt, [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        dict(a, values=runtime.ndarray("f32" if dtype == "f64" else "f64", vectors["values"])),
        dict(a, columns=runtime.ndarray("i32", indices["columns"] - 1)),
        dict(a, prior=a["assembled"]),
        dict(a, source=a["states"]),
        dict(a, x=a["seed"]),
        dict(a, workspace=runtime.ndarray(dtype, vectors["workspace"] - 1)),
    ):
        try:
            with plan.prepare(module, bad):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid bindings")

    def read(key):
        items = array("i" if key in indices else fmt)
        items.frombytes(a[key].read())
        return items.tolist()

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        for label, data, codes in cases(single, transpose):
            for key, items in data.items():
                a[key].write(array("i" if key in indices else fmt, items))
            saved = {k: a[k].read() for k in data}
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            assert saved == {k: a[k].read() for k in data}
            check(label, data, codes, out, dtype, transpose)
        assert call.info["launches"] == len(list(cases(single, transpose)))
        assert call.info["dispatch_count"] == 3
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for single in ((False, True) if mode == "all" else (False,)):
                for transpose in (False, True):
                    replay(runtime, module, dtype, single, transpose)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
