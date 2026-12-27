"""Verify box QPs against original input entries with the standalone Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INF = math.inf


def layout(single):
    indices = dict(raw_rows=9, raw_cols=9, rows=4, columns=9, prior=1, assembled=1, limit=1, status=1,
                   steps=1, verified=1, source=2, states=2)
    vectors = dict(contributions=9, values=9, b=3, lower=3, upper=3, seed=3, x=3, gradient=3, error=1, product=3)
    if not single:
        indices["orders"] = 1
    return [dict((k, n if single else n * 2) for k, n in table.items()) for table in (indices, vectors)]


def slot(entries, b, lo, hi, target, *, seed=None, cap=64, code=0, steps=None, prior=0):
    n = len(b)
    pad = 9 - len(entries)
    tail = [INF] * (3 - n)
    data = dict(
        orders=[n], source=[len(entries), 0], prior=[prior], limit=[cap],
        raw_rows=[i for i, _, _ in entries] + [-1] * pad, raw_cols=[j for _, j, _ in entries] + [-1] * pad,
        contributions=[v for _, _, v in entries] + [INF] * pad,
        b=b + tail, lower=lo + tail, upper=hi + tail, seed=(seed or [0] * n) + tail,
    )
    return data, (entries, target, n, code, steps)


def cases(single):
    other = slot([(0, 0, 2)], [4], [-3], [3], [2], steps=1)

    def frame(label, case, neighbor=other):
        if single:
            data = {k: v for k, v in case[0].items() if k != "orders"}
            refs = (case[1],)
        else:
            data = {k: v + neighbor[0][k] for k, v in case[0].items()}
            refs = (case[1], neighbor[1])
        if label == "release":
            data["seed"] = None  # copy the preceding successful solution
        return label, data, refs

    h3 = [(0, 0, 4), (0, 1, 1), (1, 0, 1), (1, 1, 3), (1, 2, 1), (2, 1, 1), (2, 2, 2)]
    lo, hi = [-INF, -INF, -1], [1, INF, -1]
    hit = slot(h3, [8, 6, 1], lo, hi, [1, 2, -1], steps=1)
    yield frame("hit", hit)
    yield frame("release", slot(h3, [-3, 1, 1], lo, hi, [-1, 1, -1]), slot([(0, 0, 2)], [4], [-3], [3], [2], steps=0))

    # Unsorted input with a repeated diagonal. Pad the fixed-order system by an independent identity.
    h2 = [(0, 1, 1), (1, 1, 2), (0, 0, 3), (1, 0, 1), (0, 0, -1)]
    tail = [0] if single else []
    if single:
        h2.append((2, 2, 1))

    def problem(target, lower=(0, 0), upper=(INF, INF), seed=(0, 0), **kw):
        return slot(h2, [-1, 2] + tail, list(lower) + tail, list(upper) + tail, target + tail,
                    seed=list(seed) + tail, **kw)

    yield frame("nonnegative", problem([0, 1], steps=1))
    yield frame("clip", problem([0, 5/3], seed=(-4/3, 5/3), cap=0, steps=0, code=1))
    yield frame("exact", problem([0, 1], seed=(-9, 1), cap=0, steps=0))
    yield frame("free", problem([-4/3, 5/3], lower=(-INF, -INF)))
    yield frame("limit", problem([-0.5, 1.25], lower=(-INF, -INF), cap=1, steps=1, code=1))
    yield frame("box", problem([0, 0.5], upper=(2, 0.5), steps=1))
    yield frame("conflict", problem([], lower=(1, 0), upper=(0, INF), steps=0, code=2))
    yield frame("infinity", problem([], lower=(INF, 0), steps=0, code=2))
    yield frame("nan", problem([], upper=(math.nan, INF), steps=0, code=2))
    yield frame("upstream", problem([], prior=9, steps=0, code=5))
    if not single:
        yield frame("exchange", other, hit)
        yield frame("disabled", slot([], [], [], [], [], code=6, steps=0), hit)
    yield frame("recover", hit)


def check(label, data, refs, out, dtype):
    tol = 1e-5 if dtype == "f32" else 1e-12
    eps = tol * 2
    errors = [0.0] * 5

    def compare(index, a, b):
        delta = abs(a - b)
        assert delta < eps, (label, index, a, b)
        errors[index] = max(errors[index], delta)

    for s, (entries, expected, n, code, steps) in enumerate(refs):
        vec = slice(3*s, 3*s+3)
        x, g, product = (out[k][vec] for k in ("x", "gradient", "product"))
        if data["prior"][s]:
            assert out["assembled"][s] != 0
        else:
            assert out["assembled"][s] == (6 if code == 6 else 0), (label, s, out)
        assert out["status"][s] == code and out["verified"][s] == (6 if code == 6 else 5 if code else 0), (label, s, out)
        assert 0 <= out["steps"][s] <= data["limit"][s]
        if steps is not None:
            assert out["steps"][s] == steps, (label, s, out)
        if code:
            assert product == [0] * 3
        if code >= 2:
            assert x == g == [0] * 3 and out["error"][s] == -1
            continue
        assert x[n:] == g[n:] == product[n:] == [0] * (3 - n)
        violation = 0.0
        for i in range(n):
            j = s * 3 + i
            lo, hi = data["lower"][j], data["upper"][j]
            assert math.isfinite(x[i]) and lo <= x[i] <= hi
            compare(0, x[i], expected[i])
            hx = math.fsum(v * x[c] for r, c, v in entries if r == i)
            grad = hx - data["b"][j]
            compare(1, g[i], grad)
            if not code:
                compare(3, product[i], hx)
            # One-sided directional derivatives. A lock has no feasible direction.
            if x[i] > lo:
                violation = max(violation, grad)
            if x[i] < hi:
                violation = max(violation, -grad)
        compare(2, out["error"][s], violation)
        assert (0 <= out["error"][s] <= tol) == (violation <= tol) == (code == 0), (label, s, violation, out)
        if not code:
            errors[4] = max(errors[4], violation)
    print("CHECK", label, dtype, *errors, out["status"], out["verified"], out["steps"],
          out["x"], out["gradient"], out["product"], out["error"], flush=True)


def replay(runtime, module, dtype, single):
    name = "single" if single else "batch"
    plan = module.execution_plan(name)
    indices, vectors = layout(single)
    a = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
    a.update({k: runtime.ndarray(dtype, n) for k, n in vectors.items()})
    fmt = "d" if dtype == "f64" else "f"
    for key, size in {**indices, **vectors}.items():
        a[key].write(array("i" if key in indices else fmt, [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        {k: v for k, v in a.items() if k != "lower"},
        dict(a, upper=runtime.ndarray("f32" if dtype == "f64" else "f64", vectors["upper"])),
        dict(a, lower=runtime.ndarray(dtype, vectors["lower"] - 1)),
        dict(a, error=runtime.ndarray(dtype, vectors["error"] + 1)),
        dict(a, upper=a["lower"]),
        dict(a, gradient=a["seed"]),
        dict(a, x=a["gradient"]),
        dict(a, status=a["limit"]),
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
        for label, data, codes in cases(single):
            for key, items in data.items():
                if key == "seed" and items is None:
                    a[key].write(a["x"].read())
                else:
                    a[key].write(array("i" if key in indices else fmt, items))
            saved = {k: a[k].read() for k in data}
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            assert saved == {k: a[k].read() for k in data}
            check(label, data, codes, out, dtype)
        assert call.info["launches"] == len(list(cases(single)))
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
                replay(runtime, module, dtype, single)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
