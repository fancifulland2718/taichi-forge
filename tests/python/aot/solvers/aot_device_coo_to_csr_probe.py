"""Check both assembly plans from the raw coordinates with a Runtime-only installation."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def layout(rectangular):
    slots = 1 if rectangular else 3
    indices = dict(
        raw_rows=9 * slots, raw_cols=9 * slots, source=2 * slots, prior=slots,
        rows=4 * slots, columns=7 * slots, states=2 * slots, upstream=slots,
    )
    vectors = dict(contributions=9 * slots, values=7 * slots)
    if rectangular:
        indices.update(forward=1, transpose=1)
        vectors.update(v=4, jv=3, normal=4)
    else:
        indices.update(generate=1, orders=3, limit=3, status=3, steps=3, verified=3)
        vectors.update(weights=2, b=9, x=9, residual=9, workspace=36, product=9, saved=9)
    return indices, vectors


def raw(entries):
    tail = 9 - len(entries)
    return dict(
        raw_rows=[r for r, _, _ in entries] + [2**31 - 1] * tail,
        raw_cols=[c for _, c, _ in entries] + [-1] * tail,
        contributions=[v for _, _, v in entries] + [math.inf] * tail,
        source=[len(entries), 0], prior=[0],
    )


def slot(entries, rhs, limit=12):
    return dict(raw(entries), b=rhs + [math.inf] * (3 - len(rhs)), orders=[len(rhs)], limit=[limit])


def unit(*rhs, limit=1):
    return slot([(i, i, 1) for i in reversed(range(len(rhs)))], list(rhs), limit)


def batch(*systems, generate=0):
    data = {k: [v for s in systems for v in s[k]] for k in systems[0]}
    return dict(data, generate=[generate], weights=[1, 1])


FULL = [(r, c, 1) for c in range(3) for r in range(3)]
RECT = [(2, 3, 1), (0, 2, 0.25), (2, 1, 1), (0, 0, -1), (2, 2, -2), (0, 2, 0.75)]


def cases(rectangular, dtype="f64"):
    large = 2.0**(1023 if dtype == "f64" else 127)
    overflow = [(0, 0, large), (0, 0, large), (0, 0, -large)]
    if rectangular:
        def rect(items):
            return dict(raw(items), v=[1, 2, 4, 8])

        yield "rect", rect(RECT), [0]
        yield "empty", rect([]), [0]
        yield "precision", rect([(1, 0, 1), (1, 0, 2**-33), (1, 0, -1)]), [0]
        yield "reorder", rect([(1, 0, 1), (1, 0, -1), (1, 0, 2**-33)]), [0]
        yield "column", rect([(0, 4, 0)]), [2]
        yield "overflow", dict(rect(RECT), source=[6, 1]), [4]
        yield "upstream", dict(rect(RECT), prior=[1]), [5]
        yield "capacity", rect(FULL), [1]
        yield "sum", rect(overflow), [3]
        yield "restored", rect(RECT[::-1]), [0]
        return

    first = slot([], [1, 0, 0])
    changed = slot([(2, 0, -2), (0, 2, -2), (1, 1, 1), (0, 0, 1), (2, 2, 3), (0, 0, 2)], [1, 0, 0])
    pair = unit(2, 3)
    disabled = dict(slot([], []), prior=[1], source=[-1, 1])
    yield "first", batch(first, unit(5), pair, generate=1), [0, 0, 0]
    yield "limited", batch(dict(changed, limit=[1]), slot(FULL, [1, 1, 1]), unit(4)), [0, 1, 0]
    yield "range", batch(changed, slot([(1, 0, 0)], [8]), slot([(0, 1, 0)], [1])), [0, 2, 2]
    yield "grow", batch(disabled, unit(6), unit(4, 3, limit=0)), [6, 0, 0]
    yield "upstream", batch(dict(changed, prior=[2]), unit(7), dict(pair, source=[2, 1])), [5, 0, 4]
    yield "order", batch(dict(changed, orders=[4]), dict(pair, source=[10, 0]), pair), [2, 4, 0]
    yield "invalid", batch(unit(2), slot(overflow, [1]), slot([(0, 0, math.inf)], [1])), [0, 3, 3]
    yield "empty", batch(slot([], [1]), unit(8), disabled), [0, 0, 6]
    yield "recover", batch(changed, pair, unit(8)), [0, 0, 0]


def reference(data, s, dtype):
    # Accumulate in input order with one storage-width rounding per addition.
    fmt = "d" if dtype == "f64" else "f"
    totals = {}
    for j in range(9 * s, 9 * s + data["source"][2 * s]):
        key = data["raw_rows"][j], data["raw_cols"][j]
        totals[key] = array(fmt, [totals.get(key, 0) + data["contributions"][j]])[0]
    return totals


def solve(rows, b):
    # Independent partial pivoting in host double precision (at most 3x3).
    a = [row + [rhs] for row, rhs in zip(rows, b)]
    for i in range(len(a)):
        pivot = max(range(i, len(a)), key=lambda j: abs(a[j][i]))
        a[i], a[pivot] = a[pivot], a[i]
        a[i] = [v / a[i][i] for v in a[i]]
        for j in range(len(a)):
            if i != j:
                a[j] = [u - a[j][i] * v for u, v in zip(a[j], a[i])]
    return [row[-1] for row in a]


def check(name, data, codes, out, saved, dtype="f64"):
    rectangular = "v" in data
    if not rectangular and data["generate"][0]:
        # Independent device emitter contract for two unit-weight edges.
        data = {k: v[:] for k, v in data.items()}
        data["source"][:2] = [9, 0]
        data["raw_rows"][:9] = [0, 1, 1, 2, 0, 1, 1, 2, 0]
        data["raw_cols"][:9] = [1, 2, 0, 1, 0, 1, 1, 2, 0]
        data["contributions"][:9] = [-1, -1, -1, -1, 1, 1, 2, 2, 1]
    for key, vector in data.items():
        assert out[key] == vector, (name, key, out[key], vector)
    assert out["upstream"] == codes, (name, out["upstream"], codes)
    for s, code in enumerate(codes):
        totals = {} if code else reference(data, s, dtype)
        keys = sorted(totals)
        nnz = len(keys)
        offsets = [sum(r < i for r, _ in keys) for i in range(4)]
        prefix = slice(s * 7, (s + 1) * 7)
        assert out["states"][2 * s:2 * s + 2] == [nnz, int(bool(code))]
        assert out["rows"][4 * s:4 * s + 4] == offsets
        assert out["columns"][prefix] == [c for _, c in keys] + [-1] * (7 - nnz)
        assert out["values"][prefix] == [totals[k] for k in keys] + [0] * (7 - nnz)
        if rectangular:
            assert out["forward"] == out["transpose"] == [5 if code else 0]
            jv = [math.fsum(v * data["v"][j] for (i, j), v in totals.items() if i == r) for r in range(3)]
            normal = [math.fsum(v * jv[i] for (i, j), v in totals.items() if j == c) for c in range(4)]
            assert out["jv"] == jv and out["normal"] == normal, (name, out)
            print(name, code, nnz, offsets, out["values"], jv, normal)
            continue

        status = 6 if code == 6 else 5 if code else 0
        if not code and nnz == 0:
            status = 3  # Valid empty assembly, no positive Jacobi diagonal.
        if (name, s) in (("limited", 0), ("grow", 2)):
            status = 1
        assert out["status"][s] == status, (name, s, out)
        assert out["verified"][s] == (6 if status == 6 else 5 if status else 0)
        sl = slice(s * 3, s * 3 + 3)
        assert out["saved"][sl] == (saved[sl] if status else out["x"][sl])
        if status:
            assert out["product"][sl] == [0] * 3
        steps = out["steps"][s]
        if status >= 2:
            assert steps == 0 and out["x"][sl] == out["residual"][sl] == [0] * 3
            continue
        n = data["orders"][s]
        for key in ("x", "product", "residual"):
            assert out[key][sl][n:] == [0] * (3 - n)
        rows = [[totals.get((i, j), 0) for j in range(n)] for i in range(n)]
        b = data["b"][sl][:n]
        x = out["x"][sl][:n]
        ax = [math.fsum(v * u for v, u in zip(row, x)) for row in rows]
        r = [v - u for v, u in zip(b, ax)]
        norm = math.hypot(*r)
        threshold = 1e-13 if dtype == "f64" else 2e-5
        eps = 1e-14 if dtype == "f64" else 3e-6
        assert math.dist(out["residual"][sl][:n], r) <= eps
        assert 0 <= steps <= data["limit"][s]
        if status == 0:
            assert norm <= threshold and math.dist(x, solve(rows, b)) <= threshold
            assert math.dist(out["product"][sl][:n], ax) <= eps
        else:
            assert steps == data["limit"][s] and norm > threshold
        if name == "grow" and s == 2:
            assert x == [4, 0] and r == [0, 3]
        print(name, s, code, status, nnz, offsets, x, "norm", norm, "saved", out["saved"][sl])


def replay(runtime, module, rectangular, dtype):
    name = "rectangular" if rectangular else "batch"
    plan = module.execution_plan(name)
    indices, vectors = layout(rectangular)
    a = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
    a.update({k: runtime.ndarray(dtype, n) for k, n in vectors.items()})
    fmt = "d" if dtype == "f64" else "f"
    for key, size in {**indices, **vectors}.items():
        a[key].write(array("i" if key in indices else fmt, [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        dict(a, values=runtime.ndarray("f32" if dtype == "f64" else "f64", vectors["values"])),
        dict(a, columns=runtime.ndarray("i32", indices["columns"] - 1)),
        dict(a, raw_rows=a["raw_cols"]),
        dict(a, source=a["states"]),
        dict(a, prior=a["upstream"]),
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
        saved = [0.0] * 9
        if not rectangular:
            a["saved"].write(array(fmt, saved))
        for label, data, codes in cases(rectangular, dtype):
            for key, items in data.items():
                a[key].write(array("i" if key in indices else fmt, items))
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            check(label, data, codes, out, saved, dtype)
            saved = out.get("saved")
        assert call.info["launches"] == len(list(cases(rectangular, dtype)))
        assert call.info["dispatch_count"] == (3 if rectangular else 5)
        print(runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f64"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module, False, dtype)
            replay(runtime, module, True, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
