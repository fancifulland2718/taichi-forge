"""Check a variable block batch in an independent Runtime process."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INDICES = dict(shapes=2, orders=1, rows=5, columns=8, states=2, assembled=1, limit=1, status=1, steps=1, verified=1)
VECTORS = dict(values=8, b=4, seed=4, x=4, residual=4, workspace=16, product=4)
for prefix in "ajh":
    INDICES.update({prefix + "r": 3, prefix + "c": 4, prefix + "s": 2, prefix + "prior": 1})
    VECTORS[prefix + "v"] = 4


def slot(n, m, a, j, h, b, solution, *, seed=None, limit=10, codes=(0, 0), steps=None):
    def vector(v):
        return v + [math.inf] * (4 - len(v))

    def pad(v, count):
        return v + [-1] * (count - len(v))

    data = dict(shapes=[n, m], limit=[limit], b=vector(b), seed=vector(seed or [0] * (n + m)))
    for name, rows in zip("ajh", (a, j, h)):
        offsets, cols, values = [0], [], []
        for row in rows:
            for col, value in row:
                cols.append(col)
                values.append(value)
            offsets.append(len(cols))
        data[name + "r"] = pad(offsets, 3)
        data[name + "c"] = pad(cols, 4)
        data[name + "v"] = vector(values)
        data[name + "s"] = [len(cols), 0]
        data[name + "prior"] = [0]
    return data, (solution, codes, steps)


def cases():
    def frame(label, first, second):
        return label, {k: first[0][k] + second[0][k] for k in first[0]}, (first[1], second[1])

    a = [[(0, 2)], [(1, 3)]]
    j = [[(1, 0.25), (0, 1), (1, 0.75)]]
    hard = slot(2, 1, a, j, [[]], [5, 9, 3], [1, 2, 3])
    soft = slot(2, 1, a, j, [[(0, -1)]], [5, 9, 3], [20/11, 28/11, 15/11])
    swap = slot(1, 1, [[]], [[(0, 1)]], [[]], [1, 0], [0, 1], limit=2, steps=2)
    one = slot(1, 1, [[]], [[(0, 1)]], [[]], [1, 0], [0, 0], limit=1, codes=(0, 1), steps=1)
    free = slot(2, 0, a, [], [], [5, 9], [2.5, 3])
    warm = slot(2, 1, a, j, [[]], [5, 9, 3], [1, 2, 3], seed=[1, 2, 3], limit=0, steps=0)
    two = slot(1, 2, [[(0, 2)]], [[(0, 1)], [(0, 2)]], [[(1, 1)], [(0, 1), (1, -2)]],
               [2, 0, 6], [1, 2, -1])
    full = [[(1, 1), (0, 2)], [(1, 3), (0, 1)]]
    overflow = slot(2, 2, full, full, full, [1] * 4, None, codes=(1, 5))
    off = slot(0, 0, [], [], [], [], None, codes=(6, 6))
    yield frame("hard", hard, swap)
    yield frame("soft", soft, swap)
    yield frame("free", free, swap)
    yield frame("rhs", slot(2, 0, a, [], [], [2, -3], [1, -1]), swap)
    yield frame("limit", hard, one)
    yield frame("warm", warm, swap)
    yield frame("exchange", swap, two)
    yield frame("disabled", off, free)
    yield frame("capacity", overflow, swap)
    yield frame("upstream", (dict(hard[0], jprior=[3]), (None, (5, 5), 0)), soft)
    yield frame("invalid", (dict(hard[0], jc=[2, 0, 1, -1]), (None, (2, 5), 0)), swap)
    yield frame("recover", hard, swap)


INPUTS = tuple(next(cases())[1])


def check(label, data, refs, out, dtype):
    eps = 4e-5 if dtype == "f32" else 4e-12
    errors = [0.0] * 5

    def compare(index, a, b):
        delta = abs(a - b)
        assert delta < eps, (label, index, a, b)
        errors[index] = max(errors[index], delta)

    for s, (expected, (assembly, code), steps) in enumerate(refs):
        pair = slice(2*s, 2*s+2)
        vec = slice(4*s, 4*s+4)
        n, m = data["shapes"][pair]
        size = n + m
        assert out["orders"][s] == size and out["assembled"][s] == assembly, (label, s, out)
        assert out["status"][s] == code and out["verified"][s] == (6 if code == 6 else 5 if code else 0)
        if steps is not None:
            assert out["steps"][s] == steps
        x, residual, product = (out[k][vec] for k in ("x", "residual", "product"))
        offsets = out["rows"][5*s:5*s+5]
        columns, values = (out[k][8*s:8*s+8] for k in ("columns", "values"))
        if code:
            assert product == [0] * 4
        if assembly:
            assert out["states"][pair] == [0, 1] and offsets == [0] * 5
            assert columns == [-1] * 8 and values == [0] * 8
            assert x == residual == [0] * 4
            continue

        # Reconstruct the two block equations from input rows, independently
        # of the device's output count, transpose and duplicate handling.
        rows = [{} for _ in range(size)]

        def add(i, j, a):
            rows[i][j] = rows[i].get(j, 0) + a

        for p, count, dr, dc in (("a", n, 0, 0), ("j", m, n, 0), ("h", m, n, n)):
            for r in range(count):
                lo, hi = data[p + "r"][3*s+r:3*s+r+2]
                for k in range(4*s+lo, 4*s+hi):
                    j, a = data[p + "c"][k], data[p + "v"][k]
                    add(dr + r, dc + j, a)
                    if p == "j":
                        add(j, n + r, a)
        used = 0
        for i, row in enumerate(rows):
            assert offsets[i] == used
            for j in sorted(row):
                assert columns[used] == j and values[used] == row[j]
                used += 1
            compare(0, x[i], expected[i])
            ax = math.fsum(v * x[j] for j, v in row.items())
            rhs = data["b"][4*s+i]
            compare(1, residual[i], rhs - ax)
            if code == 0:
                compare(2 if i < n else 3, ax, rhs)
                compare(4, product[i], ax)
        assert out["states"][pair] == [used, 0] and offsets[size:] == [used] * (5 - size)
        assert columns[used:] == [-1] * (8 - used) and values[used:] == [0] * (8 - used)
        assert x[size:] == residual[size:] == product[size:] == [0] * (4 - size)
        if code == 1:
            assert residual[:size] == [1, 0]
        else:
            assert math.hypot(*residual) <= (2e-5 if dtype == "f32" else 2e-12)
    print("CHECK", label, dtype, *errors, out["status"], out["verified"], out["steps"], out["x"], out["product"])


def replay(runtime, module, dtype):
    plan = module.execution_plan("block")
    indices, vectors = ({k: n * 2 for k, n in d.items()} for d in (INDICES, VECTORS))
    a = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
    a.update({k: runtime.ndarray(dtype, n) for k, n in vectors.items()})
    fmt = "d" if dtype == "f64" else "f"
    for key, size in {**indices, **vectors}.items():
        a[key].write(array("i" if key in indices else fmt, [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        dict(a, jv=runtime.ndarray("f32" if dtype == "f64" else "f64", vectors["jv"])),
        dict(a, hc=runtime.ndarray("i32", indices["hc"] - 1)),
        dict(a, orders=a["assembled"]),
        dict(a, shapes=a["states"]),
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
        for label, data, codes in cases():
            for key, items in data.items():
                a[key].write(array("i" if key in indices else fmt, items))
            saved = {k: a[k].read() for k in INPUTS}
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            assert saved == {k: a[k].read() for k in INPUTS}
            check(label, data, codes, out, dtype)
        assert call.info["launches"] == len(list(cases()))
        assert call.info["dispatch_count"] == 3
        print("PLAN", runtime.arch, dtype, call.info)


def main(arch, path, dtype="f32"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
