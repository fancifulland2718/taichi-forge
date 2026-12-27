"""Check block assembly and MINRES in a fresh process with only the matching Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = ("block", "swap", "mirror")


def shapes(name):
    if name == "block":
        tables = dict(m=(3, 6), k=(3, 7), a=(3, 9), j=(1, 4), h=(1, 2), s=(4, 14))
        dims = dict(mass=1, stiffness=1, constraint=1, lower=1, combined=1, assembled=1, applied=1,
                    limit=1, solved=1, iterations=1, coeff=2, rhs=4, seed=4, solution=4, residual=4, action=4, work=16)
    elif name == "swap":
        tables = dict(s=(2, 4))
        dims = dict(limit=1, solved=1, iterations=1, rhs=2, seed=2, solution=2, residual=2, work=8, prior=1)
    else:
        tables = dict(a=(3, 5), j=(2, 6), h=(2, 4), s=(5, 12))
        dims = dict(assembled=1)
    for p, (rows, cap) in tables.items():
        dims[p + "r"] = rows + 1
        dims[p + "j"] = dims[p + "v"] = cap
        dims["n" + p] = 2
    return {k: (n,) for k, n in dims.items()}


def storage(key, dtype="f32"):
    if key.endswith("v") or key in ("coeff", "rhs", "seed", "solution", "residual", "action", "work"):
        return dtype, "f" if dtype == "f32" else "d"
    return "i32", "i"


def pack(rows, prefix, capacity):
    offsets, columns, values = [0], [], []
    for row in rows:
        for j, x in row:
            columns.append(j)
            values.append(x)
        offsets.append(len(columns))
    count = len(columns)
    assert count <= capacity
    return {prefix + "r": offsets, prefix + "j": columns + [-1] * (capacity - count),
            prefix + "v": values + [math.nan] * (capacity - count), "n" + prefix: [count, 0]}


def block_frames():
    m = pack([[(0, 2)], [(1, 3), (2, 1)], [(1, 1), (2, 4)]], "m", 6)
    k = pack([[(0, 3), (1, -1), (2, -2)], [(0, -1), (1, 1)], [(0, -2), (2, 2)]], "k", 7)
    j = pack([[(0, 1), (1, -1)]], "j", 4)
    base = dict(m, **k, **j, **pack([[]], "h", 2), coeff=[1, 0.5], mass=[0], stiffness=[0], constraint=[0],
                lower=[0], seed=[0] * 4, limit=[12], rhs=[6.5, -3.5, 12, 3])
    yield "initial", base, 0
    yield "budget", dict(base, limit=[1]), 1
    yield "seed", dict(base, seed=[2, -1, 3, 2], limit=[0]), 0
    moved = dict(base, **pack([[(2, 1), (1, 1)]], "j", 4), **pack([[(0, -0.5)]], "h", 2), rhs=[4.5, -2.5, 11, 2.5])
    yield "move", moved, 0
    yield "duplicate", dict(moved, **pack([[(2, 2), (1, 1), (2, -1)]], "j", 4),
                            **pack([[(0, 1), (0, -1.5)]], "h", 2)), 0
    yield "diagonal", dict(base, **pack([[(0, 2)], [(1, 3)], [(2, 4)]], "m", 6),
                           **pack([[], [], []], "k", 7), coeff=[1, 1], rhs=[6, -5, 12, 3]), 0
    yield "fill", dict(moved, **pack([[(0, 1), (1, 0), (2, 1)]], "j", 4)), 6
    yield "mass", dict(base, mass=[1]), 5
    yield "constraint", dict(base, constraint=[1]), 5
    yield "lower", dict(base, lower=[2], nj=[9, 0]), 5
    yield "count", dict(base, nh=[0, 1]), 1
    yield "offset", dict(base, jr=[0, 3]), 2
    yield "column", dict(base, jj=[0, 3, -1, -1]), 3
    yield "value", dict(base, jv=[1, math.inf, 0, 0]), 4
    yield "repaired", base, 0


def frames(name, dtype="f32"):
    if name == "block":
        yield from block_frames()
    elif name == "swap":
        base = dict(pack([[(1, 1)], [(0, 1)]], "s", 4), prior=[0], limit=[2], seed=[0, 0], rhs=[1, 0])
        yield "one", dict(base, limit=[1]), 1
        yield "two", base, 0
        yield "exact", dict(base, limit=[0], seed=[0, 1]), 0
        yield "warm", dict(base, limit=[0], seed=[2, 3]), 1
        yield "shift", dict(base, seed=[0.5, 1]), 0
        yield "negative", dict(base, limit=[1], rhs=[-2, 0], **pack([[(0, -2)], [(1, 1)]], "s", 4)), 0
        yield "duplicate", dict(base, **pack([[(1, 3), (1, -2)], [(0, 1)]], "s", 4)), 0
        yield "empty", dict(base, **pack([[], []], "s", 4)), 6
        yield "prior", dict(base, prior=[1], ns=[-1, 0]), 5
        yield "count", dict(base, ns=[-1, 0]), 4
        yield "limit", dict(base, limit=[-1]), 2
        yield "nonfinite", dict(base, seed=[math.nan, 1]), 2
        big = 2.0**(100 if dtype == "f32" else 700)
        yield "range", dict(base, seed=[big, big], sv=[big, big, 0, 0]), 3
        yield "repaired", base, 0
    else:
        a = pack([[(0, 2)], [], [(2, 3)]], "a", 5)
        j = pack([[(2, 1), (0, 2), (2, -1)], [(1, -1), (1, 2), (0, 0)]], "j", 6)
        h = pack([[(1, -2)], [(0, -2)]], "h", 4)
        yield "initial", dict(a, **j, **h), 0
        yield "empty", dict(pack([[], [], []], "a", 5), **pack([[], []], "j", 6), **pack([[], []], "h", 4)), 0
        yield "short", dict(a, **j, **pack([[(0, 1), (1, -2)], [(0, -2), (1, 1)]], "h", 4)), 6
        yield "repaired", dict(a, **pack([[], [(0, 1), (2, 2)]], "j", 6), **h), 0


def matrix(data, prefix, n):
    """Collapse duplicate input columns while keeping presence distinct from value."""
    off, js, vs = (data[prefix + k] for k in "rjv")
    rows = []
    for lo, hi in zip(off, off[1:]):
        rows.append({j: math.fsum(x for k, x in zip(js[lo:hi], vs[lo:hi]) if j == k)
                     for j in range(n) if j in js[lo:hi]})
    return rows


def combine(a, b, factors):
    return [{j: factors[0] * x.get(j, 0) + factors[1] * y.get(j, 0) for j in x.keys() | y.keys()}
            for x, y in zip(a, b)]


def action(row, x):
    return math.fsum(v * x[j] for j, v in row.items())



def block_rows(a, j, h):
    n = len(a)
    top = [dict(row) for row in a]
    for i, row in enumerate(j):
        for k, v in row.items():
            top[k][n + i] = v
    bottom = [dict(row) for row in j]
    for i, row in enumerate(h):
        bottom[i].update({n + k: v for k, v in row.items()})
    return top + bottom


def check(name, label, dtype, data, code):
    tol = 2e-5 if dtype == "f32" else 2e-12

    def close(actual, expected):
        assert len(actual) == len(expected)
        for x, y in zip(actual, expected):
            assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), (name, label, x, y)

    def table(prefix, status, rows, error):
        assert data[status] == [error], (label, status, data[status], error)
        offsets, js, vs = [0], [], []
        for row in rows:
            if not error:
                for k, v in sorted(row.items()):
                    js.append(k)
                    vs.append(v)
            offsets.append(len(js))
        count = len(js)
        assert data["n" + prefix] == [count, int(error != 0)]
        assert data[prefix + "r"] == offsets
        assert data[prefix + "j"] == js + [-1] * (len(data[prefix + "j"]) - count)
        close(data[prefix + "v"][:count], vs)
        assert not any(data[prefix + "v"][count:])

    upper, lower = 0.0, 0.0
    if name != "swap":
        error = 0 if label == "budget" else code
        if name == "block":
            a = combine(matrix(data, "m", 3), matrix(data, "k", 3), data["coeff"])
            table("a", "combined", a, 5 if label == "mass" else 0)
        else:
            a = matrix(data, "a", 3)
        if error:
            rows = [{}] * (4 if name == "block" else 5)
        else:
            j = matrix(data, "j", 3)
            h = matrix(data, "h", len(j))
            rows = block_rows(a, j, h)
        table("s", "assembled", rows, error)
        if not error:
            actual = matrix(data, "s", len(rows))
            for i, row in enumerate(j):
                for k in row:
                    assert actual[k][3 + i] == actual[3 + i][k]
        if name == "block" and error:
            code = 5
    if name != "mirror":
        x, rhs, steps = data["solution"], data["rhs"], data["iterations"][0]
        assert data["solved"] == [code], (name, label, data["solved"], code)
        if code >= 2:
            assert not any(x + data["residual"]) and steps == 0
        else:
            if name == "block":
                # Form both actions from the original blocks, independent of the emitted CSR.
                y = [action(row, x) + j[0].get(i, 0) * x[3] for i, row in enumerate(a)]
                y.append(action(j[0], x) + h[0].get(0, 0) * x[3])
            else:
                rows = matrix(data, "s", 2)
                y = [action(row, x) for row in rows]
            r = [b - z for b, z in zip(rhs, y)]
            close(data["residual"], r)
            if code == 0:
                upper = math.hypot(*r[:-1])
                lower = abs(r[-1])
                assert math.hypot(*r) <= tol and steps <= data["limit"][0]
                if name == "block":
                    multiplier = -1 if label in ("move", "duplicate") else 2
                    close(x, [2, -1, 3, multiplier])
                    close(data["action"], y)
                else:
                    close(x, [1, 0] if label == "negative" else [0, 1])
            else:
                assert steps == data["limit"][0] and math.hypot(*r) > tol
                if name == "block":
                    # One Krylov step minimizes ||b - t S b||.
                    sb = [action(row, rhs) for row in rows]
                    scale = math.fsum(u * v for u, v in zip(rhs, sb)) / math.fsum(v * v for v in sb)
                    close(x, [scale * b for b in rhs])
                else:
                    close(x, data["seed"])
            if name == "swap":
                assert steps == {"one": 1, "two": 2, "warm": 0, "exact": 0, "shift": 2, "negative": 1,
                                 "duplicate": 2, "repaired": 2}[label]
        if name == "block":
            assert data["applied"] == [5 if code else 0]
            if code:
                assert not any(data["action"])
    print("CHECK", name, label, dtype, data["ns"][0], code, upper, lower, data.get("solution", []))


def replay(runtime, module, name, dtype):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k, dtype)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k, dtype)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    invalid = [dict(sv=runtime.ndarray("i32", layout["sv"])), dict(sr=runtime.ndarray("i32", (2,)))]
    if name != "mirror":
        invalid.extend([dict(solution=a["seed"]), dict(work=runtime.ndarray(dtype, (1,))),
                        dict(iterations=a["limit"]), dict(residual=a["rhs"])])
    if name != "swap":
        invalid.extend([dict(ns=a["nj"]), dict(nh=a["na"]), dict(hj=runtime.ndarray("i32", (1,)))])
    if name == "block":
        invalid.extend([dict(assembled=a["lower"]), dict(constraint=a["combined"]), dict(action=a["solution"])])
    for replacement in invalid:
        try:
            with plan.prepare(module, dict(a, **replacement)):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible CSR bindings")

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        cases = list(frames(name, dtype))
        for label, inputs, codes in cases:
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
        assert call.info["launches"] == len(cases)
        assert call.info["dispatch_count"] == (4 if name == "block" else 1)
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="block"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in PLANS if mode == "all" else ("block",):
                replay(runtime, module, name, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
