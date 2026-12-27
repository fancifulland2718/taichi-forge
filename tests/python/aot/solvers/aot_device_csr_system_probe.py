"""Independent small dense references and Runtime-only replay for sparse system assembly."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = ("system", "union", "short", "boundary")


def shapes(name):
    if name == "system":
        sizes = dict(t=6, m=6, k=7, c=9, e=9)
        dims = dict(prior=1, other=1, gram=1, combined=1, eliminated=1, limit=1, solved=1, iterations=1,
                    fixed=3, coeff=2, diagonal=3, rhs=3, given=3, corrected=3, solution=3, residual=3, work=12)
    elif name == "boundary":
        sizes = dict(c=6, e=3)
        dims = dict(prior=1, eliminated=1, fixed=3, rhs=3, given=3, corrected=3)
    else:
        sizes = dict(a=6, b=5, c=5 if name == "short" else 6)
        dims = dict(prior=1, other=1, combined=1, coeff=2)
    for p, cap in sizes.items():
        dims[p + "r"] = 4 if name in ("system", "boundary") else 3
        dims[p + "j"] = dims[p + "v"] = cap
        dims["s" + p] = 2
    return {k: (n,) for k, n in dims.items()}


def storage(key, dtype="f32"):
    if key.endswith("v") or key in ("coeff", "diagonal", "rhs", "given", "corrected", "solution", "residual", "work"):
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
            prefix + "v": values + [math.nan] * (capacity - count), "s" + prefix: [count, 0]}


def system_frames():
    t = pack([[(0, 1)], [(0, -0.5), (1, 0.5)], [(0, -2), (2, 2)]], "t", 6)
    m = pack([[(0, 2)], [(1, 3), (2, 1)], [(1, 1), (2, 4)]], "m", 6)
    base = dict(t, **m, diagonal=[0, 4, 0.5], coeff=[1, 0.5], prior=[0], other=[0], limit=[12],
                rhs=[0, -1.5, 12], fixed=[1, 0, 0], given=[2, math.nan, math.nan])
    yield "initial", base, 0
    yield "move", dict(base, fixed=[0, 1, 0], given=[math.nan, -2, math.nan]), 0
    yield "free", dict(base, fixed=[0] * 3, given=[math.nan] * 3), 0
    yield "weight", dict(base, coeff=[2, 0], diagonal=[1, 2, 1]), 0
    yield "mass", dict(base, **pack([[], [], []], "t", 6), diagonal=[math.nan] * 3), 0
    diag = pack([[(0, 1)], [(1, 3)], [(2, 4)]], "m", 6)
    yield "diagonal", dict(base, **diag, coeff=[1, 1]), 0
    empty = dict(base, **pack([[], [], []], "t", 6), **pack([[], [], []], "m", 6))
    yield "all", dict(empty, fixed=[1, 1, 1], given=[-1, 0, 3]), 0
    yield "upstream", dict(base, prior=[2]), 5
    yield "other", dict(base, other=[7]), 5
    yield "coefficient", dict(base, coeff=[math.inf, 0]), 4
    yield "mask", dict(base, fixed=[1, 0, -1]), 7
    yield "given", dict(base, given=[math.inf, 2, 1]), 4
    yield "rhs", dict(base, rhs=[4, 5, math.nan]), 4
    yield "repaired", base, 0


def boundary_frames(huge):
    # A duplicate prescribed column, a missing diagonal and a free duplicate.
    c = pack([[(2, 4)], [(1, 5), (0, 3), (0, -1), (1, -5)], [(2, 2)]], "c", 6)
    base = dict(c, prior=[0], fixed=[1, 0, 0], given=[2, math.nan, math.nan], rhs=[math.nan, 6, 5])
    yield "initial", base, 0
    yield "short", dict(base, fixed=[0] * 3, rhs=[0, 6, 5]), 6
    yield "empty", dict(base, **pack([[], [], []], "c", 6), fixed=[0] * 3, rhs=[1, 2, 3]), 0
    yield "all", dict(base, fixed=[1] * 3, given=[-3, 1, 2], rhs=[math.nan] * 3), 0
    yield "column", dict(base, cj=[3, 1, 0, 0, 1, 2]), 3
    yield "mask", dict(base, fixed=[2, 0, 0]), 7
    yield "overflow", dict(base, cv=[4, 5, huge, -1, -5, 2], given=[huge, 0, 0]), 4
    yield "ignored_row", dict(base, cv=[math.inf, 5, 3, -1, -5, 2]), 4
    yield "repaired", base, 0


def frames(name, dtype="f32"):
    huge = 2.0**(100 if dtype == "f32" else 700)
    if name == "system":
        yield from system_frames()
        return
    if name == "boundary":
        yield from boundary_frames(huge)
        return
    a = pack([[(2, 3), (0, 1), (2, -1)], [(1, -1), (2, 1)]], "a", 6)
    b = pack([[(2, 4), (1, 2)], [(1, -2), (0, 3)]], "b", 5)
    base = dict(a, **b, coeff=[2, -1], prior=[0], other=[0])
    yield "initial", base, 6 if name == "short" else 0
    if name == "union":
        yield "zero", dict(base, coeff=[0, 0]), 0
        yield "right", dict(base, other=[8], sa=[-1, 0]), 5
        yield "left", dict(base, prior=[3]), 5
        yield "count", dict(base, sb=[6, 0]), 1
        yield "flag", dict(base, sa=[5, 1]), 1
        yield "offset", dict(base, br=[0, 5, 4]), 2
        yield "column", dict(base, aj=[2, 0, 2, 1, 4, -1]), 3
        yield "active", dict(base, coeff=[1, 0], bv=[4, 2, -2, math.nan, 0]), 4
        for label, value in (("overflow", huge), ("underflow", 1 / huge)):
            yield label, dict(base, coeff=[value, 1], av=[value, 1, -1, -1, 1, 0]), 4
    yield "empty", dict(base, **pack([[], []], "a", 6), **pack([[], []], "b", 5)), 0
    yield "repaired", dict(base, **pack([[], [(3, 0), (0, 1)]], "a", 6), coeff=[1 + 2**-32, 1]), 0


def matrix(data, prefix, n):
    """Collapse duplicate input columns while keeping presence distinct from value."""
    off, js, vs = (data[prefix + k] for k in "rjv")
    rows = []
    for lo, hi in zip(off, off[1:]):
        rows.append({j: math.fsum(x for k, x in zip(js[lo:hi], vs[lo:hi]) if j == k)
                     for j in range(n) if j in js[lo:hi]})
    return rows


def gram(data):
    t = matrix(data, "t", 3)
    return [{j: math.fsum(d * row[i] * row[j] for row, d in zip(t, data["diagonal"]) if i in row and j in row)
             for j in range(3) if any(i in row and j in row for row in t)} for i in range(3)]


def combine(a, b, factors):
    return [{j: factors[0] * x.get(j, 0) + factors[1] * y.get(j, 0) for j in x.keys() | y.keys()}
            for x, y in zip(a, b)]


def action(row, x):
    return math.fsum(v * x[j] for j, v in row.items())


def eliminate(c, data):
    fixed = data["fixed"]
    g = [v if f else 0 for f, v in zip(fixed, data["given"])]
    rows = [{i: 1} if fixed[i] else {j: v for j, v in row.items() if not fixed[j]} for i, row in enumerate(c)]
    rhs = [g[i] if fixed[i] else data["rhs"][i] - action(row, g) for i, row in enumerate(c)]
    return rows, rhs


def solve(rows, rhs):
    # Dense Gaussian elimination only on the tiny positive definite reference systems.
    n = len(rows)
    a = [[row.get(j, 0) for j in range(n)] + [b] for row, b in zip(rows, rhs)]
    for i in range(n):
        d = a[i][i]
        assert d > 0
        a[i] = [v / d for v in a[i]]
        for j in range(n):
            if i != j:
                a[j] = [y - a[j][i] * x for x, y in zip(a[i], a[j])]
    return [row[-1] for row in a]


def check(name, label, dtype, data, code):
    tol = 2e-5 if dtype == "f32" else 2e-12

    def close(actual, expected):
        assert len(actual) == len(expected)
        for x, y in zip(actual, expected):
            assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), (name, label, x, y)

    def table(prefix, status, rows, error):
        assert data[status] == [error], (name, label, status, data[status], error)
        offsets, js, vs = [0], [], []
        for row in rows:
            if not error:
                for j, v in sorted(row.items()):
                    js.append(j)
                    vs.append(v)
            offsets.append(len(js))
        count = len(js)
        assert data["s" + prefix] == [count, int(error != 0)]
        assert data[prefix + "r"] == offsets
        assert data[prefix + "j"] == js + [-1] * (len(data[prefix + "j"]) - count)
        close(data[prefix + "v"][:count], vs)
        assert not any(data[prefix + "v"][count:])

    error, reaction = 0.0, []
    if name in ("union", "short"):
        c = [{}, {}] if code else combine(matrix(data, "a", 4), matrix(data, "b", 4), data["coeff"])
        table("c", "combined", c, code)
        if label == "initial" and not code:
            assert data["cv"] == [2, -2, 0, -3, 0, 2]
        if label == "repaired":
            assert data["cv"][2] == (4 + 2**-32 if dtype == "f64" else 4)
    else:
        if name == "system":
            gram_code = 5 if label == "upstream" else 0
            k = [{}] * 3 if gram_code else gram(data)
            table("k", "gram", k, gram_code)
            mix_code = code if label in ("upstream", "other", "coefficient") else 0
            c = [{}] * 3 if mix_code else combine(matrix(data, "m", 3), k, data["coeff"])
            table("c", "combined", c, mix_code)
            code = 5 if mix_code else code
        else:
            c = matrix(data, "c", 3)
        e, rhs = ([{}] * 3, [0] * 3) if code else eliminate(c, data)
        table("e", "eliminated", e, code)
        close(data["corrected"], rhs)
        if code:
            assert not any(data["corrected"])
        if name == "system":
            assert data["solved"] == [5 if code else 0]
            x = data["solution"]
            if code:
                assert data["iterations"] == [0] and not any(x + data["residual"])
            else:
                assert 0 < data["iterations"][0] <= data["limit"][0]
                expected = solve(e, rhs)
                close(x, expected)
                residual = [b - action(row, x) for row, b in zip(e, rhs)]
                close(data["residual"], residual)
                original = [action(row, x) - b for row, b in zip(c, data["rhs"])]
                free = []
                for i, f in enumerate(data["fixed"]):
                    if f:
                        close([x[i]], [data["given"][i]])
                        reaction.append(original[i])
                    else:
                        free.append(original[i])
                close(reaction, [action(c[i], expected) - data["rhs"][i] for i, f in enumerate(data["fixed"]) if f])
                error = math.hypot(*free)
                assert error <= tol and math.hypot(*residual) <= tol
                if label == "initial":
                    assert data["sc"] == [9, 0] and rhs == [2, -0.5, 14]
                    close(x, [2, -1, 3])
                    close(reaction, [4.5])
    print("CHECK", name, label, dtype, data["se" if "se" in data else "sc"][0], code, error, reaction)


def replay(runtime, module, name, dtype):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k, dtype)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k, dtype)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    invalid = [
        dict(cv=runtime.ndarray("i32", layout["cv"])), dict(cr=runtime.ndarray("i32", (2,))),
        dict(cj=runtime.ndarray("i32", (1,))),
    ]
    if name != "boundary":
        src = "m" if name == "system" else "a"
        invalid.extend([dict(sc=a["s" + src]), dict(combined=a["other"]), dict(coeff=runtime.ndarray(dtype, (1,)))])
    if name in ("system", "boundary"):
        invalid.extend([dict(corrected=a["rhs"]), dict(fixed=runtime.ndarray(dtype, (3,))),
                        dict(given=a["rhs"]), dict(se=a["sc"])])
    if name == "system":
        invalid.extend([dict(gram=a["prior"]), dict(solution=a["corrected"])])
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
        assert call.info["dispatch_count"] == (4 if name == "system" else 1)
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="system"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in PLANS if mode == "all" else ("system",):
                replay(runtime, module, name, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
