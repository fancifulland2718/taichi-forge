"""Independent small dense reference and standard-library-only CSR Runtime replay."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = ("gram", "ab", "atb", "abt", "short")


def shapes(name):
    if name == "gram":
        return dict(
            ar=(4,), aj=(6,), av=(6,), sa=(2,), prior=(1,), diagonal=(3,),
            cr=(4,), cj=(7,), cv=(7,), state=(2,), product=(1,), applied=(1,), x=(3, 2), y=(3, 2),
            request=(1,), ready=(1,), rhs=(3,), solution=(3,), residual=(3,), work=(12,),
            limit=(1,), solved=(1,), iterations=(1,),
        )
    cap = 5 if name == "short" else 6
    return dict(
        ar=(4 if name == "atb" else 3,), aj=(6,), av=(6,), sa=(2,), prior=(1,),
        br=(5 if name == "abt" else 4,), bj=(8,), bv=(8,), sb=(2,), other=(1,),
        cr=(3,), cj=(cap,), cv=(cap,), state=(2,), product=(1,), applied=(1,), x=(4, 2), y=(2, 2),
    )


def storage(key, dtype="f32"):
    if key in ("av", "bv", "cv", "x", "y", "diagonal", "rhs", "solution", "residual", "work"):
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


def gram_frames():
    t = [[(0, 1)], [(0, -0.5), (1, 0.5)], [(0, -2), (2, 2)]]
    anchored = dict(pack(t, "a", 6), prior=[0], diagonal=[1, 4, 0.5], request=[1],
                    x=[1, 1, 5, 1, 4, 1], rhs=[-9, 4, 6], limit=[12])
    skip = dict(anchored, request=[0])
    yield "free", dict(skip, diagonal=[0, 4, 0.5]), 0
    yield "anchored", anchored, 0
    yield "duplicates", dict(anchored, **pack([[(0, 2), (0, -1)], t[1], t[2]], "a", 6)), 0
    yield "diagonal", dict(anchored, **pack([[(0, 1)], [(1, 1)], [(2, 1)]], "a", 6), rhs=[1, 20, 2]), 0
    yield "empty", dict(skip, **pack([[], [], []], "a", 6), diagonal=[math.nan] * 3), 0
    yield "fill", dict(anchored, **pack([[(0, 1), (2, 2), (1, 1)], [], []], "a", 6)), 6
    yield "weight", dict(anchored, diagonal=[1, math.inf, 0.5]), 4
    yield "prior", dict(anchored, prior=[9]), 5
    yield "count", dict(anchored, sa=[7, 0]), 1
    yield "offset", dict(anchored, ar=[0, 3, 2, 5]), 2
    yield "column", dict(anchored, aj=[0, 0, 1, 0, 3, -1]), 3
    yield "repaired", anchored, 0


def frames(name, dtype="f32"):
    if name == "gram":
        yield from gram_frames()
        return
    a = [[(2, 3), (0, 1), (2, -1)], [(1, -1), (2, 1)]]
    b = [[(0, 1), (1, 2)], [(0, 3), (3, 1)], [(0, 3), (1, -1), (3, 2)]]

    def transposed(rows, n):
        return [[(i, x) for i, row in enumerate(rows) for k, x in row if k == j] for j in range(n)]

    def pair(left, right):
        if name == "atb":
            left = transposed(left, 3)
        if name == "abt":
            right = transposed(right, 4)
        return dict(pack(left, "a", 6), **pack(right, "b", 8), prior=[0], other=[0],
                    x=[2, 1, -1, 1, 7, 1, 3, 1])

    base = pair(a, b)
    yield "initial", base, 6 if name == "short" else 0
    yield "switch", pair([[], [(2, 3), (2, 2)]], [[], [], [(3, 0), (1, 2), (1, -3)]]), 0
    if name == "ab":
        yield "prior", dict(base, prior=[1]), 5
        yield "other", dict(base, other=[2], sa=[-1, 0]), 5
        yield "count", dict(base, sb=[-1, 0]), 1
        yield "flag", dict(base, sa=[5, 1]), 1
        yield "offset", dict(base, br=[0, 2, 8, 7]), 2
        yield "column", dict(base, bj=[0, 1, 0, -1, 0, 1, 3, -1]), 3
        yield "nonfinite", pair([[], []], [[(1, math.nan)], [], []]), 4
        huge = 2.0**(100 if dtype == "f32" else 700)
        for label, value in (("overflow", huge), ("underflow", 1 / huge)):
            yield label, pair([[(0, value)], []], [[(0, value)], [], []]), 4
        yield "precision", pair([[(1, 1 + 2**-32)], []], [[], [(0, 1)], []]), 0
    yield "empty", pair([[], []], b), 0
    yield "repaired", pair([a[0], []], b), 0


def reference(name, data):
    # Collapse duplicates independently, retaining an explicit presence
    # mask. Only these tiny reference cases use a dense coordinate space.
    def dense(prefix, cols):
        offsets = data[prefix + "r"]
        values, pattern = [], []
        for begin, end in zip(offsets, offsets[1:]):
            indices = data[prefix + "j"][begin:end]
            payload = data[prefix + "v"][begin:end]
            pattern.append([j in indices for j in range(cols)])
            values.append([math.fsum(v for k, v in zip(indices, payload) if k == j) for j in range(cols)])
        return values, pattern

    a, ma = dense("a", 2 if name == "atb" else 3)
    if name == "gram":
        b, mb = a, ma
    else:
        b, mb = dense("b", 3 if name == "abt" else 4)
    if name in ("gram", "atb"):
        a, ma = list(zip(*a)), list(zip(*ma))
    if name == "abt":
        b, mb = list(zip(*b)), list(zip(*mb))
    rows = []
    for i in range(len(a)):
        row = {}
        for j in range(len(b[0])):
            paths = [k for k in range(len(b)) if ma[i][k] and mb[k][j]]
            if paths:
                row[j] = math.fsum(a[i][k] * b[k][j] * (data["diagonal"][k] if name == "gram" else 1)
                                   for k in paths)
        rows.append(row)
    return rows


def check(name, label, dtype, data, code):
    gram = name == "gram"
    tol = 2e-5 if dtype == "f32" else 2e-12

    def close(actual, expected):
        assert len(actual) == len(expected)
        for x, y in zip(actual, expected):
            assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), (name, label, x, y)

    assert data["product"] == [code] and data["applied"] == [5 if code else 0], (label, data["product"])
    rows = [{} for _ in range(3 if gram else 2)] if code else reference(name, data)
    offsets, columns, values = [0], [], []
    for row in rows:
        columns.extend(row)
        values.extend(row.values())
        offsets.append(len(columns))
    count, capacity = len(columns), len(data["cj"])
    assert data["state"] == [count, int(code != 0)] and data["cr"] == offsets
    assert data["cj"] == columns + [-1] * (capacity - count)
    close(data["cv"][:count], values)
    assert not any(data["cv"][count:])
    y = [math.fsum(v * data["x"][2 * j + c] for j, v in row.items()) for row in rows for c in range(2)]
    close(data["y"], y)
    if code or count == 0:
        assert not any(data["y"])
    error = 0.0
    if gram:
        solve = not code and data["request"][0] == 1
        assert data["ready"] == [int(not solve)] and data["solved"] == [0 if solve else 5]
        if solve:
            assert 0 < data["iterations"][0] <= data["limit"][0]
            close(data["solution"], [1, 5, 4])
            r = [rhs - math.fsum(v * data["solution"][j] for j, v in row.items())
                 for row, rhs in zip(rows, data["rhs"])]
            close(data["residual"], r)
            error = math.hypot(*r)
            assert error <= tol
        else:
            assert data["iterations"] == [0] and not any(data["solution"] + data["residual"])
        if label == "free":
            assert count == 7 and y == [-10, 0, 4, 0, 6, 0]
            assert math.fsum(x * z for x, z in zip(data["x"], data["y"])) == 34
    elif label == "initial" and not code:
        assert columns == [0, 1, 3, 0, 1, 3] and values == [7, 0, 4, 0, -1, 1]
    elif label == "precision":
        assert data["cv"][0] == (1 + 2**-32 if dtype == "f64" else 1)
    print("CHECK", name, label, dtype, count, code, error, data["y"][::2], data.get("solution", []))


def replay(runtime, module, name, dtype):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k, dtype)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k, dtype)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    invalid = [
        dict(state=a["sa"]), dict(product=a["prior"]), dict(av=runtime.ndarray("i32", layout["av"])),
        dict(cr=runtime.ndarray("i32", (2,))), dict(cv=runtime.ndarray(dtype, (1,))),
        dict(applied=a["product"]),
    ]
    if name == "gram":
        invalid.extend([dict(cr=a["ar"]), dict(diagonal=runtime.ndarray(dtype, (1,))), dict(rhs=a["solution"])])
    else:
        invalid.extend([dict(sa=a["sb"]), dict(other=a["prior"]), dict(bj=runtime.ndarray("i32", (2,)))])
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
        assert call.info["dispatch_count"] == (4 if name == "gram" else 2)
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="gram"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in PLANS if mode == "all" else ("gram",):
                replay(runtime, module, name, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
