"""Key-based reference and standalone sparse gradient replay using only the standard library and Runtime."""

from array import array
from itertools import product
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = {"linear": (2, 8, 30), "quadratic": (3, 54, 248)}


def shapes(name):
    d, v, c = PLANS[name]
    r = 3 * (d + 1)
    return dict(
        counts=(1,), prior=(1,), ps=(2,), ns=(2,), state=(2,), spacing=(d,),
        cells=(3, d + 1), fractions=(3, d), nodes=(v, d + 1), workspace=(3 * v,),
        offsets=(r + 1,), columns=(c,), weights=(c,), grid=(v, 3), samples=(r, 3),
        flux=(3 * d, 3), volumes=(3,), loads=(r, 3), residual=(v, 3),
        table=(1,), scatter=(1,), gather=(1,),
    )


def storage(key):
    if key in ("fractions", "spacing", "weights", "grid", "samples", "flux", "volumes", "loads", "residual"):
        return "f32", "f"
    return "i32", "i"


def flat(rows):
    return [v for row in rows for v in row]


def frames(name):
    d, _, _ = PLANS[name]
    lo, hi = -(2**31), 2**31 - 1
    origin = [7] + [0] * d
    f, g = ([0.25, 0.5], [0.75, 0.5]) if d == 2 else ([0.2, 0.31, 0.25], [0.68, 0.26, 0.77])
    zero = [0.0] * d
    step = [2, 0.5, 0.25][:d]
    q = [[-6, 1, 2], [4, 3, -1], [1, -2, 4]][:d]
    p = [[2, -3, 0], [1, 4, 2], [-1, 2, 0.5]][:d]

    def case(cells=None, fractions=None, n=2, spacing=step):
        return dict(
            counts=[n], prior=[0], cells=flat(cells or [origin] * 3), fractions=flat(fractions or [f, g, f]),
            spacing=spacing, flux=flat(q + p + q), volumes=[0.5, 1.0, 2.0],
        )

    initial = case(fractions=[zero, g, f], n=1) if d == 2 else case()
    yield "initial", initial, 0
    yield "move", case(), 0
    moved = [7, -1, 0, -1][:d + 1]
    yield "cross", case([origin, moved, origin]), 0
    yield "reorder", dict(case([moved, origin, origin], [g, f, f]), flux=flat(p + q + q), volumes=[1, 0.5, 2]), 0
    yield "groups", case([origin, [lo] + [0] * d, origin]), 0
    yield "rescale", case(spacing=[1.25, 2.5, 4][:d]), 0
    yield "entries_full", case(n=3), 3
    last = zero if d == 2 else [0.5] * d
    yield "nodes_full", case([origin, [1] + [0] * d, [2] + [0] * d], [f, g, last], n=3), 3
    yield "short", dict(case(fractions=[g, [math.nan] * d, f], n=1),
                        volumes=[1, math.inf, math.nan], flux=flat(p) + [math.nan] * (6 * d)), 0
    yield "empty", case(fractions=[[math.nan] * d] * 3, n=0), 0
    yield "count", case(n=-1), 4
    yield "prior", dict(case(n=4), prior=[7]), 5
    yield "fraction", case(fractions=[f, [1.0] * d, f]), 1
    yield "overflow", case([origin, [7] + [hi] * d, origin], [f, zero, f]), 2
    yield "zero_step", case(spacing=step[:-1] + [0]), 6
    yield "bad_step", case(spacing=[-1] * d), 6
    yield "infinite", case(spacing=[math.inf] * d), 6
    tiny = array("f")
    tiny.frombytes(array("I", [0x200] * d).tobytes())
    yield "subnormal", case(spacing=tiny), 6
    yield "underflow", case(spacing=[2**127] * d), 2
    if d == 2:
        yield "edge", case([[hi, hi - 1, lo]] * 3, [zero, f, g], n=1), 0
        yield "face", case(fractions=[[0, 0.75], g, f]), 0
    else:
        yield "edge", case([[hi, hi - 1, lo, 2**26]] * 3, [[0.5] * d] * 3, n=1), 0
        yield "center", case(fractions=[zero, [0.5 - 2**-25, 0.5 + 2**-24, 0.5], f]), 0
    yield "repaired", initial, 0


def blocks(values, width):
    return [tuple(values[i:i + width]) for i in range(0, len(values), width)]


def close(actual, expected, *, atol=2e-5):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert math.isclose(a, b, abs_tol=atol, rel_tol=2e-6), (a, b)


def rows_for_point(name, cell, f, step):
    # Evaluate each cardinal basis at signed distance from the node.
    def pair(r):
        if name == "linear":
            if -1 <= r < 0:
                return 1 + r, 1.0
            if 0 <= r < 1:
                return 1 - r, -1.0
            return 0, 0
        if abs(r) <= 0.5:
            return 0.75 - r * r, -2 * r
        half = max(0, 1.5 - abs(r))
        return half * half / 2, -math.copysign(half, r)

    rows = [{} for _ in range(len(f) + 1)]
    for rev in product(range(-1, 3), repeat=len(f)):
        shift = rev[::-1]
        key = (cell[0],) + tuple(x + s for x, s in zip(cell[1:], shift))
        factors = [pair(x - s) for x, s in zip(f, shift)]
        for r, row in enumerate(rows):
            coeff = math.prod(deriv if r == d + 1 else value for d, (value, deriv) in enumerate(factors))
            if coeff:
                row[key] = coeff / step[r - 1] if r else coeff
    return rows


def field(key):
    u = 1 + sum((4 - i) * min(64, max(-64, x)) for i, x in enumerate(key[1:]))
    return u, 2, int(key[-1] == 0)


def check(name, label, data, code):
    d, v, c = PLANS[name]
    status = [data[k][0] for k in ("table", "gather", "scatter")]
    assert status == ([code, 5, 5] if code else [0, 0, 0]), (name, label, status)
    count = 0 if code else data["counts"][0]
    cells = blocks(data["cells"], d + 1)[:count]
    fractions = blocks(data["fractions"], d)[:count]
    step = data["spacing"]
    rows = flat(rows_for_point(name, cell, f, step) for cell, f in zip(cells, fractions))
    order = list(dict.fromkeys(k for row in rows for k in row))
    size, total = len(order), sum(map(len, rows))
    assert data["ns"] == [size, int(bool(code))] and data["state"] == [total, int(bool(code))]
    nodes = blocks(data["nodes"], d + 1)
    assert nodes == order + [(0,) * (d + 1)] * (v - size)
    assert data["columns"][total:] == [-1] * (c - total) and data["weights"][total:] == [0] * (c - total)
    offsets = [0]
    for row in rows:
        start = offsets[-1]
        stop = start + len(row)
        offsets.append(stop)
        cols = data["columns"][start:stop]
        assert all(0 <= j < size for j in cols) and [nodes[j] for j in cols] == list(row)
        close(data["weights"][start:stop], row.values(), atol=0)
    assert data["offsets"] == offsets + [total] * ((3 - count) * (d + 1))

    flux = blocks(data["flux"], 3)
    loads = []
    for i in range(count):
        loads.append([0] * 3)
        for axis in range(d):
            loads.append([-data["volumes"][i] * x for x in flux[i * d + axis]])
    grid = [field(k) for k in order]
    samples = [[math.fsum(w * field(k)[a] for k, w in row.items()) for a in range(3)] for row in rows]
    residual = [[math.fsum(row.get(k, 0) * b[a] for row, b in zip(rows, loads)) for a in range(3)] for k in order]
    for buf, expected in (("loads", loads), ("grid", grid), ("samples", samples), ("residual", residual)):
        end = 3 * len(expected)
        assert not any(data[buf][end:])
        close(data[buf][:end], flat(expected))

    actual = blocks(data["samples"], 3)
    const, affine, force, dual = 0.0, 0.0, 0.0, 0.0
    for i, cell in enumerate(cells):
        for axis in range(d):
            du = actual[i * (d + 1) + axis + 1]
            const = max(const, abs(du[1]))
            if all(abs(x) < 60 for x in cell[1:]):
                affine = max(affine, abs(du[0] - (4 - axis) / step[axis]))
    for a in range(3):
        force = max(force, abs(math.fsum(data["residual"][a::3])))
        left = math.fsum(x * y for x, y in zip(data["samples"][a::3], data["loads"][a::3]))
        right = math.fsum(x * y for x, y in zip(data["grid"][a::3], data["residual"][a::3]))
        dual = max(dual, abs(left - right))
        if label == "initial" and d == 2 and a == 0:
            assert left == right == -6
    assert max(const, affine, force) <= 2e-5 and dual <= 1e-4, (label, const, affine, force, dual)
    if label == "initial":
        if d == 2:
            assert data["samples"][:9:3] == [1, 2, 6]
            assert data["residual"][:9:3] == [2.5, 1.5, -4]
        else:
            close([actual[0][2], actual[3][2]], [0.6875, -0.5 / step[2]])
    print("CHECK", name, label, size, total, code, const, affine, force, dual, actual[:min(len(rows), d + 1)])


def replay(runtime, module, name):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    for replacement in (
        dict(cells=runtime.ndarray("u32", layout["cells"])), dict(fractions=runtime.ndarray("f32", (3, 1))),
        dict(weights=runtime.ndarray("f32", (1,))), dict(workspace=runtime.ndarray("i32", (11,))),
        dict(state=a["ns"]), dict(ns=a["ps"]), dict(spacing=runtime.ndarray("f32", (1,))),
        dict(gather=a["table"]), dict(table=runtime.ndarray("i32", (2,))), dict(table=a["prior"]),
    ):
        try:
            with plan.prepare(module, dict(a, **replacement)):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible grid bindings")

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        cases = list(frames(name))
        for label, inputs, code in cases:
            for k, values in inputs.items():
                a[k].write(values if isinstance(values, array) else array(storage(k)[1], values))
            saved = {k: a[k].read() for k in inputs}
            if label == "subnormal":
                assert saved["spacing"] == inputs["spacing"].tobytes()
            with call.submit() as ticket:
                ticket.wait()
            assert all(a[k].read() == v for k, v in saved.items())
            data = {}
            for k, buf in a.items():
                values = array(storage(k)[1])
                values.frombytes(buf.read())
                data[k] = values.tolist()
            check(name, label, data, code)
        assert call.info["launches"] == len(cases)
        assert call.info["dispatch_count"] == 7
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, mode="linear"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in mode.split(","):
                replay(runtime, module, name)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
