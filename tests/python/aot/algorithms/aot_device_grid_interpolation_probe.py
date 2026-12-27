"""Key-based reference and standalone sparse grid replay using only the standard library and Runtime."""

from array import array
from itertools import product
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = {"linear": (2, 8, 10), "quadratic": (3, 54, 64)}


def shapes(name):
    d, v, c = PLANS[name]
    return dict(
        counts=(1,), prior=(1,), ps=(2,), ns=(2,), state=(2,),
        cells=(3, d + 1), fractions=(3, d), nodes=(v, d + 1), workspace=(3 * v,),
        offsets=(4,), columns=(c,), weights=(c,), payload=(3, 2), totals=(v, 2),
        grid=(v, 2), samples=(3, 2), table=(1,), scatter=(1,), gather=(1,),
    )


def storage(key):
    if key in ("fractions", "weights", "payload", "totals", "grid", "samples"):
        return "f32", "f"
    return "i32", "i"


def flat(rows):
    return [v for row in rows for v in row]


def frames(name):
    d, _, _ = PLANS[name]
    lo, hi = -(2**31), 2**31 - 1
    cell = [7, -1, 0, -3][:d + 1]
    f, g = ([0.25, 0.5], [0.75, 0.5]) if d == 2 else ([0.2, 0.31, 0.77], [0.68, 0.26, 0.18])
    payload = [[2, 6], [6, -6], [1, 2]]

    def case(cells=None, fractions=None, values=payload, n=2, prior=0):
        return dict(
            counts=[n], prior=[prior], payload=flat(values),
            cells=flat(cells or [cell] * 3), fractions=flat(fractions or [f, g, f]),
        )

    yield "initial", case(), 0
    yield "move", case(fractions=[[0.5] * d, g, f]), 0
    moved = [7, -2, 0, -2][:d + 1]
    yield "cross", case([cell, moved, cell]), 0
    yield "reorder", case([moved, cell, cell], [g, f, f], [payload[1], payload[0], payload[2]]), 0
    yield "groups", case([cell, [lo] + cell[1:], cell]), 0
    yield "entries_full", case(n=3), 3
    # 9 distinct linear nodes or 62 distinct quadratic nodes. Entries still fit.
    last = [0.0] * d if d == 2 else [0.5] * d
    yield "nodes_full", case([cell, [2] + cell[1:], [3] + cell[1:]], [f, g, last], n=3), 3
    yield "short", case(fractions=[g, [math.nan] * d, f], values=[payload[0], [math.inf, 2], payload[2]], n=1), 0
    yield "empty", case(fractions=[[math.inf] * d] * 3, n=0), 0
    yield "count", case(n=4), 4
    yield "prior", case(n=-1, prior=8), 5
    yield "nan", case(fractions=[f, [math.nan] * d, f]), 1
    yield "upper", case(fractions=[f, [1.0] * d, f]), 1
    yield "negative", case(fractions=[[-0.1] * d, g, f]), 1
    # Inject bits directly. Float conversion can flush a subnormal before upload.
    tiny = array("f")
    tiny.frombytes(array("I", [0x200] * (3 * d)).tobytes())
    yield "subnormal", dict(case(), fractions=tiny), 1
    yield "overflow", case([cell, [7] + [hi] * d, cell]), 2
    if d == 2:
        yield "underflow", case(fractions=[f, [2**-80] * d, f]), 2
        yield "edge", case([[hi, hi, lo]] * 3, [[-0.0, 1 - 2**-24], f, g], n=1), 0
        yield "large", case([[lo, hi - 1, lo]] * 3), 0
        yield "tiny", case(fractions=[[2**-70, 2**-60], f, g], n=1), 2
    else:
        yield "underflow_coord", case([[lo, lo, 1, 2]] * 3, n=1), 2
        yield "edge", case([[hi, hi - 1, lo, 0]] * 3, [[0.5] * d] * 3, n=1), 0
        yield "past_tie", case([[hi, hi - 1, lo, 0]] * 3, [[0.5 + 2**-24] * d] * 3, n=1), 2
        yield "large", case([[lo, hi - 2, lo + 1, 2**26]] * 3,
                            [[0.5 - 2**-25, 0.5 + 2**-24, 0.7], g, f]), 0
    yield "zero_mass", case(values=[[0, 0]] * 3), 0
    yield "repaired", case(), 0


def blocks(values, width):
    return [tuple(values[i:i + width]) for i in range(0, len(values), width)]


def close(actual, expected, *, atol=2e-5):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert math.isclose(a, b, abs_tol=atol, rel_tol=2e-6), (a, b)


def stencil(name, cell, fractions):
    # Evaluate the centered cardinal basis by distance in the local frame.
    def basis(r):
        if name == "linear":
            return max(0, 1 - r)
        return 0.75 - r * r if r <= 0.5 else 0.5 * max(0, 1.5 - r) ** 2

    row = {}
    for reverse in product(range(-1, 3), repeat=len(fractions)):
        shift = reverse[::-1]
        weight = math.prod(basis(abs(f - s)) for s, f in zip(shift, fractions))
        if weight > 0:
            key = (cell[0],) + tuple(a + s for a, s in zip(cell[1:], shift))
            row[key] = weight
    return row


def check(name, label, data, code):
    d, v, c = PLANS[name]
    status = [data[k][0] for k in ("table", "scatter", "gather")]
    assert status == ([code, 5, 5] if code else [0, 0, 0]), (name, label, status)
    count = 0 if code else data["counts"][0]
    cells = blocks(data["cells"], d + 1)[:count]
    fractions = blocks(data["fractions"], d)[:count]
    payload = blocks(data["payload"], 2)[:count]
    rows = [stencil(name, cell, f) for cell, f in zip(cells, fractions)]
    order = list(dict.fromkeys(k for row in rows for k in row))
    size, total = len(order), sum(map(len, rows))
    assert data["ns"] == [size, int(bool(code))] and data["state"] == [total, int(bool(code))]
    nodes = blocks(data["nodes"], d + 1)
    assert nodes == order + [(0,) * (d + 1)] * (v - size)
    assert data["columns"][total:] == [-1] * (c - total) and data["weights"][total:] == [0] * (c - total)
    offsets = [0]
    errors = [0.0, 0.0]
    for i, row in enumerate(rows):
        start = offsets[-1]
        stop = start + len(row)
        offsets.append(stop)
        cols, weights = data["columns"][start:stop], data["weights"][start:stop]
        assert all(0 <= j < size for j in cols) and [nodes[j] for j in cols] == list(row)
        assert all(w > 0 for w in weights)
        close(weights, row.values(), atol=0)
        errors[0] = max(errors[0], abs(math.fsum(weights) - 1))
        for axis in range(d):
            moment = math.fsum(w * (nodes[j][axis + 1] - cells[i][axis + 1]) for j, w in zip(cols, weights))
            errors[1] = max(errors[1], abs(moment - fractions[i][axis]))
    assert max(errors) <= 2e-6 and data["offsets"] == offsets + [total] * (3 - count)

    grid, totals = {}, {}
    for key in order:
        totals[key] = [math.fsum(row.get(key, 0) * p[b] for row, p in zip(rows, payload)) for b in range(2)]
        mass, momentum = totals[key]
        field = 1 + sum((i + 2) * min(64, max(-64, x)) for i, x in enumerate(key[1:]))
        grid[key] = [momentum / mass if mass > 0 else 0, field]
    samples = [math.fsum(w * grid[k][b] for k, w in row.items()) for row in rows for b in range(2)]
    assert not any(data["totals"][2 * size:] + data["grid"][2 * size:] + data["samples"][2 * count:])
    close(data["totals"], flat(totals.values()) + [0] * (2 * (v - size)))
    close(data["grid"], flat(grid.values()) + [0] * (2 * (v - size)))
    close(data["samples"], samples + [0] * (2 * (3 - count)))
    for b in range(2):
        drift = abs(math.fsum(data["totals"][b::2]) - math.fsum(p[b] for p in payload))
        assert drift <= 2e-5
        errors.append(drift)
    if name == "linear" and label == "initial":
        close(data["totals"][:8], [1.5, 1.5, 2.5, -1.5] * 2)
        close(data["samples"][:4], [0.6, 1, -0.2, 2])
    print("CHECK", name, label, size, total, code, *errors, data["samples"][:2 * count])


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
        dict(state=a["ns"]), dict(ns=a["ps"]), dict(grid=a["samples"]), dict(table=runtime.ndarray("i32", (2,))),
        dict(table=a["prior"]),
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
                assert saved["fractions"] == inputs["fractions"].tobytes()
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
        assert call.info["dispatch_count"] == 6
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
