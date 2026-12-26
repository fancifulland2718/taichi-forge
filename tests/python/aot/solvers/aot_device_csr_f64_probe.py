"""Check the full double precision constraint chain with just Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


DELTA = 2**-33
INTS = dict(
    source=2, matrix=2, ids=8, offsets=4, columns=5, rows=4, counts=5, inverse=8, assembly=1, limit=1,
    free_status=1, free_steps=1, status=1, steps=1, fit_status=1, transpose_status=1,
)
DOUBLES = dict(
    contributions=8, values=5, b=3, weights=3, lower=2, upper=2, free=2, free_gradient=2,
    direction=2, x=2, gradient=2, scale=2, error=1, fitted=3, transpose=2, saved=2,
)


def cases():
    plus = dict(
        source=[8, 0], offsets=[0, 3, 5, 8], ids=[1, 0, 1, 0, 1, 0, 0, 0],
        contributions=[0.25, 1, 0.75, 1, -1, 1, DELTA, -1],
        weights=[1, 1, 0], b=[1 + 3 * DELTA, 1, 2], lower=[0, 0], upper=[2, 2], limit=[96],
    )
    ok = (0, 0, 0, 0, 0)
    yield "plus", plus, ok
    yield "minus", dict(plus, b=[1 - 3 * DELTA, 1, 2]), ok
    yield "released", plus, ok
    yield "limited", dict(plus, b=[-1, 1, 2], weights=[2, 1, 0], limit=[1]), (0, 1, 1, 0, 5)
    tight = dict(
        plus, source=[2, 0], offsets=[0, 1, 2, 2], ids=[0, 1] + [-1] * 6,
        contributions=[1, 1] + [math.inf] * 6, weights=[2, 0.5, 1], b=[3, -2, 0],
        lower=[0, 0.25], upper=[0.5, 0.25],
    )
    yield "tight", tight, ok
    yield "invalid", dict(plus, weights=[-1, 1, 0]), (0, 2, 2, 0, 5)
    yield "arithmetic", dict(tight, contributions=[1e200, 1] + [0] * 6), (0, 3, 3, 0, 5)
    yield "overflow", dict(plus, source=[8, 1]), (1, 4, 4, 1, 5)
    yield "offsets", dict(plus, offsets=[0, 3, 9, 8]), (2, 4, 4, 1, 5)
    yield "capacity", dict(plus, ids=[1, 0, 1, 0, 1, 0, 1, 0]), (3, 4, 4, 1, 5)
    yield "nonfinite", dict(plus, contributions=[1e308, 1, 1e308] + [0] * 5), (4, 4, 4, 1, 5)
    yield "empty", dict(plus, source=[0, 0], offsets=[0] * 4), ok
    yield "recovered", plus, ok


def close(actual, expected, tol=2e-15):
    assert len(actual) == len(expected)
    assert all(math.isclose(x, y, abs_tol=tol, rel_tol=tol) for x, y in zip(actual, expected)), (actual, expected)


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def check(name, data, codes, out, saved):
    fields = ("assembly", "free_status", "status", "transpose_status", "fit_status")
    actual = tuple(out[key][0] for key in fields)
    assert actual == codes, (name, actual, codes)
    assert all(out[k] == v for k, v in data.items())
    # Build the reference directly from raw contributions, including repeats.
    dense = [[0.0, 0.0] for _ in range(3)]
    rows, columns, counts, values, inverse = [0], [], [], [], []
    for r in range(3):
        slots = {}
        if not codes[0]:
            for i in range(data["offsets"][r], data["offsets"][r + 1]):
                j = data["ids"][i]
                if j not in slots:
                    slots[j] = len(columns)
                    columns.append(j)
                    counts.append(0)
                dense[r][j] += data["contributions"][i]
                inverse.append(slots[j])
                counts[slots[j]] += 1
        values.extend(dense[r][j] for j in slots)
        rows.append(len(columns))
    assert out["matrix"] == [len(columns), int(bool(codes[0]))] and out["rows"] == rows
    assert out["inverse"] == inverse + [-1] * (8 - len(inverse))
    for key, expected in (("columns", columns), ("counts", counts), ("values", values)):
        assert out[key] == expected + [0] * (5 - len(expected))
    b, weights = data["b"], data["weights"]
    close(out["transpose"], [dot(c, b) for c in zip(*dense)])
    close(out["fitted"], [0] * 3 if codes[4] else [dot(row, out["x"]) for row in dense])
    assert out["saved"] == (saved if codes[4] else out["x"])
    if codes[1] >= 2:
        assert all(out[k] == [0, 0] for k in ("x", "gradient", "free", "free_gradient"))
        assert out["error"] == [-1]
        print(name, codes, "saved", out["saved"])
        return

    def gradient(x):
        residual = [(dot(row, x) - rhs) * w for row, rhs, w in zip(dense, b, weights)]
        return [y + dot(col, residual) for y, col in zip(x, zip(*dense))]

    x = out["x"]
    free_g, box_g = gradient(out["free"]), gradient(x)
    close(out["free_gradient"], free_g)
    close(out["gradient"], box_g)
    violation = []
    for lo, hi, v, g in zip(data["lower"], data["upper"], x, box_g):
        assert lo <= v <= hi
        if lo == hi:
            violation.append(0.0)
        elif v == lo:
            violation.append(max(0.0, -g))
        elif v == hi:
            violation.append(max(0.0, g))
        else:
            violation.append(abs(g))
    error = max(violation)
    close(out["error"], [error])
    if name == "limited":
        assert out["steps"] == out["free_steps"] == [1] and x != saved
        assert max(map(abs, free_g)) > 1e-13 and error > 1e-13
    else:
        assert max(map(abs, free_g)) <= 1.01e-13 and error <= 1.01e-13
        assert out["error"][0] <= 1e-13
        if name == "tight":
            close(out["free"], [2, -2 / 3])
            assert x == [0.5, 0.25] and box_g == [-4.5, 1.375]
        elif name == "empty":
            assert x == out["free"] == [0, 0]
        else:
            d = -DELTA if name == "minus" else DELTA
            close(out["free"], [2 / 3 + d, d])
            close(x, [2 / 3 + d, max(0, d)], 4e-14)
            if d < 0:
                assert x[1] == 0 and abs(box_g[1] - 3 * DELTA) <= 2e-15 and violation[1] == 0
            else:
                assert x[1] > 0
    print(name, codes, "free", out["free"], "box", x, "gradient", box_g, "error", error)


def replay(runtime, module):
    plan = module.execution_plan("constraints")
    a = {k: runtime.ndarray("i32", n) for k, n in INTS.items()}
    a.update({k: runtime.ndarray("f64", n) for k, n in DOUBLES.items()})
    for key, size in {**INTS, **DOUBLES}.items():
        a[key].write(array("i" if key in INTS else "d", [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for invalid in (
        dict(a, values=runtime.ndarray("f32", 5)),
        dict(a, error=runtime.ndarray("f64", 2)),
        dict(a, saved=a["x"]),
        dict(a, matrix=a["source"]),
        dict(a, gradient=a["scale"]),
    ):
        try:
            with plan.prepare(module, invalid):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid bindings")

    def read(key):
        result = array("i" if key in INTS else "d")
        result.frombytes(a[key].read())
        return result.tolist()

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        saved = [0.0, 0.0]
        a["saved"].write(array("d", saved))
        for name, data, codes in cases():
            for key, items in data.items():
                a[key].write(array("i" if key in INTS else "d", items))
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            check(name, data, codes, out, saved)
            saved = out["saved"]
        assert call.info["launches"] == len(list(cases())) and call.info["dispatch_count"] == 6
        print(runtime.arch, call.info)


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
