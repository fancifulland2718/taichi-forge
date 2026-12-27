"""Reconstruct each tiny equation from raw entries using only Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INTS = dict(orders=3, states=6, rows=12, columns=27, upstream=3, limit=3, status=3, steps=3, verified=3)
FLOATS = dict(values=27, b=9, x=9, residual=9, workspace=36, product=9, saved=9)


def system(rows, columns, values, b, limit=12):
    # Poison unused tails. Neither solving nor product validation may inspect them.
    return dict(
        orders=[len(b)], states=[len(values), 0], rows=rows + [-1] * (4 - len(rows)),
        columns=columns + [-1] * (9 - len(columns)), values=values + [math.inf] * (9 - len(values)),
        b=b + [math.inf] * (3 - len(b)), limit=[limit], upstream=[0],
    )


def unit(*b, limit=1):
    return system(list(range(len(b) + 1)), list(range(len(b))), [1] * len(b), list(b), limit)


def batch(*slots):
    return {key: [v for item in slots for v in item[key]] for key in slots[0]}


def cases(method="pcg", dtype="f64"):
    first = system([0, 3, 7, 9], [1, 0, 0, 1, 2, 0, 1, 1, 2], [-1, 1, 1, 1, -1, -1, 2, -1, 2], [1, 0, 0])
    second = system([0, 3, 4, 6], [2, 0, 0, 1, 0, 2], [-2, 1, 2, 1, -2, 3], [1, 0, 0])
    if method == "bicgstab":
        first = system([0, 2, 4, 6], [2, 0, 0, 1, 1, 2], [-3, 2, -1, 3, -2, 4], [1, 4, 0])
        second = dict(first, b=[2, 8, 0])
    small = unit(5)
    pair = unit(2, 3)
    yield "first", batch(first, unit(5, limit=0), pair), (0, 1, 0)
    yield "warm", batch(dict(first, limit=[0]), small, unit(2, 3, limit=0)), (0, 0, 0)
    disabled = dict(pair, orders=[0], states=[-1, 1], upstream=[9], limit=[-1])
    yield "limited", batch(dict(second, limit=[1]), unit(7), disabled), (1, 0, 6)
    yield "shrink", batch(dict(first, upstream=[3]), unit(8), unit(2, limit=0)), (5, 0, 0)
    yield "grow", batch(second, unit(9), unit(2, 3, limit=0)), (0, 0, 1)
    yield "column", batch(unit(4), dict(pair, columns=[0, 2] + [-1] * 7), pair), (0, 2, 0)
    yield "bounds", batch(dict(pair, rows=[0, 2**31-1, 2, -1]), unit(10), dict(pair, orders=[4])), (2, 0, 2)
    yield "count", batch(dict(pair, states=[10, 0]), dict(pair, states=[2, 1]), unit(4, 6)), (4, 4, 0)
    yield "breakdown", batch(system([0, 1], [0], [0], [1]), unit(11), unit(math.inf)), (3, 0, 2)
    yield "recover", batch(second, pair, unit(5)), (0, 0, 0)
    target = array("d" if dtype == "f64" else "f", [1 + 2**-33])[0]
    yield "seed", batch(unit(1), unit(2), unit(3)), (0, 0, 0)
    yield "precision", batch(unit(target, limit=0), unit(10), unit(3)), (int(dtype == "f64"), 0, 0)
    yield "last", batch(unit(target), unit(10), unit(3)), (0, 0, 0)
    if method != "bicgstab":
        diagonal = system([0, 2, 4], [0, 0, 1, 1], [1, 3, -1, 3], [4, 2], 1)
        yield "jacobi", batch(unit(7), diagonal, unit(4)), (0, int(method == "cg"), 0)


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
    assert tuple(out["status"]) == codes, (name, codes, out)
    assert all(out[k] == v for k, v in data.items())
    threshold = 1e-13 if dtype == "f64" else 2e-5
    eps = 1e-14 if dtype == "f64" else 3e-6

    def close(a, b, tol=eps):
        assert len(a) == len(b) and all(abs(u - v) <= tol for u, v in zip(a, b)), (name, a, b)

    for s, code in enumerate(codes):
        sl = slice(3 * s, 3 * s + 3)
        n = data["orders"][s]
        steps = out["steps"][s]
        assert out["verified"][s] == (6 if code == 6 else 5 if code else 0)
        assert out["saved"][sl] == (saved[sl] if code else out["x"][sl])
        if code:
            assert out["product"][sl] == [0] * 3
        if code >= 2:
            assert steps == 0 and out["x"][sl] == out["residual"][sl] == [0] * 3
            continue
        for key in ("x", "product", "residual"):
            assert out[key][sl][n:] == [0] * (3 - n)
        assert 0 <= steps <= data["limit"][s]
        rows = []
        for i in range(n):
            lo, hi = data["rows"][4 * s + i:4 * s + i + 2]
            rows.append([math.fsum(data["values"][j] for j in range(9 * s + lo, 9 * s + hi)
                                   if data["columns"][j] == col) for col in range(n)])
        x = out["x"][sl][:n]
        b = data["b"][sl][:n]
        ax = [math.fsum(v * u for v, u in zip(row, x)) for row in rows]
        residual = [v - u for v, u in zip(b, ax)]
        close(out["residual"][sl][:n], residual)
        norm = math.hypot(*residual)
        if code == 0:
            close(out["product"][sl][:n], ax)
            assert norm <= threshold, (name, s, norm)
            close(x, solve(rows, b), threshold)
        else:
            assert steps == data["limit"][s] and norm > threshold
        if steps == 0:
            assert x == saved[sl][:n]
        if name == "grow" and s == 2:
            # Zero budget preserves the rounded solution saved before growth.
            retained = saved[sl][0]
            assert abs(retained - 2) <= threshold
            assert x == [retained, 0] and residual == [2 - retained, 3]
        if name == "last" and s == 0:
            assert steps == int(dtype == "f64") and x == b
        print(name, s, code, steps, x, "norm", norm, "saved", out["saved"][sl])


def replay(runtime, module, method, dtype, name="solve"):
    plan = module.execution_plan(name)
    a = {k: runtime.ndarray("i32", n) for k, n in INTS.items()}
    a.update({k: runtime.ndarray(dtype, n) for k, n in FLOATS.items()})
    fmt = "d" if dtype == "f64" else "f"
    for key, size in {**INTS, **FLOATS}.items():
        a[key].write(array("i" if key in INTS else fmt, [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        dict(a, residual=runtime.ndarray("f32" if dtype == "f64" else "f64", 9)),
        dict(a, workspace=runtime.ndarray(dtype, 35)),
        dict(a, orders=runtime.ndarray("i32", 1)),
        dict(a, states=a["rows"]),
        dict(a, orders=a["limit"]),
        dict(a, saved=a["x"]),
        dict(a, status=a["limit"]),
        dict(a, x=a["residual"]),
    ):
        try:
            with plan.prepare(module, bad):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid bindings")

    def read(key):
        items = array("i" if key in INTS else fmt)
        items.frombytes(a[key].read())
        return items.tolist()

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        saved = [0.0] * 9
        a["saved"].write(array(fmt, saved))
        for name, data, codes in cases(method, dtype):
            for key, items in data.items():
                a[key].write(array("i" if key in INTS else fmt, items))
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            check(name, data, codes, out, saved, dtype)
            saved = out["saved"]
        assert call.info["launches"] == len(list(cases(method, dtype))) and call.info["dispatch_count"] == 3
        print(runtime.arch, method, dtype, call.info)


def main(arch, path, method="pcg", dtype="f64"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            if method == "all":
                for variant in ("cg", "pcg", "bicgstab"):
                    replay(runtime, module, variant, dtype, variant)
            else:
                replay(runtime, module, method, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
