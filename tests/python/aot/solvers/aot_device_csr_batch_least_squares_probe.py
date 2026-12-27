"""Recompute rectangular products, fits and stored gradients with only Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INDICES = dict(
    shapes=4, source=4, prior=2, raw_rows=12, raw_cols=12, rows=8, columns=10, states=4,
    assembled=2, forward=2, transpose=2, limit=2, status=2, steps=2, verified=2,
)
VECTORS = dict(
    contributions=12, values=10, v=8, u=6, jv=6, jtu=8, b=6, weights=6, x=8,
    gradient=8, direction=8, fit=6, saved=8,
)


def slot(n, entries, b, weights=None, limit=12):
    m = len(b)
    tail = 6 - len(entries)
    return dict(
        shapes=[m, n], source=[len(entries), 0], prior=[0], limit=[limit],
        raw_rows=[r for r, _, _ in entries] + [-1] * tail,
        raw_cols=[c for _, c, _ in entries] + [2**31 - 1] * tail,
        contributions=[v for _, _, v in entries] + [math.inf] * tail,
        b=b + [math.inf] * (3 - m), weights=([1] * m if weights is None else weights) + [-1] * (3 - m),
        v=[1, 2, 4, 8][:n] + [math.inf] * (4 - n), u=[3, -1, 2][:m] + [math.inf] * (3 - m),
    )


def batch(left, right):
    return {k: v + right[k] for k, v in left.items()}


def cases(dtype="f64"):
    wide = slot(4, [(2, 3, 1), (0, 2, 0.25), (2, 1, 1), (0, 0, -1), (2, 2, -2), (0, 2, 0.75)],
                [3, 5.25, 3], [2, 1, 1])
    tall = slot(2, [(2, 1, 1), (1, 1, 1), (2, 0, 1), (0, 0, 1)], [1, 2, 3])
    scalar = slot(1, [(0, 0, 1)], [4], limit=1)
    moved = slot(4, [(1, 2, -1), (0, 3, 1), (1, 0, 1)], [2, 4])
    short = slot(1, [(2, 0, 1), (1, 0, 1)], [0, 3, 3])
    disabled = dict(slot(0, [], []), source=[-1, 1], prior=[5])
    full = slot(2, [(r, c, 1) for r in range(3) for c in range(2)], [1, 2, 3])
    large = 2.0**(600 if dtype == "f64" else 100)
    target = array("d" if dtype == "f64" else "f", [2 + 2**-32])[0]
    # Codes cover assembly and solve separately. An invalid prefix must
    # never be mistaken for a valid zero optimum.
    yield "first", batch(wide, tall), ([0, 0], [0, 0])
    yield "limited", batch(scalar, dict(tall, limit=[1])), ([0, 0], [0, 1])
    yield "zero", batch(dict(tall, limit=[0]), moved), ([0, 0], [1, 0])
    yield "resize", batch(short, wide), ([0, 0], [0, 0])
    yield "range", batch(slot(2, [(0, 2, 0)], [1], [0]), scalar), ([2, 0], [5, 0])
    yield "row", batch(wide, slot(1, [(1, 0, 1)], [1])), ([0, 2], [0, 5])
    yield "capacity", batch(full, disabled), ([1, 6], [5, 6])
    yield "upstream", batch(dict(tall, prior=[4]), dict(wide, source=[6, 1])), ([5, 4], [5, 5])
    yield "invalid", batch(dict(tall, weights=[1, -1, 0]), slot(1, [], [math.inf], [0])), ([0, 0], [2, 2])
    yield "numeric", batch(slot(1, [(0, 0, 1)], [large]), scalar), ([0, 0], [3, 0])
    yield "empty", batch(slot(2, [], [1, 2], limit=0), dict(wide, weights=[0] * 3, limit=[0])), ([0, 0], [0, 0])
    yield "precision", batch(slot(1, [(0, 0, 1)], [target], limit=1), short), ([0, 0], [0, 0])
    yield "recover", batch(tall, wide), ([0, 0], [0, 0])


def solve(rows, b):
    # Independent partial pivoting in host double precision (at most 4x4).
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
    assembly, status = codes
    assert out["assembled"] == assembly and out["status"] == status, (name, out)
    assert all(out[k] == v for k, v in data.items())
    threshold = 1e-12 if dtype == "f64" else 2e-5
    eps = 2e-14 if dtype == "f64" else 4e-6
    for s in range(2):
        rs, cs = slice(s * 3, s * 3 + 3), slice(s * 4, s * 4 + 4)
        m, n = data["shapes"][2 * s:2 * s + 2]
        code = status[s]
        steps = out["steps"][s]
        assert out["verified"][s] == (6 if code == 6 else 5 if code else 0)
        assert out["saved"][cs] == (saved[cs] if code else out["x"][cs]), name
        if code:
            assert out["fit"][rs] == [0] * 3
        if code >= 2:
            assert out["x"][cs] == out["gradient"][cs] == [0] * 4 and steps == 0
        error = assembly[s]
        assert out["forward"][s] == out["transpose"][s] == (6 if error == 6 else 5 if error else 0)
        totals = {}
        if not error:
            for k in range(6 * s, 6 * s + data["source"][2 * s]):
                key = data["raw_rows"][k], data["raw_cols"][k]
                totals[key] = totals.get(key, 0.0) + data["contributions"][k]
        keys = sorted(totals)
        used = len(keys)
        assert out["states"][s * 2:s * 2 + 2] == [used, int(bool(error))]
        assert out["rows"][cs] == [sum(r < i for r, _ in keys) for i in range(4)]
        assert out["columns"][s * 5:s * 5 + 5] == [c for _, c in keys] + [-1] * (5 - used)
        assert out["values"][s * 5:s * 5 + 5] == [totals[k] for k in keys] + [0] * (5 - used)
        if error:
            assert out["jv"][rs] == [0] * 3 and out["jtu"][cs] == [0] * 4
            continue

        matrix = [[totals.get((i, j), 0) for j in range(n)] for i in range(m)]

        def forward(v):
            return [math.fsum(row[j] * v[j] for j in range(n)) for row in matrix]

        def transpose(u):
            return [math.fsum(matrix[i][j] * u[i] for i in range(m)) for j in range(n)]

        assert out["jv"][rs] == forward(data["v"][cs]) + [0] * (3 - m)
        assert out["jtu"][cs] == transpose(data["u"][rs]) + [0] * (4 - n)
        if code >= 2:
            continue
        assert out["x"][cs][n:] == out["gradient"][cs][n:] == [0] * (4 - n)
        assert out["fit"][rs][m:] == [0] * (3 - m)
        b, w = data["b"][rs][:m], data["weights"][rs][:m]
        x = out["x"][cs][:n]
        fit = forward(x)
        residual = [y - t for y, t in zip(fit, b)]
        adjoint = transpose([v * r for v, r in zip(w, residual)])
        g = [a + v for a, v in zip(adjoint, x)]
        norm = max(map(abs, g))
        assert math.dist(out["gradient"][cs][:n], g) <= eps, (name, s, g, out["gradient"])
        assert 0 <= steps <= data["limit"][s]
        if code == 0:
            # Dense reference only for the tiny host oracle. The device
            # solver applies the factors without constructing this matrix.
            h = [[math.fsum(w[i] * matrix[i][j] * matrix[i][k] for i in range(m)) + int(j == k)
                  for k in range(n)] for j in range(n)]
            rhs = transpose([v * t for v, t in zip(w, b)])
            assert math.dist(x, solve(h, rhs)) <= threshold
            assert norm <= threshold and math.dist(out["fit"][rs][:m], fit) <= eps
        else:
            assert steps == data["limit"][s] and norm > threshold
        if steps == 0:
            assert x == [0] * n
        if name == "precision" and s == 0:
            assert x == [b[0] / 2] and steps == 1
        print(name, s, code, steps, x, "norm", norm, "residual", residual, "saved", out["saved"][cs])


def replay(runtime, module, dtype):
    plan = module.execution_plan("fit")
    indices, vectors = INDICES, VECTORS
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
        dict(a, shapes=a["states"]),
        dict(a, x=a["gradient"]),
        dict(a, direction=a["x"]),
        dict(a, prior=a["assembled"]),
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
        saved = [0.0] * 8
        a["saved"].write(array(fmt, saved))
        for label, data, codes in cases(dtype):
            for key, items in data.items():
                a[key].write(array("i" if key in indices else fmt, items))
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            check(label, data, codes, out, saved, dtype)
            saved = out.get("saved")
        assert call.info["launches"] == len(list(cases(dtype)))
        assert call.info["dispatch_count"] == 6
        print(runtime.arch, "fit", dtype, call.info)


def main(arch, path, dtype="f64"):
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
