"""Check projected fits from raw contributions using only Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INDICES = dict(
    shapes=4, source=4, prior=2, raw_rows=10, raw_cols=10, rows=8, columns=8, states=4,
    assembled=2, limit=2, status=2, steps=2, verified=2,
)
VECTORS = dict(
    contributions=10, values=8, b=6, weights=6, lower=6, upper=6,
    x=6, gradient=6, scale=6, error=2, fit=6, saved=6,
)


def slot(entries, b, lo, hi, weights=None, limit=96):
    n, m = len(lo), len(b)
    tail = 5 - len(entries)
    return dict(
        shapes=[m, n], source=[len(entries), 0], prior=[0], limit=[limit],
        raw_rows=[r for r, _, _ in entries] + [-1] * tail,
        raw_cols=[c for _, c, _ in entries] + [2**31 - 1] * tail,
        contributions=[v for _, _, v in entries] + [math.inf] * tail,
        b=b + [math.inf] * (3 - m), weights=([1] * m if weights is None else weights) + [-1] * (3 - m),
        lower=lo + [math.inf] * (3 - n), upper=hi + [-math.inf] * (3 - n),
    )


def batch(left, right):
    return {k: v + right[k] for k, v in left.items()}


def cases(dtype="f64"):
    entries = [(2, 1, 1), (0, 0, 0.25), (1, 1, 1), (2, 0, 1), (0, 0, 0.75)]
    capped = slot(entries, [1, 2, 3], [0, 0], [0.5, 2])
    locked = slot(entries, [1, 2, 3], [1, 0], [1, 2])
    free = slot(entries, [1, 2, 3], [0, 0], [2, 2])
    wide = slot([(1, 1, 1), (0, 0, 1)], [-3, 4], [-1, -3, 1], [2, 3, 1], [2, 1])
    hot = dict(wide, limit=[0])
    scalar = slot([(0, 0, 1)], [4], [0], [4], limit=1)
    invalid = slot([], [0], [2], [1])
    large = 2.0**(600 if dtype == "f64" else 100)
    edge = array("d" if dtype == "f64" else "f", [1 + 2**-33])[0]
    # Assembly status, then solver status. Only a verified product may update history.
    yield "first", batch(capped, wide), ([0, 0], [0, 0])
    yield "lock", batch(locked, hot), ([0, 0], [0, 0])
    yield "unlock", batch(free, hot), ([0, 0], [0, 0])
    yield "project", batch(dict(capped, limit=[0]), scalar), ([0, 0], [1, 0])
    yield "limited", batch(dict(capped, limit=[1]), invalid), ([0, 0], [1, 2])
    yield "invalid", batch(invalid, dict(scalar, limit=[0])), ([0, 0], [2, 0])
    yield "recover", batch(dict(free, limit=[0]), slot([], [1], [1], [3], limit=0)), ([0, 0], [0, 0])
    empty = slot([], [1, 2], [0.5, -3], [1, -1], limit=0)
    yield "zero", batch(empty, dict(scalar, weights=[0, -1, -1])), ([0, 0], [0, 0])
    yield "range", batch(slot([(0, 1, 1)], [0], [0], [1]), slot([], [], [], [])), ([2, 6], [5, 6])
    yield "upstream", batch(dict(free, source=[5, 1]), dict(wide, prior=[3])), ([4, 5], [5, 5])
    yield "numeric", batch(slot([(0, 0, large)], [large], [0], [1]), scalar), ([0, 0], [3, 0])
    # The solver can ignore this zero-weight row, but Jx overflows on verification.
    yield "verify", batch(slot([(0, 0, large)], [0], [large], [large], [0]), scalar), ([0, 0], [0, 0])
    yield "precision", batch(slot([(0, 0, 1)], [4], [0], [edge], limit=1), wide), ([0, 0], [0, 0])
    yield "restore", batch(capped, wide), ([0, 0], [0, 0])


def check(name, data, codes, out, saved, dtype="f64"):
    assembly, status = codes
    assert out["assembled"] == assembly and out["status"] == status, (name, out)
    assert all(out[k] == v for k, v in data.items())
    tol = 1e-12 if dtype == "f64" else 2e-5
    eps = 3e-15 if dtype == "f64" else 2e-6
    for s in range(2):
        start = 3 * s
        vec = slice(start, start + 3)
        m, n = data["shapes"][2 * s:2 * s + 2]
        code, steps = status[s], out["steps"][s]
        bad_product = name == "verify" and s == 0
        verified = 6 if code == 6 else 5 if code else 3 if bad_product else 0
        assert out["verified"][s] == verified, (name, s, out)
        assert out["saved"][vec] == (saved[vec] if verified else out["x"][vec]), name
        if verified:
            assert out["fit"][vec] == [0] * 3
        if code >= 2:
            assert out["error"][s] == -1 and steps == 0
            assert out["x"][vec] == out["gradient"][vec] == [0] * 3
            continue
        assert 0 <= steps <= data["limit"][s]
        assert out["x"][vec][n:] == out["gradient"][vec][n:] == [0] * (3 - n)
        x = out["x"][vec][:n]
        lo, hi = data["lower"][vec][:n], data["upper"][vec][:n]
        assert all(l <= v <= h for l, v, h in zip(lo, x, hi))
        count = data["source"][2 * s]
        if steps == 0:
            seed = saved[vec][:n] if count else [0] * n
            assert x == [min(h, max(l, v)) for v, l, h in zip(seed, lo, hi)]
        # Apply the original triples directly, including duplicates. No CSR
        # or solver scratch is used to check the raw gradient and active set.
        raw = [(data["raw_rows"][k], data["raw_cols"][k], data["contributions"][k])
               for k in range(5 * s, 5 * s + count)]
        y = [math.fsum(v * x[j] for r, j, v in raw if r == i) for i in range(m)]
        if not verified:
            assert math.dist(out["fit"][vec], y + [0] * (3 - m)) <= eps
        g = list(x)
        for i, j, value in raw:
            w = data["weights"][start + i]
            if w:
                g[j] += value * w * (y[i] - data["b"][start + i])
        assert math.dist(out["gradient"][vec][:n], g) <= eps, (name, s, g, out["gradient"])
        # Test both feasible directions at each coordinate independently.
        violation = max(max(d if v > l else 0, -d if v < h else 0, 0) for d, v, l, h in zip(g, x, lo, hi))
        assert abs(violation - out["error"][s]) <= eps
        assert (out["error"][s] <= tol) == (code == 0)
        if code == 1:
            assert steps == data["limit"][s] and violation > tol
        else:
            assert violation <= tol + eps
        if s == 0:
            expected = {
                "first": [0.5, 1.5], "lock": [1, 4 / 3], "unlock": [7 / 8, 11 / 8],
                "project": [0.5, 11 / 8], "recover": [7 / 8, 11 / 8], "zero": [0.5, -1],
                "restore": [0.5, 1.5],
            }
            if name in expected:
                assert math.dist(x, expected[name]) <= tol
            if name == "project":
                assert abs(violation - 3 / 8) <= 3 * tol
            if name == "precision":
                assert x == [hi[0]] and steps == 1
        elif name in ("first", "lock", "unlock", "restore"):
            assert x == [-1, 2, 1] and g == [3, 0, 1]
        elif name == "project":
            assert steps == 1 and x == [2]
        elif name == "recover":
            assert x == [1] and steps == 0
        print(name, s, code, steps, x, "g", g, "violation", violation, "saved", out["saved"][vec])


def replay(runtime, module, dtype):
    plan = module.execution_plan("box_fit")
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
        dict(a, lower=a["upper"]),
        dict(a, saved=a["x"]),
        dict(a, scale=a["saved"]),
        dict(a, error=a["b"]),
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
        saved = [0.0] * 6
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
        assert call.info["dispatch_count"] == 4
        print(runtime.arch, "box_fit", dtype, call.info)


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
