"""Independent weighted fit references for a standalone Runtime process."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INDICES = dict(
    shapes=2, source=2, prior=1, raw_rows=7, raw_cols=7, rows=4, columns=6, states=2,
    assembled=1, limit=1, status=1, steps=1, verified=1,
)
VECTORS = dict(contributions=7, values=6, b=3, weights=3, x=3, scratch=9, metrics=2, fit=3)
INPUTS = ("shapes", "source", "prior", "raw_rows", "raw_cols", "contributions", "limit", "b", "weights")


def slot(n, entries, b, w, solution, null=(), codes=(0, 0), limit=8):
    tail = 7 - len(entries)
    data = dict(
        shapes=[len(b), n], source=[len(entries), 0], prior=[0], limit=[limit],
        raw_rows=[i for i, _, _ in entries] + [-1] * tail,
        raw_cols=[j for _, j, _ in entries] + [2**31 - 1] * tail,
        contributions=[a for _, _, a in entries] + [math.inf] * tail,
        b=b + [math.inf] * (3 - len(b)), weights=w + [-1] * (3 - len(w)),
    )
    return data, (solution, null, codes)


def cases(dtype, count=2):
    def frame(label, *slots):
        parts = slots[:count]
        return label, {k: sum((data[k] for data, _ in parts), []) for k in INPUTS}, [ref for _, ref in parts]

    tall = [(2, 1, -1), (0, 1, 1), (1, 0, 1), (2, 0, 1), (0, 0, 0.25), (1, 1, 1), (0, 0, 0.75)]
    wide = [(0, 2, 1), (1, 1, 1), (0, 0, 1), (1, 2, 1)]
    a = slot(2, tall, [1, 5, 2], [1, 3, 0], [2, 2], [1, -1])
    b = slot(3, wide, [4, 5], [1, 1], [1, 2, 3], [1, 1, -1])
    yield frame("rank", a, b)
    yield frame("weight", slot(2, tall, [1, 5, 2], [1, 3, 1], [3, 1]), b)
    yield frame("rhs", slot(2, tall, [1, 5, -2], [1, 3, 1], [1, 3]), b)
    yield frame("reshape", b, a)
    if count == 1:
        return
    exponent = 600 if dtype == "f64" else 80
    for label, factor in (("tiny", 2.0**-exponent), ("large", 2.0**exponent)):
        entries = [(i, j, v * factor) for i, j, v in tall]
        yield frame(label, slot(2, entries, [factor, 5 * factor, 2 * factor], [1, 3, 0], [2, 2], [1, -1]), b)
    yield frame("empty-column", slot(3, [(1, 1, 2)], [7, 2], [1, 1], [0, 1, 0]), a)
    yield frame("zero", slot(2, [], [1, 2], [1, 1], [0, 0], limit=0),
                slot(2, tall, [1, 5, 2], [0, 0, 0], [0, 0], limit=0))
    yield frame("limit", slot(3, wide, [4, 5], [1, 1], None, codes=(0, 1), limit=1), a)
    yield frame("no-steps", slot(2, tall, [1, 5, 2], [1, 3, 0], None, codes=(0, 1), limit=0), b)
    yield frame("bad-weight", slot(2, tall, [1, 5, 2], [1, -3, 0], None, codes=(0, 2)), b)
    yield frame("bad-rhs", slot(3, wide, [4, math.inf], [1, 1], None, codes=(0, 2)), a)
    yield frame("numeric", slot(1, [(0, 0, 2.0**-exponent)], [2.0**exponent], [1], None, codes=(0, 3)), a)
    yield frame("capacity", slot(3, [(i // 3, i % 3, 1) for i in range(7)], [1] * 3, [1] * 3,
                                 None, codes=(1, 5)), b)
    yield frame("disabled", slot(0, [], [], [], None, codes=(6, 6)), b)
    yield frame("bad-index", slot(2, [(0, 2, 1)], [2], [1], None, codes=(2, 5)), a)
    yield frame("upstream", (dict(a[0], prior=[3]), (None, (), (5, 5))), b)
    yield frame("overflow", (dict(b[0], source=[4, 1]), (None, (), (4, 5))), a)
    yield frame("recover", a, b)


def check(label, data, refs, out, dtype):
    eps = 4e-5 if dtype == "f32" else 5e-12
    errors = [0.0] * 6

    def compare(index, a, b):
        error = abs(a - b)
        assert error < eps, (label, index, a, b)
        errors[index] = max(errors[index], error)

    for s, (expected, null, (assembled, code)) in enumerate(refs):
        pair = slice(2*s, 2*s+2)
        vec = slice(3*s, 3*s+3)
        x, fit = out["x"][vec], out["fit"][vec]
        norm, relative = out["metrics"][pair]
        steps = out["steps"][s]
        assert out["assembled"][s] == assembled and out["status"][s] == code, (label, out)
        assert out["verified"][s] == (6 if code == 6 else 5 if code else 0)
        if code:
            assert x == fit == [0] * 3
            if code == 1:
                assert steps == data["limit"][s] and norm > 0 and relative > eps
                if not steps:
                    compare(2, norm, math.sqrt(76))
                    compare(5, relative, 1)
            else:
                assert norm == relative == 0
            continue

        m, n = data["shapes"][pair]
        assert 0 <= steps <= data["limit"][s]
        assert x[n:] == [0] * (3 - n) and fit[m:] == [0] * (3 - m)
        for j in range(n):
            compare(0, x[j], expected[j])
        if null:
            compare(1, math.fsum(v * z for v, z in zip(x, null)), 0)
        # Reconstruct from the original COO entries, with a common unit for
        # J and b to keep the independent reference in range at both scales.
        scale = 1.0
        if s == 0 and label in ("large", "tiny"):
            scale = data["b"][0]
        entries = range(7 * s, 7 * s + data["source"][2*s])
        rows, cols = data["raw_rows"], data["raw_cols"]
        vals = [v / scale for v in data["contributions"]]
        rhs, w = [v / scale for v in data["b"][vec]], data["weights"][vec]
        ax = [math.fsum(vals[k] * x[cols[k]] for k in entries if rows[k] == i) for i in range(m)]
        for i in range(m):
            compare(3, fit[i] / scale, ax[i])
        residual = [ax[i] - rhs[i] for i in range(m)]
        rss = math.fsum(w[i] * residual[i]**2 for i in range(m))
        compare(2, norm / scale, math.sqrt(rss))
        if label in ("rank", "weight", "rhs", "tiny", "large", "recover") and s == 0:
            compare(2, rss, 12)

        def gradient(r):
            return max(abs(math.fsum(vals[k] * w[rows[k]] * r[rows[k]] for k in entries if cols[k] == j))
                       for j in range(n))

        initial = gradient(rhs)
        actual = gradient(residual)
        compare(4, actual / max(initial, 1), 0)
        compare(5, relative, actual / initial if initial else 0)
        assert 0 <= relative <= (1e-5 if dtype == "f32" else 1e-12)
    print("CHECK", label, dtype, *errors, out["status"], out["verified"], out["steps"], out["x"], out["fit"])


def replay(runtime, module, dtype, count):
    plan = module.execution_plan("fit" if count == 2 else "single")
    indices, vectors = ({k: n * count for k, n in d.items()} for d in (INDICES, VECTORS))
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
        dict(a, x=a["weights"]),
        dict(a, scratch=runtime.ndarray(dtype, vectors["scratch"] - 1)),
        dict(a, metrics=runtime.ndarray(dtype, (count, 2))),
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
        for label, data, codes in cases(dtype, count):
            for key, items in data.items():
                a[key].write(array("i" if key in indices else fmt, items))
            saved = {k: a[k].read() for k in INPUTS}
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            assert saved == {k: a[k].read() for k in INPUTS}
            check(label, data, codes, out, dtype)
        assert call.info["launches"] == len(list(cases(dtype, count)))
        assert call.info["dispatch_count"] == 3
        print("PLAN", runtime.arch, count, dtype, call.info)


def main(arch, path, dtype="f32", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module, dtype, 2)
            if mode == "all":
                replay(runtime, module, dtype, 1)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
