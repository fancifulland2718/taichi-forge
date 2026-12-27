"""Check block Cholesky preconditioning using the Runtime and original input equations."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


B = [4, 2, 2, 2]
D = [1, 1, 1, 5]
I = [1, 0, 0, 1]
BAD = [1, 2, 2, 1]


def layout(kind, single):
    indices = dict(assembled=1, limit=1, status=1, steps=1, verified=1, states=2, rows=5, columns=12, factor_status=2)
    vectors = dict.fromkeys(("b", "seed", "x", "residual", "product"), 4)
    vectors.update(workspace={"minres": 20, "cg": 16}.get(kind, 29), values=12)
    if kind == "minres":
        for k in "ajh":
            indices.update({k + "r": 3, k + "c": 4, k + "s": 2, k + "prior": 1})
            vectors[k + "v"] = 4
        if not single:
            indices["shapes"] = 2
    else:
        indices.update(source=2, raw_rows=12, raw_cols=12, prior=1)
        vectors["contributions"] = 12
    if not single:
        indices["orders"] = 1
    slots = 1 if single else 2
    idx, vec = [{k: n * slots for k, n in d.items()} for d in (indices, vectors)]
    vec.update(blocks=(2 * slots, 2, 2), factor=(2 * slots, 2, 2))
    return idx, vec


def slot(data, entries, blocks, rhs, exact, *, limit=2, steps=2, code=0, seed=None):
    n = len(rhs)
    tail = [math.inf] * (4 - n)
    inputs = dict(data, blocks=blocks, b=rhs + tail, limit=[limit], seed=(seed or [0] * n) + tail)
    return inputs, (entries, exact, n, code, steps)


def block(small=False):
    d = dict(
        shapes=[2, 2], ar=[0, 2, 4], ac=[0, 1, 0, 1], av=B,
        jr=[0, 2, 4], jc=[0, 1, 0, 1], jv=[2, 1, 2, 3], js=[4, 0],
        hr=[0, 0, 0], hc=[-1] * 4, hv=[0] * 4, hs=[0, 0],
        aprior=[0], jprior=[0], hprior=[0], **{"as": [4, 0]},
    )
    entries = [(0, 0, 4), (0, 1, 2), (1, 0, 2), (1, 1, 2)]
    if small:
        d.update(shapes=[2, 0], js=[0, 0])
        return slot(d, entries, B + BAD, [2, 2], [0, 1], steps=1)
    j = [(2, 0, 2), (2, 1, 1), (3, 0, 2), (3, 1, 3)]
    return d, entries + j + [(c, r, v) for r, c, v in j]


def coo(entries, blocks, rhs, target, **options):
    pad = 12 - len(entries)
    data = dict(
        orders=[len(rhs)], source=[len(entries), 0], prior=[0],
        raw_rows=[i for i, _, _ in entries] + [-1] * pad, raw_cols=[j for _, j, _ in entries] + [-1] * pad,
        contributions=[v for _, _, v in entries] + [math.inf] * pad,
    )
    return slot(data, entries, blocks, rhs, target, **options)


def cases(single, kind):
    symmetric = kind == "minres"
    transpose = kind == "transpose"
    neighbor = block(True) if symmetric else coo([(0, 0, 1), (1, 1, 1)], I + BAD, [2, 0], [2, 0], steps=1)

    def frame(label, a, b=neighbor):
        if single:
            return label, {k: v for k, v in a[0].items() if k not in ("shapes", "orders")}, (a[1],)
        return label, {k: v + b[0][k] for k, v in a[0].items()}, (a[1], b[1])

    p = B + (D if single or symmetric else BAD)
    steps = 1 if kind == "cg" else 2
    if symmetric:
        d, entries = block()
        rhs, exact = [2, 2, 0, 0], [0, 0, 1/2, 1/2]
        seed = [0, 0, 1, 0]

        def problem(blocks, target, **options):
            return slot(d, entries, blocks, rhs, target, **options)

        yield frame("one", problem(p, [0, 1/2, 0, 0], limit=1, steps=1, code=1))
        yield frame("tiny", problem([q * 2**100 for q in p], [0]*4, limit=0, steps=0, code=1))
        yield frame("other", slot(d, entries, p, [4, 4, 0, 0], [0, 0, 1, 1]))
    else:
        tail = [0, 0] if single else []
        seed = [1, 0] + tail
        if kind == "cg":
            entries = [(0, 0, 4), (0, 1, 2), (1, 0, 2), (1, 1, 2)]
            rhs, exact = [2, 2] + tail, [0, 1] + tail
        else:
            entries = [(0, 0, 2), (0, 1, 1), (1, 1, 4)]
            rhs = [1, 3] + tail
            exact = ([1/2, 5/8] if transpose else [1/8, 3/4]) + tail
        if single:
            entries += [(2, 2, 1), (3, 3, 1)]

        def problem(blocks, target, **options):
            return coo(entries, blocks, rhs, target, **options)

        if kind == "cg":
            yield frame("one", problem(p, exact, limit=1, steps=1))
            yield frame("unit", problem(I + I, [0.4, 0.4] + tail, limit=1, steps=1, code=1))
            yield frame("other", coo(entries, p, [4, 2] + tail, [1, 0] + tail, steps=1))
        else:
            first = ([-10/34, 25/34] if transpose else [-122/401, 305/401]) + tail
            yield frame("one", problem(p, first, limit=1, steps=1, code=1))
            # op(A) = C diag(B,D), C u = (u0+u2/2,u1+u0/2,u2+u1/2,u3).
            rows = [[4, 2, 1/2, 1/2], [4, 3, 0, 0], [1, 1, 1, 1], [0, 0, 1, 5]]
            cyclic = [(i, j, v) for i, row in enumerate(rows) for j, v in enumerate(row) if v]
            if transpose:
                cyclic = [(j, i, v) for i, j, v in cyclic]
            inputs = cyclic, B + D, [1, 0, 0, 0]
            target = [138/189, -182/189, 40/189, -8/189]
            yield frame("three", coo(*inputs, target, limit=3, steps=3, code=1))
            yield frame("cycle", coo(*inputs, [6/9, -8/9, 2.5/9, -0.5/9], limit=64, steps=None))

    solved = problem(p, exact, steps=steps)
    yield frame("solve", solved)
    yield frame("seed", problem([4*q for q in p], exact, seed=seed, steps=steps))
    yield frame("warm", problem(p, exact, limit=0, steps=0, seed=exact))
    yield frame("zero", problem(p, seed, limit=0, steps=0, code=1, seed=seed))
    for label, broken in (("pivot", BAD), ("nonfinite", [1, 0, math.inf, 1])):
        bad = p[:4] + broken if len(rhs) == 4 else broken + p[4:]
        yield frame(label, problem(bad, None, limit=0, steps=0, code=5, seed=exact))
    prior, ref = problem(p, None, steps=0, code=5)
    prior["jprior" if symmetric else "prior"] = [9]
    yield frame("upstream", (prior, ref))
    if not single:
        yield frame("exchange", neighbor, solved)
        disabled = dict(neighbor[0], blocks=BAD * 2)
        if symmetric:
            disabled["shapes"] = [0, 0]
        else:
            disabled["orders"] = [0]
        yield frame("disabled", (disabled, ([], None, 0, 6, 0)), solved)
    yield frame("recover", solved)


def check(label, data, refs, out, dtype, kind):
    eps = 3e-5 if dtype == "f32" else 3e-12
    tol = 1e-5 if dtype == "f32" else 1e-12
    width = 4
    errors = [0.0] * 4

    def compare(index, a, b):
        delta = abs(a - b)
        assert delta < eps, (label, index, a, b)
        errors[index] = max(errors[index], delta)

    for s, (entries, expected, n, code, steps) in enumerate(refs):
        vec = slice(width*s, width*(s+1))
        x, residual, product = (out[k][vec] for k in ("x", "residual", "product"))
        if label == "upstream" and s == 0:
            assert out["assembled"][s] != 0
        else:
            assert out["assembled"][s] == (6 if code == 6 else 0), (label, s, out)
        states = out["factor_status"][2*s:2*s+2]
        if n == 0:
            assert states == [2, 2]
        elif label in ("pivot", "nonfinite") and s == 0:
            assert states[n//2 - 1] == (2 if label == "pivot" else -1)
        else:
            assert states[:n//2] == [0] * (n//2)
            if n == 2 and label != "unit":
                assert states[1] == 2
        assert out["status"][s] == code and out["verified"][s] == (6 if code == 6 else 5 if code else 0), (label, s, out)
        assert 0 <= out["steps"][s] <= data["limit"][s]
        if steps is not None:
            assert out["steps"][s] == steps, (label, s, out)
        if code:
            assert product == [0] * width
        if code > 1:
            assert x == residual == [0] * width
            continue
        assert x[n:] == residual[n:] == product[n:] == [0] * (width - n)
        if kind == "transpose":
            entries = [(j, i, v) for i, j, v in entries]
        actual = []
        for i in range(n):
            compare(0, x[i], expected[i])
            ax = math.fsum(v * x[j] for row, j, v in entries if row == i)
            r = data["b"][width*s+i] - ax
            actual.append(r)
            compare(1, residual[i], r)
            if not code:
                compare(3, product[i], ax)
        beta = math.hypot(*actual)
        assert (math.hypot(*residual) <= tol) == (beta <= tol) == (code == 0)
        if not code:
            errors[2] = max(errors[2], beta)
        elif label == "three" and s == 0:
            assert abs(beta - math.sqrt(45)/63) < eps
    print("CHECK", label, dtype, *errors, out["status"], out["verified"], out["steps"],
          out["x"], out["residual"], out["product"])


def replay(runtime, module, dtype, single, kind):
    name = ("single_" if single else "") + kind
    plan = module.execution_plan(name)
    indices, vectors = layout(kind, single)
    a = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
    a.update({k: runtime.ndarray(dtype, n) for k, n in vectors.items()})
    fmt = "d" if dtype == "f64" else "f"
    for key, size in {**indices, **vectors}.items():
        count = math.prod(size) if isinstance(size, tuple) else size
        a[key].write(array("i" if key in indices else fmt, [42] * count))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        {k: v for k, v in a.items() if k != "factor_status"},
        dict(a, factor=runtime.ndarray("f32" if dtype == "f64" else "f64", vectors["factor"])),
        dict(a, factor=runtime.ndarray(dtype, math.prod(vectors["factor"]))),
        dict(a, factor_status=runtime.ndarray("i32", indices["factor_status"] - 1)),
        dict(a, factor=a["blocks"]),
        dict(a, factor_status=a["states"]),
        dict(a, workspace=runtime.ndarray(dtype, vectors["workspace"] - 1)),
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
        for label, data, codes in cases(single, kind):
            for key, items in data.items():
                a[key].write(array("i" if key in indices else fmt, items))
            saved = {k: a[k].read() for k in data}
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            assert saved == {k: a[k].read() for k in data}
            check(label, data, codes, out, dtype, kind)
        assert call.info["launches"] == len(list(cases(single, kind)))
        assert call.info["dispatch_count"] == 4
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for single in ((False, True) if mode == "all" else (False,)):
                for kind in ("minres", "cg", "forward", "transpose"):
                    replay(runtime, module, dtype, single, kind)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
