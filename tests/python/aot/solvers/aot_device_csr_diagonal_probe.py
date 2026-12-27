"""Check dynamic inverse diagonals using the Runtime and original input equations."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def layout(kind, single):
    indices = dict(assembled=1, limit=1, status=1, steps=1, verified=1, states=2)
    width = 4 if kind == "minres" else 3
    vectors = dict.fromkeys(("b", "seed", "x", "residual", "product", "p"), width)
    if kind == "minres":
        indices.update(rows=5, columns=8)
        vectors.update(workspace=16, values=8)
        for k in "ajh":
            indices.update({k + "r": 3, k + "c": 4, k + "s": 2, k + "prior": 1})
            vectors[k + "v"] = 4
        if not single:
            indices["shapes"] = 2
    else:
        indices.update(rows=4, columns=6, source=2, raw_rows=7, raw_cols=7, prior=1)
        vectors.update(workspace=25, values=6, contributions=7)
    if not single:
        indices["orders"] = 1
    slots = 1 if single else 2
    return [{k: n * slots for k, n in d.items()} for d in (indices, vectors)]


def slot(data, entries, p, rhs, exact, *, limit=2, steps=2, code=0, seed=None):
    n = len(rhs)
    width = 4 if "ar" in data else 3
    tail = [math.inf] * (width - n)
    inputs = dict(data, p=p + tail, b=rhs + tail, limit=[limit], seed=(seed or [0] * n) + tail)
    return inputs, (entries, exact, n, code, steps)


def block(small=False):
    # Independent reference entries for K = [[A, J.T], [J, 0]].
    d = dict(
        shapes=[2, 2], ar=[0, 1, 2], ac=[0, 1, -1, -1], av=[4, 64, 0, 0],
        jr=[0, 1, 2], jc=[0, 1, -1, -1], jv=[2, 4, 0, 0], js=[2, 0],
        hr=[0, 0, 0], hc=[-1] * 4, hv=[0] * 4, hs=[0, 0],
        aprior=[0], jprior=[0], hprior=[0], **{"as": [2, 0]},
    )
    if small:
        d.update(shapes=[1, 0], ar=[0, 1, -1], js=[0, 0], **{"as": [1, 0]})
        return slot(d, [(0, 0, 4)], [1/4], [8], [2], steps=1)
    entries = [(0, 0, 4), (1, 1, 64), (2, 0, 2), (3, 1, 4), (0, 2, 2), (1, 3, 4)]
    return d, entries


def coo(entries, p, rhs, target, **options):
    pad = 7 - len(entries)
    data = dict(
        orders=[len(rhs)], source=[len(entries), 0], prior=[0],
        raw_rows=[i for i, _, _ in entries] + [-1] * pad, raw_cols=[j for _, j, _ in entries] + [-1] * pad,
        contributions=[v for _, _, v in entries] + [math.inf] * pad,
    )
    return slot(data, entries, p, rhs, target, **options)


def cases(single, kind):
    symmetric = kind == "minres"
    transpose = kind == "transpose"
    neighbor = block(True) if symmetric else coo([(0, 0, 4)], [1/4], [8], [2], steps=1)

    def frame(label, a, b=neighbor):
        if single:
            return label, {k: v for k, v in a[0].items() if k not in ("shapes", "orders")}, (a[1],)
        return label, {k: v + b[0][k] for k, v in a[0].items()}, (a[1], b[1])

    if symmetric:
        d, entries = block()
        p = [1/4, 1/64, 1, 4]
        rhs, exact = [2, 8, 0, 0], [0, 0, 1, 2]

        def problem(scale, target, **options):
            return slot(d, entries, scale, rhs, target, **options)

        yield frame("one", problem(p, [1/4, 1/16, 0, 0], limit=1, steps=1, code=1))
        yield frame("tiny", problem([q * 2**-100 for q in p], [0]*4, limit=0, steps=0, code=1))
        yield frame("identity", problem([1]*4, [0.40180185, 0.13064593, -0.01230468, -0.09843744], code=1))
        seed = [0, 0, 1, 0]
    else:
        tail = [0] if single else []
        entries = [(0, 0, 2), (0, 1, 1), (1, 1, 4)] + ([(2, 2, 1)] if single else [])
        p = [1/2, 1/4] + ([1] if single else [])
        rhs = [1, 1] + tail
        exact = ([1/2, 1/8] if transpose else [3/8, 1/4]) + tail

        def problem(scale, target, **options):
            return coo(entries, scale, rhs, target, **options)

        first = ([10/26, 5/26] if transpose else [18/41, 9/41]) + tail
        yield frame("one", problem(p, first, limit=1, steps=1, code=1))
        # Present the transpose in the second plan so op(A) P is the same C.
        cyclic = [(0, 0, 2), (1, 1, 4), (2, 2, 1), (0, 2, 1/2), (1, 0, 1), (2, 1, 2)]
        if transpose:
            cyclic = [(j, i, v) for i, j, v in cyclic]
        inputs = cyclic, [1/2, 1/4, 1], [1, 0, 0]
        yield frame("three", coo(*inputs, [94/189, -22/189, 32/189], limit=3, steps=3, code=1))
        yield frame("cycle", coo(*inputs, [4/9, -1/9, 2/9], limit=64, steps=None))
        seed = [1, 0] + tail

    solved = problem(p, exact)
    yield frame("solve", solved)
    yield frame("seed", problem([4*q for q in p], exact, seed=seed))
    yield frame("warm", problem(p, exact, limit=0, steps=0, seed=exact))
    for label, value in (("zero", 0), ("negative", -1), ("nan", math.nan), ("infinite", math.inf)):
        yield frame(label, problem(p[:-1] + [value], None, limit=0, steps=0, code=2, seed=exact))
    if not single:
        yield frame("exchange", neighbor, solved)
        disabled = dict(neighbor[0])
        if symmetric:
            disabled["shapes"] = [0, 0]
        else:
            disabled["orders"] = [0]
        yield frame("disabled", (disabled, ([], None, 0, 6, 0)), solved)
    yield frame("recover", solved)


def check(label, data, refs, out, dtype, kind):
    eps = 3e-5 if dtype == "f32" else 3e-12
    tol = 1e-5 if dtype == "f32" else 1e-12
    width = 4 if kind == "minres" else 3
    errors = [0.0] * 4

    def compare(index, a, b):
        delta = abs(a - b)
        assert delta < eps, (label, index, a, b)
        errors[index] = max(errors[index], delta)

    for s, (entries, expected, n, code, steps) in enumerate(refs):
        vec = slice(width*s, width*(s+1))
        x, residual, product = (out[k][vec] for k in ("x", "residual", "product"))
        assert out["assembled"][s] == (6 if code == 6 else 0), (label, s, out)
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
            if label == "identity" and not s:
                assert abs(x[i] - expected[i]) < 2e-5
            else:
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
        elif label == "identity":
            assert abs(beta - 1.046) < 0.001
        elif label == "three":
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
        a[key].write(array("i" if key in indices else fmt, [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        dict(a, p=runtime.ndarray("f32" if dtype == "f64" else "f64", vectors["p"])),
        dict(a, p=runtime.ndarray(dtype, vectors["p"] - 1)),
        dict(a, p=a["seed"]),
        dict(a, p=a["x"]),
        dict(a, p=a["residual"]),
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
        assert call.info["dispatch_count"] == 3
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for single in ((False, True) if mode == "all" else (False,)):
                for kind in ("minres", "forward", "transpose"):
                    replay(runtime, module, dtype, single, kind)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
