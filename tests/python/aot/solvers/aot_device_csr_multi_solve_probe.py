"""Check independent RHS columns and gated products using only the Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


KINDS = ("cg", "gmres", "transpose")
ZERO = (0, 0)
SPD = [(0, 1, 1), (1, 1, 2), (0, 0, 3), (1, 0, 1), (0, 0, -1)]
GENERAL = [(0, 0, 2), (0, 1, 1), (1, 1, 1)]
IDENTITY = [(1, 0), (0, 1), ZERO]


def plan_name(single, kind):
    base = "single" if single else "batch"
    return base if kind == "cg" else base + "_" + kind


def layout(single, kind):
    indices = dict(raw_rows=5, raw_cols=5, rows=3, columns=5, prior=1, assembled=1, limit=3, status=3,
                   steps=3, verified=3, source=2, states=2)
    if not single:
        indices["orders"] = 1
    s = 1 if single else 2
    work = 8 if kind == "cg" else 21 if single else 12
    dense = (2, 3) if single else (2, 2, 3)
    vectors = dict.fromkeys(("b", "seed", "x", "residual", "product"), dense)
    vectors.update(contributions=5*s, values=5*s, work=3*s*work)
    return {k: v*s for k, v in indices.items()}, vectors


def slot(entries, rhs, target, *, n=2, seed=None, limit=(32, 32, 32), codes=(0, 0, 0), steps=None, prior=0):
    def pack(cols):
        return [col[i] if i < n else math.inf for i in range(2) for col in cols]

    pad = 5 - len(entries)
    data = dict(
        orders=[n], source=[len(entries), 0], prior=[prior], limit=list(limit),
        raw_rows=[i for i, _, _ in entries] + [-1] * pad, raw_cols=[j for _, j, _ in entries] + [-1] * pad,
        contributions=[v for _, _, v in entries] + [math.inf] * pad,
        b=pack(rhs), seed=pack(seed or [ZERO] * 3),
    )
    return data, (entries, target, n, codes, steps)


def cases(single, kind="cg"):
    other = slot([(0, 0, 2)], [(4,), (0,), (4,)], [(2,), (0,), (2,)], n=1, steps=(1, 0, 1))

    def frame(label, case, neighbor=other):
        if single:
            data = {k: v for k, v in case[0].items() if k != "orders"}
            refs = (case[1],)
        else:
            data = {k: v + neighbor[0][k] for k, v in case[0].items()}
            refs = (case[1], neighbor[1])
        return kind + "-" + label, data, refs

    if kind == "cg":
        rhs = [(1, 1), (1, 0), (2, -2)]
        exact = [(1/3, 1/3), (2/3, -1/3), (2, -2)]
        normal = slot(SPD, rhs, exact, limit=(1, 2, 1), steps=(1, 2, 1))
        for scale in (1, 65536):
            # A block norm masks the middle residual of 1/2 in the second frame.
            yield frame("one" if scale == 1 else "scaled", slot(
                SPD, [(scale, scale), *rhs[1:]], [(scale/3, scale/3), (0.5, 0), exact[2]],
                limit=(1, 1, 1), codes=(0, 1, 0), steps=(1, 1, 1),
            ))
        yield frame("two", normal)
        yield frame("seeds", slot(
            SPD, [(3, 3), (1, 0), ZERO], [(1, 1), (0, 1), ZERO], seed=[(1, 1), (0, 1), ZERO],
            limit=(0, 0, 0), codes=(0, 1, 0), steps=(0, 0, 0),
        ))
        yield frame("related", slot(
            SPD, [rhs[0], rhs[0], (2, 2)], [exact[0], exact[0], (2/3, 2/3)], steps=(1, 1, 1),
        ))
        yield frame("invalid", slot(
            SPD, [rhs[0], (math.nan, 0), rhs[2]], exact, limit=(1, 1, -1), codes=(0, 2, 2), steps=(1, 0, 0),
        ))
    else:
        forward = kind == "gmres"
        exact = [(0.5, 0), (-0.5, 1), ZERO] if forward else [(0.5, -0.5), (0, 1), ZERO]
        normal = slot(GENERAL, IDENTITY, exact, steps=(1, 2, 0) if forward else (2 if single else None, 1, 0))
        yield frame("unit", normal)
        trial = [(0.5, 0), (0, 0.5), ZERO] if forward else [(0.4, 0), (0, 1), ZERO]
        yield frame("one", slot(
            GENERAL, IDENTITY, trial, limit=(1, 1, 0), codes=(0, 1, 0) if forward else (1, 0, 0), steps=(1, 1, 0),
        ))
        yield frame("warm", slot(GENERAL, IDENTITY, exact, seed=exact, limit=(0, 0, 0), steps=(0, 0, 0)))
        if not single:
            yield frame("restart", slot(
                [(0, 0, 2), (1, 1, 1)], [(1, 1), (1, 0), ZERO], [(0.45, 0.9), (0.5, 0), ZERO],
                limit=(2, 2, 0), codes=(1, 0, 0), steps=(2, 1, 0),
            ))
            # With restart=1 a perpendicular first direction stalls this column.
            rot = [(0, 1, 1), (1, 0, -1)]
            own = (1, 0) if forward else (-1, 0)
            yield frame("stalled", slot(
                rot, [(1, 0), (0, -1), ZERO], [ZERO, own, ZERO], seed=[ZERO, own, ZERO],
                codes=(7, 0, 0), steps=(1, 0, 0),
            ))

    yield frame("bad-seed", slot(SPD, [(3, 3)] * 3, [(1, 1)] * 3, seed=[ZERO, (0, math.inf), ZERO], codes=(0, 2, 0)))
    yield frame("upstream", slot(SPD, IDENTITY, [], prior=9, codes=(5,)*3, steps=(0,)*3))
    yield frame("assembly", slot([(0, 2, 1)], IDENTITY, [], codes=(5,)*3, steps=(0,)*3))
    if not single:
        yield frame("shrink", other, normal)
        yield frame("disabled", slot([], [ZERO] * 3, [], n=0, codes=(6,)*3, steps=(0,)*3), normal)
    yield frame("recover", normal)


def flat(values):
    return [num for v in values for num in (flat(v) if isinstance(v, list) else [v])]


def check(label, data, refs, out, dtype):
    tol = 1e-5 if dtype == "f32" else 1e-12
    errors = [0.0] * 5
    transpose = label.startswith("transpose-")
    values = {k: flat(out[k]) for k in ("x", "residual", "product")}

    def compare(index, a, b, scale=1.0):
        delta = abs(a - b) / max(1.0, scale)
        assert delta < tol * 3, (label, index, a, b)
        errors[index] = max(errors[index], delta)

    for s, (entries, target, n, codes, steps) in enumerate(refs):
        if data["prior"][s]:
            assert out["assembled"][s] == 5
        elif s == 0 and label.endswith("-assembly"):
            assert out["assembled"][s] == 2
        else:
            assert out["assembled"][s] == (6 if not n else 0), (label, s, out)
        for c, code in enumerate(codes):
            lane = 3*s + c
            vec = slice(6*s + c, 6*s + 6, 3)
            x, residual, product = (values[k][vec] for k in ("x", "residual", "product"))
            assert out["status"][lane] == code, (label, lane, out)
            assert out["verified"][lane] == (6 if not n else 5 if code else 0), (label, lane, out)
            assert 0 <= out["steps"][lane] <= max(0, data["limit"][lane])
            if steps and steps[c] is not None:
                assert out["steps"][lane] == steps[c], (label, lane, out)
            if code:
                assert product == [0, 0]
            if code >= 2:
                assert x == residual == [0, 0]
                continue
            assert x[n:] == residual[n:] == product[n:] == [0] * (2 - n)
            b = data["b"][vec][:n]
            scale = math.hypot(*b)
            true = []
            for i in range(n):
                compare(0, x[i], target[c][i], scale)
                ax = math.fsum(v*x[r if transpose else j] for r, j, v in entries if (j if transpose else r) == i)
                true.append(b[i] - ax)
                compare(1, residual[i], true[-1], scale)
                if not code:
                    compare(2, product[i], ax, scale)
            compare(3, math.hypot(*residual), math.hypot(*true), scale)
            assert (math.hypot(*true) <= tol*scale) == (code == 0), (label, lane, true, out)
            if not code:
                errors[4] = max(errors[4], math.hypot(*true) / max(1.0, scale))
    print("CHECK", label, dtype, *errors, out["status"], out["verified"], out["steps"],
          values["x"], values["residual"], values["product"], flush=True)


def replay(runtime, module, dtype, single, kind):
    name = plan_name(single, kind)
    plan = module.execution_plan(name)
    indices, vectors = layout(single, kind)
    fmt = "d" if dtype == "f64" else "f"

    def allocate():
        a = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
        a.update({k: runtime.ndarray(dtype, n) for k, n in vectors.items()})
        for key, size in {**indices, **vectors}.items():
            count = size if isinstance(size, int) else math.prod(size)
            a[key].write(array("i" if key in indices else fmt, [42] * count))
        return a

    def snapshot(a):
        return {k: v.read() for k, v in a.items()}

    a = allocate()
    before = snapshot(a)
    for bad in (
        {k: v for k, v in a.items() if k != "seed"},
        dict(a, x=runtime.ndarray("f32" if dtype == "f64" else "f64", vectors["x"])),
        dict(a, b=runtime.ndarray(dtype, (3, 2) if single else (2, 3, 2))),
        dict(a, work=runtime.ndarray(dtype, vectors["work"] - 1)),
        dict(a, status=runtime.ndarray("i32", indices["status"] - 1)),
        dict(a, residual=a["seed"]), dict(a, x=a["residual"]), dict(a, status=a["limit"]),
    ):
        try:
            with plan.prepare(module, bad):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            assert before == snapshot(a)
            continue
        raise AssertionError("Accepted invalid bindings")

    def submit(call, arrays, frame):
        label, data, refs = frame
        for key, items in data.items():
            arrays[key].write(array("i" if key in indices else fmt, items))
        saved = {k: arrays[k].read() for k in data}
        with call.submit() as ticket:
            ticket.wait()
        out = {}
        for key, raw in snapshot(arrays).items():
            items = array("i" if key in indices else fmt)
            items.frombytes(raw)
            out[key] = items.tolist()
        assert saved == {k: arrays[k].read() for k in data}
        check(label, data, refs, out, dtype)

    frames = list(cases(single, kind))
    with plan.prepare(module, a) as call:
        assert before == snapshot(a)
        for frame in frames[:-1]:
            submit(call, a, frame)
        other = allocate()
        saved = snapshot(a)
        with plan.prepare(module, other) as rebound:
            submit(rebound, other, frames[0])
        assert saved == snapshot(a)
        saved = snapshot(other)
        submit(call, a, frames[-1])
        assert saved == snapshot(other)
        assert call.info["launches"] == len(frames)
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
                for kind in (KINDS if mode == "all" else ("cg",)):
                    replay(runtime, module, dtype, single, kind)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
