"""Standalone SVD plan replay with independent, small analytical references."""

from array import array
from contextlib import ExitStack
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


FACTORS = ("u", "s", "v", "factor_status")
SOLVE = (*FACTORS, "rhs", "out", "rank", "status")
A = [1, 1, 0, 1, 1, 1, 1, 1, 2, 1, 1, 3]
B = [3, -1, -1, 2, 1, 1, -1, 6]
PEER = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
LOAD = [1, -1, 2, 1, 3, 0, 0, 0]
DELTA = 2.0**-10


def shapes(group):
    batch, m, n, r = {"batch": ((2,), 4, 3, 2), "wide": ((), 2, 3, 2), "square": ((), 3, 3, 1)}[group]
    k = min(m, n)
    state = batch or (1,)
    return dict(a=(*batch, m, n), u=(*batch, m, k), s=(*batch, k), v=(*batch, n, k),
                factor_status=state, rhs=(*batch, m, r), out=(*batch, n, r), fit=(*batch, m, r),
                rank=state, status=state)


def operation(name):
    if name == "limited":
        return "refresh", dict(max_sweeps=1)
    if name == "cut":
        return "solve", dict(rcond=DELTA)
    return ("solve" if name == "solve" else "refresh"), {}


def reads(name):
    return (*FACTORS, "rhs") if operation(name)[0] == "solve" else ("a", "rhs")


def cases(dtype, group="batch", extended=False):
    if group == "wide":
        yield "wide", "wide", dict(a=[1, 0, 1, 0, 1, 1], rhs=[3, 1, 3, -1]), (0, 0, 2)
        return
    if group == "square":
        yield "square", "square", dict(a=[2, 1, 0, 1, 2, 0, 0, 0, -3], rhs=[4, 5, 3]), (0, 0, 3)
        return

    def inputs(matrix=A, rhs=B, scale=1):
        return dict(a=[v * scale for v in matrix] + PEER, rhs=[v * scale for v in rhs] + LOAD)

    ok = (0, 0, 2)
    corrupt = (0, -2, -1)
    yield "initial", "refresh", inputs(), ok
    yield "loads", "solve", dict(rhs=[x + 1 for x in B] + LOAD), ok
    yield "bad_rhs", "solve", dict(rhs={7: math.nan}), (0, -1, -1)
    yield "reused", "solve", dict(rhs=B + LOAD), ok
    yield "zero", "refresh", inputs([0] * 12), (0, 0, 0)
    yield "nonfinite", "refresh", inputs([math.inf] + A[1:]), (-1, -2, -1)
    yield "invalid", "solve", {}, (-1, -2, -1)
    big = 2.0 ** (127 if dtype == "f32" else 1023)
    yield "overflow", "refresh", inputs([big, 1, 0] * 4), (-1, -2, -1)
    scale = 2.0 ** (90 if dtype == "f32" else 700)
    yield "tiny", "refresh", inputs(scale=1 / scale), ok
    yield "solve_overflow", "solve", dict(rhs={0: big}), (0, -1, -1)
    yield "large", "refresh", inputs(scale=scale), ok
    if extended:
        yield "limited", "limited", inputs([1, 2, 3, 2, 4, -2, 1, 3, 1, 0, 2, 3]), (1, -2, -1)
    diagonal = PEER.copy()
    diagonal[8] = DELTA
    yield "keep", "refresh", inputs(diagonal, [1, -1, 2, 1, 3 * DELTA, DELTA, 0, 0]), (0, 0, 3)
    if extended:
        yield "cut", "cut", {}, ok
        yield "uncut", "solve", {}, (0, 0, 3)
    yield "bad_order", "solve", dict(s={1: 2}), corrupt
    yield "negative", "solve", dict(s={1: 1, 2: -1}), corrupt
    yield "bad_left", "solve", dict(s={2: DELTA}, u={0: math.nan}), corrupt
    yield "bad_right", "solve", dict(u={0: 1}, v={0: 0}), corrupt
    yield "repaired", "refresh", inputs(), ok


def transpose(a):
    return list(zip(*a))


def multiply(a, b):
    return [[math.fsum(u * v for u, v in zip(row, col)) for col in transpose(b)] for row in a]


def check(label, name, dtype, data, codes):
    tol = 4e-5 if dtype == "f32" else 2e-12
    count = len(data["status"])
    metrics = [0.0] * 7
    for p in range(count):
        def block(key):
            width = len(data[key]) // count
            return data[key][p * width:(p + 1) * width]

        def matrix(key, rows, scale=1):
            values = [v / scale for v in block(key)]
            width = len(values) // rows
            return [values[i:i + width] for i in range(0, len(values), width)]

        def compare(actual, expected, metric):
            assert len(actual) == len(expected)
            for row, ref in zip(actual, expected):
                assert len(row) == len(ref)
                for value, target in zip(row, ref):
                    err = abs(value - target)
                    assert err <= tol, (label, name, p, metric, actual, expected)
                    metrics[metric] = max(metrics[metric], err)

        fs, code, rank = codes if p == 0 else (0, 0, 3)
        assert (data["factor_status"][p], data["status"][p], data["rank"][p]) == (fs, code, rank), (
            label, p, data["factor_status"], data["status"], data["rank"], data["s"],
        )
        if fs:
            assert not any(block("u") + block("s") + block("v"))
        if code:
            assert not any(block("out"))
            if code == -2:
                continue

        m = len(block("a")) // 3
        scale = block("a")[0] if not p and label in ("tiny", "large", "solve_overflow") else 1
        a = matrix("a", m, scale)
        u, v = matrix("u", m), matrix("v", 3)
        s = [x / scale for x in block("s")]
        assert s == sorted(s, reverse=True) and min(s) >= 0
        us = [[x * sigma for x, sigma in zip(row, s)] for row in u]
        compare(multiply(us, transpose(v)), a, 0)
        for q in (u, v):
            gram = multiply(transpose(q), q)
            compare(gram, [[int(i == j and sigma > 0) for i, sigma in enumerate(s)] for j in range(len(s))], 1)
        if code:
            continue
        x, b = matrix("out", 3), matrix("rhs", m, scale)
        fit = multiply(a, x)
        if operation(name)[0] == "refresh":
            compare(matrix("fit", m, scale), fit, 2)
        residual = [[y - pred for y, pred in zip(obs, row)] for obs, row in zip(b, fit)]
        rss = [math.fsum(z * z for z in col) for col in transpose(residual)]
        target_rss = [0] * len(rss)
        null = []
        if p:
            expected, values = [[1, -1], [2, 1], [3, 0]], [1, 1, 1]
        elif name == "wide":
            expected, values = [[1, 1], [1, -1], [2, 0]], [math.sqrt(3), 1]
            null = [-1, -1, 1]
        elif name == "square":
            expected, values = [[1], [2], [-1]], [3, 3, 1]
        elif label == "zero":
            expected, values = [[0, 0]] * 3, [0, 0, 0]
            target_rss = [12, 42]
        elif label in ("keep", "cut", "uncut"):
            values = [1, 1, DELTA]
            expected = [[1, -1], [2, 1], [3, 1]]
            if label == "cut":
                expected[2] = [0, 0]
                a[2][2] = 0  # Stationarity for the truncated operator only.
                target_rss = [(3 * DELTA)**2, DELTA**2]
                null = [0, 0, 1]
        else:
            shift = 0.5 if label == "loads" else 0
            expected = [[1 + shift, -0.5 + shift]] * 2 + [[-1, 2]]
            values, target_rss = [math.sqrt(20), math.sqrt(2), 0], [6, 6]
            null = [1, -1, 0]
        compare([s], [values], 0)
        compare(x, expected, 3)
        compare(multiply(transpose(a), residual), [[0] * len(rss)] * 3, 4)
        if null:
            compare(multiply([null], x), [[0] * len(rss)], 5)
        compare([rss], [target_rss], 6)
    print("CHECK", name, label, dtype, *metrics, data["factor_status"], data["status"], data["rank"])


def storage(name, dtype):
    if name in ("factor_status", "rank", "status"):
        return "i32", "i"
    return dtype, "f" if dtype == "f32" else "d"


def replay(runtime, module, dtype, group="batch", extended=False):
    layout = shapes(group)
    frames = list(cases(dtype, group, extended))
    buffers = {k: runtime.ndarray(storage(k, dtype)[0], shape) for k, shape in layout.items()}

    def write(k, values):
        if isinstance(values, dict):
            old = read(k)
            for pos, v in values.items():
                old[pos] = v
            values = old
        buffers[k].write(array(storage(k, dtype)[1], values))

    def read(k):
        values = array(storage(k, dtype)[1])
        values.frombytes(buffers[k].read())
        return values.tolist()

    for k, shape in layout.items():
        write(k, [42] * math.prod(shape))
    before = {k: buf.read() for k, buf in buffers.items()}
    plans = {}
    with ExitStack() as stack:
        for name in dict.fromkeys(frame[1] for frame in frames):
            plan = module.execution_plan(name)
            refresh = operation(name)[0] == "refresh"
            a = {k: buffers[k] for k in ((*SOLVE, "a", "fit") if refresh else SOLVE)}
            bad = [
                dict(s=runtime.ndarray("i32", layout["s"])),
                dict(v=runtime.ndarray(dtype, (2,))),
                dict(rhs=runtime.ndarray(dtype, (math.prod(layout["rhs"]),))),
                dict(rank=runtime.ndarray("i32", (3,))),
                dict(rank=a["factor_status"]), dict(status=a["rank"]),
                dict(out=a["v"]),
            ]
            if refresh:
                bad.append(dict(u=a["a"]))
            for replacement in bad:
                try:
                    with plan.prepare(module, dict(a, **replacement)):
                        pass
                except (AotError, RuntimeError, ValueError, TypeError):
                    continue
                raise AssertionError("Accepted incompatible SVD bindings")
            plans[name] = stack.enter_context(plan.prepare(module, a))
        assert before == {k: buf.read() for k, buf in buffers.items()}
        for label, name, changes, codes in frames:
            for key, vals in changes.items():
                write(key, vals)
            saved = {k: buffers[k].read() for k in reads(name)}
            with plans[name].submit() as ticket:
                ticket.wait()
            assert all(buffers[k].read() == v for k, v in saved.items())
            data = {k: read(k) for k in layout}
            check(label, name, dtype, data, codes)
        for name, call in plans.items():
            assert call.info["dispatch_count"] == (3 if operation(name)[0] == "refresh" else 1)
            assert call.info["launches"] == sum(f[1] == name for f in frames)
            print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module, dtype, extended=mode == "all")
            if mode == "all":
                for group in ("wide", "square"):
                    replay(runtime, module, dtype, group)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
