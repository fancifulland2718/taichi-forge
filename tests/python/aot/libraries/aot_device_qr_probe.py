"""Standalone QR replay with independent small dense references."""

from array import array
from contextlib import ExitStack
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def shapes(single):
    batch, r = ((), 1) if single else ((2,), 2)
    a = dict(a=(*batch, 4, 2), factor=(*batch, 4, 2), tau=(*batch, 2), out=(*batch, 2, r))
    for name in ("rhs", "work", "fit", "qt", "restored"):
        a[name] = (*batch, 4, r)
    for name in ("factor_status", "status", "qt_status", "q_status"):
        a[name] = batch or (1,)
    return a


FACTORS = ("factor", "tau", "factor_status")
READS = dict(refresh=("a", "rhs"), single=("a", "rhs"), solve=(*FACTORS, "rhs"), transform=(*FACTORS, "rhs"))
SOLVE = (*READS["solve"], "work", "out", "status")
PORTS = dict(solve=SOLVE, refresh=(*SOLVE, "a", "fit"), single=(*SOLVE, "a", "fit"),
             transform=(*READS["transform"], "qt", "qt_status", "restored", "q_status"))
A = [1, 0, 1, 1, 1, 2, 1, 3]
B = [3, -1, -1, 2, 1, 1, -1, 6]
TRIANGULAR = [2, 1, 0, -1, 0, 0, 0, 0]
PEER = [2, -2, 3, 0, 1, -1, 0, 2]


def cases(dtype, single=False):
    ok = (0, 0)
    if single:
        e = 2.0**-13
        # The last entry of the exact Gram matrix rounds to 4 in binary32.
        assert array("f", [4 + 2 * e * e])[0] == 4
        yield "near", "single", dict(a=[1, 1, 1, 1 + e, 1, 1 - e, 1, 1], rhs=[0, e, -e, 0]), ok
        return

    def inputs(matrix=A, scale=1):
        return dict(a=[v * scale for v in matrix] + TRIANGULAR, rhs=[v * scale for v in B] + PEER)

    yield "initial", "refresh", inputs(), ok
    yield "loads", "solve", dict(rhs=[x + 1 for x in B] + PEER), ok
    yield "roundtrip", "transform", {}, ok
    yield "bad_rhs", "solve", dict(rhs={7: math.nan}), (0, -1)
    yield "reused", "solve", dict(rhs=B + PEER), ok
    yield "deficient", "refresh", inputs([1, 1] * 4), (2, -2)
    yield "failed", "transform", {}, (2, -2)
    yield "zero", "refresh", inputs([0, 1] * 4), (1, -2)
    big = 2.0 ** (127 if dtype == "f32" else 1023)
    yield "overflow", "refresh", inputs([big, 1] * 4), (-1, -2)
    scale = 2.0 ** (90 if dtype == "f32" else 700)
    yield "tiny", "refresh", inputs(scale=1 / scale), ok
    yield "solve_overflow", "solve", dict(rhs={0: big}), (0, -1)
    yield "large", "refresh", inputs(scale=scale), ok
    yield "scaled_roundtrip", "transform", {}, ok
    yield "restored", "refresh", inputs(), ok
    yield "bad_tau", "solve", dict(tau={0: 0.75}), (0, -2)
    yield "bad_entry", "transform", dict(tau={0: 1.5}, factor={1: math.inf}), (0, -2)
    yield "bad_diagonal", "solve", dict(factor={1: -3, 3: 0}), (0, -2)
    yield "repaired", "refresh", inputs(), ok


def transpose(a):
    return list(zip(*a))


def multiply(a, b):
    return [[math.fsum(u * v for u, v in zip(row, col)) for col in transpose(b)] for row in a]


def orthogonal(factor, tau):
    # Form Q explicitly only in this host reference, multiplying full H matrices.
    identity = [[int(i == j) for j in range(4)] for i in range(4)]
    q = identity
    for k, t in enumerate(tau):
        v = [0] * k + [1] + [row[k] for row in factor[k + 1:]]
        h = [[identity[i][j] - t * v[i] * v[j] for j in range(4)] for i in range(4)]
        q = multiply(q, h)
    return q, identity


def check(label, name, dtype, data, codes):
    tol = 3e-5 if dtype == "f32" else 2e-12
    count = len(data["factor_status"])
    metrics = [0.0] * 6
    for p in range(count):
        def block(key):
            width = len(data[key]) // count
            return data[key][p * width:(p + 1) * width]

        def matrix(key, rows=4, scale=1):
            values = [v / scale for v in block(key)]
            width = len(values) // rows
            return [values[i:i + width] for i in range(0, len(values), width)]

        def compare(actual, expected, metric=None, bound=tol):
            assert len(actual) == len(expected)
            errors = []
            for row, ref in zip(actual, expected):
                assert len(row) == len(ref)
                errors.extend(abs(u - v) for u, v in zip(row, ref))
            assert all(v <= bound for v in errors), (label, name, p, actual, expected)
            if metric is not None:
                metrics[metric] = max(metrics[metric], max(errors))

        fs, code = codes if p == 0 else (0, 0)
        assert data["factor_status"][p] == fs
        transform = name == "transform"
        if transform:
            assert data["qt_status"][p] == data["q_status"][p] == code
        else:
            assert data["status"][p] == code
        if fs:
            assert not any(block("factor") + block("tau"))
        if code:
            keys = ("qt", "restored") if transform else ("out", "work")
            for key in keys:
                assert not any(block(key))
            if name == "refresh":
                assert not any(block("fit"))
        if code == -2:
            continue

        # Undo uniform rescaling so an all-zero result cannot pass for a tiny system.
        scale = block("a")[0] if p == 0 else 1
        a, f, tau = matrix("a", scale=scale), matrix("factor"), block("tau")
        if p == 1:
            assert tau == [0, 0]
        q, identity = orthogonal(f, tau)
        r = [[v / scale if j >= i else 0 for j, v in enumerate(row)] for i, row in enumerate(f)]
        compare(multiply(q, r), a, 0)
        compare(multiply(transpose(q), q), identity, 1)
        if code:
            continue
        b = matrix("rhs", scale=scale)
        if transform:
            compare(matrix("qt", scale=scale), multiply(transpose(q), b))
            compare(matrix("restored", scale=scale), b, 2)
            continue

        x = matrix("out", rows=2)
        fit = multiply(a, x)
        if name != "solve":
            compare(matrix("fit", scale=scale), fit)
        residual = [[v - u for v, u in zip(row, pred)] for row, pred in zip(b, fit)]
        compare(multiply(transpose(a), residual), [[0] * len(x[0])] * 2, 3)
        squares = [math.fsum(v * v for v in col) for col in transpose(residual)]
        if name == "single":
            compare(x, [[-1], [1]], 5, 5e-3 if dtype == "f32" else 5e-10)
            compare([squares], [[0]])
        elif p == 0:
            shift = int(label == "loads")
            compare(x, [[2 + shift, -1 + shift], [-1, 2]])
            compare([squares], [[6, 6]], 4)
        else:
            compare(x, [[2.5, -1], [-3, 0]])
    print("CHECK", name, label, dtype, *metrics, data["factor_status"], data["qt_status" if name == "transform" else "status"])


def storage(name, dtype):
    if name.endswith("status"):
        return "i32", "i"
    return dtype, "f" if dtype == "f32" else "d"


def replay(runtime, module, dtype, single=False):
    layout = shapes(single)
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
        for name in (("single",) if single else ("refresh", "solve", "transform")):
            plan = module.execution_plan(name)
            a = {k: buffers[k] for k in PORTS[name]}
            bad = [
                dict(factor=runtime.ndarray("i32", layout["factor"])),
                dict(tau=runtime.ndarray(dtype, (3,))),
                dict(rhs=runtime.ndarray(dtype, (math.prod(layout["rhs"]),))),
                dict(factor_status=runtime.ndarray("i32", (3,))),
            ]
            if name == "transform":
                bad.extend([dict(qt=a["rhs"]), dict(restored=a["qt"]), dict(q_status=a["factor_status"])])
            else:
                bad.extend([dict(work=a["rhs"]), dict(status=a["factor_status"])])
                if name != "solve":
                    bad.append(dict(factor=a["a"]))
            for replacement in bad:
                try:
                    with plan.prepare(module, dict(a, **replacement)):
                        pass
                except (AotError, RuntimeError, ValueError, TypeError):
                    continue
                raise AssertionError("Accepted incompatible QR bindings")
            plans[name] = stack.enter_context(plan.prepare(module, a))
        assert before == {k: buf.read() for k, buf in buffers.items()}
        frames = list(cases(dtype, single))
        for label, name, changes, codes in frames:
            for key, vals in changes.items():
                write(key, vals)
            saved = {k: buffers[k].read() for k in READS[name]}
            with plans[name].submit() as ticket:
                ticket.wait()
            assert all(buffers[k].read() == v for k, v in saved.items())
            data = {k: read(k) for k in layout}
            check(label, name, dtype, data, codes)
        for name, call in plans.items():
            assert call.info["dispatch_count"] == dict(refresh=3, solve=1, transform=2, single=3)[name]
            assert call.info["launches"] == sum(f[1] == name for f in frames)
            print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module, dtype)
            if mode == "all":
                replay(runtime, module, dtype, single=True)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
