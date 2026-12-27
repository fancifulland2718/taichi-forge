"""Check reusable device LU plans with only the matching AOT Runtime."""

from array import array
from contextlib import ExitStack
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def shapes(single):
    batch, r = ((), 1) if single else ((2,), 2)
    a = {k: (*batch, 3, 3) for k in ("a", "factor")}
    a.update({k: (*batch, 3, r) for k in ("rhs", "out", "t_rhs", "t_out")})
    a.update({k: batch or (1,) for k in ("factor_status", "status", "t_status")})
    return dict(a, perm=(*batch, 3), product=(*batch, r, r))


READS = dict(refresh=("a", "rhs", "t_rhs"), solve=("factor", "perm", "factor_status", "rhs", "t_rhs"))
READS["single"] = READS["refresh"]
SOLVE = READS["solve"] + ("status", "t_status", "out", "t_out")
A = [0, 2, 1, 1, 1, 0, 3, 0, 1]
TIE = [-2, 1, 0, 2, 2, 1, 0, 0, -3]
X = [1, -1, -2, 0, 3, 2]


def multiply(a, b, r, transpose=False):
    return [math.fsum(a[3 * k + i if transpose else 3 * i + k] * b[r * k + c] for k in range(3))
            for i in range(3) for c in range(r)]


def cases(dtype, single=False):
    ok = (0, 0, 0)
    if single:
        x = X[::2]
        yield "column", "single", dict(a=A, rhs=multiply(A, x, 1), t_rhs=multiply(A, x, 1, True)), ok
        return

    def inputs(matrix, scale=1):
        return dict(a=matrix + TIE, rhs=[v * scale for v in multiply(A, X, 2)] + multiply(TIE, X, 2),
                    t_rhs=[v * scale for v in multiply(A, X, 2, True)] + multiply(TIE, X, 2, True))

    base = inputs(A)
    yield "initial", "refresh", base, ok
    changed = dict(rhs=[], t_rhs=[])
    for mat in (A, TIE):
        changed["rhs"].extend(multiply(mat, [x + 1 for x in X], 2))
        changed["t_rhs"].extend(multiply(mat, [x - 1 for x in X], 2, True))
    yield "loads", "solve", changed, ok
    yield "bad_rhs", "solve", dict(rhs={5: math.nan}), (0, -1, 0)
    yield "bad_transpose", "solve", dict(rhs=base["rhs"], t_rhs={1: math.inf}), (0, 0, -1)
    yield "reused", "solve", dict(t_rhs=base["t_rhs"]), ok
    singular = [1, 2, 3, 0, 1, 2, 1, 2, 3]
    yield "singular", "refresh", inputs(singular), (3, -2, -2)
    yield "failed_factor", "solve", {}, (3, -2, -2)
    yield "nonfinite", "refresh", inputs([math.inf] + A[1:]), (-1, -2, -2)
    big = 2.0 ** (127 if dtype == "f32" else 1023)
    yield "overflow", "refresh", inputs([1, big, 0, -1, big, 0, 0, 0, 1]), (-1, -2, -2)
    tiny = 2.0 ** (-90 if dtype == "f32" else -700)
    yield "tiny", "refresh", inputs([tiny * v for v in A], tiny), ok
    yield "solve_overflow", "solve", dict(rhs={0: big}), (0, -1, 0)
    yield "restored", "refresh", base, ok
    for label, index in (("large_index", 3), ("negative_index", -1), ("repeated_index", 1)):
        yield label, "solve", dict(perm={0: index}), (0, -2, -2)
    yield "zero_diagonal", "solve", dict(perm={0: 2}, factor={0: 0}), (0, -2, -2)
    yield "invalid_entry", "solve", dict(factor={0: 3, 1: math.nan}), (0, -2, -2)
    yield "changed", "refresh", dict(
        a=TIE * 2, rhs=multiply(TIE, X, 2) * 2, t_rhs=multiply(TIE, X, 2, True) * 2,
    ), ok
    yield "repaired", "refresh", base, ok


def check(label, name, dtype, data, codes):
    tol = 2e-5 if dtype == "f32" else 2e-12
    count = len(data["status"])
    r = len(data["rhs"]) // (count * 3)
    errors = [0.0] * 3
    for p in range(count):
        def block(key):
            width = len(data[key]) // count
            return data[key][p * width:(p + 1) * width]

        def compare(actual, expected, scale=1):
            assert len(actual) == len(expected)
            err = max(abs(u - v) / scale for u, v in zip(actual, expected))
            assert all(math.isfinite(v) for v in actual) and err <= tol, (label, p, actual, expected)
            return err

        fs, normal, transposed = codes if p == 0 else (0, 0, 0)
        assert [data[k][p] for k in ("factor_status", "status", "t_status")] == [fs, normal, transposed]
        a, lu, perm = block("a"), block("factor"), block("perm")
        # Normalize the tiny matrix and its right-hand sides by the input scale.
        scale = abs(a[1]) / 2 if p == 0 and label in ("tiny", "solve_overflow") else 1
        if fs:
            assert not any(lu) and perm == [-1] * 3
        elif normal != -2:
            assert perm == ([2, 0, 1] if p == 0 and label != "changed" else [0, 1, 2])
            lower = [lu[3 * i + j] if i > j else int(i == j) for i in range(3) for j in range(3)]
            upper = [lu[3 * i + j] if i <= j else 0 for i in range(3) for j in range(3)]
            pa = [a[3 * i + j] for i in perm for j in range(3)]
            errors[0] = max(errors[0], compare(multiply(lower, upper, 3), pa, scale))

        for index, (prefix, code) in enumerate((("", normal), ("t_", transposed)), 1):
            x, rhs = block(prefix + "out"), block(prefix + "rhs")
            if code:
                assert not any(x)
            else:
                actual = multiply(a, x, r, transpose=index == 2)
                errors[index] = max(errors[index], compare(actual, rhs, scale))
                # Include unchanged peer systems after injecting a single bad RHS.
                shift = 0
                if label in ("loads", "bad_rhs") or (label == "bad_transpose" and index == 2):
                    shift = 1 if index == 1 else -1
                compare(x, [v + shift for v in (X[::2] if r == 1 else X)])
        if name != "solve":
            x, y = block("out"), block("t_out")
            product = [math.fsum(x[r * i + j] * y[r * i + k] for i in range(3))
                       for j in range(r) for k in range(r)]
            compare(block("product"), product)
    print("CHECK", name, label, dtype, *errors, data["factor_status"], data["status"], data["t_status"])


def storage(name, dtype):
    if name == "perm" or name.endswith("status"):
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
        for name in (("single",) if single else ("refresh", "solve")):
            plan = module.execution_plan(name)
            a = {k: buffers[k] for k in (SOLVE if name == "solve" else layout)}
            bad = [
                dict(status=a["factor_status"]), dict(out=a["rhs"]),
                dict(factor=runtime.ndarray("i32", layout["factor"])), dict(t_out=a["t_rhs"]),
                dict(perm=runtime.ndarray("i32", (2, 2))), dict(t_status=a["factor_status"]),
                dict(rhs=runtime.ndarray(dtype, (math.prod(layout["rhs"]),))),
                dict(factor_status=runtime.ndarray("i32", (3,))),
            ]
            if name != "solve":
                bad.append(dict(factor=a["a"]))
            for replacement in bad:
                try:
                    with plan.prepare(module, dict(a, **replacement)):
                        pass
                except (AotError, RuntimeError, ValueError, TypeError):
                    continue
                raise AssertionError("Accepted incompatible LU bindings")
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
            assert call.info["dispatch_count"] == dict(refresh=4, solve=2, single=4)[name]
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
