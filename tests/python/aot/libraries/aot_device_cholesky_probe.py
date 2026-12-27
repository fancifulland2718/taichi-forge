"""Standalone device Cholesky replay and independent small-system references."""

from array import array
from contextlib import ExitStack
from itertools import product
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHAPES = dict(
    design=(2, 3, 5), weight=(5, 5), tmp=(2, 3, 5), a=(2, 3, 3), factor=(2, 3, 3),
    factor_status=(2,), rhs=(2, 3, 2), out=(2, 3, 2), status=(2,),
)
SOLVE = ("factor", "factor_status", "rhs", "out", "status")
SINGLE = dict(a=(3, 3), factor=(3, 3), factor_status=(1,), rhs=(3, 1), out=(3, 1), status=(1,))
READS = dict(refresh=("design", "weight", "rhs"), solve=SOLVE[:3], single=("a", "rhs"))


def cases():
    # A sequence of edits to the same buffers. Status pairs describe system zero.
    j = [1, 2, 1, 0, 0, 0, 1, 0, 1, 0, -1, 1, 0, 0, 1,
         2, 0, 1, 0, 0, 1, -1, 0, 1, 0, 0, 1, 0, 0, 1]
    weight = [2, 0.5, 0, 0, 0, 0.5, 1, 0, 0, 0, 0, 0, 0.5, 0, 0,
              0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0.5]
    b = [i - 5 for i in range(12)]
    yield "initial", "refresh", dict(design=j, weight=weight, rhs=b), (0, 0)
    b = [v + 2 for v in b]
    yield "loads", "solve", dict(rhs=b), (0, 0)
    j = [2] + j[1:]
    yield "edit", "refresh", dict(design=j), (0, 0)
    yield "singular", "refresh", dict(design=j[:10] + [0] * 5 + j[15:]), (3, -2)
    yield "blocked", "solve", dict(rhs=b), (3, -2)
    yield "bad_matrix", "refresh", dict(design=[math.nan] + j[1:]), (-1, -2)
    yield "repaired", "refresh", dict(design=j), (0, 0)
    yield "bad_rhs", "solve", dict(rhs=b[:5] + [math.inf] + b[6:]), (0, -1)
    yield "retry", "solve", dict(rhs=b), (0, 0)
    yield "flag", "solve", dict(factor_status=[1, 0]), (1, -2)
    yield "diagonal", "solve", dict(factor_status=[0, 0], factor={4: 0}), (0, -2)
    yield "off_diagonal", "solve", dict(factor={4: 1, 6: math.nan}), (0, -2)
    yield "restored", "refresh", dict(design=j), (0, 0)


def single_case(dtype):
    eps = 2**-32 if dtype == "f64" else 0
    # The upper triangle is deliberately unusable.
    return dict(a=[4, math.nan, math.inf, 2, 5, 42, 0, -2, 2], rhs=[2 + 4 * eps, -7 + 2 * eps, 6])


def reference(a, b):
    # Gauss-Jordan elimination with partial pivoting, independent of the device factor.
    rows = [a[3*i:3*i+3] + b[2*i:2*i+2] for i in range(3)]
    for j in range(3):
        p = max(range(j, 3), key=lambda i: abs(rows[i][j]))
        rows[p], rows[j] = rows[j], rows[p]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(3):
            if i != j:
                rows[i] = [x - rows[i][j] * y for x, y in zip(rows[i], rows[j])]
    return [v for row in rows for v in row[3:]]


def check(label, dtype, data, codes):
    assert data["factor_status"] == [codes[0], 0] and data["status"] == [codes[1], 0], label
    errors = dict(matrix=0.0, factor=0.0, solution=0.0, residual=0.0)
    for p in range(2):
        l = data["factor"][9*p:9*p+9]
        x = data["out"][6*p:6*p+6]
        b = data["rhs"][6*p:6*p+6]
        if p == 0 and codes[1]:
            assert x == [0] * 6
            if label in ("singular", "blocked", "bad_matrix"):
                assert l == [0] * 9
            continue
        # Evaluate J W J.T plus the explicit diagonal shift directly.
        j = data["design"][15*p:15*p+15]
        a = []
        for i, k in product(range(3), repeat=2):
            u, v = j[5*i:5*i+2]
            w, z = j[5*k:5*k+2]
            a.append(2*u*w + (u*z + v*w) / 2 + v*z + (0.5 if i == k else 0))
        actual = data["a"][9*p:9*p+9]
        assert all(map(math.isfinite, l + x + actual))
        assert all(l[4*i] > 0 for i in range(3)) and l[1] == l[2] == l[5] == 0
        errors["matrix"] = max(errors["matrix"], max(abs(r - t) for r, t in zip(a, actual)))
        ll = [math.fsum(l[3*i+k] * l[3*j+k] for k in range(3)) for i, j in product(range(3), repeat=2)]
        errors["factor"] = max(errors["factor"], max(abs(r - t) for r, t in zip(a, ll)))
        ref = reference(a, b)
        errors["solution"] = max(errors["solution"], max(abs(r - t) for r, t in zip(x, ref)))
        norm_a = max(sum(map(abs, a[3*i:3*i+3])) for i in range(3))
        for c in range(2):
            residual = max(abs(math.fsum(a[3*i+k] * x[2*k+c] for k in range(3)) - b[2*i+c]) for i in range(3))
            scale = norm_a * max(map(abs, x[c::2])) + max(map(abs, b[c::2]))
            errors["residual"] = max(errors["residual"], residual / scale if scale else residual)
    tol = 2e-5 if dtype == "f32" else 1e-12
    assert max(errors.values()) <= tol and errors["residual"] <= tol / 10, (label, dtype, errors)
    print("CHECK", label, dtype, errors)
    return errors


def check_single(dtype, data):
    assert data["factor_status"] == data["status"] == [0]
    ref = [1 + (2**-32 if dtype == "f64" else 0), -1, 2]
    assert all(abs(x - y) <= (1e-6 if dtype == "f32" else 1e-13) for x, y in zip(data["out"], ref))
    print("SINGLE", dtype, data["out"])


def storage(name, dtype):
    if name in ("factor_status", "status"):
        return "i32", "i"
    return dtype, "f" if dtype == "f32" else "d"


def replay(runtime, module, dtype, single=False):
    shapes = SINGLE if single else SHAPES
    buffers = {k: runtime.ndarray(storage(k, dtype)[0], shape) for k, shape in shapes.items()}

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

    for k, shape in shapes.items():
        write(k, [42] * math.prod(shape))
    before = {k: buf.read() for k, buf in buffers.items()}
    plans = {}
    with ExitStack() as stack:
        for name in (("single",) if single else ("refresh", "solve")):
            plan = module.execution_plan(name)
            a = {k: buffers[k] for k in (SOLVE if name == "solve" else shapes)}
            other = "f32" if dtype == "f64" else "f64"
            bad = [
                dict(status=a["factor_status"]), dict(out=a["rhs"]),
                dict(factor=runtime.ndarray(other, shapes["factor"])),
                dict(rhs=runtime.ndarray(dtype, (math.prod(shapes["rhs"]),))),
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
                raise AssertionError("Accepted incompatible Cholesky bindings")
            plans[name] = stack.enter_context(plan.prepare(module, a))
        assert before == {k: buf.read() for k, buf in buffers.items()}
        frames = [("single", "single", single_case(dtype), (0, 0))] if single else list(cases())
        for label, name, changes, codes in frames:
            for key, vals in changes.items():
                write(key, vals)
            saved = {k: buffers[k].read() for k in READS[name]}
            with plans[name].submit() as ticket:
                ticket.wait()
            assert all(buffers[k].read() == v for k, v in saved.items())
            data = {k: read(k) for k in shapes}
            if single:
                check_single(dtype, data)
            else:
                check(label, dtype, data, codes)
        for name, call in plans.items():
            assert call.info["dispatch_count"] == dict(refresh=4, solve=1, single=2)[name]
            assert call.info["launches"] == sum(f[1] == name for f in frames)
            print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f64", mode="batch"):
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
