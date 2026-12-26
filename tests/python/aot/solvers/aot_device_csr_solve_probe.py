"""Reconstruct each tiny equation from raw entries using only Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


INTS = dict(
    source=2, matrix=2, ids=9, offsets=4, columns=7, rows=4, counts=7, inverse=9,
    assembly=1, limit=1, status=1, steps=1, verified=1,
)
FLOATS = dict(contributions=9, values=7, b=3, x=3, residual=3, workspace=12, product=3, saved=3)


def cases(method="pcg", dtype="f64"):
    diffusion = dict(
        source=[9, 0], offsets=[0, 3, 7, 9], ids=[1, 0, 0, 1, 2, 0, 1, 1, 2],
        contributions=[-1, 1, 1, 1, -1, -1, 2, -1, 2], b=[1, 0, 0], limit=[12],
    )
    changed = dict(
        source=[6, 0], offsets=[0, 3, 4, 6], ids=[2, 0, 0, 1, 0, 2, -1, -1, -1],
        contributions=[-2, 1, 2, 1, -2, 3, math.inf, 0, 0], b=[1, 0, 0], limit=[12],
    )
    transport = dict(
        source=[6, 0], offsets=[0, 2, 4, 6], ids=[2, 0, 0, 1, 1, 2, -1, -1, -1],
        contributions=[-3, 2, -1, 3, -2, 4, math.inf, 0, 0], b=[1, 4, 0], limit=[12],
    )
    first, second = diffusion, changed
    if method == "bicgstab":
        first, second = transport, dict(transport, b=[2, 8, 0])
    yield "first", first, (0, 0)
    yield "warm", dict(first, limit=[0]), (0, 0)
    yield "limited", dict(second, limit=[1]), (0, 1)
    yield "bad_offsets", dict(diffusion, offsets=[0, 5, 4, 9]), (2, 5)
    yield "overflow", dict(first, source=[9, 1]), (1, 5)
    yield "capacity", dict(diffusion, ids=[0, 1, 2] * 3), (3, 5)
    yield "bad_column", dict(changed, ids=[-1] + changed["ids"][1:]), (0, 2)
    yield "breakdown", dict(first, contributions=[0] * 9), (0, 3)
    yield "recover", second, (0, 0)
    identity = dict(
        source=[3, 0], offsets=[0, 1, 2, 3], ids=[0, 1, 2] + [-1] * 6,
        contributions=[1, 1, 1] + [math.inf] * 6, b=[1, 1, 1], limit=[1],
    )
    yield "seed", identity, (0, 0)
    target = array("d" if dtype == "f64" else "f", [1 + 2**-33])[0]
    perturb = dict(identity, b=[target, 1, 1])
    yield "precision", dict(perturb, limit=[0]), (0, int(dtype == "f64"))
    yield "last", perturb, (0, 0)
    if method != "bicgstab":
        diagonal = dict(identity, contributions=[4, 2, 1] + [0] * 6, b=[0, 0, 0])
        yield "jacobi", diagonal, (0, int(method == "cg"))


def check(name, data, codes, out, saved, dtype="f64"):
    merge, status = codes
    assert (out["assembly"][0], out["status"][0], out["verified"][0]) == (merge, status, 5 if status else 0), name
    assert all(out[k] == v for k, v in data.items())
    steps = out["steps"][0]
    assert 0 <= steps <= data["limit"][0]
    assert out["saved"] == (saved if status else out["x"])
    if status:
        assert out["product"] == [0, 0, 0]
    if status >= 2:
        assert steps == 0 and out["x"] == out["residual"] == [0, 0, 0]
        if merge:
            assert out["matrix"] == [0, 1]
        print(name, codes, "saved", out["saved"])
        return

    # Use the three original rows, independent of packed ordering or storage.
    rows = []
    for lo, hi in zip(data["offsets"], data["offsets"][1:]):
        rows.append([math.fsum(data["contributions"][i] for i in range(lo, hi) if data["ids"][i] == j)
                     for j in range(3)])

    def det(m):
        a, b, c = m
        return sum(a[i] * (b[i - 2] * c[i - 1] - b[i - 1] * c[i - 2]) for i in range(3))

    def solution(j):
        replaced = [row[:j] + [rhs] + row[j + 1:] for row, rhs in zip(rows, data["b"])]
        return det(replaced) / det(rows)

    def close(a, b):
        eps = 1e-14 if dtype == "f64" else 3e-6
        assert all(abs(u - v) <= eps for u, v in zip(a, b)), (name, a, b)

    x = out["x"]
    ax = [math.fsum(v * u for v, u in zip(row, x)) for row in rows]
    residual = [b - y for b, y in zip(data["b"], ax)]
    close(out["residual"], residual)
    threshold = 1e-13 if dtype == "f64" else 2e-5
    if status == 0:
        close(ax, out["product"])
        assert math.hypot(*residual) <= threshold, (name, residual)
        assert all(abs(x[j] - solution(j)) <= threshold for j in range(3)), (name, x)
    else:
        assert steps == data["limit"][0] and math.hypot(*residual) > threshold
    if name in ("warm", "precision"):
        assert x == saved and steps == 0
    if name == "last":
        assert steps == int(dtype == "f64")
        if dtype == "f64":
            assert x == data["b"]
    print(name, codes, steps, x, "norm", math.hypot(*residual), "saved", out["saved"])


def replay(runtime, module, method, dtype, name="solve"):
    plan = module.execution_plan(name)
    a = {k: runtime.ndarray("i32", n) for k, n in INTS.items()}
    a.update({k: runtime.ndarray(dtype, n) for k, n in FLOATS.items()})
    fmt = "d" if dtype == "f64" else "f"
    for key, size in {**INTS, **FLOATS}.items():
        a[key].write(array("i" if key in INTS else fmt, [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        dict(a, residual=runtime.ndarray("f32" if dtype == "f64" else "f64", 3)),
        dict(a, workspace=runtime.ndarray(dtype, 11)),
        dict(a, saved=a["x"]),
        dict(a, status=a["limit"]),
        dict(a, x=a["residual"]),
    ):
        try:
            with plan.prepare(module, bad):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid bindings")

    def read(key):
        items = array("i" if key in INTS else fmt)
        items.frombytes(a[key].read())
        return items.tolist()

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        saved = [0.0] * 3
        a["saved"].write(array(fmt, saved))
        for name, data, codes in cases(method, dtype):
            for key, items in data.items():
                a[key].write(array("i" if key in INTS else fmt, items))
            with call.submit() as ticket:
                ticket.wait()
            out = {k: read(k) for k in a}
            check(name, data, codes, out, saved, dtype)
            saved = out["saved"]
        assert call.info["launches"] == len(list(cases(method, dtype))) and call.info["dispatch_count"] == 4
        print(runtime.arch, method, dtype, call.info)


def main(arch, path, method="pcg", dtype="f64"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            if method == "all":
                for variant in ("cg", "pcg", "bicgstab"):
                    replay(runtime, module, variant, dtype, variant)
            else:
                replay(runtime, module, method, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
