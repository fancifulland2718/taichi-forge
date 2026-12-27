"""Exact reference and standalone Runtime replay of mutable square and rectangular neighbors."""

from array import array
from fractions import Fraction
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = ("transfer", "spheres", "directed", "unique")


def shapes(name):
    cross = name in ("transfer", "spheres")
    dim = 3 if name in ("spheres", "unique") else 2
    result = dict(
        positions=(4, dim), groups=(4,), sources=(4,), ss=(2,), state=(2,), search=(1,),
        offsets=(4 if cross else 5,), neighbors=(4,), workspace=(12 + dim * (7 if cross else 4),),
    )
    if cross:
        result.update(
            counts=(1, 2), qs=(2,), prior=(1,), points=(3, dim), labels=(3,), ids=(3,), weights=(4,),
            x=(4, 2), y=(3, 2), z=(4, 2), forward=(1,), adjoint=(1,),
        )
    if name == "spheres":
        result["query_radii"] = (3,)
    if dim == 3:
        result["radii"] = (4,)
    return result


def storage(key):
    floats = ("positions", "points", "radii", "query_radii", "weights", "x", "y", "z")
    return ("f32", "f") if key in floats else ("i32", "i")


def frames(name):
    dim = shapes(name)["positions"][1]

    def points(*values):
        return [v for x in values for v in (x, *([0] * (dim - 1)))]

    inf = float("inf")
    base = dict(groups=[7, 7, -1, 7], sources=[9, -3, 9, 4], positions=points(0, 0.75, 0, 1))
    if name in ("directed", "unique"):
        base.update(ss=[3, 0], positions=points(0, 0.5, 0, inf), sources=[9, -3, 9, 9])
        if name == "unique":
            base["radii"] = [0.25, 0.25, 0, -1]
        yield "pair", base, 0
        yield "swapped", dict(base, positions=points(0.5, 0, 0, inf), sources=[-3, 9, 9, 9]), 0
        if name == "unique":
            yield "critical", dict(base, positions=points(0, 0.25, 0, inf), radii=[0.25, 2**-60, 0, -1]), 2
        else:
            yield "raw_count", dict(base, ss=[5, 0]), 4
        yield "empty", dict(base, ss=[0, 0]), 0
        yield "repaired", base, 0
        return

    base.update(
        counts=[3, 2], prior=[0], points=points(0.25, 0, 0.75), labels=[7, -1, 7], ids=[9, 9, 8],
        weights=[1] * 4, x=[1, 2, 3, 5, 7, 11, 13, 17],
    )
    # Both inactive tails contain nonfinite coordinates and duplicate identities.
    tail = dict(base, positions=points(0, 0.75, 0, inf), points=points(0.25, 0, inf),
                sources=[9, -3, 9, 9], ids=[9, 9, 9], x=base["x"][:6] + [inf, inf])
    if name == "spheres":
        tail.update(radii=[0.25, 0.25, 0, -1], query_radii=[0.25, 0.125, -1])
        yield "strict", tail, 0
        yield "radius", dict(tail, query_radii=[0, 0.125, -1]), 0
        yield "active_bad", dict(tail, query_radii=[-1, 0.125, -1]), 1
        yield "recovered", tail, 0
        return
    full = dict(base, counts=[3, 3])
    yield "initial", tail, 0
    yield "grow", full, 0
    yield "overflow", dict(base, counts=[4, 3]), 3
    yield "recovered", full, 0
    yield "shrink", dict(base, counts=[1, 3]), 0
    yield "no_source", dict(base, counts=[0, 3]), 0
    yield "no_query", dict(base, counts=[4, 0]), 0
    yield "upstream", dict(base, prior=[7]), 5
    yield "bad_source", dict(base, counts=[5, 1]), 4
    yield "bad_query", dict(base, counts=[2, -1]), 4
    yield "duplicate", dict(full, ids=[9, 9, 9]), 1
    yield "restored", full, 0


def check(name, label, data, code):
    cross = "counts" in data
    dim = shapes(name)["positions"][1]
    assert data["search"] == [code], (name, label, data)
    if cross:
        ns, nq = data["counts"]
        for bound, size, state in ((4, ns, "ss"), (3, nq, "qs")):
            assert data[state] == [min(bound, max(0, size)), int(not 0 <= size <= bound)]
        assert data["forward"] == data["adjoint"] == [5 if code else 0]
    else:
        ns = nq = data["ss"][0]

    def point(key, i):
        return tuple(map(Fraction, data[key][dim * i:dim * (i + 1)]))

    rows = [[] for _ in range(3 if cross else 4)]
    if code in (0, 3):
        for i in range(nq):
            a = point("points" if cross else "positions", i)
            group = data["labels" if cross else "groups"][i]
            for j in range(ns):
                if group != data["groups"][j] or (not cross and i == j):
                    continue
                if name == "unique" and data["sources"][i] >= data["sources"][j]:
                    continue
                b = point("positions", j)
                radius = Fraction(1, 2)
                if "radii" in data:
                    radius = Fraction(data["query_radii" if cross else "radii"][i]) + Fraction(data["radii"][j])
                d = sum((u - v)**2 for u, v in zip(a, b))
                if d < radius**2 or (name != "spheres" and d == radius**2):
                    rows[i].append(j)
            rows[i].sort(key=lambda j: tuple(math.floor(2 * x) for x in reversed(point("positions", j))))
        assert (sum(map(len, rows)) > 4) == (code == 3)
        if code:
            rows = [[] for _ in rows]
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    count = offsets[-1]
    assert data["state"] == [count, int(code != 0)] and data["offsets"] == offsets, (label, data)
    assert data["neighbors"] == [j for row in rows for j in row] + [-1] * (4 - count), (label, rows, data)
    if cross:
        # Compute the transpose from the input rows without reading back the device's forward result.
        y = [sum(data["x"][2 * j + c] for j in row) for row in rows for c in range(2)]
        z = [sum(y[2 * i + c] for i, row in enumerate(rows) if j in row) for j in range(4) for c in range(2)]
        assert data["y"] == y and data["z"] == z, (label, data, y, z)
        if label == "grow":
            assert y == [4, 7, 7, 11, 3, 5] and z[2:4] == [7, 12]
    print("CHECK", name, label, count, code, data.get("z", data["neighbors"]))


def replay(runtime, module, name):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    for replacement in (
        dict(groups=a["sources"]), dict(positions=runtime.ndarray("i32", layout["positions"])),
        dict(workspace=runtime.ndarray("i32", (1,))), dict(state=runtime.ndarray("i32", (1,))),
        dict(state=a["ss"]), dict(search=runtime.ndarray("i32", (2,))),
        dict(qs=a["ss"]) if "qs" in a else dict(ss=runtime.ndarray("i32", (1,))),
        dict(counts=a["ss"]) if "counts" in a else dict(positions=runtime.ndarray("f32", (1, 2))),
    ):
        try:
            with plan.prepare(module, dict(a, **replacement)):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible radius bindings")

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        cases = list(frames(name))
        for label, inputs, code in cases:
            for k, values in inputs.items():
                a[k].write(array(storage(k)[1], values))
            saved = {k: a[k].read() for k in inputs}
            with call.submit() as ticket:
                ticket.wait()
            assert all(a[k].read() == v for k, v in saved.items())
            data = {}
            for k, buf in a.items():
                values = array(storage(k)[1])
                values.frombytes(buf.read())
                data[k] = values.tolist()
            check(name, label, data, code)
        assert call.info["launches"] == len(cases)
        assert call.info["dispatch_count"] == (8 if "counts" in a else 5)
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, mode="single"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in PLANS if mode == "all" else ("transfer",):
                replay(runtime, module, name)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
