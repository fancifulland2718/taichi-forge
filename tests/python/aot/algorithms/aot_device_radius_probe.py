"""Exact small references and Runtime-only replay of grouped radius aggregation."""

from array import array
from fractions import Fraction
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


# dimension, capacity, spheres, closed, unordered
PLANS = {"neighbors": (3, 6, True, True, True), "strict": (2, 6, True, False, True), "fixed": (2, 12, False, True, False)}
PLANS["distances"] = PLANS["neighbors"]
PLANS["cached"] = (2, 1024, False, True, False)


def shapes(name):
    dim, cap, spheres, _, _ = PLANS[name]
    n = 512 if name == "cached" else 5
    result = dict(
        positions=(n, dim), groups=(n,), sources=(n,), offsets=(n + 1,), neighbors=(cap,), state=(2,),
        workspace=(n * (3 + dim),), status=(1,), features=(n, 2), weights=(cap,), consumer=(1,), sums=(n, 2),
    )
    if name in ("distances", "cached"):
        result["squared_distances"] = (cap,)
    if spheres:
        result["radii"] = (5,)
    return result


def storage(key):
    if key == "squared_distances":
        return "f64", "d"
    return ("f32", "f") if key in ("features", "weights", "positions", "radii", "sums") else ("i32", "i")


def frames(name):
    dim, cap, spheres, _, _ = PLANS[name]

    def points(xs, shift=0):
        return [v for x in xs for v in (x, *([0] * (dim - 2)), shift)]

    if name == "cached":
        # Two scratch slots per row. Include a long row alongside short
        # and empty rows, then exceed total capacity and recover.
        n = shapes(name)["sources"][0]
        for label, cluster in (("mixed", 5), ("full", 34), ("repair", 3)):
            base = dict(
                positions=points([0.125 * (i % 4) for i in range(n)]),
                groups=[0] * cluster + [1 + (i - cluster) // 2 for i in range(cluster, n)],
                sources=list(range(n)), features=list(range(n * 2)), weights=[1] * cap,
            )
            yield label, base, 3 if cluster == 34 else 0
        return

    base = dict(
        positions=points([0, 0, 0.75, 0.875, 0]), groups=[7, 7, 7, 7, -1], sources=[9, -3, 4, 8, 9],
        features=list(range(10)), weights=[1] * cap,
    )
    if spheres:
        base["radii"] = [0.25, 0.125, 0.5, 0.25, 0.5]
    yield "initial", base, 0
    if name == "strict":
        yield "radii", dict(base, radii=[0.0625] * 5), 0
        return
    if name == "fixed":
        yield "endpoint", dict(base, positions=points([-1, 0, 1, 2, 0])), 0
        return

    yield "same_cell", dict(base, positions=points([0, 0, 0.8125, 0.875, 0])), 0
    moved = dict(base, positions=points([-1.25, -1.25, -0.5, -0.375, 0], -2))
    order = [4, 2, 1, 3, 0]
    for k in ("positions", "features", "groups", "sources", "radii"):
        stride = len(moved[k]) // 5
        moved[k] = [moved[k][stride * i + j] for i in order for j in range(stride)]
    yield "reordered", moved, 0
    lifted = list(base["positions"])
    lifted[8] = 0.25
    yield "lifted", dict(base, positions=lifted), 0
    yield "isolated", dict(base, groups=list(range(5))), 0
    yield "dense", dict(base, positions=[0] * 15, groups=[7] * 5, sources=list(range(5))), 3
    yield "recovered", base, 0
    yield "duplicate", dict(base, positions=points([0, 0, 0, 0, 100]), groups=[7] * 5), 1
    yield "bad_cell", dict(base, positions=points([0, 0, 0, 0, 2**29])), 1
    yield "bad_radius", dict(base, radii=[0.25] * 4 + [0.75]), 1
    pair = dict(base, groups=[2, 2, 3, 4, 5], positions=points([0, 0.5, 0, 0, 0]))
    yield "lost_radius", dict(pair, radii=[0.5, 2**-60, 0, 0, 0]), 2
    yield "off_lattice", dict(pair, positions=points([2**-60, 0.5, 0, 0, 0]), radii=[0.5, 0, 0, 0, 0]), 2
    yield "signed", dict(pair, sources=[2**31 - 1, -(2**31), 1, 2, 3], radii=[0.5, 0, 0, 0, 0]), 0


def check(name, label, data, code):
    dim, cap, spheres, closed, unordered = PLANS[name]
    ids, groups = data["sources"], data["groups"]
    assert data["status"] == [code] and data["consumer"] == [5 if code else 0], (label, data)
    rows = [[] for _ in ids]
    expected = []
    if code in (0, 3):
        # Exact dyadic all-pairs control, independent of the device hash and predicate.
        coords = [tuple(map(Fraction, data["positions"][i:i + dim])) for i in range(0, len(ids) * dim, dim)]
        for i, a in enumerate(coords):
            for j, b in enumerate(coords):
                if i == j or groups[i] != groups[j] or (unordered and ids[i] >= ids[j]):
                    continue
                radius = Fraction(data["radii"][i]) + Fraction(data["radii"][j]) if spheres else 1
                d = sum((u - v)**2 for u, v in zip(a, b))
                if d < radius**2 or (closed and d == radius**2):
                    rows[i].append(j)
                    expected.append((groups[i], ids[i], ids[j]))
            rows[i].sort(key=lambda j: tuple(map(math.floor, reversed(coords[j]))))
        assert (len(expected) > cap) == (code == 3)
        if code:
            rows, expected = [[] for _ in ids], []
    count = len(expected)
    assert data["state"] == [count, int(code != 0)], (label, data)
    assert data["neighbors"][count:] == [-1] * (cap - count)
    if "squared_distances" in data:
        distances = [float(sum((x - y)**2 for x, y in zip(coords[i], coords[j])))
                     for i, row in enumerate(rows) for j in row]
        assert data["squared_distances"] == distances + [math.inf] * (cap - count), label
    actual = []
    start = 0
    for i, row in enumerate(rows):
        end = start + len(row)
        assert data["offsets"][i:i + 2] == [start, end]
        got = data["neighbors"][start:end]
        assert got == row, (label, i, got, row)
        actual.extend((groups[i], ids[i], ids[j]) for j in got)
        sums = [sum(data["features"][2 * j + c] for j in row) for c in range(2)]
        assert data["sums"][2 * i:2 * i + 2] == sums, (label, data)
        start = end
    assert sorted(actual) == sorted(expected)
    if label == "initial":
        if spheres:
            assert sorted(actual) == [(7, -3, 9), (7, 4, 8), (7, 4, 9)][:3 if closed else 2]
        else:
            assert count == 12
    print("CHECK", name, label, count, code, data["sums"][:10])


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
        dict(consumer=a["status"]), dict(features=a["sums"]),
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
        assert call.info["dispatch_count"] == 6
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, mode="single"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in PLANS if mode == "all" else ("neighbors",):
                replay(runtime, module, name)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
