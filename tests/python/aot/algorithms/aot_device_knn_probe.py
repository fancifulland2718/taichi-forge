"""Independent group sort and weighted-transfer checks with the standalone Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = ("nearest", "same")


def shapes(name):
    if name == "same":
        return dict(
            positions=(4, 3), groups=(4,), sources=(4,), ss=(2,), state=(2,), search=(1,),
            offsets=(5,), neighbors=(6,), d2=(6,), workspace=(12,),
        )
    return dict(
        positions=(4, 2), groups=(4,), sources=(4,), ss=(2,), state=(2,), search=(1,),
        offsets=(4,), neighbors=(3,), d2=(3,), workspace=(12,), counts=(1, 2), qs=(2,), prior=(1,),
        points=(3, 2), labels=(3,), ids=(3,), weights=(3,), x=(4, 1), y=(3, 1), z=(4, 1),
        forward=(1,), adjoint=(1,),
    )


def storage(key):
    if key in ("positions", "points"):
        return "f32", "f"
    if key in ("d2", "weights", "x", "y", "z"):
        return "f64", "d"
    return "i32", "i"


def frames(name):
    if name == "same":
        base = dict(
            positions=[0, 0, 0, 0, 0, 0, 0, 0, 0.5, math.inf, 0, 0],
            groups=[-2] * 4, sources=[9, -3, 4, 9], ss=[3, 0],
        )
        yield "coincident", base, 0
        yield "short", dict(base, ss=[2, 0]), 0
        yield "raw_count", dict(base, ss=[5, 0]), 4
        yield "empty", dict(base, ss=[0, 0]), 0
        yield "repaired", base, 0
        return

    base = dict(
        counts=[4, 3], prior=[0], positions=[0, 0, -1, 0, 1, 0, 16, 0], groups=[7, 7, 7, -1], sources=[9, 4, -3, 9],
        points=[0] * 6, labels=[7, -1, 11], ids=[9, 9, 9], x=[2, 6, 10, 257],
    )
    yield "initial", base, 0
    yield "move", dict(base, points=[-0.25] + [0] * 5), 0
    yield "reorder", dict(base, positions=[0, 0, 1, 0, -1, 0, 16, 0], sources=[9, -3, 4, 9], x=[2, 10, 6, 257]), 0
    # The smaller ID loses for 1 + 2^-26 but wins once 1 + 2^-60 rounds to 1 in f64.
    for label, dy in (("precision", 2**-13), ("rounded_tie", 2**-30)):
        yield label, dict(base, positions=[0, 0, -1, 0, 1, dy, 2**80, 0]), 0
    yield "tails", dict(
        base, counts=[3, 2], positions=base["positions"][:6] + [math.inf, 0], groups=[7] * 4,
        points=[0] * 4 + [math.inf, 0], labels=[7, -1, 7], x=[2, 6, 10, math.inf],
    ), 0
    yield "regroup", dict(base, groups=[7, 11, 7, 99]), 0
    yield "overflow", dict(base, labels=[7, -1, 7], ids=[9, 9, 8]), 3
    yield "restored", base, 0
    yield "no_source", dict(base, counts=[0, 3]), 0
    yield "no_query", dict(base, counts=[4, 0]), 0
    yield "upstream", dict(base, prior=[2]), 5
    yield "overflow_flag", dict(base, counts=[4, 4]), 4
    yield "duplicate", dict(base, sources=[9, 9, -3, 9]), 1
    yield "bad_query", dict(base, points=[0] * 5 + [math.inf]), 1
    yield "repaired", base, 0


def check(name, label, data, code):
    cross = name == "nearest"
    dim, cap = (2, 3) if cross else (3, 6)
    assert data["search"] == [code], (name, label, data)
    if cross:
        ns, nq = data["counts"]
        for bound, size, state in ((4, ns, "ss"), (3, nq, "qs")):
            assert data[state] == [min(bound, max(0, size)), int(not 0 <= size <= bound)]
        assert data["forward"] == data["adjoint"] == [5 if code else 0]
    else:
        ns = nq = data["ss"][0]

    rows = [[] for _ in range(3 if cross else 4)]
    if code in (0, 3):
        # Python binary64 arithmetic, direct all-pairs comparison and full sorting.
        q = data["points" if cross else "positions"]
        for i in range(nq):
            group = data["labels" if cross else "groups"][i]
            candidates = []
            for j in range(ns):
                if group != data["groups"][j] or (not cross and i == j):
                    continue
                d2 = 0.0
                for k in range(dim):
                    delta = q[dim * i + k] - data["positions"][dim * j + k]
                    d2 += delta * delta
                candidates.append((d2, data["sources"][j], j))
            rows[i] = sorted(candidates)[:2]
        assert (sum(map(len, rows)) > cap) == (code == 3)
        if code:
            rows = [[] for _ in rows]

    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    count = offsets[-1]
    assert data["state"] == [count, int(code != 0)] and data["offsets"] == offsets, (label, data)
    columns = [j for row in rows for _, _, j in row]
    distances = [d for row in rows for d, _, _ in row]
    assert data["neighbors"] == columns + [-1] * (cap - count), (label, rows, data)
    assert data["d2"] == distances + [math.inf] * (cap - count), (label, rows, data)
    if cross:
        weights = [1 / (1 + d) for d in distances] + [0] * (cap - count)
        y = [math.fsum(data["x"][j] / (1 + d) for d, _, j in row) for row in rows]
        z = [math.fsum(y[i] / (1 + d) for i, row in enumerate(rows) for d, _, j in row if j == s) for s in range(4)]
        for field, expected in (("weights", weights), ("y", y), ("z", z)):
            assert all(math.isclose(a, b, rel_tol=1e-13) for a, b in zip(data[field], expected)), (label, field, data)
        if label == "initial":
            assert columns == [0, 2, 3] and y == [7, 1, 0] and z == [7, 0, 3.5, 1 / 257]
        if label in ("initial", "reorder", "rounded_tie"):
            assert rows[0][1][1] == -3
    print("CHECK", name, label, count, code, columns, distances, data.get("z"))


def replay(runtime, module, name):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    for replacement in (
        dict(d2=runtime.ndarray("f32", layout["d2"])), dict(groups=a["sources"]),
        dict(positions=runtime.ndarray("i32", layout["positions"])),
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
        raise AssertionError("Accepted incompatible neighbor bindings")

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
        assert call.info["dispatch_count"] == (9 if "counts" in a else 5)
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, mode="single"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in PLANS if mode == "all" else ("nearest",):
                replay(runtime, module, name)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
