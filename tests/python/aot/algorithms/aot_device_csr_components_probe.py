"""Standalone component replay with a host traversal of the original edge list."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


EDGES = [(0, 3), (3, 5), (1, 4), (4, 2)]
LOADS = [3, -3, 1, 0, 0, -1, 0]


def layout(direct):
    g = 3 if direct else 7
    indices = dict(rows=8, columns=8, assembled=1, labels=7, ids=7, representatives=g, status=1,
                   ones=7, sizes=g, counts=7, reduced=1, gathered=1, edges=2, groups=2, vertices=2,
                   totals=2, result=2)
    floats = dict(loads=7, sums=g, samples=7)
    if not direct:
        indices.update(raw_rows=10, raw_cols=10, source=2)
        floats.update(weights=10, values=8)
    return indices, floats


def cases(direct):
    def frame(label, raw, *, code=0, assembly=0, loads=LOADS, **overrides):
        data = dict(loads=loads, ones=[1]*7)
        edges = raw
        m = len(edges)
        if direct:
            counts = [0]
            cols = []
            for row in range(7):
                cols.extend(j for i, j in edges if i == row)
                counts.append(len(cols))
            data.update(rows=counts, columns=cols + [-9]*(8-m), edges=[m, 0], assembled=[assembly])
        else:
            # Explicit zeros are edges, even where repeated entries sum to zero.
            data.update(
                raw_rows=[i for i, j in edges] + [-9]*(10-m), raw_cols=[j for i, j in edges] + [-9]*(10-m),
                weights=[0]*m + [math.inf]*(10-m), source=[m, 0],
            )
        data.update(overrides)
        return label, data, (edges, code, assembly)

    yield frame("split", EDGES)
    yield frame("bridge", EDGES + [(5, 4)])
    yield frame("cut", EDGES)
    # In the reversed case a tree root may be larger than its first member.
    flipped = [(2, 4), (5, 3), (4, 1), (3, 0), (2, 4), (3, 5), (6, 6), (3, 3)]
    yield frame("permuted", flipped)
    yield frame("chain", [(i, i-1) for i in range(6, 0, -1)])
    yield frame("rounding", EDGES, loads=[2**30, -3, 1, 1, 0, -(2**30), 0])
    if direct:
        yield frame("capacity", [], code=4)
        yield frame("negative", EDGES, code=1, edges=[-1, 0])
        yield frame("overflow", EDGES, code=1, edges=[9, 0])
        yield frame("sticky", EDGES, code=1, edges=[4, 1])
        yield frame("nonmonotone", EDGES, code=2, rows=[0, 2, 1, 2, 3, 4, 4, 4])
        yield frame("past-end", EDGES, code=2, rows=[0, 1, 2, 2, 3, 9, 4, 4])
        yield frame("bad-last", EDGES, code=2, rows=[0, 1, 2, 2, 3, 4, 4, 3])
        yield frame("endpoint", EDGES, code=3, columns=[3, 4, 7, 2, -1, -1, -1, -1])
        yield frame("prior", EDGES, code=5, assembly=9)
    else:
        yield frame("empty", [])
        yield frame("cancel", EDGES + [(0, 3)], weights=[1, 0, 0, 0, -1] + [math.inf]*5)
        yield frame("coordinate", EDGES + [(3, 7)], code=5, assembly=2)
        yield frame("full", [(0, i) for i in range(7)] + [(1, 1), (2, 2)], code=5, assembly=1)
        yield frame("source", EDGES, code=5, assembly=4, source=[4, 1])
    yield frame("recover", EDGES)


def traverse(edges):
    # Compute the reference without using device CSR offsets, IDs or labels.
    neighbors = [set() for _ in range(7)]
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    ids = [-1]*7
    groups = []
    for seed in range(7):
        if ids[seed] != -1:
            continue
        members = {seed}
        pending = [seed]
        while pending:
            for j in neighbors[pending.pop()] - members:
                members.add(j)
                pending.append(j)
        for i in members:
            ids[i] = len(groups)
        groups.append(sorted(members))
    return ids, groups


def check(label, data, reference, out, dtype):
    edges, code, assembly = reference
    g = 3 if "columns" in data else 7
    assert out["assembled"] == [assembly] and out["status"] == [code], (label, out)
    if "source" in data:
        assert out["edges"] == ([0, 1] if assembly else [len(set(edges)), 0])
    assert out["reduced"] == out["gathered"] == [int(bool(code))], (label, out)
    error = 0.0
    if code:
        assert out["groups"] == out["vertices"] == out["totals"] == out["result"] == [0, 1]
        assert out["labels"] == out["ids"] == [-1]*7 and out["representatives"] == [-1]*g
        assert out["sizes"] == out["sums"] == [0]*g
        assert out["counts"] == out["samples"] == [0]*7
    else:
        ids, parts = traverse(edges)
        count = len(parts)
        leaders = [members[0] for members in parts]
        assert out["vertices"] == out["result"] == [7, 0]
        assert out["groups"] == out["totals"] == [count, 0]
        assert out["ids"] == ids and out["labels"] == [leaders[j] for j in ids], (label, out)
        assert out["representatives"] == leaders + [-1]*(g-count)
        sizes = [len(part) for part in parts]
        assert out["sizes"] == sizes + [0]*(g-count)
        assert out["counts"] == [sizes[j] for j in ids]
        sums = []
        fmt = "f" if dtype == "f32" else "d"
        for part in parts:
            total = 0.0
            for i in part:
                total = array(fmt, [total + data["loads"][i]])[0]
            sums.append(total)
        assert out["sums"] == sums + [0]*(g-count), (label, out)
        for i, j in enumerate(ids):
            value = sums[j] / sizes[j]
            delta = abs(out["samples"][i] - value)
            assert delta <= (2e-7 if dtype == "f32" else 4e-16) * max(1.0, abs(value)), (label, out)
            error = max(error, delta)
    print("CHECK", label, dtype, error, out["status"], out["groups"], out["labels"],
          out["sizes"], out["sums"], out["samples"], flush=True)


def replay(runtime, module, dtype, direct):
    name = "direct" if direct else "assembled"
    plan = module.execution_plan(name)
    indices, vectors = layout(direct)
    fmt = "d" if dtype == "f64" else "f"

    def allocate():
        a = {k: runtime.ndarray("i32", n) for k, n in indices.items()}
        a.update({k: runtime.ndarray(dtype, n) for k, n in vectors.items()})
        for key, size in {**indices, **vectors}.items():
            a[key].write(array("i" if key in indices else fmt, [42] * size))
        return a

    def snapshot(a):
        return {k: v.read() for k, v in a.items()}

    a = allocate()
    before = snapshot(a)
    for bad in (
        {k: v for k, v in a.items() if k != "ids"},
        dict(a, labels=runtime.ndarray("f32", 7)), dict(a, rows=runtime.ndarray("i32", 7)),
        dict(a, representatives=runtime.ndarray("i32", indices["representatives"] - 1)),
        dict(a, loads=runtime.ndarray("f32" if dtype == "f64" else "f64", 7)),
        dict(a, samples=runtime.ndarray(dtype, 6)), dict(a, status=runtime.ndarray("i32", 2)),
        dict(a, labels=a["ids"]), dict(a, vertices=a["groups"]), dict(a, groups=a["edges"]),
        dict(a, status=a["assembled"]), dict(a, samples=a["sums"]), dict(a, counts=a["ids"]),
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

    frames = list(cases(direct))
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
        assert call.info["dispatch_count"] == (8 if direct else 9)
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="assembled"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for direct in ((False, True) if mode == "all" else (False,)):
                replay(runtime, module, dtype, direct)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
