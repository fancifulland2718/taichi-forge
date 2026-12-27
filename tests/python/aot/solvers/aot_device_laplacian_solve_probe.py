"""Independent weighted graph checks with only the Python standard library and Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


EDGES = [(0, 3), (3, 5), (1, 4), (4, 2)]
LOADS = [3, -3, 1, 0, 0, -1, 0]


CUT = EDGES + [(5, 4)]
COMPATIBLE = [7/3, -7/3, 5/3, -2/3, 2/3, -5/3, 0]


def layout(direct):
    indices = dict(src=8, dst=8, assembled=1, labels=7, forest=7, limit=1, status=1, info=2, edges=2)
    floats = dict(weights=8, loads=7, x=7, residual=7, removed=7, work=70, flux=8, balance=7)
    if not direct:
        indices.update(rows=8, columns=8, picks=8, source=2, active=2)
        floats.update(values=8)
    return indices, floats


def cases(direct, dtype):
    def frame(label, edges=CUT, weights=(1, 1, 1, 1, 0), loads=LOADS, code=0, prior=0, culprit=-1, **extra):
        m = len(edges)
        rows = [i for i, _ in edges] + [-9]*(8-m)
        cols = [j for _, j in edges] + [-9]*(8-m)
        values = list(weights) + [math.inf]*(8-m)
        data = dict(loads=loads, limit=[16])
        if direct:
            data.update(src=rows, dst=cols, weights=values, edges=[m, 0], assembled=[prior])
        else:
            data.update(rows=rows, columns=cols, values=values, source=[m, 0], active=[m, 0], picks=list(range(8)))
        data.update(extra)
        return label, data, (edges, weights, code, prior, culprit)

    strict = {} if direct else dict(code=6, culprit=0)
    yield frame("split", **strict)
    yield frame("bridge", weights=[1, 1, 1, 1, 2])
    yield frame("cut", **strict)
    yield frame("compatible", loads=COMPATIBLE)
    yield frame("cycle", [(0, 1), (1, 2), (2, 0)], [1, 1, 1], [3, 0, -3, 0, 0, 0, 0])
    yield frame("parallel", [(0, 1), (1, 0), (1, 1), (0, 1)], [1, 2, 13, 1], [4, -4, 0, 0, 0, 0, 0])
    yield frame("tiny", [(1, 0)], [2**-30], [1, -1, 0, 0, 0, 0, 0])
    yield frame("empty", [], [], [0]*7, limit=[0])
    yield frame("isolated", [], [], [0]*6+[1], **({} if direct else dict(code=6, culprit=6)))
    yield frame("local", [(0, 1), (2, 3)], [1, 1], [2**25, -2**25, 1, 0, 0, 0, 0],
                **({} if direct else dict(code=6, culprit=2)))
    yield frame("budget", weights=[1, 1, 1, 1, 2], code=1, limit=[1])
    yield frame("endpoint", [(3, 7)], [0], code=2)
    yield frame("negative", weights=[1, 1, 1, 1, -1], code=2)
    yield frame("invalid", weights=[1, 1, 1, math.inf, 0], code=2)
    yield frame("invalid-load", loads=[0]*6+[math.nan], code=2)
    tiny = 1e-30 if dtype == "f32" else 1e-200
    yield frame("breakdown", [(1, 2)], [1], [0, tiny, -tiny, 0, 0, 0, 0], code=3)
    if direct:
        yield frame("prior", prior=9, code=5)
        label, data, refs = frame("capacity", code=4)
        yield label, dict(data, edges=[9, 0]), refs
    else:
        yield frame("prior", prior=2, code=5, picks=[0, 1, 2, 3, 6, 0, 0, 0])
    yield frame("recover", weights=[1, 1, 1, 1, 2])


def traverse(edges):
    # Compute the reference without using device forest, IDs or labels.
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
    edges, weights, code, prior, culprit = reference
    projected = "edges" in data
    assert out["assembled"] == [prior] and out["status"] == [code], (label, out)
    assert out["info"][1] == culprit, (label, out)
    assert 0 <= out["info"][0] <= data["limit"][0]
    if code == 1:
        assert out["info"][0] == data["limit"][0]
    if not projected:
        assert out["edges"] == ([0, 1] if prior else [len(edges), 0])
    error = gauge = 0.0
    if code:
        assert out["labels"] == [-1]*7
        for key in ("removed", "x", "residual", "balance", "flux"):
            assert not any(out[key]), (label, key, out)
    else:
        # Recompute connectivity, projection and all rows from the original
        # records, without trusting a reduced matrix or recurrence residual.
        ids, parts = traverse([edge for edge, a in zip(edges, weights) if a > 0])
        assert out["labels"] == [parts[g][0] for g in ids], (label, out)
        tol = 1e-5 if dtype == "f32" else 1e-12
        x = out["x"]
        loads = out["loads"]
        balance = [0.0]*7

        def close(a, b, scale=1.0):
            assert abs(a-b) <= tol*max(scale, abs(b)), (label, a, b, out)

        for e, ((i, j), weight) in enumerate(zip(edges, weights)):
            q = weight*(x[i]-x[j])
            close(out["flux"][e], q)
            balance[i] += q
            balance[j] -= q
        assert not any(out["flux"][len(edges):])
        for part in parts:
            avg = math.fsum(loads[i] for i in part)/len(part) if projected else 0.0
            scale = max(abs(loads[i]-avg) for i in part)
            xm = math.fsum(x[i] for i in part)/len(part)
            gauge = max(gauge, abs(xm))
            close(xm, 0.0, max(abs(x[i]) for i in part))
            for i in part:
                close(out["removed"][i], avg)
                close(out["balance"][i], balance[i], scale)
                diff = loads[i]-avg-balance[i]
                error = max(error, abs(diff))
                close(diff, 0.0, scale)
                close(out["residual"][i], diff, scale)
                close(balance[i] + out["removed"][i], loads[i], scale)
        if label in ("split", "cut", "compatible"):
            for value, num in zip(x, [19, -19, 17, -2, 2, -17, 0]):
                close(value, num/9)
        if label in ("bridge", "recover"):
            for value, num in zip(x, [16, -14, -2, 7, -5, -2, 0]):
                close(value, num/3)
            for value, q in zip(out["flux"], [3, 3, -3, -1, 2]):
                close(value, q)
        if label == "cycle":
            for value, q in zip(out["flux"], [1, 1, -2]):
                close(value, q)
    print("CHECK", label, dtype, error, gauge, out["status"], out["info"], out["x"],
          out["removed"], out["flux"], flush=True)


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
        {k: v for k, v in a.items() if k != "forest"},
        dict(a, labels=runtime.ndarray("f32", 7)), dict(a, src=runtime.ndarray("i32", 7)),
        dict(a, work=runtime.ndarray(dtype, 69)), dict(a, info=runtime.ndarray("i32", 1)),
        dict(a, loads=runtime.ndarray("f32" if dtype == "f64" else "f64", 7)),
        dict(a, x=runtime.ndarray(dtype, 6)), dict(a, status=runtime.ndarray("i32", 2)),
        dict(a, flux=a["weights"]), dict(a, balance=a["x"]), dict(a, balance=a["loads"]),
        dict(a, labels=a["forest"]), dict(a, src=a["dst"]), dict(a, info=a["edges"]),
        dict(a, status=a["assembled"]), dict(a, x=a["loads"]), dict(a, removed=a["residual"]),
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

    frames = list(cases(direct, dtype))
    with plan.prepare(module, a) as call:
        assert before == snapshot(a)
        for frame in frames[:-1]:
            submit(call, a, frame)
        other = allocate()
        saved = snapshot(a)
        with plan.prepare(module, other) as rebound:
            submit(rebound, other, frames[1])
        assert saved == snapshot(a)
        saved = snapshot(other)
        submit(call, a, frames[-1])
        assert saved == snapshot(other)
        assert call.info["launches"] == len(frames)
        assert call.info["dispatch_count"] == (2 if direct else 6)
        print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="assembled"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for direct in {"assembled": (False,), "direct": (True,), "all": (False, True)}[mode]:
                replay(runtime, module, dtype, direct)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
