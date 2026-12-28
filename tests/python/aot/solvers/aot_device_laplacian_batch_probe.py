"""Check independent graph slots from raw edges with only the standard library and Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def layout(direct):
    indices = dict(src=24, dst=24, assembled=3, labels=18, forest=18, limit=3, status=3, info=6, fixed=18, counts=6)
    floats = dict(weights=24, loads=18, x=18, residual=18, removed=18, work=180, flux=24, balance=18,
                  prescribed=18, conductance=18, external=18, exchange=18, reaction=18)
    if not direct:
        indices.update(request=9)
    return indices, floats


def cases(direct, dtype):
    def slot(loads, edges=(), fixed=None, ports=None, limit=16, prior=0, counts=None, code=0, culprit=-1):
        n, m = len(loads), len(edges)
        fixed, ports = fixed or {}, ports or {}
        cols = dict(
            loads=list(loads), fixed=[int(i in fixed) for i in range(n)],
            prescribed=[fixed.get(i, 0) for i in range(n)],
            conductance=[ports.get(i, (0, 0))[0] for i in range(n)],
            external=[ports.get(i, (0, 0))[1] for i in range(n)],
        )
        for k, col in cols.items():
            col.extend([9 if k == "fixed" else math.inf]*(6-n))
        cols.update(
            src=[u for u, _, _ in edges] + [-9]*(8-m), dst=[v for _, v, _ in edges] + [-9]*(8-m),
            weights=[a for _, _, a in edges] + [math.inf]*(8-m), limit=[limit], assembled=[prior],
        )
        vertices, records = counts or (n, m)
        if direct:
            cols.update(counts=[vertices, records])
        else:
            cols.update(request=[0, 6, 8] if code == 7 else [1, vertices, records])
        return cols, (vertices, records, code, culprit)

    def frame(name, *slots):
        return name, {k: [v for cols, _ in slots for v in cols[k]] for k in slots[0][0]}, [ref for _, ref in slots]

    path = [(0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 4, 1)]
    edge = [(0, 1, 1)]
    b = [1, 2, 0, 3, -1, 0]
    bridge = slot(b, path, {0: 4})
    broken = {} if direct else dict(code=6, culprit=0)
    floating = slot([3, -1], edge, **broken)
    robin = slot([3, -1], edge, ports={1: (2, 1)})
    off = slot([], limit=-1, prior=9, code=7)
    isolated = slot([1, 4, 0], fixed={0: 7}, ports={1: (2, 1)})
    pinned = slot([1, 0], edge, {0: 5, 1: 1}, limit=0)
    short = slot(b, path, {0: 4}, limit=1, code=1)
    yield frame("strict", bridge, floating, off)
    yield frame("exchange", bridge, robin, off)
    yield frame("budget", short, robin, isolated)
    yield frame("shrink", off, pinned, bridge)
    yield frame("duplicate", isolated, slot([2, -2], edge + [(1, 0, 1), (0, 0, 4)]), pinned)
    yield frame("split", pinned, off, slot(b, path[:2]+[(2, 3, 0), (3, 4, 1)], {0: 4},
                                          **({} if direct else dict(code=6, culprit=3))))
    yield frame("bounds", bridge, slot([], counts=(2**31-1, 1), code=4), short)
    yield frame("upstream", short, slot([1], prior=2, counts=(1, -1), code=5), bridge)
    yield frame("negative", slot([], counts=(-1, 0), code=4), robin, slot([], counts=(0, 1), code=4))
    yield frame("overrun", slot([], counts=(1, 9), code=4), slot([1], [(0, 1, 0)], code=2), isolated)
    yield frame("invalid", slot([1], ports={0: (-1, 1)}, code=2), pinned, slot([math.inf], code=2))
    large = 2**25 if dtype == "f32" else 2**54
    yield frame("scale", slot([large], fixed={0: 1}), floating, slot([1], ports={0: (1, large)}, code=3))
    yield frame("reactivate", robin, isolated, slot([1], ports={0: (2**-30, 0)}))
    yield frame("recover", bridge, robin, pinned)


def traverse(n, edges):
    # Compute the reference without using device forest, IDs or labels.
    neighbors = [set() for _ in range(n)]
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    ids = [-1]*n
    groups = []
    for seed in range(n):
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


def check_slot(label, s, data, reference, out, dtype):
    size, count, code, culprit = reference
    projected = "counts" in data
    assert out["counts"][2*s:2*s+2] == [size, count]
    assert out["status"][s] == code, (label, s, out)
    steps, failed = out["info"][2*s:2*s+2]
    assert failed == culprit and 0 <= steps <= max(0, data["limit"][s])
    if code == 1:
        assert steps == data["limit"][s]
    if code in (2, 4, 5, 6, 7):
        assert steps == 0
    n, m = (0, 0) if code else (size, count)
    start, edge = s*6, s*8
    assert out["labels"][start+n:start+6] == [-1]*(6-n)
    assert not any(out["flux"][edge+m:edge+8])
    for key in ("removed", "x", "residual", "balance", "exchange", "reaction", "injections"):
        assert not any(out[key][start+n:start+6]), (label, s, key, out)
    if code:
        return 0.0, 0.0, 0.0

    edges = list(zip(data["src"][edge:edge+m], data["dst"][edge:edge+m]))
    weights = data["weights"][edge:edge+m]
    flux = out["flux"][edge:edge+m]
    out = {k: v[start:start+n] for k, v in out.items()}
    data = {k: v[start:start+n] for k, v in data.items()}
    error = gauge = budget = 0.0
    ids, parts = traverse(n, [edge for edge, a in zip(edges, weights) if a > 0])
    assert out["labels"] == [parts[g][0] for g in ids], (label, out)
    tol = 1e-5 if dtype == "f32" else 1e-12
    x, loads, fixed = out["x"], data["loads"], data["fixed"]
    reaction, exchange = out["reaction"], out["exchange"]
    seed = [g if flag else 0.0 for flag, g in zip(fixed, data["prescribed"])]
    initial = [0.0]*n
    balance = [0.0]*n
    sums = [0.0]*n

    def close(a, b, scale=1.0):
        assert abs(a-b) <= tol*max(scale, abs(b)), (label, a, b, out)

    for k, ((i, j), weight) in enumerate(zip(edges, weights)):
        q0 = weight*(seed[i]-seed[j])
        initial[i] += q0
        initial[j] -= q0
        q = weight*(x[i]-x[j])
        close(flux[k], q)
        balance[i] += q
        balance[j] -= q
    for part in parts:
        floating = not any(fixed[i] or data["conductance"][i] for i in part)
        shift = math.fsum(loads[i] for i in part)/len(part) if projected and floating else 0.0
        if floating:
            xm = math.fsum(x[i] for i in part)/len(part)
            gauge = max(gauge, abs(xm))
            close(xm, 0.0, max(abs(x[i]) for i in part))
        # Independently reconstruct the free and reduced RHS scales.
        scale = 0.0
        for i in part:
            if not fixed[i]:
                target = loads[i]-shift
                reduced = target-initial[i]+data["conductance"][i]*data["external"][i]
                scale = max(scale, abs(target), abs(reduced))
        for i in part:
            assert out["removed"][i] == shift
            close(out["balance"][i], balance[i])
            outward = data["conductance"][i]*(x[i]-data["external"][i])
            close(exchange[i], outward)
            defect = loads[i]-shift-balance[i]-outward
            if fixed[i]:
                assert x[i] == data["prescribed"][i] and out["residual"][i] == 0
                close(reaction[i], -defect)
            else:
                assert reaction[i] == 0
                error = max(error, abs(defect))
                close(defect, 0.0, scale)
                close(out["residual"][i], defect)
        sums[part[0]] = math.fsum(reaction[i] for i in part)
        mismatch = math.fsum(loads[i]-shift+reaction[i]-exchange[i] for i in part)
        budget = max(budget, abs(mismatch))
        bound = max(abs(math.fsum(exchange[i] for i in part)),
                    max(max(abs(loads[i]-shift), abs(reaction[i]), abs(exchange[i])) for i in part))
        close(mismatch, 0.0, bound)
    for value, ref in zip(out["injections"], sums):
        close(value, ref)
    if label in ("strict", "exchange", "recover"):
        if s == 0:
            for actual, ref in zip(x, [4, 8, 10, 11, 10, 0]):
                close(actual, ref)
            close(reaction[0], -5)
        if s == 1:
            if label == "strict":
                assert out["removed"] == [1, 1] and x == [1, -1]
            else:
                close(x[0], 5)
                close(x[1], 2)
                close(flux[0], 3)
                close(exchange[1], 2)
    return error, gauge, budget


def check(label, data, reference, out, dtype):
    out = dict(out, injections=out["work"][:18])
    results = [check_slot(label, s, data, r, out, dtype) for s, r in enumerate(reference)]
    error, gauge, budget = map(max, zip(*results))
    print("CHECK", label, dtype, error, gauge, budget, out["status"], out["info"], out["x"],
          out["removed"], out["flux"], out["exchange"], out["reaction"], out["injections"], flush=True)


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
        dict(a, labels=runtime.ndarray("f32", 18)), dict(a, src=runtime.ndarray("i32", 23)),
        dict(a, work=runtime.ndarray(dtype, 179)), dict(a, info=runtime.ndarray("i32", 1)),
        dict(a, loads=runtime.ndarray("f32" if dtype == "f64" else "f64", 18)),
        dict(a, x=runtime.ndarray(dtype, 5)), dict(a, status=runtime.ndarray("i32", 2)),
        dict(a, fixed=a["labels"]), dict(a, reaction=a["exchange"]), dict(a, reaction=a["loads"]),
        dict(a, external=a["removed"]), dict(a, exchange=a["loads"]), dict(a, reaction=a["prescribed"]),
        dict(a, fixed=runtime.ndarray("i32", 5)), dict(a, conductance=runtime.ndarray("i32", 18)),
        dict(a, flux=a["weights"]), dict(a, balance=a["x"]), dict(a, balance=a["loads"]),
        dict(a, labels=a["forest"]), dict(a, src=a["dst"]), dict(a, info=a["counts"]),
        dict(a, counts=runtime.ndarray("i32", 5)), dict(a, limit=a["status"]),
        dict(a, status=a["assembled"]), dict(a, x=a["loads"]), dict(a, removed=a["residual"]),
    ):
        try:
            with plan.prepare(module, bad):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            assert before == snapshot(a)
            continue
        raise AssertionError(("Accepted invalid bindings", [k for k in a if bad.get(k) is not a[k]]))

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
        assert call.info["dispatch_count"] == (3 if direct else 4)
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
