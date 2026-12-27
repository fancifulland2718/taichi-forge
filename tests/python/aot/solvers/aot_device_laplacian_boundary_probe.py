"""Check mixed graph boundaries from raw edges with only the standard library and Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


EDGES = [(0, 1), (1, 2), (2, 3), (3, 4)]


def layout(direct):
    indices = dict(src=8, dst=8, assembled=1, labels=6, forest=6, limit=1, status=1, info=2, edges=2,
                   fixed=6, reduced=1, vertices=2, targets=2, result=2)
    floats = dict(weights=8, loads=6, x=6, residual=6, removed=6, work=60, flux=8, balance=6,
                  prescribed=6, conductance=6, external=6, exchange=6, reaction=6, injections=6)
    if not direct:
        indices.update(rows=8, columns=8, picks=8, source=2, active=2)
        floats.update(values=8)
    return indices, floats


def cases(direct, dtype):
    def frame(label, bridge=0, port=0, empty=False, code=0, prior=0, culprit=-1, **changes):
        edges = [] if empty else EDGES
        weights = [] if empty else [1, 1, bridge, 1]
        m = len(edges)
        rows = [i for i, _ in edges] + [-9]*(8-m)
        cols = [j for _, j in edges] + [-9]*(8-m)
        values = weights + [math.inf]*(8-m)
        data = dict(
            loads=[1, 2, 0, 3, -1, 0], limit=[16], fixed=[1, 0, 0, 0, 0, 0],
            prescribed=[4, 0, 0, 0, 0, 0], conductance=[0, 0, 0, 0, port, 0],
            external=[0, 0, 0, 0, 1, 0], vertices=[6, 0], targets=[6, 0],
        )
        if direct:
            data.update(src=rows, dst=cols, weights=values, edges=[m, 0], assembled=[prior])
        else:
            data.update(rows=rows, columns=cols, values=values, source=[m, 0], active=[m, 0], picks=list(range(8)))
        data.update(changes)
        return label, data, (edges, weights, code, prior, culprit)

    strict = {} if direct else dict(code=6, culprit=3)
    yield frame("split", **strict)
    yield frame("bridge", bridge=2)
    yield frame("exchange", port=2)
    yield frame("withdraw", **strict)
    yield frame("multiple", bridge=2, fixed=[0, 1, 0, 1, 1, 0], prescribed=[4, 2, 0, 8, -2, 0],
                conductance=[0, 2, 0, 0, 0, 0], external=[0, -1, 0, 0, 0, 0])
    yield frame("all", fixed=[1]*6, prescribed=[1, 3, -1, 0, 4, 2], port=2, limit=[0])
    yield frame("empty", empty=True, loads=[1, 0, 0, 0, 0, 4], conductance=[0]*5+[2], external=[0]*5+[1])
    yield frame("tiny", empty=True, fixed=[0]*6, loads=[0]*5+[1], conductance=[0]*5+[2**-30])
    yield frame("floating", fixed=[0]*6, loads=[1, 0, -1, 2, -2, 0])
    yield frame("scale", loads=[2**25, 0, 0, 3, -1, 0], **strict)
    yield frame("budget", bridge=2, limit=[1], code=1)
    yield frame("mask", fixed=[2]+[0]*5, code=2)
    yield frame("negative", port=-1, code=2)
    yield frame("nonfinite", external=[math.inf]*6, code=2)
    huge = 1e30 if dtype == "f32" else 1e200
    yield frame("breakdown", bridge=2, conductance=[huge]+[0]*5, prescribed=[huge]+[0]*5, code=3)
    if direct:
        yield frame("prior", prior=9, code=5)
        yield frame("capacity", edges=[9, 0], code=4)
    else:
        yield frame("prior", prior=2, code=5, picks=[0, 1, 2, 4, 0, 0, 0, 0])
    yield frame("recover", bridge=2)


def traverse(edges):
    # Compute the reference without using device forest, IDs or labels.
    neighbors = [set() for _ in range(6)]
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    ids = [-1]*6
    groups = []
    for seed in range(6):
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
    assert out["info"][1] == culprit and 0 <= out["info"][0] <= data["limit"][0]
    if code == 1:
        assert out["info"][0] == data["limit"][0]
    if not projected:
        assert out["edges"] == ([0, 1] if prior else [len(edges), 0])
    error = gauge = budget = 0.0
    if code:
        assert out["labels"] == [-1]*6 and out["result"] == [0, 1] and out["reduced"] == [2]
        for key in ("removed", "x", "residual", "balance", "flux", "exchange", "reaction", "injections"):
            assert not any(out[key]), (label, key, out)
    else:
        assert out["result"] == [6, 0] and out["reduced"] == [0]
        ids, parts = traverse([edge for edge, a in zip(edges, weights) if a > 0])
        assert out["labels"] == [parts[g][0] for g in ids], (label, out)
        tol = 1e-5 if dtype == "f32" else 1e-12
        x, loads, fixed = out["x"], data["loads"], data["fixed"]
        reaction, exchange = out["reaction"], out["exchange"]
        seed = [g if flag else 0.0 for flag, g in zip(fixed, data["prescribed"])]
        initial = [0.0]*6
        balance = [0.0]*6
        sums = [0.0]*6

        def close(a, b, scale=1.0):
            assert abs(a-b) <= tol*max(scale, abs(b)), (label, a, b, out)

        for k, ((i, j), weight) in enumerate(zip(edges, weights)):
            q0 = weight*(seed[i]-seed[j])
            initial[i] += q0
            initial[j] -= q0
            q = weight*(x[i]-x[j])
            close(out["flux"][k], q)
            balance[i] += q
            balance[j] -= q
        assert not any(out["flux"][len(edges):])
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
        known = {
            "split": ([4, 6, 6, 1, -1, 0], [-3, 0, 0, 0, 0, 0]),
            "bridge": ([4, 8, 10, 11, 10, 0], [-5, 0, 0, 0, 0, 0]),
            "exchange": ([4, 6, 6, 5, 2, 0], [-3, 0, 0, 0, 0, 0]),
            "multiple": ([3, 2, 6, 8, -2, 0], [0, -1, 0, 11, -9, 0]),
            "empty": ([4, 0, 0, 0, 0, 3], [-1, 0, 0, 0, 0, 0]),
            "tiny": ([0]*5+[2**30], [0]*6),
            "floating": ([1, 0, -1, 1, -1, 0], [0]*6),
        }
        name = {"withdraw": "split", "recover": "bridge"}.get(label, label)
        if name in known:
            for actual, expected in zip((x, reaction), known[name]):
                for value, ref in zip(actual, expected):
                    close(value, ref)
        if name == "bridge":
            for value, ref in zip(out["flux"], [-4, -2, -2, 1]):
                close(value, ref)
        if name == "exchange":
            close(exchange[4], 2)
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
        dict(a, labels=runtime.ndarray("f32", 6)), dict(a, src=runtime.ndarray("i32", 7)),
        dict(a, work=runtime.ndarray(dtype, 59)), dict(a, info=runtime.ndarray("i32", 1)),
        dict(a, loads=runtime.ndarray("f32" if dtype == "f64" else "f64", 6)),
        dict(a, x=runtime.ndarray(dtype, 5)), dict(a, status=runtime.ndarray("i32", 2)),
        dict(a, fixed=a["labels"]), dict(a, reaction=a["exchange"]), dict(a, injections=a["reaction"]),
        dict(a, external=a["removed"]), dict(a, exchange=a["loads"]), dict(a, reaction=a["prescribed"]),
        dict(a, fixed=runtime.ndarray("i32", 5)), dict(a, conductance=runtime.ndarray("i32", 6)),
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
        assert call.info["dispatch_count"] == (4 if direct else 8)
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
