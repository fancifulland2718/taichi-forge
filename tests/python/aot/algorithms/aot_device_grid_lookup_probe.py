"""Independent full-key reference and standalone Runtime replay for sparse grid transfers."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = ("transfer", "volume")


def shapes(name):
    pooled = name == "transfer"
    dim, cap = (2, 9) if pooled else (3, 8)
    layout = dict(
        sources=(4, dim + 1), queries=(5, dim + 1), shifts=(3, dim), ss=(2,), qs=(2,), state=(2,),
        prior=(1,), offsets=(6,), columns=(cap,), slots=(cap,), workspace=(12,), lookup=(1,),
        factors=(3,), weights=(cap,), x=(4, 2), y=(5, 2), jx=(5, 2), jty=(4, 2), forward=(1,), backward=(1,),
    )
    if pooled:
        layout.update(
            counts=(1, 2), rows=(2,), ms=(2,), keys=(6, 3), starts=(5,), members=(6,), inverse=(6,),
            ones=(6,), features=(6, 2), sums=(4, 2), grouped=(1,), summed=(1,),
        )
    return layout


def storage(key):
    if key in ("ones", "features", "sums", "factors", "weights", "x", "y", "jx", "jty"):
        return "f32", "f"
    return "i32", "i"


def flat(rows):
    return [v for row in rows for v in row]


def frames(name):
    common = dict(prior=[0], factors=[1, 2, 3], y=[1, 2, 2, 5, 3, -1, 4, 7, 5, 0])
    if name == "volume":
        def line(z):
            return [7, 2, -8, z]

        lo, hi = -(2**31), 2**31 - 1
        base = dict(
            common, ss=[4, 0], qs=[4, 0], sources=line(-1) + line(0) + [-1, 2, -8, -1] + line(1),
            queries=line(0) + line(1) + [-1, 2, -8, -1] + line(4) + line(0),
            shifts=[0, 0, -1, 0, 0, 0, 0, 0, 1], x=[6, 3, 5, 2, 8, 6, 9, 0],
        )
        yield "initial", base, 0
        yield "overflow", dict(base, qs=[5, 0]), 3
        yield "restored", base, 0
        yield "extremes", dict(base, sources=line(lo) + line(hi) + line(0) + line(-1),
                               queries=line(hi) + line(lo) + line(0) * 3, qs=[2, 0]), 0
        yield "large_shifts", dict(base, sources=line(lo) + line(hi) + line(0) + line(-1),
                                   queries=line(hi) + line(lo) + line(0) * 3, qs=[3, 0],
                                   shifts=[0, 0, lo, 0, 0, hi, 0, 0, 0]), 0
        yield "axes", dict(base, queries=[7, 1, -6, 1] * 5, shifts=[1, -2, -1, 1, -2, 0, 0, 0, 0]), 0
        yield "duplicates", dict(base, sources=line(-1) + line(0) + line(1) + line(-1)), 1
        yield "short", dict(base, sources=line(-1) + line(0) + line(1) + line(-1), ss=[3, 0],
                            x=base["x"][:6] + [math.inf, math.inf]), 0
        yield "bad_source", dict(base, ss=[5, 0]), 4
        yield "bad_query", dict(base, qs=[-1, 0]), 4
        yield "flag", dict(base, ss=[2, 1]), 4
        yield "prior", dict(base, prior=[9]), 5
        yield "empty", dict(base, ss=[0, 0]), 0
        yield "repaired", base, 0
        return

    keys = [[7, -1, 0], [7, 0, 0], [7, -1, 0], [-1, -1, 0], [7, 0, 0], [7, 1, 0]]
    queries = [[7, 0, 0], [7, 1, 0], [-1, -1, 0], [7, 4, 0], [7, 0, 0]]
    features = [[2, 8], [6, 1], [10, -2], [8, 6], [4, 3], [9, 0]]
    base = dict(common, counts=[6, 5], keys=flat(keys), queries=flat(queries),
                shifts=[-1, 0, 0, 0, 1, 0], features=flat(features))
    yield "initial", base, 0
    yield "reorder", dict(base, keys=flat(reversed(keys)), features=flat(reversed(features)),
                          queries=flat(reversed(queries))), 0
    yield "move", dict(base, keys=flat(keys[:2] + [[7, 1, 0]] + keys[3:])), 0
    yield "slots", dict(base, counts=[6, 3], shifts=[1, 0, 0, 0, 1, 0], factors=[-2, 3, 4]), 0
    yield "miss", dict(base, queries=[11, 0, 0] * 5), 0
    yield "overflow", dict(base, queries=[7, 0, 0] * 5), 3
    yield "short", dict(base, counts=[3, 2], features=base["features"][:6] + [math.inf] * 6,
                        y=base["y"][:4] + [math.inf] * 6), 0
    yield "no_sources", dict(base, counts=[0, 5]), 0
    yield "no_queries", dict(base, counts=[6, 0]), 0
    yield "bad_query", dict(base, counts=[6, 6]), 4
    yield "bad_records", dict(base, counts=[7, 5]), 5
    yield "group_full", dict(base, keys=flat(keys[:2] + [[7, -2, 0]] + keys[3:])), 5
    yield "prior", dict(base, prior=[9]), 5
    yield "repaired", base, 0


def blocks(values, width):
    return [tuple(values[i:i + width]) for i in range(0, len(values), width)]


def close(actual, expected):
    assert len(actual) == len(expected)
    assert all(math.isclose(x, y, rel_tol=2e-6, abs_tol=1e-6) for x, y in zip(actual, expected)), (actual, expected)


def pool(data):
    n, m = data["counts"]
    for count, bound, key in ((n, 6, "rows"), (m, 5, "qs")):
        assert data[key] == [max(0, min(bound, count)), int(not 0 <= count <= bound)]
    groups = {}
    failure = 5 if data["prior"][0] else 4 if not 0 <= n <= 6 else 0
    if not failure:
        for i, key in enumerate(blocks(data["keys"], 3)[:n]):
            groups.setdefault(key, []).append(i)
        if len(groups) > 4:
            groups.clear()
            failure = 3
    assert data["grouped"] == [failure] and data["summed"] == [5 if failure else 0]
    assert data["ss"] == [len(groups), int(bool(failure))]
    assert data["ms"] == [0 if failure else n, int(bool(failure))]
    assert data["sources"] == flat(groups) + [0] * (3 * (4 - len(groups)))
    means = [0.0] * 8
    for j, ids in enumerate(groups.values()):
        for k in range(2):
            means[2 * j + k] = math.fsum(data["features"][2 * i + k] for i in ids) / len(ids)
    close(data["x"], means)
    return means


def check(name, label, data, code):
    dim = 2 if name == "transfer" else 3
    features = pool(data) if dim == 2 else data["x"]
    ns, nq = data["ss"][0], data["qs"][0]
    cap = len(data["columns"])
    assert data["lookup"] == [code], (name, label, data)
    assert data["forward"] == data["backward"] == [5 if code else 0]
    rows = [[] for _ in range(5)]
    if code in (0, 3):
        sources = blocks(data["sources"], dim + 1)[:ns]
        assert len(set(sources)) == ns
        for i, query in enumerate(blocks(data["queries"], dim + 1)[:nq]):
            for k, shift in enumerate(blocks(data["shifts"], dim)):
                # Python integers never wrap. Compare the complete tuple.
                target = (query[0],) + tuple(x + s for x, s in zip(query[1:], shift))
                if target in sources:
                    rows[i].append((sources.index(target), k, data["factors"][k]))
        assert (sum(map(len, rows)) > cap) == (code == 3)
        if code:
            rows = [[] for _ in rows]

    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    entries = flat(rows)
    count = len(entries)
    assert data["state"] == [count, int(code != 0)] and data["offsets"] == offsets
    for index, field, pad in ((0, "columns", -1), (1, "slots", -1), (2, "weights", 0)):
        assert data[field] == [e[index] for e in entries] + [pad] * (cap - count), (name, label, data)
    jx = [math.fsum(w * features[2 * j + c] for j, _, w in row) for row in rows for c in range(2)]
    jty = [math.fsum(w * data["y"][2 * i + c] for i, row in enumerate(rows) for j, _, w in row if j == s)
           for s in range(4) for c in range(2)]
    close(data["jx"], jx)
    close(data["jty"], jty)
    if label == "initial" and dim == 2:
        assert offsets == [0, 3, 5, 6, 6, 9] and data["columns"] == [0, 1, 3, 1, 3, 2, 0, 1, 3]
        assert jx[::2] == [43, 23, 16, 0, 43] and jty[::2] == [6, 14, 6, 22]
        assert sum(x * y for x, y in zip(data["jx"][::2], data["y"][::2])) == 352
        assert sum(x * y for x, y in zip(data["x"][::2], data["jty"][::2])) == 352
    print("CHECK", name, label, count, code, data["columns"][:count], data["slots"][:count],
          data["jx"][::2], data["jty"][::2])


def replay(runtime, module, name):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    for replacement in (
        dict(sources=runtime.ndarray("u32", layout["sources"])), dict(queries=runtime.ndarray("i32", (5, 2))),
        dict(shifts=runtime.ndarray("i32", (1, 2))), dict(workspace=runtime.ndarray("i32", (11,))),
        dict(state=a["ss"]), dict(ss=a["qs"]), dict(slots=a["columns"]), dict(lookup=runtime.ndarray("i32", (2,))),
        dict(lookup=a["summed"] if "counts" in a else a["prior"]),
    ):
        try:
            with plan.prepare(module, dict(a, **replacement)):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible grid bindings")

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
        assert call.info["dispatch_count"] == (14 if "counts" in a else 8)
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, mode="transfer"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in mode.split(","):
                replay(runtime, module, name)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
