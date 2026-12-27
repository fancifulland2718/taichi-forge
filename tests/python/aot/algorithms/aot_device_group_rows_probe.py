"""Recompute stable groups and feature pooling using only Python and the standalone Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


PLANS = {"pool": 3, "volume": 4, "keys3": 3, "keys4": 4}


def shapes(name):
    width = PLANS[name]
    raw = name.startswith("keys")
    layout = dict(
        keys=(6, width), unique=(4, width), offsets=(5,), members=(5 if raw else 6,), inverse=(6,),
        prior=(1,), state=(2,), group_state=(2,), member_state=(2,), grouped=(1,),
    )
    if not raw:
        layout.update(
            counts=(1, 1), positions=(6, width - 1), groups=(6,), sources=(6,), workspace=(18,),
            weights=(6,), x=(6, 2), sums=(4, 2), means=(4, 2), out=(6, 2),
            encoded=(1,), forward=(1,), backward=(1,),
        )
    return layout


def storage(key):
    if key in ("positions", "weights", "x", "sums", "means", "out"):
        return "f32", "f"
    return "i32", "i"


def frames(name):
    if name.startswith("keys"):
        lo, hi = -(2**31), 2**31 - 1
        prefix = [lo, 7] + ([hi] if name == "keys4" else [])
        a, b = prefix + [lo], prefix + [hi]
        c = [hi] + a[1:]
        d = [-1] * len(a)
        base = dict(keys=a + b + c + d + a + b, state=[5, 0], prior=[0])
        yield "initial", base, 0
        yield "short", dict(base, state=[2, 0]), 0
        yield "member_full", dict(base, state=[6, 0]), 3
        yield "group_full", dict(base, keys=a + b + c + d + [0] * len(a) + b), 3
        yield "invalid", dict(base, state=[7, 0]), 4
        yield "negative", dict(base, state=[-1, 0]), 4
        yield "flag", dict(base, state=[1, 1]), 4
        yield "prior", dict(base, prior=[9]), 5
        yield "empty", dict(base, state=[0, 0]), 0
        yield "repaired", base, 0
        return

    def points(x):
        return [v for r in x for v in ([r, 0] if name == "pool" else [-0.5, 2, r])]

    coords = [-0.25, 0.75, -1, -0.25, 0.25, 1]
    base = dict(
        counts=[6], prior=[0], positions=points(coords), groups=[7, 7, 7, -1, 7, 7],
        sources=[9, 4, -3, 9, 12, 16], x=[2, 8, 6, 1, 10, -2, 8, 6, 4, 3, 9, 0],
    )

    def move(x):
        return dict(base, positions=points(coords[:2] + [x] + coords[3:]))

    yield "initial", base, 0
    yield "move", move(0.5), 0
    order = [5, 1, 3, 4, 0, 2]
    yield "reorder", dict(base, positions=points([coords[i] for i in order]),
                          groups=[base["groups"][i] for i in order], sources=[base["sources"][i] for i in order],
                          x=[base["x"][2 * i + k] for i in order for k in range(2)]), 0
    yield "regroup", dict(base, groups=[7, 7, -1, -1, 7, 7]), 0
    yield "short", dict(base, counts=[4], positions=points(coords[:4] + [math.inf, 0]),
                        sources=[9, 4, -3, 9, 9, 9], x=base["x"][:8] + [math.inf] * 4), 0
    yield "overflow", move(-1.25), 3
    yield "restored", base, 0
    yield "empty", dict(base, counts=[0]), 0
    yield "upstream", dict(base, prior=[2]), 5
    yield "count", dict(base, counts=[7]), 4
    yield "identity", dict(base, sources=[9, 4, 9, 9, 12, 16]), 1
    yield "range", move(-(2**29)), 1
    yield "invalid", move(math.inf), 1
    yield "repaired", base, 0


def check(name, label, data, code):
    width = PLANS[name]
    raw = name.startswith("keys")
    if raw:
        n = data["state"][0]
        keys = data["keys"]
        grouped = code
    else:
        n = data["counts"][0]
        assert data["state"] == [min(6, max(0, n)), int(not 0 <= n <= 6)]
        encoded = code if code != 3 else 0
        grouped = 5 if encoded else code
        assert data["encoded"] == [encoded]
        assert data["forward"] == data["backward"] == [5 if code else 0]
        keys = []
        # Both sample radii round up to cell width 1 after f32 storage.
        for i in range(0 if encoded else n):
            keys.append(data["groups"][i])
            keys.extend(math.floor(x) for x in data["positions"][i * (width - 1):(i + 1) * (width - 1)])
        assert data["keys"] == keys + [0] * (6 * width - len(keys)), (name, label, data)
    assert data["grouped"] == [grouped], (name, label, data)
    capacity = len(data["members"])
    table = {}
    if code in (0, 3):
        for i in range(n):
            row = tuple(keys[width * i:width * (i + 1)])
            table.setdefault(row, []).append(i)
        assert (n > capacity or len(table) > 4) == (code == 3)
    if code:
        table.clear()
        n = 0
    offsets, members, inverse = [0], [], [-1] * 6
    for j, rows in enumerate(table.values()):
        members.extend(rows)
        offsets.append(len(members))
        for i in rows:
            inverse[i] = j
    size = len(table)
    assert data["group_state"] == [size, int(code != 0)]
    assert data["member_state"] == [n, int(code != 0)]
    assert data["unique"] == [v for key in table for v in key] + [0] * ((4 - size) * width)
    assert data["offsets"] == offsets + [n] * (4 - size)
    assert data["members"] == members + [-1] * (capacity - n)
    assert data["inverse"] == inverse
    if not raw:
        assert data["weights"] == [1] * n + [0] * (6 - n)
        sums, means, out = [0] * 8, [0] * 8, [0] * 12
        for j, rows in enumerate(table.values()):
            for k in range(2):
                total = math.fsum(data["x"][2 * i + k] for i in rows)
                sums[2 * j + k] = total
                means[2 * j + k] = total / len(rows)
                for i in rows:
                    out[2 * i + k] = total / len(rows)
        assert data["sums"] == sums
        for key, expected in (("means", means), ("out", out)):
            assert all(math.isclose(x, y, rel_tol=2e-6) for x, y in zip(data[key], expected)), (label, data)
        if label == "initial":
            assert offsets == [0, 2, 4, 5, 6] and members == [0, 2, 1, 4, 3, 5]
            assert inverse == [0, 1, 0, 2, 1, 3] and sums[::2] == [12, 10, 8, 9]
            assert out[::2] == [6, 5, 6, 8, 5, 9]
    print("CHECK", name, label, size, n, code, members, data.get("out", [])[::2])


def replay(runtime, module, name):
    plan = module.execution_plan(name)
    layout = shapes(name)
    a = {k: runtime.ndarray(storage(k)[0], shape) for k, shape in layout.items()}
    for k, shape in layout.items():
        a[k].write(array(storage(k)[1], [42] * math.prod(shape)))
    before = {k: v.read() for k, v in a.items()}
    for replacement in (
        dict(keys=runtime.ndarray("f32", layout["keys"])), dict(unique=runtime.ndarray("i32", (4, 2))),
        dict(state=a["group_state"]), dict(member_state=a["group_state"]),
        dict(grouped=a["prior"] if "counts" not in a else a["encoded"]),
        dict(grouped=runtime.ndarray("i32", (2,))), dict(inverse=runtime.ndarray("i32", (5,))),
        dict(members=a["inverse"]) if "counts" in a else dict(members=a["offsets"]),
        dict(groups=a["sources"]) if "counts" in a else dict(state=runtime.ndarray("i32", (1,))),
    ):
        try:
            with plan.prepare(module, dict(a, **replacement)):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible grouping bindings")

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
        assert call.info["dispatch_count"] == (9 if "counts" in a else 2)
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, mode="pool"):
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
