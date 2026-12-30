"""Exercise separate build and refill plans with just the standard library and Runtime."""

from array import array
from contextlib import ExitStack
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHARED = ("source", "unique", "offsets", "columns", "targets", "built")
COORDINATES = ("request", "rows", "cols")
A, B, C = [1, 0, 2, 0, -2, 1], [2, 0, -1, 0, 3, 1], [-1, 1, 0, 2, 0, -1]
D, E = [1, 2, 0, -1, 0, 1], [0, -1, 1, 2, 1, 0]
X = [1, 2, -1, 0, -1, 3, 2, 1, 1]


def check_solve(d, second, double):
    scale = 2 if second else 1
    h = [2, 1, -2, -1, 1, 3, -1, -3, -2, -1, 2, 1, -1, -3, 1, 3]
    matrix = [scale*x + int(i % 5 == 0) for i, x in enumerate(h)]
    assert d["entries"] == matrix and d["scalar"] == [16, 0]
    assert d["expanded"] == d["solved"] == [0]
    assert 0 < d["iterations"][0] <= 12
    x, b = d["solution"], d["rhs"]
    ax = [math.fsum(matrix[4*i+j]*x[j] for j in range(4)) for i in range(4)]
    tol = 1e-12 if double else 1e-5
    assert math.dist(x, [0, 1, 1, -2] if second else [1, -2, 0, 1]) <= tol
    assert math.dist(ax, b) <= tol and math.dist(d["y"], b) <= tol
    print("CG", "f64" if double else "f32", scale, x, "true_residual", math.dist(ax, b), "steps", d["iterations"][0])


def exercise(case, double, submit, read):
    """The two numeric bindings share the structure and own disjoint result buffers."""
    def structure():
        return {k: read(0, k) for k in SHARED}

    def build(count, rows, cols, error=0):
        submit("build", 0, dict(request=[count], rows=rows, cols=cols))
        d = structure()
        assert d["source"] == [min(count, 6), int(count > 6)] and d["built"] == [error]
        if error or not count:
            assert d["unique"] == [0, int(bool(error))]
            assert d["targets"] == [-1]*6 and d["columns"] == [-1]*4 and not any(d["offsets"])
        return d

    def update(index, values, error=0, **data):
        before = structure()
        submit("update", index, dict(values=values, **data))
        assert before == structure()
        keys = ["updated", "checked", "compressed", "y"]
        if case == "solve":
            keys += ["entries", "expanded", "solved", "scalar", "solution", "rhs", "iterations"]
        d = {k: read(index, k) for k in keys}
        assert d["updated"] == [error] and d["checked"] == [5 if error else 0], (error, d, read(index, "values"))
        if error:
            assert not any(d["compressed"] + d["y"])
        return d

    if case == "solve":
        d = build(6, [0, 1, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1])
        assert d["targets"] == [0, 3, 0, 1, 2, 3] and d["unique"] == [4, 0]
        for scale, b in ((1, [0, -10, 1, 9]), (2, [2, 17, -1, -18])):
            k = [scale*x for x in [2, 1, 1, 3]]
            values = [1, 0, 0, 1]*2 + k + [-x for x in k]*2 + k
            check_solve(update(0, values, rhs=b, limit=[12]), scale == 2, double)
        return

    if case == "scalar":
        d = build(5, [0]*6, [1, 0, 1, 0, 1, -1])
        assert d["targets"] == [1, 0, 1, 0, 1, -1] and d["unique"] == [2, 0]
        assert d["offsets"] == [0, 2, 2, 2] and d["columns"] == [0, 1, -1, -1]
        step = 2**-33 if double else 2**-25
        for a, b, expected in ((step, -1, step if double else 0), (-1, step, step)):
            result = update(0, [1, 4, a, -4, b, math.nan], x=[1, 2, 3])
            assert result["compressed"] == [0, expected, 0, 0] and result["y"] == [2*expected, 0, 0]
            print("ORDER", "f64" if double else "f32", result["y"])
        # The last row starts after an earlier key. Move a duplicate chain
        # twice, then revisit an interior column with the output at capacity.
        d = build(6, [2, 0, 2, 2, 2, 2], [2, 2, 2, 1, 0, 1])
        assert d["offsets"] == [0, 1, 1, 4] and d["columns"] == [2, 0, 1, 2]
        assert d["targets"] == [3, 0, 3, 2, 1, 2] and d["unique"] == [4, 0]
        result = update(0, [3, 7, 5, 2, -2, 4], x=[1, 2, 3])
        assert result["compressed"] == [7, -2, 6, 8] and result["y"] == [21, 0, 34]
        return

    rows, cols = [2, 0, 2, 0, 0, 1], [1, 0, 2, 1, 1, -1]
    d = build(5, rows, cols)
    assert d["unique"] == [4, 0] and d["targets"] == [2, 0, 3, 1, 1, -1]
    assert d["offsets"] == [0, 2, 2, 4] and d["columns"] == [0, 1, 1, 2]
    values = A + B + C + D + E + [math.nan]*6
    cancel = A + B + C + D + [-v for v in D] + [math.nan]*6
    first = update(0, values, x=X)
    assert first["compressed"] == B + [1]*6 + A + C and first["y"] == [5, 7, 0, 0, 5, 8]
    second = update(1, cancel, x=X)
    assert second["compressed"] == B + [0]*6 + A + C and second["y"] == [3, 5, 0, 0, 5, 8]
    for x in (math.inf, math.nan, 2**-149, 3e38):
        bad = values.copy()
        bad[18] = bad[24] = x
        update(1, bad, 3, x=X)
    assert update(1, cancel, x=X) == second
    assert {k: read(0, k) for k in first} == first
    print("INDEPENDENT", d["targets"], first["y"], second["y"])

    changed = build(5, rows, [2, 0, 0, 1, 1, -1])
    assert changed["targets"] == [3, 0, 2, 1, 1, -1] and changed["columns"] == [0, 1, 0, 2]
    assert update(0, values, x=X)["y"] == [5, 7, 0, 0, 5, 2]
    for size, tail, error in ((6, -1, 2), (6, 0, 1), (7, -1, 4), (0, -1, 0)):
        build(size, rows, cols[:5]+[tail], error)
        empty = update(0, values, 5 if error else 0, x=X)
        assert not any(empty["compressed"] + empty["y"])
    assert build(5, rows, cols) == d and update(0, values, x=X) == first


def reject(plan, module, args, key, value, reason):
    bad = dict(args, **{key: value})

    def snapshot():
        return [a.read() for a in (*args.values(), value)]

    before = snapshot()
    try:
        with plan.prepare(module, bad):
            raise AssertionError(f"accepted invalid {key}")
    except AotError as exc:
        assert exc.code == -4 and key in str(exc) and reason in str(exc), str(exc)
        print("REJECT", exc)
    assert snapshot() == before


def replay(runtime, module, case, double):
    n = 2 if case == "solve" else 3
    args, codes = {}, {}

    def bind(key, size, axes=(), floating=False):
        code, dtype = (("d", "f64") if double else ("f", "f32")) if floating else ("i", "i32")
        codes[key] = code
        args[key] = runtime.ndarray(dtype, size, element_shape=axes)
        args[key].write(array(code, [42]*(size*math.prod(axes))))

    for key, size in dict(request=1, rows=6, cols=6, source=2, unique=2, offsets=n+1, columns=4,
                          targets=6, built=1, updated=1, checked=1).items():
        bind(key, size)
    axes = () if case == "scalar" else (2, n)
    bind("values", 6, axes, True)
    bind("compressed", 4, axes, True)
    if case == "solve":
        for key, size in dict(scalar=2, ptr=5, indices=16, expanded=1, solved=1, iterations=1, limit=1).items():
            bind(key, size)
        for key in ("rhs", "solution", "residual", "y", "work", "entries"):
            bind(key, 16 if key in ("work", "entries") else 4, floating=True)
    else:
        bind("x", 3, (3,) if axes else (), True)
        bind("y", 3, (2,) if axes else (), True)
    build = module.execution_plan(case + "_build")
    update = module.execution_plan(case + "_update")
    prep = {k: args[k] for k in COORDINATES + SHARED}
    numeric = {k: v for k, v in args.items() if k not in COORDINATES}
    outputs = [args]
    with ExitStack() as stack:
        calls = [stack.enter_context(build.prepare(module, prep)), stack.enter_context(update.prepare(module, numeric))]
        if case == "block":
            reject(build, module, prep, "targets", args["rows"], "disjoint")
            reject(update, module, numeric, "compressed", runtime.ndarray("f32", 4, element_shape=(3, 2)), "element_shape")
            reject(update, module, numeric, "targets", runtime.ndarray("i32", 5), "exact_shape")
            reject(update, module, numeric, "unique", args["source"], "disjoint")
            other = dict(numeric)
            for key, size, dims in (("compressed", 4, (2, 3)), ("y", 3, (2,)), ("updated", 1, ()), ("checked", 1, ())):
                other[key] = runtime.ndarray("i32" if codes[key] == "i" else "f32", size, element_shape=dims)
            calls.append(stack.enter_context(update.prepare(module, other)))
            outputs.append(other)

        def submit(stage, index, data):
            for key, values in data.items():
                raw = array(codes[key], values)
                for i, v in enumerate(values):
                    if v == 2**-149:
                        memoryview(raw).cast("B").cast("I")[i] = 1
                args[key].write(raw)
            before = {k: args[k].read() for k in data}
            with calls[0 if stage == "build" else index+1].submit() as ticket:
                ticket.wait()
            assert before == {k: args[k].read() for k in data}

        def read(index, key):
            return array(codes[key], outputs[index][key].read()).tolist()

        exercise(case, double, submit, read)
        for i, call in enumerate(calls):
            print("PLAN", runtime.arch, case, i, call.info)
        expected_launches = {"block": [7, 7, 6], "scalar": [2, 3], "solve": [1, 2]}
        assert [c.info["launches"] for c in calls] == expected_launches[case]


def main(arch, path, wide=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(path) as module:
            for case in ("block", "scalar", "solve"):
                replay(runtime, module, case, False)
        if wide:
            with runtime.load_module(wide) as module:
                for case in ("scalar", "solve"):
                    replay(runtime, module, case, True)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
