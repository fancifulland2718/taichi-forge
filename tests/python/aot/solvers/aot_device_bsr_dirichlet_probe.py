"""Verify original-equation balance using only the matching Runtime and standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHARED = ("source", "unique", "offsets", "columns", "targets", "built")
COORDINATES = ("request", "rows", "cols")
CASES = ((2, 3), (3, 1))


def frame(d, second=False):
    if d == 3:
        matrix = [6, 1, 2, 1, 5, -1, 2, -1, 4] if second else [4, 1, 1, 1, 3, 1, 1, 1, 2]
        return dict(
            values=[v/2 for v in matrix]*2 + [math.nan]*9, active=[1], limit=[1], prior=[0],
            fixed=[0, 1, 0] if second else [1, 0, 0], prescribed=[0, -2, 0] if second else [1, 0, 0],
            initial=[0, 9, 0] if second else [9, 0, 0], rhs=[6, 3, 8] if second else [8, 6, 1],
        )
    values = []
    for slot in range(3):
        diag = [4, -2, -2, 10] if second and slot == 0 else [4, 2, 2, 2]
        cross = [-v/(2 if slot else 1) for v in diag]
        half = [v/2 for v in diag]
        values.extend(cross + half + diag + cross + half + [math.nan]*4)
    return dict(
        values=values, active=[1]*3, limit=[8, 8, 0], prior=[0]*3,
        fixed=([0, 1, 1, 0] if second else [1, 0, 0, 1]) + [0]*4 + [int(not second)]*4,
        prescribed=([0, 0.5, -2, 0] if second else [1, 0, 0, -1]) + [0]*4 + [1, -2, 3, 1],
        initial=([0, 8, 9, 0] if second else [8, 0, 0, 9]) + [0]*8,
        rhs=([11, 4, 3, -3.5] if second else [3, 10, -14, 4]) + [15, 6, -15, -6] + [0]*4,
    )


def eliminate(matrix, rhs, fixed, given):
    # Independent dense elimination on free coordinates. Only the test forms A.
    free = [i for i, flag in enumerate(fixed) if not flag]
    x = [g if flag else 0 for flag, g in zip(fixed, given)]
    rows = [[matrix[i][j] for j in free] + [rhs[i] - dot(matrix[i], x)] for i in free]
    for k, row in enumerate(rows):
        pivot = row[k]
        assert pivot > 0
        rows[k] = [a/pivot for a in row]
        for j in range(len(rows)):
            if j != k:
                rows[j] = [a - rows[j][k]*b for a, b in zip(rows[j], rows[k])]
    for i, row in zip(free, rows):
        x[i] = row[-1]
    return x


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def check(d, data, double, read):
    n, capacity = (4, 5) if d == 2 else (3, 2)
    tol = 1e-12 if double else 1e-5
    for slot in range(len(data["active"])):
        span = slice(slot*n, (slot+1)*n)
        rhs, mask, given = (data[k][span] for k in ("rhs", "fixed", "prescribed"))
        start = slot*(capacity+1)*d*d
        source = data["values"][start:start+capacity*d*d]
        diag = [v*2 for v in (source[4:8] if d == 2 else source[:9])]
        flat = diag + source[:4] + source[:4] + diag if d == 2 else diag
        start = slot*capacity*d*d
        assert read("blocks")[start:start+capacity*d*d] == flat + [0]*d*d
        matrix = [[flat[((i//d)*(n//d) + j//d)*d*d + (i%d)*d + j%d] for j in range(n)] for i in range(n)]
        exact = eliminate(matrix, rhs, mask, given)
        for prefix in ("", "plain_") if d == 2 else ("",):
            x, r, q, ax = (read(prefix+k)[span] for k in ("x", "residual", "reaction", "ax"))
            code = read(prefix+"status")[slot]
            steps = read(prefix+"iterations")[slot]
            assert code == (1 if slot == 0 and data["limit"][slot] == 0 else 0)
            assert read(prefix+"checked")[slot] == (5 if code else 0)
            product = [dot(row, x) for row in matrix]
            defect = [b-y for b, y in zip(rhs, product)]
            free = [0 if flag else v for flag, v in zip(mask, defect)]
            force = [-v if flag else 0 for flag, v in zip(mask, defect)]
            for i, flag in enumerate(mask):
                if flag:
                    assert x[i] == given[i] and r[i] == 0
                else:
                    assert q[i] == 0
            assert math.dist(r, free) <= tol and math.dist(q, force) <= tol
            assert math.dist(product, [b-v+f for b, v, f in zip(rhs, r, q)]) <= tol
            if code:
                assert steps == 0 and not any(ax) and math.hypot(*free) > tol
                assert x == [g if flag else z for flag, g, z in zip(mask, given, data["initial"][span])]
            else:
                assert math.dist(x, exact) <= tol and math.hypot(*free) <= tol
                assert math.dist(ax, product) <= tol
                if d == 3:
                    assert steps == 1
                if slot == 2:
                    assert steps == 0
            if not prefix and slot == 0:
                print("BALANCE", "f64" if double else "f32", d, code, steps, math.hypot(*free), x, q)


def exercise(d, slots, double, submit, read):
    coords = (dict(request=[5], rows=[1, 0, 1, 0, 0, -1], cols=[0, 0, 1, 1, 0, -1]) if d == 2
              else dict(request=[2], rows=[0, 0, -1], cols=[0, 0, -1]))
    submit("build", coords)
    structure = {k: read(k) for k in SHARED}
    assert structure["built"] == [0] and structure["unique"] == [4 if d == 2 else 1, 0]

    def run(data):
        submit("solve", data)
        assert structure == {k: read(k) for k in SHARED}
        assert read("updated") == [0 if flag else 6 for flag in data["active"]]

    for second in (False, True):
        data = frame(d, second)
        run(data)
        check(d, data, double, read)

    if d == 2:
        limited = frame(d)
        limited["limit"][0] = 0
        limited["initial"][1:3] = [0.5, -0.5]
        run(limited)
        check(d, limited, double, read)
        stable = {k: read(k)[4:8] for k in ("x", "residual", "reaction", "ax")}
        bad = frame(d)
        bad["fixed"][0] = 2
        bad["active"][2] = 0
        run(bad)
        assert read("status") == [2, 0, 6] and read("checked") == [5, 0, 6]
        for key, saved in stable.items():
            assert read(key)[4:8] == saved and not any(read(key)[:4] + read(key)[8:])
    else:
        bad = frame(d)
        bad["prescribed"][0] = math.nan
        run(bad)
        assert read("status") == [2] and read("checked") == [5]
        assert not any(read("x") + read("residual") + read("reaction") + read("ax"))
    print("BLOCKED", d, read("status"), read("checked"))
    data = frame(d)
    run(data)
    check(d, data, double, read)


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


def replay(runtime, module, d, slots, double):
    args, codes = {}, {}
    fp = "f64" if double else "f32"

    def bind(key, count, axes=(), floating=False):
        dtype = fp if floating else "i32"
        codes[key] = {"i32": "i", "f32": "f", "f64": "d"}[dtype]
        args[key] = runtime.ndarray(dtype, count, element_shape=axes)
        args[key].write(array(codes[key], [42]*(count*math.prod(axes))))

    rows, count, cap = (2, 6, 5) if d == 2 else (1, 3, 2)
    for key, length in dict(source=2, unique=2, request=1, rows=count, cols=count, offsets=rows+1, columns=cap,
                            targets=count, built=1, updated=slots, limit=slots, active=slots, prior=slots).items():
        bind(key, length)
    bind("values", count*slots, (d, d), True)
    bind("blocks", cap*slots, (d, d), True)
    bind("fixed", rows*slots, (d,))
    for key in ("rhs", "initial", "prescribed"):
        bind(key, rows*slots, (d,), True)
    for prefix in ("", "plain_") if d == 2 else ("",):
        for key in ("x", "ax", "residual", "reaction"):
            bind(prefix + key, rows*slots, (d,), True)
        for key in ("status", "checked", "iterations"):
            bind(prefix + key, slots)
        bind(prefix + "work", slots*rows*(2*d + (0 if prefix else d*(d+1)//2)), floating=True)

    build = module.execution_plan(f"dirichlet{d}_build")
    solve = module.execution_plan(f"dirichlet{d}_solve")
    pattern = {k: args[k] for k in COORDINATES + SHARED}
    numeric = {k: v for k, v in args.items() if k not in COORDINATES}
    with build.prepare(module, pattern) as first, solve.prepare(module, numeric) as repeated:
        reject(solve, module, numeric, "reaction", args["prescribed"], "disjoint")
        reject(solve, module, numeric, "reaction", args["residual"], "disjoint")
        reject(solve, module, numeric, "fixed", runtime.ndarray("i32", rows*slots, element_shape=(5-d,)), "element_shape")
        reject(solve, module, numeric, "prescribed", runtime.ndarray(fp, rows*slots+1, element_shape=(d,)), "exact_shape")
        reject(solve, module, numeric, "work", runtime.ndarray(fp, slots*rows*2*d), "exact_shape")

        def submit(stage, data):
            for key, values in data.items():
                args[key].write(array(codes[key], values))
            before = {k: args[k].read() for k in data}
            with (first if stage == "build" else repeated).submit() as ticket:
                ticket.wait()
            assert before == {k: args[k].read() for k in data}

        exercise(d, slots, double, submit, lambda k: array(codes[k], args[k].read()).tolist())
        print("PLAN", runtime.arch, d, slots, "build", first.info)
        print("PLAN", runtime.arch, d, slots, "solve", repeated.info)
        assert first.info["launches"] == 1
        assert repeated.info["launches"] == (5 if d == 2 else 4)
        assert first.info["dispatch_count"] == 2
        assert repeated.info["dispatch_count"] == (5 if d == 2 else 3)


def main(arch, path, wide=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(path) as module:
            for d, slots in CASES:
                replay(runtime, module, d, slots, False)
        if wide:
            with runtime.load_module(wide) as module:
                for d, slots in CASES:
                    replay(runtime, module, d, slots, True)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
