"""Validate BSR plans with only the matching Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHARED = ("source", "unique", "offsets", "columns", "targets", "built")
COORDINATES = ("request", "rows", "cols")


def frame(d, second=False):
    if d == 2:
        left = right = [4, -2, -2, 10] if second else [4, 2, 2, 2]
        cross = [-v/2 for v in left]
        rhs = [3, 12, -3, -12] if second else [12, 9, -12, -9]
        solution = [1, 1, -1, -1] if second else [1, 2, -1, -2]
    else:
        left = [5, 1, 0, 1, 4, 1, 0, 1, 3]
        right = [4, -1, 1, -1, 5, 0, 1, 0, 6]
        cross = [-1, 0, 0, 0, -0.5, 0.25, 0, 0, -1]
        rhs = [4, -6.5, -2.5, -4, 7, 10]
        solution = [1, -2, 0.5, -1, 1, 2]
    lower = [cross[j*d+i] for i in range(d) for j in range(d)]
    half = [v/2 for v in left]
    values = lower + half + right + cross + half + [math.nan]*(d*d)
    data = dict(values=values, rhs=rhs, limit=[1 if d == 2 else 16])
    if d == 3:
        data["initial"] = [0.25, 0, 0, 0, -0.5, 0]
    return data, [left, cross, lower, right], solution


def check_solution(d, second, double, read):
    data, blocks, expected = frame(d, second)
    rhs = data["rhs"]
    tol = 1e-12 if double else 1e-5
    assert read("blocks") == sum(blocks, []) + [0]*(d*d)
    assert read("updated") == read("status") == read("checked") == [0]
    for prefix in ("", "plain_") if d == 2 else ("",):
        x = read(prefix + "x")
        # Recompute with the reference coefficients, independent of the device SpMV.
        ax = [math.fsum(blocks[2*r+c][i*d+j]*x[c*d+j] for c in range(2) for j in range(d))
              for r in range(2) for i in range(d)]
        residual = [b-a for b, a in zip(rhs, ax)]
        size = math.dist(rhs, ax)
        assert math.dist(read(prefix + "residual"), residual) <= tol
        steps = read(prefix + "iterations")[0]
        if prefix:
            assert read("plain_status") == [1] and read("plain_checked") == [5]
            assert not any(read("plain_ax")) and steps == 1
            assert math.isclose(size, 6.382528 if second else 1.631785, abs_tol=1e-5)
        else:
            assert (steps == 1 if d == 2 else 1 < steps <= 16)
            assert math.dist(x, expected) <= tol and size <= tol
            assert math.dist(read("ax"), rhs) <= tol
        print("RESIDUAL", "f64" if double else "f32", d, second, prefix or "pcg", steps, size)


def exercise(d, double, submit, read):
    submit("build", dict(request=[5], rows=[1, 0, 1, 0, 0, -1], cols=[0, 0, 1, 1, 0, -1]))
    structure = {k: read(k) for k in SHARED}
    assert structure == dict(source=[5, 0], unique=[4, 0], offsets=[0, 2, 4], columns=[0, 1, 0, 1, -1],
                             targets=[2, 0, 3, 1, 0, -1], built=[0])

    def run(data):
        submit("solve", data)
        assert structure == {k: read(k) for k in SHARED}

    for second in (False, True) if d == 2 else (False,):
        run(frame(d, second)[0])
        check_solution(d, second, double, read)

    bad = frame(d)[0]
    if d == 2:
        bad["values"][0] = math.nan
    else:
        # The exact zero seed must not hide a bad diagonal.
        bad.update(initial=[0]*6, rhs=[0]*6)
        bad["values"][2*d*d] = -1
    run(bad)
    assert read("updated") == [3 if d == 2 else 0]
    assert read("status") == [5 if d == 2 else 2] and read("checked") == [5]
    assert read("iterations") == [0] and not any(read("x") + read("residual") + read("ax"))
    print("BLOCKED", d, read("updated"), read("status"), read("checked"))
    run(frame(d)[0])
    check_solution(d, False, double, read)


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


def replay(runtime, module, d, double):
    args, codes = {}, {}
    fp = "f64" if double else "f32"

    def bind(key, count, axes=(), floating=False):
        dtype = fp if floating else "i32"
        codes[key] = {"i32": "i", "f32": "f", "f64": "d"}[dtype]
        args[key] = runtime.ndarray(dtype, count, element_shape=axes)
        args[key].write(array(codes[key], [42]*(count*math.prod(axes))))

    for key, count in dict(source=2, unique=2, request=1, rows=6, cols=6, offsets=3, columns=5,
                           targets=6, built=1, updated=1, limit=1).items():
        bind(key, count)
    bind("values", 6, (d, d), True)
    bind("blocks", 5, (d, d), True)
    bind("rhs", 2, (d,), True)
    if d == 3:
        bind("initial", 2, (d,), True)
    for prefix in ("", "plain_") if d == 2 else ("",):
        for key in ("x", "ax", "residual"):
            bind(prefix + key, 2, (d,), True)
        for key in ("status", "checked", "iterations"):
            bind(prefix + key, 1)
        bind(prefix + "work", 4*d + (0 if prefix else d*(d+1)), floating=True)

    build = module.execution_plan(f"bsr{d}_build")
    solve = module.execution_plan(f"bsr{d}_solve")
    pattern = {k: args[k] for k in COORDINATES + SHARED}
    numeric = {k: v for k, v in args.items() if k not in COORDINATES}
    with build.prepare(module, pattern) as first, solve.prepare(module, numeric) as repeated:
        reject(solve, module, numeric, "x", args["rhs"], "disjoint")
        reject(solve, module, numeric, "rhs", runtime.ndarray(fp, 2, element_shape=(5-d,)), "element_shape")
        reject(solve, module, numeric, "work", runtime.ndarray(fp, 4*d), "exact_shape")
        reject(solve, module, numeric, "blocks", runtime.ndarray(fp, 4, element_shape=(d, d)), "exact_shape")

        def submit(stage, data):
            for key, values in data.items():
                args[key].write(array(codes[key], values))
            before = {k: args[k].read() for k in data}
            with (first if stage == "build" else repeated).submit() as ticket:
                ticket.wait()
            assert before == {k: args[k].read() for k in data}

        exercise(d, double, submit, lambda k: array(codes[k], args[k].read()).tolist())
        print("PLAN", runtime.arch, d, "build", first.info)
        print("PLAN", runtime.arch, d, "solve", repeated.info)
        assert first.info["launches"] == 1 and repeated.info["launches"] == (4 if d == 2 else 3)


def main(arch, path, wide=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(path) as module:
            for d in (2, 3):
                replay(runtime, module, d, False)
        if wide:
            with runtime.load_module(wide) as module:
                for d in (2, 3):
                    replay(runtime, module, d, True)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
