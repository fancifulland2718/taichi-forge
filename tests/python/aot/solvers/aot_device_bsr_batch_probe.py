"""Check shared BSR plans using only the matching Runtime and Python standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHARED = ("source", "unique", "offsets", "columns", "targets", "built")
COORDINATES = ("request", "rows", "cols")
CASES = ((2, 3), (2, 5), (3, 3))


def reference(d, slot, second):
    variant = (slot + int(second)) % 3
    if d == 2:
        left = right = [4, -2, -2, 10] if variant else [4, 2, 2, 2]
        cross = [0]*4 if variant == 2 else [-v/2 for v in left]
        rhs = [15, 6, -15, -6]
        solution = ([3, -1, -3, 1], [3, 1, -3, -1], [4.5, 1.5, -4.5, -1.5])[variant]
    else:
        scale = 2**variant
        sign = (-1)**slot
        left = [scale*v for v in [5, 1, 0, 1, 4, 1, 0, 1, 3]]
        right = [scale*v for v in [4, -1, 1, -1, 5, 0, 1, 0, 6]]
        cross = [scale*v for v in [-1, 0, 0, 0, -0.5, 0.25, 0, 0, -1]]
        rhs = [sign*scale*v for v in [4, -6.5, -2.5, -4, 7, 10]]
        solution = [sign*v for v in [1, -2, 0.5, -1, 1, 2]]
    lower = [cross[j*d+i] for i in range(d) for j in range(d)]
    half = [v/2 for v in left]
    values = lower + half + right + cross + half + [math.nan]*(d*d)
    return values, rhs, [left, cross, lower, right], solution


def frame(d, slots, second=False):
    data = dict(values=[], rhs=[], active=[1]*slots, prior=[0]*slots, limit=[1 if d == 2 else 16]*slots)
    for slot in range(slots):
        values, rhs, _, _ = reference(d, slot, second)
        data["values"].extend(values)
        data["rhs"].extend(rhs)
    if d == 3:
        data["initial"] = [0.25, 0, 0, 0, -0.5, 0]*slots
    return data


def check_solution(d, slots, second, double, read):
    tol = 1e-12 if double else 1e-5
    assert read("updated") == read("status") == read("checked") == [0]*slots
    sizes = []
    for slot in range(slots):
        _, rhs, blocks, expected = reference(d, slot, second)
        start = slot*5*d*d
        assert read("blocks")[start:start+5*d*d] == sum(blocks, []) + [0]*(d*d)
        bounds = slice(slot*2*d, (slot+1)*2*d)
        for prefix in ("", "plain_") if d == 2 else ("",):
            x = read(prefix + "x")[bounds]
            ax = [math.fsum(blocks[2*r+c][i*d+j]*x[c*d+j] for c in range(2) for j in range(d))
                  for r in range(2) for i in range(d)]
            residual = [b-y for b, y in zip(rhs, ax)]
            size = math.dist(rhs, ax)
            assert math.dist(read(prefix + "residual")[bounds], residual) <= tol
            steps = read(prefix + "iterations")[slot]
            if prefix:
                assert read("plain_status")[slot] == 1 and read("plain_checked")[slot] == 5
                assert steps == 1 and size > tol and not any(read("plain_ax")[bounds])
                ab = [math.fsum(blocks[2*r+c][i*d+j]*rhs[c*d+j] for c in range(2) for j in range(d))
                      for r in range(2) for i in range(d)]
                alpha = sum(v*v for v in rhs) / sum(v*y for v, y in zip(rhs, ab))
                assert math.dist(x, [alpha*v for v in rhs]) <= tol
            else:
                assert (steps == 1 if d == 2 else 1 < steps <= 16)
                assert math.dist(x, expected) <= tol and size <= tol, (slot, x, size)
                assert math.dist(read("ax")[bounds], ax) <= tol
                sizes.append(size)
    print("RESIDUAL", "f64" if double else "f32", d, slots, second, read("iterations"), sizes)


def exercise(d, slots, double, submit, read):
    coords = dict(request=[5], rows=[1, 0, 1, 0, 0, -1], cols=[0, 0, 1, 1, 0, -1])
    submit("build", coords)
    structure = dict(source=[5, 0], unique=[4, 0], offsets=[0, 2, 4], columns=[0, 1, 0, 1, -1],
                     targets=[2, 0, 3, 1, 0, -1], built=[0])

    def run(data):
        submit("solve", data)
        assert {k: read(k) for k in SHARED} == structure

    for second in (False, True):
        run(frame(d, slots, second))
        check_solution(d, slots, second, double, read)

    if (d, slots) == (2, 5):
        good = {k: read(k)[:4] for k in ("x", "residual", "ax")}
        mix = frame(d, slots, True)
        mix["limit"][1] = 0
        mix["values"][2*6*4] = math.nan
        mix["active"][3] = 0
        mix["prior"][3] = 9
        mix["values"][4*6*4+8] = -1
        run(mix)
        assert read("updated") == [0, 0, 3, 6, 0]
        assert read("status") == [0, 1, 5, 6, 2]
        assert read("iterations") == [1, 0, 0, 0, 0]
        assert read("checked") == [0, 5, 5, 6, 5]
        assert all(read(k)[:4] == v for k, v in good.items())
        assert read("residual")[4:8] == mix["rhs"][4:8]
        assert not any(read("x")[4:] + read("residual")[8:] + read("ax")[4:])
        assert not any(read("blocks")[40:80])
        print("MIXED", read("updated"), read("status"), read("checked"))
        submit("solve", dict(frame(d, slots), offsets=[0, 2**31-1, 4]))
        assert read("updated") == [2]*slots and read("status") == read("checked") == [5]*slots
        assert not any(read("blocks") + read("x") + read("residual") + read("ax"))
        submit("build", coords)
        run(frame(d, slots))
        check_solution(d, slots, False, double, read)
        print("REBUILT", read("status"))
    if d == 3:
        data = frame(d, slots)
        data["prior"][1] = 1
        data["initial"][-6:] = [0]*6
        data["rhs"][-6:] = [0]*6
        data["values"][-4*d*d] = -1
        run(data)
        assert read("status") == [0, 5, 2] and read("checked") == [0, 5, 5]
        assert not any(read("x")[6:] + read("residual")[6:] + read("ax")[6:])
        run(frame(d, slots))
        check_solution(d, slots, False, double, read)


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

    for key, count in dict(source=2, unique=2, request=1, rows=6, cols=6, offsets=3, columns=5,
                           targets=6, built=1, updated=slots, limit=slots, active=slots, prior=slots).items():
        bind(key, count)
    bind("values", 6*slots, (d, d), True)
    bind("blocks", 5*slots, (d, d), True)
    bind("rhs", 2*slots, (d,), True)
    if d == 3:
        bind("initial", 2*slots, (d,), True)
    for prefix in ("", "plain_") if d == 2 else ("",):
        for key in ("x", "ax", "residual"):
            bind(prefix + key, 2*slots, (d,), True)
        for key in ("status", "checked", "iterations"):
            bind(prefix + key, slots)
        bind(prefix + "work", slots*(4*d + (0 if prefix else d*(d+1))), floating=True)

    build = module.execution_plan(f"batch{d}_{slots}_build")
    solve = module.execution_plan(f"batch{d}_{slots}_solve")
    pattern = {k: args[k] for k in COORDINATES + SHARED}
    numeric = {k: v for k, v in args.items() if k not in COORDINATES}
    with build.prepare(module, pattern) as first, solve.prepare(module, numeric) as repeated:
        reject(solve, module, numeric, "x", args["rhs"], "disjoint")
        reject(solve, module, numeric, "rhs", runtime.ndarray(fp, 2*slots, element_shape=(5-d,)), "element_shape")
        reject(solve, module, numeric, "work", runtime.ndarray(fp, slots*4*d), "exact_shape")
        reject(solve, module, numeric, "blocks", runtime.ndarray(fp, 4*slots, element_shape=(d, d)), "exact_shape")
        reject(solve, module, numeric, "active", runtime.ndarray("i32", slots-1), "exact_shape")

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
        assert first.info["launches"] == (2 if slots == 5 else 1)
        assert repeated.info["launches"] == (5 if slots == 5 else 4 if d == 3 else 2)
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
