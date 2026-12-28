"""Standalone block assembly, expansion and CG checks using only the Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


FRAMES = ("base", "bad_coordinate", "full", "changed", "empty", "overflow", "arithmetic", "base")
SOLVE = ("base", "bad_coordinate", "base")
RHS = [0, -10, 1, 9]
MATRIX = [3, 1, -2, -1, 1, 4, -1, -3, -2, -1, 3, 1, -1, -3, 1, 4]
X = [1, 2, -1, 0, -1, 3, 2, 1, 1]
INPUTS = ("request", "rows", "cols", "values")
A = [1, 0, 2, 0, -2, 1]
B = [2, 0, -1, 0, 3, 1]
C = [-1, 1, 0, 2, 0, -1]


def inputs(frame, solve):
    if solve:
        eye, k = [1, 0, 0, 1], [2, 1, 1, 3]
        data = dict(request=[6], rows=[0, 1, 0, 0, 1, 1], cols=[0, 1, 0, 1, 0, 1],
                    values=eye*2 + k + [-v for v in k]*2 + k, rhs=RHS, limit=[12])
    else:
        data = dict(request=[5], rows=[2, 0, 2, 0, 0, 1], cols=[1, 0, 2, 1, 1, -1], x=X, flat_x=X,
                    values=A + B + C + [1, 2, 0, -1, 0, 1, 0, -1, 1, 2, 1, 0] + [math.nan]*6)
    if frame == "bad_coordinate":
        data["cols"][5] = -1
        data["request"] = [6]
    elif frame == "full":
        data["request"] = [6]
        data["cols"][5] = 0
        data["values"][30:] = [0]*6
    elif frame == "changed":
        data["request"] = [2]
        data["rows"][:2] = [0, 2]
        data["cols"][:2] = [0, 1]
        data["values"][0] = 4
    elif frame == "empty":
        data["request"] = [0]
    elif frame == "overflow":
        data["request"] = [7]
    elif frame == "arithmetic":
        data["values"][18] = data["values"][24] = 3e38
    else:
        assert frame == "base"
    return data


def check_solve(d, error, double):
    assert d["solved"] == [5 if error else 0]
    if error:
        assert not any(d["solution"] + d["residual"] + d["ax"])
        return
    assert d["ptr"] == [0, 4, 8, 12, 16] and d["indices"] == list(range(4))*4
    assert d["entries"] == MATRIX and 0 < d["iterations"][0] <= 12
    x = d["solution"]
    tol = 1e-12 if double else 1e-5
    assert math.dist(x, [1, -2, 0, 1]) <= tol
    ax = [sum(MATRIX[4*i+j]*x[j] for j in range(4)) for i in range(4)]
    residual = math.dist(ax, RHS)
    assert residual <= tol and math.dist(d["ax"], RHS) <= tol
    assert math.dist(d["residual"], [0]*4) <= tol
    print("CG", "f64" if double else "f32", x, "true_residual", residual, "steps", d["iterations"][0])


def check_frame(frame, d, *, double=False):
    solve = "rhs" in d
    error = {"bad_coordinate": 2, "full": 1, "overflow": 4, "arithmetic": 3}.get(frame, 0)
    n = 2 if solve else 3
    count = d["request"][0]
    assert d["source"] == [min(count, 6), int(count > 6)]
    assert d["assembly"] == [error]
    blocks = 0 if error or frame == "empty" else 2 if frame == "changed" else 4
    used = 2*n*blocks
    expansion = 5 if error else int(used > len(d["entries"]))
    assert d["unique"] == [blocks, int(bool(error))]
    assert d["scalar"] == ([0, 1] if expansion else [used, 0])
    assert d["expansion"] == [expansion] and d["checked"] == [5 if expansion else 0]
    assert d["columns"][blocks:] == [-1]*(4-blocks)
    assert not any(d["blocks"][used:])
    assert d["indices"][used:] == [-1]*max(0, len(d["indices"])-used)
    assert not any(d["entries"][used:])
    if not blocks:
        assert not any(d["offsets"])
    if not blocks or expansion:
        assert not any(d["ptr"] + d["entries"]) and d["indices"] == [-1]*len(d["indices"])
    if solve:
        check_solve(d, expansion, double)
        return
    assert d["forward"] == d["normal"] == [5 if error else 0]
    if frame == "base":
        assert d["offsets"] == [0, 2, 2, 4] and d["columns"] == [0, 1, 1, 2]
        assert d["blocks"] == B + [1]*6 + A + C
        if not expansion:
            assert d["ptr"] == [0, 6, 12, 12, 12, 18, 24]
            assert d["indices"] == list(range(6))*2 + list(range(3, 9))*2
            assert d["entries"] == B[:3] + [1]*3 + B[3:] + [1]*3 + A[:3] + C[:3] + A[3:] + C[3:]
        y, z = [5, 7, 0, 0, 5, 8], [10, 21, 2, 17, -4, 30, 11, 5, -8]
    elif frame == "changed":
        assert d["offsets"] == [0, 1, 1, 2] and d["columns"][:2] == [0, 1]
        assert d["ptr"] == [0, 3, 6, 6, 6, 9, 12]
        y, z = [2, -5, 0, 0, -3, 0], [8, 10, -1, -6, 0, 3, 0, 0, 0]
    else:
        y, z = [0]*6, [0]*9
    assert d["y"] == y and d["z"] == z
    assert d["flat_y"] == ([0]*6 if expansion else y)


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


def replay(runtime, module, name, *, double=False, short=False):
    solve = name == "solve"
    n = 2 if solve else 3
    capacity = 18 if short else 8*n
    plan = module.execution_plan(name)
    args, codes = {}, {}

    def bind(key, size, axes=(), floating=False):
        code, dtype = (("d", "f64") if double else ("f", "f32")) if floating else ("i", "i32")
        codes[key] = code
        args[key] = runtime.ndarray(dtype, size, element_shape=axes)
        args[key].write(array(code, [42]*(size*math.prod(axes))))

    for key, size in dict(request=1, rows=6, cols=6, source=2, unique=2, scalar=2, offsets=n+1, columns=4,
                          ptr=2*n+1, indices=capacity, assembly=1, expansion=1, checked=1).items():
        bind(key, size)
    bind("values", 6, (2, n), True)
    bind("blocks", 4, (2, n), True)
    bind("entries", capacity, floating=True)
    if solve:
        for key in ("limit", "iterations", "solved"):
            bind(key, 1)
        for key in ("rhs", "solution", "residual", "ax", "work"):
            bind(key, 16 if key == "work" else 4, floating=True)
    else:
        for key in ("forward", "normal"):
            bind(key, 1)
        for key in ("x", "y", "z"):
            bind(key, 3, (2 if key == "y" else 3,), True)
        bind("flat_x", 9, floating=True)
        bind("flat_y", 6, floating=True)
    with plan.prepare(module, args) as call:
        if not solve and not short:
            reject(plan, module, args, "blocks", runtime.ndarray("f32", 4, element_shape=(3, 2)), "element_shape")
            reject(plan, module, args, "indices", runtime.ndarray("i32", 23), "exact_shape")
            reject(plan, module, args, "scalar", args["unique"], "disjoint")
        frames = SOLVE if solve else ("base", "changed", "base") if short else FRAMES
        for frame in frames:
            data = inputs(frame, solve)
            for key, values in data.items():
                args[key].write(array(codes[key], values))
            before = [args[k].read() for k in data]
            with call.submit() as ticket:
                ticket.wait()
            assert before == [args[k].read() for k in data]
            d = {k: array(codes[k], a.read()).tolist() for k, a in args.items()}
            check_frame(frame, d, double=double)
            print("FRAME", name, frame, d["assembly"], d["expansion"], d["checked"], d["unique"], d["scalar"])
        print("PLAN", runtime.arch, name, call.info)


def main(arch, path, short=None, wide=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(path) as module:
            replay(runtime, module, "products")
            replay(runtime, module, "solve")
        if short:
            with runtime.load_module(short) as module:
                replay(runtime, module, "products", short=True)
        if wide:
            with runtime.load_module(wide) as module:
                replay(runtime, module, "solve", double=True)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
