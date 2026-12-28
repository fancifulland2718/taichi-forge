"""Compare assembled systems against dense elimination using only the Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


CASES = ((2, 2, 3, 8), (3, 4, 6, 24))
SHARED = ("nodes", "offsets", "columns", "targets", "built", "source", "unique")


def frame(d, m, rows, second):
    data = dict(active=[1, 1], prior=[0, 0], limit=[48, 48])
    for k in ("local_blocks", "local_loads", "diagonal", "loads", "fixed", "prescribed"):
        data[k] = []
    for t in (int(second), 1-int(second)):
        if d == 2:
            diag = [1, 0, 0, 1]
            data["loads"] += [x+t for x in (8, 0, -7, 1, 10, -6)]
            blocks = [4, 0, 0, 5, 1, 2, -1, 0, 5, 1, 1, 6, 3, 0, 0, 4, 0, -1, 2, 0, 5, 0, 0, 4]
            data["local_blocks"] += [v*(1+t) for v in blocks]
            data["local_loads"] += [v*(1+t) for v in (1, 2, 3, -1, -2, 4, 1, 3)]
        else:
            unit = [1, 0, 0, 0, 1, 0, 0, 0, 1]
            diag = [v*(16+t) for v in unit]
            data["loads"] += [i % 7 - 3 - t for i in range(rows*d)]
            for e in range(2):
                cross = [-1, 0, 0, -2, -1, 0, 0, 0, 1] if e and t else [1, 2, 0, 0, 1, 0, 0, 0, -1]
                for i in range(m):
                    data["local_blocks"] += [v*6 for v in unit] + cross*(m-1-i)
                data["local_loads"] += [i % 5 - 2 + e + t for i in range(m*d)]
        data["local_blocks"] += [math.nan]*(m*(m+1)//2*d*d)
        data["local_loads"] += [math.nan]*(m*d)
        data["diagonal"] += diag*rows
        given = [0]*(rows*d)
        given[t], given[-1-t] = 1+t, -1-t
        data["fixed"] += [int(v != 0) for v in given]
        data["prescribed"] += given
    return data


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


def reference(d, m, rows, nodes, data, slot):
    n = rows*d
    a = [[0]*n for _ in range(n)]
    b = data["loads"][slot*n:(slot+1)*n]
    for i in range(n):
        start = (slot*n+i)*d
        j = i // d * d
        a[i][j:j+d] = data["diagonal"][start:start+d]
    for e in range(2):
        cell = nodes[e*m:(e+1)*m]
        dof = [r*d+u for r in cell for u in range(d)]
        offset = (3*slot+e)*m*d
        for i, r in enumerate(dof):
            b[r] += data["local_loads"][offset+i]
            for j, c in enumerate(dof):
                u, v = i % d, j % d
                p, q = i//d, j//d
                if p > q:
                    p, q, u, v = q, p, v, u
                # Count preceding upper block rows by subtracting a triangle.
                upper = m*(m+1)//2
                block = (3*slot+e+1)*upper - (m-p)*(m-p+1)//2 + q-p
                a[r][c] += data["local_blocks"][block*d*d+u*d+v]
    return a, b


def exercise(d, m, rows, cap, double, submit, read):
    nodes = ([2, 0, 0, 1] if d == 2 else [3, 0, 2, 1, 4, 2, 0, 3]) + [-1]*m
    submit("build", dict(request=[2], nodes=nodes))
    pattern = {k: read(k) for k in SHARED}
    pairs = [(i, i) for i in range(rows)]
    for e in range(2):
        cell = nodes[e*m:(e+1)*m]
        pairs += [(i, j) for i in cell for j in cell]
    keys = sorted(set(pairs))
    used = len(keys)
    assert pattern["built"] == [0] and pattern["unique"] == [used, 0]
    assert pattern["columns"] == [j for _, j in keys] + [-1]*(cap-used)
    assert pattern["offsets"] == [sum(i < r for i, _ in keys) for r in range(rows+1)]
    assert pattern["targets"] == [keys.index(p) for p in pairs] + [-1]*(m*m)

    n = rows*d
    tol = 1e-12 if double else 1e-5

    def run(data, broken=False):
        submit("solve", data)
        assert pattern == {k: read(k) for k in SHARED}
        assert read("assembled") == ([3, 0] if broken else [0, 0])
        assert read("status") == read("checked") == ([5, 0] if broken else [0, 0])
        for slot in range(2):
            sl = slice(slot*n, (slot+1)*n)
            b, x, r, q, ax = (read(k)[sl] for k in ("rhs", "x", "residual", "reaction", "ax"))
            blocks = read("blocks")[slot*cap*d*d:(slot+1)*cap*d*d]
            if broken and slot == 0:
                assert not any(blocks+b+x+r+q+ax)
                continue
            matrix, load = reference(d, m, rows, nodes, data, slot)
            flat = [matrix[i*d+u][j*d+v] for i, j in keys for u in range(d) for v in range(d)]
            assert blocks == flat + [0]*((cap-used)*d*d)
            assert b == load
            mask, given = data["fixed"][sl], data["prescribed"][sl]
            exact = eliminate(matrix, b, mask, given)
            product = [dot(row, x) for row in matrix]
            defect = [v-y for v, y in zip(b, product)]
            assert math.dist(x, exact) <= tol and math.dist(ax, product) <= tol
            assert all((x[i] == given[i] and r[i] == 0) if flag else q[i] == 0 for i, flag in enumerate(mask))
            free = [v if not flag else 0 for flag, v in zip(mask, defect)]
            force = [-v if flag else 0 for flag, v in zip(mask, defect)]
            gap = math.dist(product, [v-y+f for v, y, f in zip(b, r, q)])
            assert math.dist(r, free) <= tol and math.dist(q, force) <= tol
            assert gap <= tol and math.hypot(*free) <= tol
            if d == 2 and mask[0]:
                assert b == [9, 3, -6, 4, 11, -4] and math.dist(q, [2, 0, 0, 0, 0, -3]) <= tol
            print("BALANCE", "f64" if double else "f32", d, used, slot, math.hypot(*free), gap, read("iterations")[slot])

    run(frame(d, m, rows, False))
    run(frame(d, m, rows, True))
    bad = frame(d, m, rows, False)
    bad["local_loads"][m*d-1] = math.inf
    run(bad, True)
    print("BLOCKED", d, read("assembled"), read("status"), read("checked"))
    run(frame(d, m, rows, False))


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


def replay(runtime, module, d, m, rows, cap, double):
    args, codes = {}, {}
    fp = "f64" if double else "f32"

    def bind(key, count, axes=(), floating=False):
        dtype = fp if floating else "i32"
        codes[key] = {"i32": "i", "f32": "f", "f64": "d"}[dtype]
        args[key] = runtime.ndarray(dtype, count, element_shape=axes)
        args[key].write(array(codes[key], [42]*(count*math.prod(axes))))

    slots = 2
    for key, length in dict(source=2, unique=2, request=1, offsets=rows+1, columns=cap, targets=rows+3*m*m,
                            built=1, assembled=slots, limit=slots, active=slots, prior=slots,
                            status=slots, iterations=slots, checked=slots).items():
        bind(key, length)
    bind("nodes", 3, (m,))
    bind("local_blocks", 3*m*(m+1), (d, d), True)
    bind("diagonal", slots*rows, (d, d), True)
    bind("blocks", cap*slots, (d, d), True)
    bind("local_loads", slots*3*m, (d,), True)
    bind("fixed", rows*slots, (d,))
    for key in ("loads", "rhs", "prescribed", "x", "ax", "residual", "reaction"):
        bind(key, rows*slots, (d,), True)
    bind("work", slots*rows*(2*d+d*(d+1)//2), floating=True)

    build = module.execution_plan(f"elements{d}_build")
    solve = module.execution_plan(f"elements{d}_solve")
    pattern = {k: args[k] for k in ("request", *SHARED)}
    numeric = {k: v for k, v in args.items() if k != "request"}
    with build.prepare(module, pattern) as first, solve.prepare(module, numeric) as repeated:
        reject(solve, module, numeric, "rhs", args["loads"], "disjoint")
        reject(solve, module, numeric, "nodes", runtime.ndarray("i32", 3, element_shape=(6-m,)), "element_shape")
        reject(solve, module, numeric, "local_blocks", runtime.ndarray(fp, 3*m*(m+1)-1, element_shape=(d, d)), "exact_shape")
        reject(solve, module, numeric, "targets", runtime.ndarray("i32", rows+3*m*m-1), "exact_shape")

        def submit(stage, data):
            for key, values in data.items():
                args[key].write(array(codes[key], values))
            before = {k: args[k].read() for k in data}
            with (first if stage == "build" else repeated).submit() as ticket:
                ticket.wait()
            assert before == {k: args[k].read() for k in data}

        exercise(d, m, rows, cap, double, submit, lambda k: array(codes[k], args[k].read()).tolist())
        print("PLAN", runtime.arch, d, slots, "build", first.info)
        print("PLAN", runtime.arch, d, slots, "solve", repeated.info)
        assert first.info["launches"] == 1
        assert repeated.info["launches"] == 4
        assert first.info["dispatch_count"] == 2
        assert repeated.info["dispatch_count"] == 3


def main(arch, path, wide=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(path) as module:
            for d, m, rows, cap in CASES:
                replay(runtime, module, d, m, rows, cap, False)
        if wide:
            with runtime.load_module(wide) as module:
                for d, m, rows, cap in CASES:
                    replay(runtime, module, d, m, rows, cap, True)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
