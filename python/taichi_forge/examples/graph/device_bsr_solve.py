"""Build one coordinate pattern, refresh BSR coefficients and solve without expanding CSR."""

import argparse
from contextlib import ExitStack

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_assembly import publish
from taichi_forge.examples.graph.device_coo_pattern import ports


def buffers(d, dtype=ti.f32):
    source, unique = ti.DeviceExtent(6), ti.DeviceExtent(5)
    a = dict(source=source.state, unique=unique.state)
    for key, count in dict(request=1, rows=6, cols=6, offsets=3, columns=5,
                           targets=6, built=1, updated=1, limit=1).items():
        a[key] = ti.ndarray(ti.i32, count)
    a["values"] = ti.Matrix.ndarray(d, d, dtype, 6)
    a["blocks"] = ti.Matrix.ndarray(d, d, dtype, 5)
    a["rhs"] = ti.Vector.ndarray(d, dtype, 2)
    if d == 3:
        a["initial"] = ti.Vector.ndarray(d, dtype, 2)
    for prefix in ("", "plain_") if d == 2 else ("",):
        for key in ("x", "residual", "ax"):
            a[prefix + key] = ti.Vector.ndarray(d, dtype, 2)
        for key in ("status", "iterations", "checked"):
            a[prefix + key] = ti.ndarray(ti.i32, 1)
        a[prefix + "work"] = ti.ndarray(dtype, 4*d + (0 if prefix else d*(d+1)))
    return a, (source, unique)


def record(a, extents, stage, builder=None):
    source, unique = extents
    ops = ti.linalg if builder is None else builder
    pattern = a["offsets"], a["columns"], a["targets"], a["built"]
    if stage == "build":
        if builder is None:
            publish(a["request"], a["source"])
        else:
            builder.dispatch(publish, a["request"], a["source"])
        ops.device_coo_pattern(a["rows"], a["cols"], *pattern, extent=source, output_extent=unique, ncols=2)
        return

    ops.device_coo_update(
        a["values"], *pattern, a["blocks"], a["updated"], extent=source, pattern_extent=unique, ncols=2,
    )
    matrix = a["offsets"], a["columns"], a["blocks"]
    for prefix in ("", "plain_") if "plain_x" in a else ("",):
        x, status = a[prefix + "x"], a[prefix + "status"]
        ops.device_bsr_solve(
            *matrix, a["rhs"], x, a[prefix + "residual"], a[prefix + "work"], a["limit"],
            status, a[prefix + "iterations"], extent=unique, initial=a.get("initial"),
            upstream_status=a["updated"], preconditioner=None if prefix else "block_jacobi",
            atol=1e-5 if a["rhs"].dtype == ti.f32 else 1e-12,
        )
        ops.device_bsr_matvec(*matrix, x, a[prefix + "ax"], a[prefix + "checked"],
                              extent=unique, upstream_status=status)


def compile_plan(a, extents, stage, stack, module=None):
    builder = ti.graph.GraphBuilder()
    record(a, extents, stage, builder)
    graph = builder.compile()
    stack.callback(graph.close)
    if module is not None:
        name = f"bsr{a['blocks'].n}_{stage}"
        module.add_execution_plan(name, graph, source_bindings=ports(a, stage))
    return graph, graph.bind({})


def coordinates(a):
    a["request"].fill(5)
    a["rows"].from_numpy(np.array([1, 0, 1, 0, 0, -1], np.int32))
    a["cols"].from_numpy(np.array([0, 0, 1, 1, 0, -1], np.int32))


def coefficients(a, second=False):
    d = a["blocks"].n
    fp = np.float32 if a["blocks"].dtype == ti.f32 else np.float64
    if d == 2:
        left = right = np.array([[4, -2], [-2, 10]] if second else [[4, 2], [2, 2]], fp)
        cross = -left/2
        rhs = np.array([[3, 12], [-3, -12]] if second else [[12, 9], [-12, -9]], fp)
        a["limit"].fill(1)
    else:
        left = np.array([[5, 1, 0], [1, 4, 1], [0, 1, 3]], fp)
        right = np.array([[4, -1, 1], [-1, 5, 0], [1, 0, 6]], fp)
        cross = np.array([[-1, 0, 0], [0, -0.5, 0.25], [0, 0, -1]], fp)
        u, v = np.array([[1, -2, 0.5], [-1, 1, 2]], fp)
        rhs = np.stack([left @ u + cross @ v, cross.T @ u + right @ v])
        a["initial"].from_numpy(np.array([[0.25, 0, 0], [0, -0.5, 0]], fp))
        a["limit"].fill(16)
    tail = np.full((d, d), np.nan, fp)
    a["values"].from_numpy(np.stack([cross.T, left/2, right, cross, left/2, tail]))
    a["rhs"].from_numpy(rhs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, fast_math=False)
    module = ti.aot.Module() if args.archive else None
    for d in (2, 3):
        a, extents = buffers(d)
        with ExitStack() as stack:
            build, topology = compile_plan(a, extents, "build", stack, module)
            solve, numbers = compile_plan(a, extents, "solve", stack, module)
            coordinates(a)
            build.submit(topology).wait()
            for second in (False, True) if d == 2 else (False,):
                coefficients(a, second)
                solve.submit(numbers).wait()
                for prefix in ("", "plain_") if d == 2 else ("",):
                    print(d, second, prefix or "pcg", "status", a[prefix + "status"][0],
                          "steps", a[prefix + "iterations"][0], "residual", np.linalg.norm(a[prefix + "residual"].to_numpy()),
                          "x", a[prefix + "x"].to_numpy().ravel().tolist())
    if module is not None:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
