"""Build a device pattern once, then refill and consume it without coordinates."""

import argparse
from contextlib import ExitStack

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_assembly import publish
from taichi_forge.examples.graph.device_bsr_matvec import BLOCKS
from taichi_forge.lang.matrix import MatrixNdarray


SHARED = ("source", "unique", "offsets", "columns", "targets", "built")
COORDINATES = ("request", "rows", "cols")
CASES = ("block", "scalar", "solve")


def buffers(case, dtype=ti.f32):
    n = 2 if case == "solve" else 3
    source, unique = ti.DeviceExtent(6), ti.DeviceExtent(4)
    a = dict(source=source.state, unique=unique.state)
    for key, count in dict(request=1, rows=6, cols=6, offsets=n+1, columns=4,
                           targets=6, built=1, updated=1, checked=1).items():
        a[key] = ti.ndarray(ti.i32, count)
    for key, count in (("values", 6), ("compressed", 4)):
        a[key] = ti.ndarray(dtype, count) if case == "scalar" else ti.Matrix.ndarray(2, n, dtype, count)
    if case == "block":
        a.update(x=ti.Vector.ndarray(3, dtype, 3), y=ti.Vector.ndarray(2, dtype, 3))
    elif case == "scalar":
        a.update(x=ti.ndarray(dtype, 3), y=ti.ndarray(dtype, 3))
    else:
        scalar = ti.DeviceExtent(16)
        a.update(scalar=scalar.state, ptr=ti.ndarray(ti.i32, 5), indices=ti.ndarray(ti.i32, 16))
        for key in ("expanded", "solved", "iterations", "limit"):
            a[key] = ti.ndarray(ti.i32, 1)
        for key in ("entries", "work", "solution", "residual", "rhs", "y"):
            a[key] = ti.ndarray(dtype, 16 if key in ("entries", "work") else 4)
        return a, (source, unique, scalar)
    return a, (source, unique)


def ports(a, stage):
    if stage == "build":
        return {k: a[k] for k in COORDINATES + SHARED}
    return {k: v for k, v in a.items() if k not in COORDINATES}


def record(a, extents, stage, builder=None):
    source, unique = extents[:2]
    ops = ti.linalg if builder is None else builder
    pattern = a["offsets"], a["columns"], a["targets"], a["built"]
    ncols = 2 if "rhs" in a else 3
    if stage == "build":
        if builder is None:
            publish(a["request"], a["source"])
        else:
            builder.dispatch(publish, a["request"], a["source"])
        ops.device_coo_pattern(a["rows"], a["cols"], *pattern, extent=source, output_extent=unique, ncols=ncols)
        return
    ops.device_coo_update(
        a["values"], *pattern, a["compressed"], a["updated"], extent=source, pattern_extent=unique, ncols=ncols,
    )
    matrix = (a["offsets"], a["columns"], a["compressed"])
    if "rhs" not in a:
        multiply = ops.device_bsr_matvec if isinstance(a["values"], MatrixNdarray) else ops.device_csr_matvec
        multiply(*matrix, a["x"], a["y"], a["checked"], extent=unique, upstream_status=a["updated"])
        return
    scalar = extents[2]
    csr = a["ptr"], a["indices"], a["entries"]
    ops.device_bsr_to_csr(
        *matrix, *csr, a["expanded"], extent=unique, output_extent=scalar, ncols=ncols, upstream_status=a["updated"]
    )
    ops.device_csr_solve(
        *csr, a["rhs"], a["solution"], a["residual"], a["work"], a["limit"], a["solved"], a["iterations"],
        extent=scalar, method="cg", upstream_status=a["expanded"], atol=1e-5 if a["rhs"].dtype == ti.f32 else 1e-12,
    )
    ops.device_csr_matvec(*csr, a["solution"], a["y"], a["checked"], extent=scalar, upstream_status=a["solved"])


def compile_plan(a, extents, case, stage, stack, module=None):
    builder = ti.graph.GraphBuilder()
    record(a, extents, stage, builder)
    graph = builder.compile()
    stack.callback(graph.close)
    if module is not None:
        module.add_execution_plan(case + "_" + stage, graph, source_bindings=ports(a, stage))
    return graph, graph.bind({})


def coordinates(a, case):
    rows, cols = {
        "block": ([2, 0, 2, 0, 0, 1], [1, 0, 2, 1, 1, -1]),
        "scalar": ([0]*6, [1, 0, 1, 0, 1, -1]),
        "solve": ([0, 1, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1]),
    }[case]
    a["request"].fill(6 if case == "solve" else 5)
    a["rows"].from_numpy(np.array(rows, np.int32))
    a["cols"].from_numpy(np.array(cols, np.int32))


def coefficients(a, case, second):
    fp = np.float32 if a["values"].dtype == ti.f32 else np.float64
    if case == "block":
        data = np.array(BLOCKS, fp)[[3, 1, 4, 0, 2, 5]]
        data[5].fill(np.nan)
        if second:
            data[4] = -data[3]
        a["x"].from_numpy(np.array([[1, 2, -1], [0, -1, 3], [2, 1, 1]], fp))
    elif case == "scalar":
        delta = 2**-25 if fp == np.float32 else 2**-33
        data = np.array([1, 4, delta, -4, -1, np.nan], fp)
        if second:
            data[2], data[4] = -1, delta
        a["x"].from_numpy(np.array([1, 2, 3], fp))
    else:
        k = np.array([[2, 1], [1, 3]], fp) * (2 if second else 1)
        eye = np.eye(2, dtype=fp)
        data = np.stack([eye, eye, k, -k, -k, k])
        a["rhs"].from_numpy(np.array([2, 17, -1, -18] if second else [0, -10, 1, 9], fp))
        a["limit"].fill(12)
    a["values"].from_numpy(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, fast_math=False)
    module = ti.aot.Module() if args.archive else None
    for case in CASES:
        a, extents = buffers(case)
        with ExitStack() as stack:
            build, topology = compile_plan(a, extents, case, "build", stack, module)
            update, numbers = compile_plan(a, extents, case, "update", stack, module)
            coordinates(a, case)
            build.submit(topology).wait()
            for second in (False, True):
                coefficients(a, case, second)
                update.submit(numbers).wait()
                result = a.get("solution", a["y"])
                print(case, second, "status", a["built"][0], a["updated"][0], a["checked"][0],
                      "unique", a["unique"][0], "result", result.to_numpy().reshape(-1).tolist())
    if module is not None:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
