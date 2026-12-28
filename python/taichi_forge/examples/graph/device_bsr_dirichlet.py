"""Change prescribed components on a shared BSR pattern and recover support reactions."""

import argparse
from contextlib import ExitStack

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_assembly import publish
from taichi_forge.examples.graph.device_coo_pattern import ports


CASES = ((2, 3), (3, 1))


def buffers(d, slots, dtype=ti.f32):
    rows, count, capacity = (2, 6, 5) if d == 2 else (1, 3, 2)
    source, unique = ti.DeviceExtent(count), ti.DeviceExtent(capacity)
    a = dict(source=source.state, unique=unique.state)
    for key, length in dict(request=1, rows=count, cols=count, offsets=rows+1, columns=capacity,
                           targets=count, built=1, updated=slots, limit=slots, active=slots, prior=slots).items():
        a[key] = ti.ndarray(ti.i32, length)
    a["values"] = ti.Matrix.ndarray(d, d, dtype, slots*count)
    a["blocks"] = ti.Matrix.ndarray(d, d, dtype, slots*capacity)
    a["fixed"] = ti.Vector.ndarray(d, ti.i32, slots*rows)
    for key in ("rhs", "initial", "prescribed"):
        a[key] = ti.Vector.ndarray(d, dtype, slots*rows)
    for prefix in ("", "plain_") if d == 2 else ("",):
        for key in ("x", "residual", "reaction", "ax"):
            a[prefix + key] = ti.Vector.ndarray(d, dtype, slots*rows)
        for key in ("status", "iterations", "checked"):
            a[prefix + key] = ti.ndarray(ti.i32, slots)
        a[prefix + "work"] = ti.ndarray(dtype, slots*rows*(2*d + (0 if prefix else d*(d+1)//2)))
    return a, (source, unique)


def record(a, extents, stage, builder=None):
    source, unique = extents
    rows = a["offsets"].shape[0] - 1
    ops = ti.linalg if builder is None else builder
    pattern = a["offsets"], a["columns"], a["targets"], a["built"]
    if stage == "build":
        if builder is None:
            publish(a["request"], a["source"])
        else:
            builder.dispatch(publish, a["request"], a["source"])
        ops.device_coo_pattern(a["rows"], a["cols"], *pattern, extent=source, output_extent=unique, ncols=rows)
        return

    ops.device_bsr_batch_update(
        a["values"], *pattern, a["blocks"], a["updated"], extent=source, pattern_extent=unique, ncols=rows,
        active=a["active"], upstream_status=a["prior"],
    )
    matrix = a["offsets"], a["columns"], a["blocks"]
    for prefix in ("", "plain_") if "plain_x" in a else ("",):
        x, status = a[prefix + "x"], a[prefix + "status"]
        ops.device_bsr_batch_dirichlet(
            *matrix, a["rhs"], x, a[prefix + "residual"], a[prefix + "work"], a["limit"],
            status, a[prefix + "iterations"], extent=unique, active=a["active"], initial=a["initial"],
            fixed=a["fixed"], prescribed=a["prescribed"], reaction=a[prefix + "reaction"],
            upstream_status=a["updated"], preconditioner=None if prefix else "block_jacobi",
            atol=1e-5 if a["rhs"].dtype == ti.f32 else 1e-12,
        )
        ops.device_bsr_batch_matvec(
            *matrix, x, a[prefix + "ax"], a[prefix + "checked"],
            extent=unique, active=a["active"], upstream_status=status,
        )


def compile_plan(a, extents, stage, stack, module=None):
    builder = ti.graph.GraphBuilder()
    record(a, extents, stage, builder)
    graph = builder.compile()
    stack.callback(graph.close)
    if module is not None:
        name = f"dirichlet{a['blocks'].n}_{stage}"
        module.add_execution_plan(name, graph, source_bindings=ports(a, stage))
    return graph, graph.bind({})


def coordinates(a):
    if a["blocks"].n == 2:
        from taichi_forge.examples.graph.device_bsr_batch import coordinates as build_two_rows

        build_two_rows(a)
    else:
        a["request"].fill(2)
        for key in ("rows", "cols"):
            a[key].from_numpy(np.array([0, 0, -1], np.int32))


def coefficients(a, second=False):
    d = a["blocks"].n
    fp = np.float32 if a["blocks"].dtype == ti.f32 else np.float64
    tail = np.full((d, d), np.nan, fp)
    if d == 2:
        # The first slot has a translation nullspace until the supports are applied.
        soft = np.array([[4, 2], [2, 2]], fp)
        stiff = np.array([[4, -2], [-2, 10]], fp)
        values = []
        for slot in range(a["active"].shape[0]):
            diag = stiff if second and slot == 0 else soft
            cross = -diag if slot == 0 else -diag/2
            values.extend([cross, diag/2, diag, cross, diag/2, tail])
        mask = [[0, 1, 1, 0] if second else [1, 0, 0, 1], [0]*4, [0]*4 if second else [1]*4]
        given = [[0, 0.5, -2, 0] if second else [1, 0, 0, -1], [0]*4, [1, -2, 3, 1]]
        rhs = [[11, 4, 3, -3.5] if second else [3, 10, -14, 4], [15, 6, -15, -6], [0]*4]
        seed = [[0, 8, 9, 0] if second else [8, 0, 0, 9], [0]*4, [0]*4]
        limit = [8, 8, 0]
    else:
        diag = np.array([[6, 1, 2], [1, 5, -1], [2, -1, 4]] if second else [[4, 1, 1], [1, 3, 1], [1, 1, 2]], fp)
        values = [diag/2, diag/2, tail]
        mask = [[0, 1, 0] if second else [1, 0, 0]]
        given = [[0, -2, 0] if second else [1, 0, 0]]
        rhs = [[6, 3, 8] if second else [8, 6, 1]]
        seed = [[0, 9, 0] if second else [9, 0, 0]]
        limit = [1]
    slots = a["active"].shape[0]
    a["values"].from_numpy(np.array(values, fp))
    a["fixed"].from_numpy(np.array(mask[:slots], np.int32).reshape(-1, d))
    for name, data in (("prescribed", given), ("rhs", rhs), ("initial", seed)):
        a[name].from_numpy(np.array(data[:slots], fp).reshape(-1, d))
    a["limit"].from_numpy(np.array(limit[:slots], np.int32))
    a["active"].fill(1)
    a["prior"].fill(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, fast_math=False)
    module = ti.aot.Module() if args.archive else None
    for d, slots in CASES:
        a, extents = buffers(d, slots)
        with ExitStack() as stack:
            build, topology = compile_plan(a, extents, "build", stack, module)
            solve, numbers = compile_plan(a, extents, "solve", stack, module)
            coordinates(a)
            build.submit(topology).wait()
            for second in (False, True):
                coefficients(a, second)
                solve.submit(numbers).wait()
                print("SUPPORT", d, slots, second, "status", a["status"].to_numpy().tolist(),
                      "steps", a["iterations"].to_numpy().tolist(),
                      "x", a["x"].to_numpy().reshape(slots, -1).tolist(),
                      "reaction", a["reaction"].to_numpy().reshape(slots, -1).tolist())
    if module is not None:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
