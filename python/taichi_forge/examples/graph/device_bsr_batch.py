"""One shared pattern, independent BSR solves and products across all active slots."""

import argparse
from contextlib import ExitStack

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_assembly import publish
from taichi_forge.examples.graph.device_coo_pattern import ports


CASES = ((2, 3), (2, 5), (3, 3))


def buffers(d, slots, dtype=ti.f32):
    source, unique = ti.DeviceExtent(6), ti.DeviceExtent(5)
    a = dict(source=source.state, unique=unique.state)
    for key, count in dict(request=1, rows=6, cols=6, offsets=3, columns=5,
                           targets=6, built=1, updated=slots, limit=slots, active=slots, prior=slots).items():
        a[key] = ti.ndarray(ti.i32, count)
    a["values"] = ti.Matrix.ndarray(d, d, dtype, slots*6)
    a["blocks"] = ti.Matrix.ndarray(d, d, dtype, slots*5)
    a["rhs"] = ti.Vector.ndarray(d, dtype, slots*2)
    if d == 3:
        a["initial"] = ti.Vector.ndarray(d, dtype, slots*2)
    for prefix in ("", "plain_") if d == 2 else ("",):
        for key in ("x", "residual", "ax"):
            a[prefix + key] = ti.Vector.ndarray(d, dtype, slots*2)
        for key in ("status", "iterations", "checked"):
            a[prefix + key] = ti.ndarray(ti.i32, slots)
        a[prefix + "work"] = ti.ndarray(dtype, slots*(4*d + (0 if prefix else d*(d+1))))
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

    ops.device_bsr_batch_update(
        a["values"], *pattern, a["blocks"], a["updated"], extent=source, pattern_extent=unique, ncols=2,
        active=a["active"], upstream_status=a["prior"],
    )
    matrix = a["offsets"], a["columns"], a["blocks"]
    for prefix in ("", "plain_") if "plain_x" in a else ("",):
        x, status = a[prefix + "x"], a[prefix + "status"]
        ops.device_bsr_batch_solve(
            *matrix, a["rhs"], x, a[prefix + "residual"], a[prefix + "work"], a["limit"],
            status, a[prefix + "iterations"], extent=unique, active=a["active"], initial=a.get("initial"),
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
        name = f"batch{a['blocks'].n}_{a['active'].shape[0]}_{stage}"
        module.add_execution_plan(name, graph, source_bindings=ports(a, stage))
    return graph, graph.bind({})


def coordinates(a):
    a["request"].fill(5)
    a["rows"].from_numpy(np.array([1, 0, 1, 0, 0, -1], np.int32))
    a["cols"].from_numpy(np.array([0, 0, 1, 1, 0, -1], np.int32))


def coefficients(a, second=False):
    d, slots = a["blocks"].n, a["active"].shape[0]
    fp = np.float32 if a["blocks"].dtype == ti.f32 else np.float64
    values = np.full((slots, 6, d, d), np.nan, fp)
    rhs = np.empty((slots, 2, d), fp)
    seed = np.zeros_like(rhs)
    for slot in range(slots):
        variant = (slot + int(second)) % 3
        if d == 2:
            left = right = np.array([[4, -2], [-2, 10]] if variant else [[4, 2], [2, 2]], fp)
            cross = np.zeros_like(left) if variant == 2 else -left/2
            rhs[slot] = [[15, 6], [-15, -6]]
        else:
            scale = 2**variant
            left = scale*np.array([[5, 1, 0], [1, 4, 1], [0, 1, 3]], fp)
            right = scale*np.array([[4, -1, 1], [-1, 5, 0], [1, 0, 6]], fp)
            cross = scale*np.array([[-1, 0, 0], [0, -0.5, 0.25], [0, 0, -1]], fp)
            u, v = np.array([[1, -2, 0.5], [-1, 1, 2]], fp) * (1 if slot % 2 == 0 else -1)
            rhs[slot] = np.stack([left @ u + cross @ v, cross.T @ u + right @ v])
            seed[slot] = [[0.25, 0, 0], [0, -0.5, 0]]
        values[slot, :5] = [cross.T, left/2, right, cross, left/2]
    a["values"].from_numpy(values.reshape(-1, d, d))
    a["rhs"].from_numpy(rhs.reshape(-1, d))
    if d == 3:
        a["initial"].from_numpy(seed.reshape(-1, d))
    a["limit"].fill(1 if d == 2 else 16)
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
                print("BATCH", d, slots, second, "status", a["status"].to_numpy().tolist(),
                      "steps", a["iterations"].to_numpy().tolist(),
                      "x", a["x"].to_numpy().reshape(slots, -1).tolist())
    if module is not None:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
