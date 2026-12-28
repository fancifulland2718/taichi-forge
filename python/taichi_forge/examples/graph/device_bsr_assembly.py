"""Assemble matrix contributions once, then multiply in blocks or use scalar CSR."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_matvec import BLOCKS


FRAMES = ("base", "bad_coordinate", "full", "changed", "empty", "overflow", "arithmetic", "base")


@ti.kernel
def publish(request: ti.types.ndarray(ti.i32, 1), state: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(state, 6, request[0])


def buffers(*, solve=False, dtype=ti.f32, scalar_capacity=None):
    n, q = (2, 2) if solve else (3, 3)
    if scalar_capacity is None:
        scalar_capacity = 4 * 2 * q
    extents = ti.DeviceExtent(6), ti.DeviceExtent(4), ti.DeviceExtent(scalar_capacity)
    a = dict(
        source=extents[0].state, unique=extents[1].state, scalar=extents[2].state,
        rows=ti.ndarray(ti.i32, 6), cols=ti.ndarray(ti.i32, 6), values=ti.Matrix.ndarray(2, q, dtype, 6),
        offsets=ti.ndarray(ti.i32, n+1), columns=ti.ndarray(ti.i32, 4), blocks=ti.Matrix.ndarray(2, q, dtype, 4),
        ptr=ti.ndarray(ti.i32, 2*n+1), indices=ti.ndarray(ti.i32, scalar_capacity),
        entries=ti.ndarray(dtype, scalar_capacity),
    )
    for key in ("request", "assembly", "expansion", "checked"):
        a[key] = ti.ndarray(ti.i32, 1)
    if solve:
        for key in ("limit", "iterations", "solved"):
            a[key] = ti.ndarray(ti.i32, 1)
        for key in ("rhs", "solution", "residual", "ax"):
            a[key] = ti.ndarray(dtype, 4)
        a["work"] = ti.ndarray(dtype, 16)
    else:
        a.update(
            x=ti.Vector.ndarray(3, dtype, 3), y=ti.Vector.ndarray(2, dtype, 3), z=ti.Vector.ndarray(3, dtype, 3),
            forward=ti.ndarray(ti.i32, 1), normal=ti.ndarray(ti.i32, 1),
            flat_x=ti.ndarray(dtype, 9), flat_y=ti.ndarray(dtype, 6),
        )
    return a, extents


def load_frame(a, frame):
    fp = np.float64 if a["values"].dtype == ti.f64 else np.float32
    if "rhs" in a:
        k = np.array([[2, 1], [1, 3]], dtype=fp)
        identity = np.eye(2, dtype=fp)
        values = np.stack([identity, identity, k, -k, -k, k])
        rows, cols, size = [0, 1, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1], 6
        a["rhs"].from_numpy(np.array([0, -10, 1, 9], fp))
        a["limit"].fill(12)
    else:
        rows, cols, size = [2, 0, 2, 0, 0, 1], [1, 0, 2, 1, 1, -1], 5
        values = np.array(BLOCKS, fp)[[3, 1, 4, 0, 2, 5]]
        values[5].fill(np.nan)
        x = np.array([[1, 2, -1], [0, -1, 3], [2, 1, 1]], fp)
        a["x"].from_numpy(x)
        a["flat_x"].from_numpy(x.reshape(-1))
    if frame == "bad_coordinate":
        size = 6
        cols[5] = -1
    elif frame == "full":
        size = 6
        cols[5] = 0
        values[5].fill(0)
    elif frame == "changed":
        size = 2
        rows[:2], cols[:2] = [0, 2], [0, 1]
        values[0, 0, 0] = 4
    elif frame == "empty":
        size = 0
    elif frame == "overflow":
        size = 7
    elif frame == "arithmetic":
        values[3:5, 0, 0] = 3e38
    elif frame != "base":
        raise ValueError(frame)
    for name, data in (("request", [size]), ("rows", rows), ("cols", cols)):
        a[name].from_numpy(np.array(data, np.int32))
    a["values"].from_numpy(values)


def assemble(a, extents, builder=None):
    source, unique, scalar = extents
    ncols = 2 if "rhs" in a else 3
    if builder is None:
        publish(a["request"], a["source"])
        ops = ti.linalg
    else:
        builder.dispatch(publish, a["request"], a["source"])
        ops = builder
    bsr = (a["offsets"], a["columns"], a["blocks"])
    csr = (a["ptr"], a["indices"], a["entries"])
    ops.device_coo_to_bsr(
        a["rows"], a["cols"], a["values"], *bsr, a["assembly"],
        extent=source, output_extent=unique, ncols=ncols,
    )
    if "x" in a:
        ops.device_bsr_matvec(*bsr, a["x"], a["y"], a["forward"], extent=unique, upstream_status=a["assembly"])
        ops.device_bsr_transpose_matvec(
            *bsr, a["y"], a["z"], a["normal"], extent=unique, upstream_status=a["forward"]
        )
    ops.device_bsr_to_csr(
        *bsr, *csr, a["expansion"], extent=unique, output_extent=scalar, ncols=ncols, upstream_status=a["assembly"]
    )
    if "rhs" in a:
        ops.device_csr_solve(
            *csr, a["rhs"], a["solution"], a["residual"], a["work"], a["limit"], a["solved"], a["iterations"],
            extent=scalar, method="cg", upstream_status=a["expansion"], atol=1e-5 if a["rhs"].dtype == ti.f32 else 1e-12,
        )
        ops.device_csr_matvec(
            *csr, a["solution"], a["ax"], a["checked"], extent=scalar, upstream_status=a["solved"]
        )
    else:
        ops.device_csr_matvec(
            *csr, a["flat_x"], a["flat_y"], a["checked"], extent=scalar, upstream_status=a["expansion"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, fast_math=False)
    module = ti.aot.Module() if args.archive else None
    for name in ("products", "solve"):
        a, extents = buffers(solve=name == "solve")
        builder = ti.graph.GraphBuilder()
        assemble(a, extents, builder)
        with closing(builder.compile()) as graph:
            if module is not None:
                module.add_execution_plan(name, graph, source_bindings=a)
            bound = graph.bind({})
            for frame in FRAMES if name == "products" else ("base", "bad_coordinate", "base"):
                load_frame(a, frame)
                graph.submit(bound).wait()
                result = a["flat_y"] if name == "products" else a["solution"]
                print(name, frame, "status", a["assembly"][0], a["expansion"][0], a["checked"][0],
                      "counts", a["unique"][0], a["scalar"][0], result.to_numpy().tolist())
    if module is not None:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
