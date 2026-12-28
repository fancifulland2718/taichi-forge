"""Variable block rows, normal product and adjoint check without a transpose table."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


BLOCKS = [
    [[1, 2, 0], [-1, 0, 1]],
    [[2, 0, -1], [0, 3, 1]],
    [[0, -1, 1], [2, 1, 0]],
    [[1, 0, 2], [0, -2, 1]],
    [[-1, 1, 0], [2, 0, -1]],
    [[0, 0, 0], [0, 0, 0]],
]
FRAMES = ("base", "bad_column", "changed", "empty", "overflow", "base")


@ti.kernel
def publish(request: ti.types.ndarray(ti.i32, 1), state: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(state, 6, request[0])


def buffers():
    extent = ti.DeviceExtent(6)
    a = dict(
        rows=ti.ndarray(ti.i32, 4), cols=ti.ndarray(ti.i32, 6),
        blocks=ti.Matrix.ndarray(2, 3, ti.f32, 6), state=extent.state,
        x=ti.Vector.ndarray(3, ti.f32, 3), y=ti.Vector.ndarray(2, ti.f32, 3),
        z=ti.Vector.ndarray(3, ti.f32, 3), w=ti.Vector.ndarray(2, ti.f32, 3),
        atw=ti.Vector.ndarray(3, ti.f32, 3),
    )
    for name in ("request", "forward", "normal", "adjoint"):
        a[name] = ti.ndarray(ti.i32, 1)
    return a, extent


def load_frame(a, frame):
    count = 5
    rows = [0, 3, 3, 5]
    cols = [1, 0, 1, 1, 2, -1]
    blocks = np.array(BLOCKS, np.float32)
    blocks[5].fill(np.nan)
    x = np.array([[1, 2, -1], [0, -1, 3], [2, 1, 1]], np.float32)
    if frame == "bad_column":
        count = rows[-1] = 6
    elif frame == "changed":
        count = 2
        rows = [0, 0, 1, 2]
        cols[:2] = [2, 0]
        blocks[0, 0, 2] = 4
        x[2, 1] = 3
    elif frame == "empty":
        count = 0
        rows = [0] * 4
    elif frame == "overflow":
        count = 7
    elif frame != "base":
        raise ValueError(frame)

    for name, data in (("rows", rows), ("cols", cols), ("request", [count])):
        a[name].from_numpy(np.array(data, np.int32))
    a["blocks"].from_numpy(blocks)
    a["x"].from_numpy(x)
    a["w"].from_numpy(np.array([[2, -1], [4, 5], [-1, 3]], np.float32))


def products(a, extent, builder=None):
    """Feed Ax straight into the transpose product, carrying failure on device."""
    if builder is None:
        publish(a["request"], a["state"])
        ops = ti.linalg
    else:
        builder.dispatch(publish, a["request"], a["state"])
        ops = builder
    matrix = (a["rows"], a["cols"], a["blocks"])
    ops.device_bsr_matvec(*matrix, a["x"], a["y"], a["forward"], extent=extent)
    ops.device_bsr_transpose_matvec(
        *matrix, a["y"], a["z"], a["normal"], extent=extent, upstream_status=a["forward"]
    )
    ops.device_bsr_transpose_matvec(*matrix, a["w"], a["atw"], a["adjoint"], extent=extent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    a, extent = buffers()
    builder = ti.graph.GraphBuilder()
    products(a, extent, builder)
    with closing(builder.compile()) as graph:
        if args.archive:
            module = ti.aot.Module()
            module.add_execution_plan("products", graph, source_bindings=a)
            module.archive(args.archive)
        bound = graph.bind({})
        for frame in FRAMES:
            load_frame(a, frame)
            graph.submit(bound).wait()
            lhs = (a["y"].to_numpy() * a["w"].to_numpy()).sum()
            rhs = (a["x"].to_numpy() * a["atw"].to_numpy()).sum()
            print(frame, "status", a["forward"][0], a["normal"][0], a["adjoint"][0],
                  "dots", lhs, rhs, "AtAx", a["z"].to_numpy().tolist())


if __name__ == "__main__":
    main()
