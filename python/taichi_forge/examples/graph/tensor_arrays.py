"""Replay two active particles and a fixed tile in larger tensor buffers."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


Vec = ti.types.vector(2, ti.f32)
Mat = ti.types.matrix(2, 2, ti.f32)
Cell = ti.types.vector(3, ti.i32)


@ti.kernel
def stamp(frame: ti.types.ndarray(ti.i32, 1)):
    frame[0] += 1


@ti.kernel
def affine(v: ti.types.ndarray(Vec, 1), C: ti.types.ndarray(Mat, 1),
           d: ti.types.ndarray(Vec, 1), mid: ti.types.ndarray(Vec, 1)):
    # The launch size is independent of each array's capacity.
    for i in range(2):
        mid[i] = v[i] + C[i] @ d[i]


@ti.kernel
def consume(mid: ti.types.ndarray(Vec, 1), dst: ti.types.ndarray(Vec, 1)):
    for i in range(2):
        x, y = mid[i][0], mid[i][1]
        dst[i] = Vec(x + 2*y, y - 3*x)


@ti.kernel
def gather(grid: ti.types.ndarray(Cell, 2), samples: ti.types.ndarray(Cell, 1)):
    for i, j in ti.ndrange(2, 3):
        samples[3*i+j] = grid[i, j]


def port(name, dtype, ndim=1):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=ndim)


def particles(d):
    v, C = port("v", Vec), port("C", Mat)
    mid, dst = port("mid", Vec), port("dst", Vec)
    builder = ti.graph.GraphBuilder()
    frame = port("frame", ti.i32)
    builder.dispatch(stamp, frame)
    builder.require_shape(frame, exact=(1,))
    builder.dispatch(affine, v, C, d, mid)
    builder.dispatch(consume, mid, dst)
    for arg in (v, C, mid, dst):
        builder.require_shape(arg, minimum=(2,))
    # dst may reuse v because consume runs after the last read of v.
    builder.require_disjoint(v, mid).require_disjoint(mid, dst)
    builder.require_disjoint(d, mid)
    return builder


def tile():
    grid, samples = port("grid", Cell, 2), port("samples", Cell)
    builder = ti.graph.GraphBuilder()
    frame = port("frame", ti.i32)
    builder.dispatch(stamp, frame)
    builder.require_shape(frame, exact=(1,))
    builder.dispatch(gather, grid, samples)
    builder.require_shape(grid, minimum=(2, 3))
    builder.require_shape(samples, exact=(6,))
    return builder


def offsets():
    d = ti.Vector.ndarray(2, ti.f32, 2)
    d.from_numpy(np.array([[2, -1], [1, 2]], np.float32))
    return d


def buffers(n, shift=0):
    v, mid = (ti.Vector.ndarray(2, ti.f32, n) for _ in range(2))
    C = ti.Matrix.ndarray(2, 2, ti.f32, n)
    frame = ti.ndarray(ti.i32, 1)
    v.from_numpy(np.array([[1+shift, -1], [-2, 3]] + [[42, 42]]*(n-2), np.float32))
    C.from_numpy(np.array([[[1, 2], [3, 4]], [[0, 2], [-1, 3]]] + [[[0, 0], [0, 0]]]*(n-2), np.float32))
    mid.fill(42)
    frame.fill(0)
    return dict(v=v, C=C, mid=mid, dst=v, frame=frame)


def cells(width):
    grid = ti.Vector.ndarray(3, ti.i32, (2, width))
    grid.from_numpy(np.arange(6*width, dtype=np.int32).reshape(2, width, 3))
    samples = ti.Vector.ndarray(3, ti.i32, 6)
    samples.fill(-1)
    frame = ti.ndarray(ti.i32, 1)
    frame.fill(0)
    return dict(grid=grid, samples=samples, frame=frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, fast_math=False)
    d = offsets()
    with closing(particles(d).compile()) as move, closing(tile().compile()) as read:
        if args.archive:
            module = ti.aot.Module()
            module.add_execution_plan("particles", move, source_bindings={"offsets": d})
            module.add_execution_plan("tile", read)
            module.archive(args.archive)
        a, b = buffers(2), buffers(5, 5)
        bound = move.bind(a)
        for group in (a, b, a):
            bound.update(group)
            move.submit(bound).wait()
            print("affine", group["mid"].to_numpy().tolist(), "frame", group["frame"][0])
        for width in (3, 4, 3):
            group = cells(width)
            read.run(group)
            print("tile", width, group["samples"].to_numpy()[:, 0].tolist())


if __name__ == "__main__":
    main()
