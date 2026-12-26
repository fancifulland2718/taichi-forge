"""Build two height pyramids and rule out heights above six on the device."""

import argparse
from contextlib import closing

import taichi_forge as ti


@ti.kernel
def paint(corner: ti.types.ndarray(ti.f32, 1), pixels: ti.types.ndarray(ti.f32, 2)):
    for x, y in pixels:
        value = 2.0
        if x == 0 and y == 0:
            value = -3.0
        if x == 10 and y == 4:
            value = corner[0]
        pixels[x, y] = value


@ti.kernel
def query(lower: ti.types.texture(2), upper: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 2)):
    for i in range(5):
        begin, end, level = ti.Vector([0, 0]), ti.Vector([4, 5]), 2
        if i == 1:  # Only the right cell, including the folded corner.
            begin, end = ti.Vector([9, 3]), ti.Vector([11, 5])
        elif i == 2:  # Whole image at the coarsest level.
            end, level = ti.Vector([11, 5]), 3
        elif i >= 3:  # Straddles x=4. Compare levels 2 and 1.
            begin, end, level = ti.Vector([3, 1]), ti.Vector([5, 2]), 5 - i
        low, high, valid = ti.algorithms.height_bounds(lower, upper, ti.Vector([11, 5]), 4, begin, end, level)
        output[i, 0], output[i, 1] = low, high
        output[i, 2] = ti.cast(valid and high <= 6.0, ti.f32)


def build_graph():
    builder = ti.graph.GraphBuilder()
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    lower = arg(kind.TEXTURE, "lower", ndim=2)
    upper = arg(kind.TEXTURE, "upper", ndim=2)
    pixels = builder.private_ndarray("pixels", ti.f32, (11, 5))
    builder.dispatch(paint, arg(kind.NDARRAY, "corner", ti.f32, ndim=1), pixels)
    builder.generate_height_bounds(lower, upper, pixels, shape=(11, 5), mip_levels=4)
    builder.dispatch(query, lower, upper, arg(kind.NDARRAY, "output", ti.f32, ndim=2))
    return builder.compile()


def run(archive=None, *, corners=(9.0, -5.0)):
    corner = ti.ndarray(ti.f32, 1)
    output = ti.ndarray(ti.f32, (5, 3))
    images = {name: ti.Texture(ti.Format.r32f, (11, 5), mip_levels=4) for name in ("lower", "upper")}
    with closing(build_graph()) as graph:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("bounds", graph, source_bindings=images)
            module.archive(str(archive))
        frames = []
        bound = graph.bind(dict(corner=corner, output=output, **images))
        for value in corners:
            corner.fill(value)
            graph.submit(bound).wait()
            frames.append((output.to_numpy(), tuple(s.last_path for s in graph.execution_stats().segments)))
        return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="vulkan")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    print("Rows: left, right, whole, crossing L2, crossing L1. Columns: low, high, excludes > 6")
    for result, paths in run(args.archive, corners=(9.0, -5.0, float("nan"), 9.0)):
        print(result, paths)


if __name__ == "__main__":
    main()
