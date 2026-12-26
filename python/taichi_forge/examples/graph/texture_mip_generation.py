"""Generate, sample and refresh a 2D height texture without host mip images."""

import argparse
from contextlib import closing

import taichi_forge as ti


@ti.kernel
def paint(right: ti.types.ndarray(ti.f32, 1), pixels: ti.types.ndarray(ti.f32, 2)):
    for x, y in pixels:
        pixels[x, y] = 1.0 if x < 4 else right[0]


@ti.kernel
def sample(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 1)):
    for x in range(2):
        output[x] = image.fetch(ti.Vector([7 * x, 3]), 0).x
        output[2 + x] = image.fetch(ti.Vector([x, 0]), 2).x
    output[4] = image.fetch(ti.Vector([0, 0]), 3).x


def build_graph():
    builder = ti.graph.GraphBuilder()
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    image = arg(kind.TEXTURE, "image", ndim=2)
    pixels = builder.private_ndarray("pixels", ti.f32, (8, 4))
    builder.dispatch(paint, arg(kind.NDARRAY, "right", ti.f32, ndim=1), pixels)
    builder.generate_mips(image, pixels, shape=(8, 4), mip_levels=4)
    builder.dispatch(sample, image, arg(kind.NDARRAY, "output", ti.f32, ndim=1))
    return builder.compile()


def run(archive=None):
    right = ti.ndarray(ti.f32, 1)
    output = ti.ndarray(ti.f32, 5)
    image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=4)
    with closing(build_graph()) as graph:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("heights", graph, source_bindings={"image": image})
            module.archive(str(archive))
        frames = []
        bound = graph.bind(dict(right=right, output=output, image=image))
        for value in (5, 9):
            right.fill(float(value))
            graph.submit(bound).wait()
            frames.append((output.to_numpy(), tuple(s.last_path for s in graph.execution_stats().segments)))
        return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), default="vulkan")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    print("Base corners, level 2, level 3")
    for pixels, paths in run(args.archive):
        print(pixels, paths)


if __name__ == "__main__":
    main()
