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


@ti.kernel
def paint_edge(right: ti.types.ndarray(ti.f32, 1), pixels: ti.types.ndarray(ti.f32, 2)):
    for x, y in pixels:
        pixels[x, y] = right[0] if x == 4 else 0.0


@ti.kernel
def filter_edge(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 1)):
    # The final three columns form one group. Give the resulting two
    # level-one cells equal weight at level two.
    for i in range(2):
        output[i] = image.fetch(ti.Vector([i, 0]), 1).x
    output[2] = image.fetch(ti.Vector([0, 0]), 2).x
    output[3] = image.sample_lod(ti.Vector([0.75, 0.5]), 1.25).x


def build_graph(*, filtered=False):
    builder = ti.graph.GraphBuilder()
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    image = arg(kind.TEXTURE, "image", ndim=2)
    shape, count = ((5, 3), 3) if filtered else ((8, 4), 4)
    pixels = builder.private_ndarray("pixels", ti.f32, shape)
    builder.dispatch(paint_edge if filtered else paint, arg(kind.NDARRAY, "right", ti.f32, ndim=1), pixels)
    builder.generate_mips(image, pixels, shape=shape, mip_levels=count)
    builder.dispatch(filter_edge if filtered else sample, image, arg(kind.NDARRAY, "output", ti.f32, ndim=1))
    return builder.compile()


def run(archive=None, *, filtered=False):
    right = ti.ndarray(ti.f32, 1)
    output = ti.ndarray(ti.f32, 4 if filtered else 5)
    if filtered:
        sampler = ti.hardware.sampling.SamplerConfig(mip_filter="linear")
        image = ti.Texture(ti.Format.r32f, (5, 3), mip_levels=3, sampler=sampler)
    else:
        image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=4)
    with closing(build_graph(filtered=filtered)) as graph:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("heights", graph, source_bindings={"image": image})
            module.archive(str(archive))
        frames = []
        bound = graph.bind(dict(right=right, output=output, image=image))
        for value in ((9, -9, 9) if filtered else (5, 9)):
            right.fill(float(value))
            graph.submit(bound).wait()
            frames.append((output.to_numpy(), tuple(s.last_path for s in graph.execution_stats().segments)))
        return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="vulkan")
    parser.add_argument("--archive")
    parser.add_argument("--filtered", action="store_true", help="Filter across the levels of a 5 by 3 image")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    print("Level 1, level 2, LOD 1.25" if args.filtered else "Base corners, level 2, level 3")
    for pixels, paths in run(args.archive, filtered=args.filtered):
        print(pixels, paths)


if __name__ == "__main__":
    main()
