"""Sample a narrow stripe and update one mip inside a single bound Graph.

Run python -m taichi_forge.examples.graph.texture_grad [--vulkan] [--isotropic].
"""

import argparse

import numpy as np
import taichi_forge as ti

SHAPE = (64, 32)
LEVELS = 5
# Width and height of the footprint in base texels, then the level-one patch.
FRAMES = ((1, 1, 5), (2, 2, 5), (2, 2, 9), (4, 4, 9), (8, 1, 9), (1, 8, 9))


@ti.kernel
def paint(stamp: ti.types.ndarray(ti.f32, 1), pixels: ti.types.ndarray(ti.f32, 2)):
    for i, j in pixels:
        pixels[i, j] = stamp[0]


@ti.kernel
def sample(
    image: ti.types.texture(2),
    duvdx: ti.types.ndarray(ti.f32, 1),
    duvdy: ti.types.ndarray(ti.f32, 1),
    output: ti.types.ndarray(ti.f32, 1),
):
    uv = ti.Vector([0.5, 0.5])
    dx = ti.Vector([duvdx[0], duvdx[1]])
    dy = ti.Vector([duvdy[0], duvdy[1]])
    output[0] = image.sample_grad(uv, dx, dy).x
    output[1] = image.fetch(ti.Vector([15, 7]), 1).x
    output[2] = image.sample_lod(uv, 1.0).x
    output[3] = image.fetch(ti.Vector([13, 7]), 1).x


def build_graph():
    def vector(name):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=1)

    builder = ti.graph.GraphBuilder()
    region = dict(mip_level=1, offset=(14, 6), extent=(4, 4))
    pixels = builder.private_ndarray("pixels", ti.f32, region["extent"])
    builder.dispatch(paint, vector("stamp"), pixels)
    transfer = ti.hardware.image
    if ti.cfg.arch == ti.cuda:
        update = transfer.CudaBufferToImageRecording(source="pixels", destination="image", **region)
    else:
        update = transfer.VulkanBufferToImageRecording(
            source="pixels", destination="image", image_region=transfer.VulkanImageRegion(**region)
        )
    builder.append_native(update, admission="auto")
    builder.dispatch(
        sample,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
        vector("duvdx"),
        vector("duvdy"),
        vector("output"),
    )
    return builder.compile()


def run(max_anisotropy=8):
    sampler = ti.hardware.sampling.SamplerConfig(max_anisotropy=max_anisotropy)
    image = ti.Texture(ti.Format.r32f, SHAPE, mip_levels=LEVELS, sampler=sampler)
    for level in range(LEVELS):
        shape = image.mip_shape(level)
        data = np.full(shape, 10 * level, np.float32)
        if level == 0:
            data[31:33, :] = 1  # A two-texel stripe parallel to v.
        if ti.cfg.arch == ti.vulkan:
            # Packed Vulkan transfers advance u first. UV and gradients do not change.
            data = data.T.copy().reshape(shape)
        source = ti.ndarray(ti.f32, shape)
        source.from_numpy(data)
        image.from_ndarray(source, mip_level=level)

    stamp = ti.ndarray(ti.f32, 1)
    dx, dy = ti.ndarray(ti.f32, 2), ti.ndarray(ti.f32, 2)
    out = ti.ndarray(ti.f32, 4)
    graph = build_graph()
    rows = []
    try:
        bound = graph.bind(dict(image=image, stamp=stamp, duvdx=dx, duvdy=dy, output=out))
        for width, height, value in FRAMES:
            # The caller supplies normalized UV displacement per output sample.
            dx.from_numpy(np.array([width / SHAPE[0], 0], np.float32))
            dy.from_numpy(np.array([0, height / SHAPE[1]], np.float32))
            stamp.fill(value)
            graph.run(bound)
            row = out.to_numpy()
            # The same kernel can read the patched image directly.
            sample(image, dx, dy, out)
            np.testing.assert_allclose(out.to_numpy(), row, atol=1e-5)
            rows.append(row)
        paths = tuple(segment.last_path for segment in graph.execution_stats().segments)
        return np.array(rows), paths
    finally:
        graph.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--isotropic", action="store_true", help="Use the default sampler")
    args = parser.parse_args()
    ti.init(arch=ti.vulkan if args.vulkan else ti.cuda, enable_fallback=False)
    rows, paths = run(1 if args.isotropic else 8)
    print("Graph", paths)
    print("Footprint   Gradient     Patch     LOD 1  Neighbor")
    for (width, height, _), row in zip(FRAMES, rows):
        print(f"{width:4} x {height:<3}" + "".join(f"{item:10.3f}" for item in row))


if __name__ == "__main__":
    main()
