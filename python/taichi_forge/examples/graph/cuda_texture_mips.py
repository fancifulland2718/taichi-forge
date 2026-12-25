"""Sample a CUDA mip chain before and after editing its middle level.

Run with python -m taichi_forge.examples.graph.cuda_texture_mips.
"""

import numpy as np
import taichi_forge as ti


def main():
    ti.init(arch=ti.cuda, enable_fallback=False)
    sampler = ti.hardware.sampling.SamplerConfig(mip_filter="linear")
    image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=3, sampler=sampler)

    # A single bright texel contributes to one 2x2 box at each coarser level.
    pixels = np.zeros(image.shape, np.float32)
    pixels[2, 0] = 4
    levels = []
    for level in range(image.mip_levels):
        x, y = image.mip_shape(level)
        if level:
            pixels = pixels.reshape(x, 2, y, 2).mean(axis=(1, 3))
        source = ti.ndarray(ti.f32, (x, y))
        source.from_numpy(pixels)
        image.from_ndarray(source, mip_level=level)
        levels.append(source)

    @ti.kernel
    def sample(texture: ti.types.texture(2), out: ti.types.ndarray(ti.f32, 1)):
        for level in range(3):
            out[level] = texture.fetch(ti.Vector([2 >> level, 0]), level).x
        # Normalized coordinates of the center of texel (1, 0) at level one.
        out[3] = texture.sample_lod(ti.Vector([0.375, 0.25]), 0.5).x

    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        sample,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=1),
    )
    graph = builder.compile()
    out = ti.ndarray(ti.f32, 4)
    bound = graph.bind(dict(image=image, out=out))
    graph.run(bound)
    before = out.to_numpy()
    levels[1].fill(3)
    image.from_ndarray(levels[1], mip_level=1)
    graph.run(bound)
    after = out.to_numpy()
    graph.close()

    np.testing.assert_allclose(before, [4, 1, 0.25, 1])
    np.testing.assert_allclose(after, [4, 3, 0.25, 2])
    print("                       level 0   level 1   level 2   LOD 0.5")
    for label, row in (("Original", before), ("Middle level edited", after)):
        print(f"{label:20}" + "".join(f"{value:10.2f}" for value in row))


if __name__ == "__main__":
    main()
