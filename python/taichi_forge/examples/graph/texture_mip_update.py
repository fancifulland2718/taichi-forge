"""Generate a rectangle on CUDA and copy it into mip level one inside a Graph.

Run with python -m taichi_forge.examples.graph.texture_mip_update.
"""

import numpy as np
import taichi_forge as ti


def main():
    ti.init(arch=ti.cuda, enable_fallback=False)
    sampler = ti.hardware.sampling.SamplerConfig(mip_filter="linear")
    image = ti.Texture(ti.Format.r32f, (16, 8), mip_levels=3, sampler=sampler)
    for level, value in enumerate((10, 20, 30)):
        initial = ti.ndarray(ti.f32, image.mip_shape(level))
        initial.fill(value)
        image.from_ndarray(initial, mip_level=level)

    @ti.kernel
    def paint(seed: ti.types.ndarray(ti.f32, 1), pixels: ti.types.ndarray(ti.f32, 2)):
        for x, y in pixels:
            pixels[x, y] = seed[0] + 10 * x + y

    @ti.kernel
    def read(tex: ti.types.texture(2), out: ti.types.ndarray(ti.f32, 1)):
        out[0] = tex.fetch(ti.Vector([0, 0]), 1).x
        out[1] = tex.fetch(ti.Vector([3, 1]), 1).x
        # Center of (3, 1) in the 8 by 4 level, blended with the base level.
        out[2] = tex.sample_lod(ti.Vector([3.5 / 8, 1.5 / 4]), 0.5).x
        out[3] = tex.fetch(ti.Vector([0, 0]), 2).x

    extent = (3, 2)
    upload = ti.hardware.image.CudaBufferToImageRecording(
        source="pixels", destination="image", mip_level=1, offset=(2, 1), extent=extent
    )
    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        paint,
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "seed", ti.f32, ndim=1),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "pixels", ti.f32, ndim=2),
    )
    builder.append_native(upload, admission="auto")
    builder.dispatch(
        read,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=1),
    )
    graph = builder.compile()
    seed, pixels, out = ti.ndarray(ti.f32, 1), ti.ndarray(ti.f32, extent), ti.ndarray(ti.f32, 4)
    bound = graph.bind(dict(seed=seed, pixels=pixels, image=image, out=out))
    print("   Outside    Inside   LOD 0.5   Level 2")
    for value in (40, 80):
        seed.fill(value)
        graph.run(bound)
        row = out.to_numpy()
        np.testing.assert_allclose(row, [20, value + 10, (value + 20) / 2, 30])
        print("".join(f"{item:10.2f}" for item in row))
    graph.close()


if __name__ == "__main__":
    main()
