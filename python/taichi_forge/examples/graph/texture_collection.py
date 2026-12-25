"""Two materials in one dispatch, selected by device data.

Run python -m taichi_forge.examples.graph.texture_collection [--vulkan].
"""

import argparse

import numpy as np
import taichi_forge as ti


def material(shape, levels, base):
    sampler = ti.hardware.sampling.SamplerConfig(min_filter="nearest", mag_filter="nearest")
    image = ti.Texture(ti.Format.r32f, shape, mip_levels=levels, sampler=sampler)
    for level in range(levels):
        pixels = ti.ndarray(ti.f32, image.mip_shape(level))
        pixels.fill(base + 4 * level)
        image.from_ndarray(pixels, mip_level=level)
    return image


@ti.kernel
def prepare(
    phase: ti.types.ndarray(ti.i32, 1),
    ids: ti.types.ndarray(ti.i32, 1),
    value: ti.types.ndarray(ti.f32, 1),
    patch: ti.types.ndarray(ti.f32, 2),
):
    for i in ids:
        ids[i] = (i + phase[0]) % 2
    patch[0, 0] = value[0]


@ti.kernel
def shade(
    table: ti.types.texture_collection(ndim=2, capacity=2),
    ids: ti.types.ndarray(ti.i32, 1),
    result: ti.types.ndarray(ti.f32, 2),
):
    for i in ids:
        slot = ids[i]
        uv = ti.Vector([4.5 / 8, 2.5 / 4])
        a = table[slot].sample_lod(uv, 1.0).x
        b = table[1 - slot].sample_lod(uv, 1.0).x
        result[i, 0] = a
        result[i, 1] = b
        result[i, 2] = 0.75 * a + 0.25 * b
        # Two texels on the first image, one on the second.
        result[i, 3] = table[slot].sample_grad(uv, ti.Vector([0.125, 0.0]), ti.Vector([0.0, 0.25])).x
        result[i, 4] = table[slot].fetch(ti.Vector([1, 0]), 1).x


def build_graph():
    def array(name, dtype, rank=1):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=rank)

    builder = ti.graph.GraphBuilder()
    ids = builder.private_ndarray("ids", ti.i32, 2)
    patch = builder.private_ndarray("patch", ti.f32, (1, 1))
    builder.dispatch(prepare, array("phase", ti.i32), ids, array("value", ti.f32), patch)
    region = dict(mip_level=1, offset=(4, 2), extent=(1, 1))
    api = ti.hardware.image
    if ti.cfg.arch == ti.cuda:
        copy = api.CudaBufferToImageRecording(source="patch", destination="first", **region)
    else:
        copy = api.VulkanBufferToImageRecording(
            source="patch", destination="first", image_region=api.VulkanImageRegion(**region)
        )
    builder.append_native(copy, admission="auto")
    builder.dispatch(
        shade,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE_COLLECTION, "table", ndim=2, capacity=2),
        ids,
        array("result", ti.f32, 2),
    )
    return builder.compile()


def run():
    first = material((16, 8), 3, 10)
    second = material((8, 4), 2, 40)
    replacement = material((8, 4), 2, 60)
    original = ti.TextureCollection((first, second))
    changed = ti.TextureCollection((first, replacement))
    phase, value = ti.ndarray(ti.i32, 1), ti.ndarray(ti.f32, 1)
    result = ti.ndarray(ti.f32, (2, 5))
    ids, patch = ti.ndarray(ti.i32, 2), ti.ndarray(ti.f32, (1, 1))
    phase.fill(0)
    value.fill(14)
    prepare(phase, ids, value, patch)
    shade(original, ids, result)
    direct = result.to_numpy()

    graph = build_graph()
    try:
        inputs = dict(first=first, phase=phase, value=value, result=result)
        old = graph.bind(dict(inputs, table=original))
        new = graph.bind(dict(inputs, table=changed))
        frames = []
        for bound, rotation, pixel in ((old, 0, 14), (old, 1, 14), (old, 1, 22), (new, 1, 22), (old, 1, 22)):
            phase.fill(rotation)
            value.fill(pixel)
            graph.run(bound)
            paths = tuple(s.last_path for s in graph.execution_stats().segments)
            frames.append((result.to_numpy(), paths))
        np.testing.assert_allclose(frames[0][0], direct)
        return frames
    finally:
        graph.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vulkan", action="store_true")
    args = parser.parse_args()
    ti.init(arch=ti.vulkan if args.vulkan else ti.cuda, enable_fallback=False)
    print("Each row shows selected LOD, other LOD, mix, gradient and neighboring texel")
    for name, (rows, paths) in zip(("Original", "Flip IDs", "Patch", "Replace", "Original binding"), run()):
        print(name, paths)
        print(rows)


if __name__ == "__main__":
    main()
