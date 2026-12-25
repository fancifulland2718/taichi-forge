"""Cutout foreground over a solid triangle, using one CUDA RGBA8 texture.

Run python -m taichi_forge.examples.graph.optix_alpha_lod [--archive scene.tcm].
Each row is (LOD, sampled alpha, closest primitive, distance, short-ray occlusion).
"""

import argparse
from contextlib import closing

import numpy as np

import taichi_forge as ti

LODS = (0.0, 0.75, 1.0)


@ti.kernel
def sample(image: ti.types.texture(2), alpha: ti.types.ndarray(ti.f32, 1)):
    for i in ti.static(range(3)):
        alpha[i] = image.sample_lod(ti.Vector([0.125, 0.375]), LODS[i]).w


def build_graph(scene):
    builder = ti.graph.GraphBuilder()
    # Change just the foreground texel in level 1 on each submission.
    builder.append_native(
        ti.hardware.image.CudaBufferToImageRecording(
            source="patch", destination="image", fmt=ti.Format.rgba8, mip_level=1, offset=(0, 1), extent=(1, 1)
        ),
        admission="auto",
    )
    builder.dispatch(
        sample,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "alpha", ti.f32, ndim=1),
    )
    for i, lod in enumerate(LODS):
        masks = (ti.hardware.ray.OptixAlphaMask("uvs", "image", cutoff=0.5, channel=3, lod=lod),)
        closest = scene.record_typed(1, hits=f"hits{i}", hit_indices=f"ids{i}", alpha_masks=masks)
        shadow = scene.record_occlusion(1, rays="short", occluded=f"flag{i}", alpha_masks=masks)
        builder.append_native(closest, admission="explicit")
        builder.append_native(shadow, admission="explicit")
    return builder.compile()


def array(values, dtype=ti.f32):
    data = np.array(values, np.float32 if dtype == ti.f32 else np.int32)
    result = ti.ndarray(dtype, data.shape)
    result.from_numpy(data)
    return result


def material(base_alpha):
    sampler = ti.hardware.sampling.SamplerConfig(min_filter="nearest", mag_filter="nearest", mip_filter="linear")
    image = ti.Texture(ti.Format.rgba8, (4, 8), mip_levels=2, sampler=sampler)
    for level, column, value in ((0, 3, base_alpha), (1, 1, 204)):
        data = np.full((*image.mip_shape(level), 4), 255, np.uint8)
        data[0, column, 3] = value
        pixels = ti.Vector.ndarray(4, ti.u8, image.mip_shape(level))
        pixels.from_numpy(data)
        image.from_ndarray(pixels, mip_level=level)
    return image


def run(provider, archive=None):
    xy = [(0, 0), (1, 0), (0, 1)]
    vertices = array([(x, y, z) for z in (1, 0) for x, y in xy])
    indices = array([[0, 1, 2], [3, 4, 5]], ti.i32)
    # The front interpolates UV = (x, y). The back always samples a solid texel.
    patch = ti.Vector.ndarray(4, ti.u8, (1, 1))
    image = material(51)
    args = dict(
        rays=array([[0.125, 0.375, 2, 0, 0, 0, -1, 3]]),
        short=array([[0.125, 0.375, 2, 0, 0, 0, -1, 1.5]]),
        uvs=array(xy + [(0.75, 0.75)] * 3),
        patch=patch,
        alpha=ti.ndarray(ti.f32, len(LODS)),
    )
    for i in range(len(LODS)):
        args[f"hits{i}"] = ti.ndarray(ti.f32, (1, 4))
        args[f"ids{i}"] = ti.ndarray(ti.i32, (1, 4))
        args[f"flag{i}"] = ti.ndarray(ti.i32, 1)

    with provider.triangle_scene(vertices, indices) as scene, closing(build_graph(scene)) as graph:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan(
                "cutout",
                graph,
                source_bindings=dict(image=image),
                resource_bindings={
                    scene: dict(vertices="vertices", indices="indices"),
                    image: dict(pixels_0="base", pixels_1="level1"),
                },
            )
            module.archive(str(archive))

        def replay(bound, value):
            patch.from_numpy(np.array([[[255, 255, 255, value]]], np.uint8))
            graph.submit(bound).wait()
            rows = []
            for i, alpha in enumerate(args["alpha"].to_numpy()):
                primitive = args[f"ids{i}"].to_numpy()[0, 0]
                distance = args[f"hits{i}"].to_numpy()[0, 0]
                flag = args[f"flag{i}"].to_numpy()[0]
                rows.append((LODS[i], float(alpha), int(primitive), float(distance), int(flag)))
            return rows, tuple(s.last_path for s in graph.execution_stats().segments)

        original = graph.bind(dict(args, image=image))
        first = replay(original, 204)
        edited = replay(original, 51)
        replacement = graph.bind(dict(args, image=material(255)))
        return first, edited, replay(replacement, 51), replay(original, 204)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=ti.cuda, enable_fallback=False)
    with ti.hardware.ray.load_optix_provider(required_features=("alpha_mask_lod",)) as provider:
        print(provider.identity)
        frames = run(provider, args.archive)
        for name, (rows, paths) in zip(("Initial", "Edit mip 1", "Replace", "Restore original"), frames):
            print(name, paths)
            for row in rows:
                print(*row)


if __name__ == "__main__":
    main()
