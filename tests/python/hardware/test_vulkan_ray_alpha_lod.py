"""Filter triangle candidates with the selected alpha mip during traversal."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_ray_alpha_lod_replay():
    ray = ti.hardware.ray
    if not ray.is_available():
        pytest.skip("Vulkan ray query is unavailable")

    @ti.func
    def accept(hit: ti.template(), image: ti.template(), lod: ti.template()):
        uv = ti.Vector([hit.barycentric_u, hit.barycentric_v])
        return hit.primitive_index == 1 or image.sample_lod(uv, ti.cast(lod, ti.f32)).w >= 0.5

    @ti.kernel
    def trace(
        scene: ti.types.acceleration_structure(),
        image: ti.types.texture(2),
        result: ti.types.ndarray(ti.f32, ndim=2),
    ):
        for lod in range(2):
            origin = ti.Vector([0.125, 0.375, 2.0])
            direction = ti.Vector([0.0, 0.0, -1.0])
            nearest = scene.trace_closest_filtered(origin, direction, accept, args=(image, lod), t_max=3.0)
            shadow = scene.trace_any_filtered(origin, direction, accept, args=(image, lod), t_max=1.5)
            result[lod, 0] = nearest.primitive_index
            result[lod, 1] = nearest.t
            result[lod, 2] = shadow.hit

    vertices = ti.ndarray(ti.f32, (6, 3))
    indices = ti.ndarray(ti.i32, (2, 3))
    vertices.from_numpy(np.array([(x, y, z) for z in (1, 0) for x, y in ((0, 0), (1, 0), (0, 1))], np.float32))
    indices.from_numpy(np.arange(6, dtype=np.int32).reshape(2, 3))
    sampler = ti.hardware.sampling.SamplerConfig(min_filter="nearest", mag_filter="nearest", mip_filter="linear")
    image = ti.Texture(ti.Format.rgba8, (4, 8), mip_levels=2, sampler=sampler)
    base = np.full((4, 8, 4), 255, np.uint8)
    level1 = np.full((2, 4, 4), 255, np.uint8)
    base[0, 3, 3] = 51
    level1[0, 1, 3] = 204
    sources = [ti.Vector.ndarray(4, ti.u8, shape=n) for n in (32, 8)]

    def upload(level, rgba):
        # Vulkan buffer copies expect x to vary fastest within each row.
        sources[level].from_numpy(rgba.transpose(1, 0, 2).copy().reshape(-1, 4))
        ti.hardware.image.VulkanBufferToImageRecording(
            image_region=ti.hardware.image.VulkanImageRegion(mip_level=level)
        ).execute(dict(source=sources[level], destination=image))

    upload(0, base)
    upload(1, level1)
    result = ti.ndarray(ti.f32, (2, 3))
    builder = ti.graph.GraphBuilder()
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    builder.dispatch(
        trace,
        arg(kind.ACCELERATION_STRUCTURE, "scene"),
        arg(kind.TEXTURE, "image", ndim=2),
        arg(kind.NDARRAY, "result", ti.f32, ndim=2),
    )
    with ray.TriangleBLAS(vertices, indices) as blas:
        with ray.InstanceTLAS([ray.RayInstance(blas)]) as scene, closing(builder.compile()) as graph:
            bound = graph.bind(dict(scene=scene, image=image, result=result))
            graph.run(bound)
            np.testing.assert_allclose(result.to_numpy(), [[1, 2, 0], [0, 1, 1]], atol=1e-6)
            level1[0, 1, 3] = 51
            upload(1, level1)
            graph.run(bound)
            np.testing.assert_allclose(result.to_numpy(), [[1, 2, 0], [1, 2, 0]], atol=1e-6)
