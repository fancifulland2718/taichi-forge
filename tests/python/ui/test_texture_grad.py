"""CUDA sampled textures use normalized, caller-supplied derivatives."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.examples.graph import texture_grad
from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_sample_grad_direction_and_mip_update():
    default, _ = texture_grad.run(1)
    np.testing.assert_allclose(default[:, 0], [1, 5, 9, 20, 30, 30], atol=1e-5)
    try:
        rows, paths = texture_grad.run(8)
    except RuntimeError as error:
        if ti.cfg.arch == ti.vulkan and ("anisotropy is not enabled" in str(error) or "max_anisotropy" in str(error)):
            pytest.skip("Vulkan device does not support 8x anisotropy")
        raise
    np.testing.assert_allclose(rows[:4, 0], [1, 5, 9, 20], atol=1e-5)
    for result in (rows, default):
        np.testing.assert_allclose(result[:, 1], [5, 5, 9, 9, 9, 9])
        np.testing.assert_allclose(result[:, 2], result[:, 1], atol=1e-5)
        np.testing.assert_allclose(result[:, 3], 10)
    # Crossing the stripe averages in dark texels. The tap pattern is hardware-dependent.
    across, along = rows[-2:, 0]
    assert 0 <= across < along - 0.25 and abs(along - 1) < 0.1
    if ti.cfg.arch == ti.cuda:
        assert paths == ("cuda_exact_replay",)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_sample_grad_device_footprints_and_graph_replay():
    image = ti.Texture(ti.Format.r32f, (16, 8), mip_levels=4)
    for level in range(image.mip_levels):
        shape = image.mip_shape(level)
        x, y = np.indices(shape, dtype=np.float32)
        pixels = ti.ndarray(ti.f32, shape)
        pixels.from_numpy(100 * level + 10 * x + y)
        image.from_ndarray(pixels, mip_level=level)

    @ti.kernel
    def directions(step: ti.types.ndarray(ti.f32, 1), gradients: ti.types.ndarray(ti.f32, 2)):
        # Activate exactly one of du/dx, dv/dx, du/dy and dv/dy per row.
        for i, j in ti.ndrange(4, 4):
            gradients[i, j] = step[0] if i == j else 0.0

    @ti.kernel
    def sample(tex: ti.types.texture(2), gradients: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 1)):
        for i in range(4):
            dx = ti.Vector([gradients[i, 0], gradients[i, 1]])
            dy = ti.Vector([gradients[i, 2], gradients[i, 3]])
            out[i] = tex.sample_grad(ti.Vector([0.375, 0.25]), dx, dy).x

    step = ti.ndarray(ti.f32, 1)
    gradients = ti.ndarray(ti.f32, (4, 4))
    output = ti.ndarray(ti.f32, 4)
    # Bilinear samples of the four ramps at uv * mip_shape - 0.5.
    levels = np.array([56.5, 125.5, 210.0, 302.5], np.float32)

    def check(u_level):
        # Equal normalized steps span twice as many texels in U as in V.
        u, v = levels[u_level], levels[u_level - 1]
        np.testing.assert_allclose(output.to_numpy(), [u, v, u, v], rtol=0, atol=1e-5)

    for size, u_level in ((0.125, 1), (0.5, 3)):
        step.fill(size)
        directions(step, gradients)
        sample(image, gradients, output)
        check(u_level)

    builder = ti.graph.GraphBuilder()
    slopes = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "gradients", ti.f32, ndim=2)
    builder.dispatch(directions, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "step", ti.f32, ndim=1), slopes)
    builder.dispatch(
        sample,
        ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
        slopes,
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=1),
    )
    graph = builder.compile()
    bound = graph.bind(dict(image=image, gradients=gradients, step=step, output=output))
    for index, (size, u_level) in enumerate(((0.125, 1), (0.25, 2), (0.5, 3), (0.125, 1))):
        step.fill(size)
        graph.run(bound)
        check(u_level)
        if index:
            (segment,) = graph.execution_stats().segments
            assert segment.dispatch_count == 2
            assert segment.last_path == "cuda_exact_replay"
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_sample_grad_rgba8_linear_clamps_and_exact_fetch():
    sampler = ti.hardware.sampling.SamplerConfig(mip_filter="linear", min_lod=0.5, max_lod=1.5)
    image = ti.Texture(ti.Format.rgba8, (16, 8), mip_levels=3, sampler=sampler)
    colors = np.array([[240, 64, 16, 80], [24, 160, 72, 32], [128, 0, 200, 208]], np.uint8)
    for level, color in enumerate(colors):
        shape = image.mip_shape(level)
        pixels = ti.Vector.ndarray(4, ti.u8, shape)
        pixels.from_numpy(np.broadcast_to(color, (*shape, 4)).copy())
        image.from_ndarray(pixels, mip_level=level)

    @ti.kernel
    def sample(tex: ti.types.texture(2), out: ti.types.ndarray(ti.f32, 2)):
        uv = ti.Vector([0.5, 0.5])
        zero = ti.Vector([0.0, 0.0])
        # Footprints of one and four texels request levels zero and two.
        fine = tex.sample_grad(uv, ti.Vector([0.0625, 0.0]), zero)
        coarse = tex.sample_grad(uv, zero, ti.Vector([0.0, 0.5]))
        low = tex.sample_lod(uv, 0.0)
        high = tex.sample_lod(uv, 2.0)
        first = tex.fetch(ti.Vector([0, 0]), 0)
        last = tex.fetch(ti.Vector([0, 0]), 2)
        for c in ti.static(range(4)):
            out[0, c] = fine[c]
            out[1, c] = coarse[c]
            out[2, c] = low[c]
            out[3, c] = high[c]
            out[4, c] = first[c]
            out[5, c] = last[c]

    result = ti.ndarray(ti.f32, (6, 4))
    sample(image, result)
    first, middle, last = colors.astype(np.float32) / 255
    low, high = (first + middle) / 2, (middle + last) / 2
    np.testing.assert_allclose(result.to_numpy(), [low, high, low, high, first, last], atol=1e-6)
