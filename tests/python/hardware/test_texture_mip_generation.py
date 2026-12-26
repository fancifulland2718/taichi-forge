"""Generate and replace the coarse levels of one managed CPU, CUDA or Vulkan texture."""

from contextlib import closing

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_generate_mips_odd_edges_and_regenerate_from_middle():
    # The last block spans x=8..10 and y=2..4. Its corner contributes 162/9.
    base = np.zeros((11, 5), np.float32)
    base[0, 0], base[1, 4], base[4, 2] = 16, 48, 36
    base[10, 0], base[10, 4] = 72, 162
    expected = (
        base,
        np.array([[4, 8], [0, 0], [0, 6], [0, 0], [12, 18]], np.float32),
        np.array([[3], [6]], np.float32),
        np.array([[4.5]], np.float32),
    )
    tex = ti.Texture(ti.Format.r32f, base.shape, mip_levels=len(expected))
    pixels = ti.ndarray(ti.f32, base.shape)
    pixels.from_numpy(base)  # generate_mips takes logical [x, y] on all three backends.
    tex.generate_mips(pixels)

    @ti.kernel
    def fetch(image: ti.types.texture(2), level: ti.i32, out: ti.types.ndarray(ti.f32, 2)):
        for x, y in out:
            out[x, y] = image.fetch(ti.Vector([x, y]), level).x

    def check_levels():
        for level, reference in enumerate(expected):
            out = ti.ndarray(ti.f32, tex.mip_shape(level))
            fetch(tex, level, out)
            np.testing.assert_allclose(out.to_numpy(), reference, rtol=0, atol=1e-6)

    check_levels()
    # A constant also has the same raw upload order on Vulkan and CUDA.
    middle = ti.ndarray(ti.f32, tex.mip_shape(1))
    middle.fill(-12)
    tex.from_ndarray(middle, mip_level=1)
    tex.generate_mips(source_level=1)
    for reference in expected[1:]:
        reference.fill(-12)
    check_levels()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_generate_mips_rejects_invalid_sources():
    tex = ti.Texture(ti.Format.r32f, (11, 5), mip_levels=4)
    with pytest.raises(ValueError):
        tex.generate_mips(ti.ndarray(ti.f32, tex.shape[::-1]))
    with pytest.raises(TypeError):
        tex.generate_mips(source_level=True)
    for level in (-1, tex.mip_levels - 1, tex.mip_levels):
        with pytest.raises(ValueError):
            tex.generate_mips(source_level=level)

    # A populated source alone leaves a hole in the finer levels.
    middle = ti.ndarray(ti.f32, tex.mip_shape(1))
    middle.fill(7)
    tex.from_ndarray(middle, mip_level=1)
    with pytest.raises(RuntimeError, match="initialization"):
        tex.generate_mips(source_level=1)
    with pytest.raises(ValueError, match="r32f"):
        ti.Texture(ti.Format.rgba8, (11, 5), mip_levels=2).generate_mips()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_generate_mips_after_drawing_intermediate_level():
    from taichi_forge.examples.graph.texture_mip_generation import sample
    from tests.python.hardware.test_hardware_graphics import _triangle_pipeline

    image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=4)
    base = ti.ndarray(ti.f32, image.shape)
    base.fill(17.0)
    image.generate_mips(base)
    gfx = ti.hardware.graphics
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    symbol = arg(kind.TEXTURE, "image", ndim=2)
    with _triangle_pipeline() as pipeline:
        draw = pipeline.pass_draw(gfx.Draw(3), vertex_buffers={0: "vertices"})
        render = pipeline.record_pass(
            (draw,),
            colors=(gfx.ColorAttachment("image", mip_level=1, clear_value=(1, 0, 0, 1)),),
            viewport=(0, 0, 2, 2),
        )
        builder = ti.graph.GraphBuilder()
        builder.append_native(render)
        builder.generate_mips(symbol, shape=image.shape, mip_levels=4, source_level=1)
        builder.dispatch(sample, symbol, arg(kind.NDARRAY, "output", ti.f32, ndim=1))
        with closing(builder.compile()) as graph:
            vertices = ti.ndarray(ti.f32, 15)
            output = ti.ndarray(ti.f32, 5)
            bound = graph.bind(dict(image=image, vertices=vertices, output=output))
            for value in (5, 9):
                vertices.from_numpy(
                    np.array([v for x, y in ((-1, -1), (3, -1), (-1, 3)) for v in (x, y, value, 0, 0)], np.float32)
                )
                graph.submit(bound).wait()
                np.testing.assert_allclose(output.to_numpy(), [17, 17, value, 1, (value + 1) / 2], atol=1e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_generate_mips_external_base_rebind_and_capacity():
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    builder = ti.graph.GraphBuilder()
    builder.generate_mips(
        arg(kind.TEXTURE, "image", ndim=2),
        arg(kind.NDARRAY, "base", ti.f32, ndim=2),
        shape=(9, 3),
        mip_levels=2,
    )

    @ti.kernel
    def last(image: ti.types.texture(2)) -> ti.f32:
        return image.fetch(ti.Vector([3, 0]), 1).x

    with closing(builder.compile()) as graph:
        image = ti.Texture(ti.Format.r32f, (9, 3), mip_levels=2)
        base = ti.ndarray(ti.f32, (9, 3))
        base.fill(13.0)
        image.from_ndarray(base)
        image.generate_mips()
        np.testing.assert_allclose(last(image), 13, rtol=1e-6)
        with pytest.raises((ValueError, RuntimeError), match="shape|matching"):
            graph.bind(dict(image=image, base=ti.ndarray(ti.f32, (8, 3))))
        with pytest.raises((ValueError, RuntimeError), match="matching|mip"):
            graph.bind(dict(image=ti.Texture(ti.Format.r32f, (9, 3), mip_levels=3), base=base))
        bound = graph.bind(dict(image=image, base=base))
        other = ti.Texture(ti.Format.r32f, (9, 3), mip_levels=2)
        base.fill(17.0)
        graph.submit(bound).wait()
        base.fill(1e38)
        graph.run(dict(image=other, base=base))
        np.testing.assert_allclose(last(other), 1e38, rtol=1e-6)
        np.testing.assert_allclose(last(image), 17, rtol=1e-6)
        base.fill(-4.0)
        graph.submit(bound).wait()
        np.testing.assert_allclose(last(image), -4, rtol=1e-6)
