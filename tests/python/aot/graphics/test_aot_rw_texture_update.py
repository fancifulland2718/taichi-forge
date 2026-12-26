"""Use the same non-square texture across sampled and storage dispatches."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import rw_texture, texture_feedback
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_rw_texture_update(tmp_path):
    arch = "cpu" if ti.cfg.arch == ti.cpu else ti.cfg.arch.name
    archive = tmp_path / "update.tcm"
    reference = [
        [31, 35, 12, 27.5, 3, 5, 31, 0, 0, 1],
        [35, 34, 12, 27.25, 3, 5, 35, 0, 0, 1],
        [34, 34, 12, 27.25, 3, 5, 34, 0, 0, 1],
    ]
    eager, recorded = rw_texture.run(eager=True), rw_texture.run(archive)
    if arch == "cuda":
        assert recorded[1][2] == recorded[2][2] == ("cuda_exact_replay",)
    for frames in (eager, recorded):
        assert [delta for delta, _, _ in frames] == [4, -1, 0]
        for (_, values, paths), expected in zip(frames, reference):
            assert paths
            np.testing.assert_allclose(values, expected, atol=1e-4, rtol=0)

    ti.reset()
    _probe(arch, archive)


def _probe(arch, archive):
    probe = Path(__file__).with_name("rw_texture_update_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    assert "cleanup failed" not in log and "Validation Error" not in log, log


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_rw_texture_rebind():
    @ti.kernel
    def inspect_pixels(image: ti.types.texture(2), pixels: ti.types.ndarray(ti.f32, 2)):
        for x, y in pixels:
            pixels[x, y] = image.fetch(ti.Vector([x, y]), 0).x

    first, other = rw_texture.make_image(), rw_texture.make_image(100)
    wrong = ti.Texture(ti.Format.rgba32f, (3, 5))
    delta, output = ti.ndarray(ti.f32, 1), ti.ndarray(ti.f32, 10)
    with pytest.raises(ti.TaichiRuntimeError, match="format mismatch"):
        rw_texture.update(wrong, delta, output)
    with closing(rw_texture.make_graph()) as graph:
        bound = graph.bind(dict(sampled=first, writable=first, delta=delta, output=output))
        for image, change, before in ((first, 4, 31), (other, 2, 131), (first, -1, 35)):
            bound.update(sampled=image, writable=image)
            revision = bound.revision
            with pytest.raises(ti.TaichiRuntimeError, match="wrong format"):
                bound.update(writable=wrong)
            assert bound.revision == revision
            delta.fill(change)
            graph.submit(bound).wait()
            np.testing.assert_array_equal(output.to_numpy()[:2], [before, before + change])
            if ti.cfg.arch == ti.cuda and change == -1:
                assert graph.execution_stats().segments[0].last_path == "cuda_exact_replay"

        pixels = ti.ndarray(ti.f32, (3, 5))
        for image, offset, value in ((first, 0, 34), (other, 100, 133)):
            inspect_pixels(image, pixels)
            expected = np.fromfunction(lambda x, y: offset + 10 * y + x, (3, 5))
            expected[1, 3] = value
            np.testing.assert_array_equal(pixels.to_numpy(), expected)

        ti.reset()
        with pytest.raises(ti.TaichiRuntimeError, match="before ti.reset"):
            graph.submit(bound).wait()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_texture_feedback(tmp_path):
    from tests.python.aot.graphics.rw_texture_update_probe import check_feedback

    arch = "cpu" if ti.cfg.arch == ti.cpu else ti.cfg.arch.name
    for dim, rgba in ((3, False), (3, True), (2, True)):
        archive = tmp_path / f"feedback-{dim}-{rgba}.tcm"
        for eager in (True, False):
            previous = None
            frames = texture_feedback.run(dim, rgba=rgba, eager=eager, archive=None if eager else archive)
            for index, (values, paths) in enumerate(frames):
                previous = check_feedback(values.tolist(), dim, rgba, 0, previous)
                if not eager and arch == "cuda" and index:
                    assert paths == ("cuda_exact_replay",)
        _probe(arch, archive)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_texture_feedback_rebind():
    from tests.python.aot.graphics.rw_texture_update_probe import check_feedback

    shape, fmt = (3, 4, 5), ti.Format.rgba32f
    ops = texture_feedback.kernels(shape, fmt)
    seed, _, filter_into, _ = ops
    out = ti.ndarray(ti.f32, 27)
    pairs = {}
    for bias in (0, 100):
        a, b = ti.Texture(fmt, shape), ti.Texture(fmt, shape)
        seed(a, bias)
        seed(b, bias + 1000)
        pairs[bias] = texture_feedback.views(a, b)
    with pytest.raises(RuntimeError, match="alias"):
        filter_into(a, a, out)
    with closing(texture_feedback.make_graph(ops, 3, fmt)) as graph:
        bound = graph.bind(dict(pairs[0], out=out))
        previous = {}
        for bias in (0, 100, 0, 100):
            bound.update(**pairs[bias])
            revision = bound.revision
            out.fill(-1)
            for invalid, error in (
                (pairs[bias]["read_a"], "alias"),
                (ti.Texture(fmt, (3, 4)), "dimensionality"),
                (ti.Texture(ti.Format.r32f, shape), "format"),
            ):
                with pytest.raises(ti.TaichiRuntimeError, match=error):
                    bound.update(write_b=invalid)
                with pytest.raises(ti.TaichiRuntimeError, match=error):
                    graph.run(dict(pairs[bias], write_b=invalid, out=out))
                assert bound.revision == revision and out.to_numpy().tolist() == [-1] * 27
            graph.submit(bound).wait()
            previous[bias] = check_feedback(out.to_numpy().tolist(), 3, True, bias, previous.get(bias))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_sampling_boundaries():
    @ti.kernel
    def inspect(image: ti.types.texture(3), out: ti.types.ndarray(ti.f32, 1)):
        out[0] = image.sample_lod(ti.Vector([-0.125, 0.375, 0.5]), 0.0).x
        out[1] = image.fetch(ti.Vector([2, 1, 2]), 0).x
        out[2] = image.fetch(ti.Vector([-1, 1, 2]), 0).x
        out[3] = image.fetch(ti.Vector([2, 1, 2]), 1).w
        out[4] = image.sample_lod(ti.Vector([-1e-20, 0.375, 0.5]), 0).x

    shape = (3, 4, 5)
    pixels = ti.ndarray(ti.f32, shape)
    pixels.from_numpy(np.fromfunction(lambda x, y, z: 100 * x + 10 * y + z, shape, dtype=np.float32))
    out = ti.ndarray(ti.f32, 5)
    config = ti.hardware.sampling.SamplerConfig
    # -1/8 * 3 - 1/2 = -7/8, between texels 212 and 12.
    for sampler, expected in (
        (config(), 187),
        (config(address_mode_u="clamp_to_edge"), 12),
        (config(min_filter="nearest", mag_filter="nearest"), 212),
    ):
        image = ti.Texture(ti.Format.r32f, shape, sampler=sampler)
        image.from_ndarray(pixels)
        inspect(image, out)
        values = out.to_numpy()
        assert values[0] == pytest.approx(expected, abs=1e-4)
        assert values[1:4].tolist() == [212, 0, 0]
        if sampler.min_filter == "nearest":
            assert values[4] == 212


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_texture_upload_and_contract():
    @ti.kernel
    def inspect(image: ti.types.texture(2), out: ti.types.ndarray(ti.f32, 1)):
        p = image.fetch(ti.Vector([1, 2]), 0)
        for c in ti.static(range(4)):
            out[c] = p[c]

    shape = (2, 3)
    fmt = ti.Format.rgba32f
    image = ti.Texture(fmt, shape)
    rgba = ti.Vector.ndarray(4, ti.f32, shape)
    data = np.arange(24, dtype=np.float32).reshape(*shape, 4)
    rgba.from_numpy(data)
    image.from_ndarray(rgba)
    for invalid in (ti.ndarray(ti.f32, shape), ti.Vector.ndarray(4, ti.i32, shape),
                    ti.Vector.ndarray(4, ti.f32, shape[::-1])):
        with pytest.raises(RuntimeError, match="packed f32"):
            image.from_ndarray(invalid)
    out = ti.ndarray(ti.f32, 4)
    inspect(image, out)
    np.testing.assert_array_equal(out.to_numpy(), data[1, 2])

    with pytest.raises(ValueError, match="2D/3D"):
        ti.Texture(fmt, (2,))
    with pytest.raises(ValueError, match="r32f"):
        ti.Texture(ti.Format.rgba8, shape)
    with pytest.raises(ValueError, match="mip chains"):
        ti.Texture(fmt, shape, mip_levels=2)
    with pytest.raises(OverflowError, match="overflow"):
        ti.Texture(fmt, (1 << 30, 1 << 30, 16))
    for unsupported in (dict(min_filter="nearest"), dict(address_mode_v="mirrored_repeat"),
                        dict(min_lod=0.5), dict(max_anisotropy=1.00000001), dict(mip_filter="linear")):
        with pytest.raises(ValueError, match="CPU textures"):
            ti.Texture(fmt, shape, sampler=ti.hardware.sampling.SamplerConfig(**unsupported))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_rw_texture_byte_offsets():
    @ti.kernel
    def write(image: ti.types.rw_texture(3, fmt=ti.Format.rgba32f), out: ti.types.ndarray(ti.f32, 1)):
        # Either index would wrap to the first texel after an unchecked i32 shift.
        for z in ti.static((1 << 28, -(1 << 28))):
            p = ti.Vector([0, 0, z])
            out[ti.static(int(z < 0))] = image.load(p).w
            image.store(p, ti.Vector([0.0, 0.0, 0.0, 23.0]))

    @ti.kernel
    def inspect(image: ti.types.texture(3), out: ti.types.ndarray(ti.f32, 1)):
        out[2] = image.fetch(ti.Vector([0, 0, 0]), 0).w

    seed, *_ = texture_feedback.kernels((3, 4, 5), ti.Format.rgba32f)
    image = ti.Texture(ti.Format.rgba32f, (3, 4, 5))
    out = ti.ndarray(ti.f32, 3)
    seed(image, 7)
    write(image, out)
    inspect(image, out)
    assert out.to_numpy().tolist() == [0, 0, 7]


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_rw_texture_rejects_unsafe_bindings_before_dispatch():
    @ti.kernel
    def copy_texel(src: ti.types.texture(2), dst: ti.types.rw_texture(2, fmt=ti.Format.r32f)):
        xy = ti.Vector([1, 3])
        dst.store(xy, src.fetch(xy, 0))

    @ti.kernel
    def reversed_args(dst: ti.types.rw_texture(2, fmt=ti.Format.r32f), src: ti.types.texture(2)):
        xy = ti.Vector([1, 3])
        dst.store(xy, src.fetch(xy, 0))

    source = rw_texture.make_image()
    for kernel in (copy_texel, reversed_args):
        with pytest.raises(RuntimeError, match="alias"):
            kernel(source, source)
    invalid_targets = [(source, "alias")]
    if ti.cfg.arch == ti.cuda:
        mipped = ti.Texture(ti.Format.r32f, (3, 5), mip_levels=2)
        with pytest.raises(RuntimeError, match="single-level"):
            copy_texel(source, mipped)
        invalid_targets.append((mipped, "single-level"))

    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    sampled = arg(kind.TEXTURE, "src", ndim=2)
    writable = arg(kind.RWTEXTURE, "dst", ndim=2, fmt=ti.Format.r32f)
    output = ti.ndarray(ti.f32, 1)
    output.fill(-1)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(rw_texture.before, sampled, arg(kind.NDARRAY, "output", ti.f32, ndim=1))
    builder.dispatch(copy_texel, sampled, writable)
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        with pytest.raises(ti.TaichiRuntimeError, match="alias"):
            module.add_execution_plan(
                "invalid", graph, source_bindings=dict(src=source, dst=source),
                resource_bindings={source: dict(pixels="pixels")},
            )
        assert not module._exported_kernels
        for target, message in invalid_targets:
            with pytest.raises(RuntimeError, match=message):
                graph.run(dict(src=source, dst=target, output=output))
            # A rejected second dispatch must not run the first one.
            assert output.to_numpy()[0] == -1
        target = rw_texture.make_image(100)
        graph.run(dict(src=source, dst=target, output=output))
        assert output.to_numpy()[0] == 31
        output.fill(-1)
        rw_texture.before(target, output)
        assert output.to_numpy()[0] == 31
