"""Explicit alpha-mask LOD for single-channel CUDA textures."""

from contextlib import ExitStack

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.hardware import _optix
from tests import test_utils
from tests.python.hardware.test_hardware_optix_alpha import _provider
from tests.python.hardware.test_hardware_optix_faces import _RAYS, _TRIANGLES, _array, _geometry


def test_optix_alpha_lod_rejects_invalid_values():
    for lod in (True, -0.5, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError), match="lod|LOD"):
            ti.hardware.ray.OptixAlphaMask("uvs", "alpha", channel=0, lod=lod)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_optix_alpha_normalized_channel_and_instance_lod():
    ray = ti.hardware.ray
    with ExitStack() as stack:
        provider = stack.enter_context(_provider())
        vertices, indices = _geometry(_TRIANGLES[:1])
        gas = stack.enter_context(provider.triangle_gas(vertices, indices))
        back = ray.OptixRayInstance(gas, transform=(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -1))
        scene = stack.enter_context(provider.instance_scene((ray.OptixRayInstance(gas), back)))
        args = dict(
            rays=_array(_RAYS[[2]], ti.f32),
            hits=ti.ndarray(ti.f32, (1, 4)),
            hit_indices=ti.ndarray(ti.i32, (1, 4)),
            uvs=_array([[0, 0], [1, 0], [0, 1]], ti.f32),
        )
        base = ti.Vector.ndarray(4, ti.u8, (2, 4))
        base.from_numpy(np.tile(np.array([255, 51, 255, 255], np.uint8), (2, 4, 1)))
        texture = ti.Texture(ti.Format.rgba8, (2, 4))
        texture.from_ndarray(base)
        low = ray.OptixAlphaMask("uvs", "image", channel=1)
        high = ray.OptixAlphaMask("uvs", "image", channel=1, lod=1)

        def trace(image, masks):
            query = scene.record_typed(1, alpha_masks=masks)
            query.prepare_graph_execute(dict(args, image=image))()
            ti.sync()
            return args["hit_indices"].to_numpy()[0].tolist()

        # Single-level UNORM works with the original float-returning adapter.
        assert trace(texture, (low, None)) == [0, 1, 0, 1]
        chain = ti.Texture(ti.Format.rgba8, (2, 4), mip_levels=2)
        chain.from_ndarray(base)
        level = ti.Vector.ndarray(4, ti.u8, (1, 2))
        level.fill(255)
        chain.from_ndarray(level, mip_level=1)
        if "alpha_mask_lod" in provider.identity["supported_features"]:
            assert trace(chain, (low, high)) == [0, 1, 0, 1]
            assert trace(chain, (high, low)) == [0, 0, 0, 1]
        else:
            with pytest.raises(RuntimeError, match="LOD"):
                trace(chain, (low, high))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_optix_alpha_lod_any_hit_and_face_rules(monkeypatch):
    with ExitStack() as stack:
        provider = stack.enter_context(_provider())
        required = _optix._ALPHA_MASK_LOD | _optix._FACE_FILTER_TYPED | _optix._FACE_FILTER_ALPHA
        if int(provider.identity["feature_bits"]) & required != required:
            pytest.skip("OptiX adapter lacks alpha LOD or combined face filtering")

        vertices, indices = _geometry(_TRIANGLES[:1])
        scene = stack.enter_context(provider.triangle_scene(vertices, indices))
        # Both rays cross the triangle, first from the front and then from the back.
        ids = ti.ndarray(ti.u32, (2, 4))
        args = dict(
            rays=_array(_RAYS[[2, 0]], ti.f32),
            hits=ti.ndarray(ti.f32, (2, 4)),
            hit_indices=ids,
            uvs=_array([[0, 0], [1, 0], [0, 1]], ti.f32),
        )
        mask = ti.hardware.ray.OptixAlphaMask("uvs", "alpha", channel=0, lod=1.0)
        both = scene.record_typed(2, alpha_masks=(mask,), any_hit=True)
        front = scene.record_typed(2, alpha_masks=(mask,), any_hit=True, face_rules=("front_only",))

        for fmt, dtype, opaque, low, high in (
            (ti.Format.r8, ti.u8, 255, 127, 128),
            (ti.Format.r32f, ti.f32, 1.0, 0.25, 0.5),
        ):
            image = ti.Texture(fmt, (8, 4), mip_levels=2)
            base = ti.ndarray(dtype, image.shape)
            base.fill(opaque)
            image.from_ndarray(base)
            with pytest.raises(RuntimeError, match="initialization"):
                both.prepare_graph_execute(dict(args, alpha=image))
            level = ti.ndarray(dtype, image.mip_shape(1))
            level.fill(high)
            image.from_ndarray(level, mip_level=1)
            bindings = dict(args, alpha=image)
            any_hit = both.prepare_graph_execute(bindings)
            front_hit = front.prepare_graph_execute(bindings)
            # Keep level zero opaque and reuse both prepared queries across updates.
            for value, accepted in ((low, 0), (high, 1), (low, 0)):
                level.fill(value)
                image.from_ndarray(level, mip_level=1)
                for execute, back in ((any_hit, accepted), (front_hit, 0)):
                    execute()
                    ti.sync()
                    np.testing.assert_array_equal(ids.to_numpy()[:, 3], [accepted, back])

            if fmt == ti.Format.r8:
                for channel, lod, error in ((1, 1.0, "channel"), (0, 2.0, "lod|LOD")):
                    invalid = ti.hardware.ray.OptixAlphaMask("uvs", "alpha", channel=channel, lod=lod)
                    with pytest.raises((ValueError, RuntimeError), match=error):
                        scene.record_typed(2, alpha_masks=(invalid,)).prepare_graph_execute(bindings)
                with monkeypatch.context() as patched:
                    info = provider._loaded.api.info
                    patched.setattr(info, "features", int(info.features) & ~_optix._ALPHA_MASK_LOD)
                    with pytest.raises(RuntimeError, match="LOD"):
                        scene.record_typed(2, alpha_masks=(mask,)).prepare_graph_execute(bindings)
