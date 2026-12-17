"""Ordinary CGraph bindings share the compiled kernel value and resource ABI."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import AotError, Runtime
from tests import test_utils


A, K = ti.graph.Arg, ti.graph.ArgKind


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_graph_matrix_and_vector_snapshots(tmp_path):
    rotation = ti.types.matrix(2, 2, ti.f32)
    shift = ti.types.vector(2, ti.f32)

    @ti.kernel
    def apply(r: rotation, dst: ti.types.ndarray(ti.f32, 2), d: shift):
        for i in range(32):
            p = ti.Vector([2 * i, 2 * i + 1]) / 8.0
            q = r @ p + d
            dst[i, 0], dst[i, 1] = q[0], q[1]

    b = ti.graph.GraphBuilder()
    b.dispatch(apply, A(K.MATRIX, "r", rotation), A(K.NDARRAY, "dst", ti.f32, ndim=2), A(K.MATRIX, "d", shift))
    module = ti.aot.Module()
    module.add_graph("move", b.compile())
    path = tmp_path / "affine"
    module.save(str(path))
    arch = ti.cfg.arch.name
    ti.reset()

    with Runtime(arch) as rt:
        graph = rt.load_module(str(path)).graph("move")
        out = rt.ndarray("f32", (32, 2))
        points = np.arange(64, dtype=np.float32).reshape(32, 2) / 8
        for r, d in [(((0, -1), (1, 0)), (2, 3)), (((-1, 0), (0, -1)), (-1, 0.5))]:
            expected = points @ np.array(r).T + d
            graph.run(dict(r=r, d=d, dst=out))
            rt.wait()
            np.testing.assert_array_equal(np.frombuffer(out.read(), np.float32).reshape(32, 2), expected)
            mutable = list(d)
            call = graph.bind(dict(dst=out, d=mutable, r=graph.value("r", np.array(r))))
            mutable[0] = 50
            with call.prepare() as prepared:
                for _ in range(2):
                    out.write(np.zeros_like(points))
                    prepared.run()
                    rt.wait()
                    np.testing.assert_array_equal(np.frombuffer(out.read(), np.float32).reshape(32, 2), expected)
        with pytest.raises(ValueError, match="shape"):
            graph.bind(dict(r=(1, 2, 3, 4), d=d, dst=out))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_graph_imported_texture_updates(tmp_path):
    @ti.kernel
    def fetch(tex: ti.types.texture(2), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = tex.fetch(ti.Vector([i % 32, i // 32]), 0)[0]

    b = ti.graph.GraphBuilder()
    b.dispatch(fetch, A(K.TEXTURE, "tex", ndim=2), A(K.NDARRAY, "dst", ti.f32, ndim=1))
    module = ti.aot.Module()
    module.add_graph("draw", b.compile())
    path = tmp_path / "image"
    module.save(str(path))

    texture = ti.Texture(ti.Format.r32f, (32, 16))
    src = ti.ndarray(ti.f32, shape=(32, 16))
    out = ti.ndarray(ti.f32, shape=512)
    src.fill(0.0)
    texture.from_ndarray(src)
    ti.sync()
    with ti.aot.borrow_runtime() as rt:
        graph = rt.load_module(str(path)).graph("draw")
        image = rt.import_texture(texture)
        dst = rt.import_ndarray(out)
        for args in (dict(tex=image, dst=dst), dict(dst=dst, tex=image)):
            call = graph.bind(args)
            with call.prepare() as prepared:
                for frame in range(3):
                    values = ((np.arange(512) % 64 + 64 * frame) / 256).astype(np.float32)
                    src.from_numpy(values.reshape(32, 16))
                    texture.from_ndarray(src)
                    for route in (call, prepared):
                        out.fill(-1)
                        ti.sync()
                        route.run()
                        rt.wait()
                        np.testing.assert_array_equal(out.to_numpy(), values)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_graph_texture_collection_in_standalone_runtime(tmp_path):
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if not caps.get("spirv_has_sampled_image_array_non_uniform_indexing") or caps.get(
        "max_sampled_texture_collection_size"
    ) < 4:
        pytest.skip("Vulkan device requires four dynamically indexed sampled images")

    @ti.kernel
    def fetch(images: ti.types.texture_collection(2, 4), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = images[i % 4].fetch(ti.Vector([i % 32, i // 32]), 0)[0]

    b = ti.graph.GraphBuilder()
    b.dispatch(fetch, A(K.TEXTURE_COLLECTION, "images", ndim=2, capacity=4), A(K.NDARRAY, "dst", ti.f32, ndim=1))
    module = ti.aot.Module(
        ti.vulkan, caps=["spirv_has_sampled_image_array_non_uniform_indexing", "max_sampled_texture_collection_size=4"]
    )
    module.add_graph("draw", b.compile())
    path = tmp_path / "atlas"
    module.save(str(path))
    ti.reset()

    with Runtime("vulkan") as rt:
        graph = rt.load_module(str(path)).graph("draw")
        out = rt.ndarray("f32", (512,))
        images = []
        for i in range(4):
            pixels = rt.ndarray("f32", (32, 16))
            pixels.write(np.full((32, 16), (i + 1) / 8, np.float32))
            images.append(rt.native_resource(
                "image", "sampled", parameters=dict(shape=[32, 16], format="r32f"), bindings=dict(pixels=pixels)
            ))
            pixels.close()

        def collection(members):
            return rt.native_resource(
                "image", "collection", parameters=dict(dimensions=2, image_count=len(members)),
                bindings={f"image_{i}": image for i, image in enumerate(members)},
            )

        for reverse in (False, True):
            table = collection(images[::-1] if reverse else images)
            call = graph.bind(dict(images=table, dst=out))
            expected = np.arange(1, 5, dtype=np.float32) / 8
            expected = np.tile(expected[::-1] if reverse else expected, 128)
            with call.prepare() as prepared:
                for route in (call, prepared, prepared):
                    out.write(np.zeros(512, np.float32))
                    route.run()
                    rt.wait()
                    np.testing.assert_array_equal(np.frombuffer(out.read(), np.float32), expected)
        with pytest.raises(AotError, match="capacity"):
            graph.bind(dict(images=collection(images[:3]), dst=out)).prepare()
