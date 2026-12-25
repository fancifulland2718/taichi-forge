"""Host graphics, sampled textures and resource validation."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import _shader_bytes

SAMPLED_TEXTURE_SOURCE = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        self.n, self.m = n, m
        scope = ti.experimental.ResourceScope(self)
        scope.output = scope.field(ti.f32, shape=(scope.dim('n'), scope.dim('m')))
    @ti.kernel
    def publish(self, image: ti.types.texture(2), gain: ti.f32):
        for i, j in self.output:
            self.output[i, j] = image.fetch(ti.Vector([i, j]), 0).x * gain
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.publish,
            ti.graph.Arg(ti.graph.ArgKind.TEXTURE, 'image', ndim=2),
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32),
            template_args={'self': self})
        return builder.compile()
"""


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_optix_host_graph_and_live_refit(tmp_path, monkeypatch):
    adapter = os.environ.get("TAICHI_FORGE_TEST_OPTIX_PROVIDER")
    library = os.environ.get("GP_OPTIX_LIBRARY")
    if not adapter or not library:
        pytest.skip("requires real OptiX adapter and vendor library")
    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.f32, shape=1)
    @ti.kernel
    def publish(self, hits: ti.types.ndarray(ti.f32, 2)):
        self.out[0] = hits[0, 0]
    def provider(self, adapter, library):
        return ti.hardware.ray.load_optix_provider(provider_path=adapter, library_path=library,
            required_features=('instances',))
    def scene(self, provider, geometry, transform):
        return provider.instance_scene([ti.hardware.ray.OptixRayInstance(geometry, transform=transform)])
''')
    output = tmp_path / "sdk"
    manifest = ti.aot.export_package(package.model, output, artifact_format="bc-library")
    assert manifest["version"] == 97
    result = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("aot_package_optix_probe.py")),
                             str(output), adapter, library], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_sampled_texture_inputs_preserve_live_data_and_bindings(tmp_path, monkeypatch):
    source_root = tmp_path / 'src'
    source_root.mkdir()
    package = _source_package(source_root, monkeypatch, SAMPLED_TEXTURE_SOURCE)
    output = tmp_path / 'forge_aot/texture'
    manifest = ti.aot.export_package(package.model, output, source_root=source_root, artifact_format='bc-library')
    assert manifest['version'] == 86
    entry = next(item for item in manifest['entries'].values() if item['arguments'][0]['name'] == 'image')
    assert entry['arguments'][0] == dict(name='image', kind='texture', ndim=2)
    shapes = [(3, 5), (4, 7)]
    expected = []
    for shape in shapes:
        model = package.Model(*shape)
        pixels = ti.ndarray(ti.f32, shape)
        pixels.from_numpy(np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1)
        image = ti.Texture(ti.Format.r32f, shape)
        image.from_ndarray(pixels)
        model.publish(image, 2.0)
        expected.append(model.output.to_numpy())
    np.savez(tmp_path / 'expected.npz', *expected)
    probe = tmp_path / 'consume.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc
        import json
        from pathlib import Path
        import sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package, ExecutionPlan
        from taichi_forge_runtime.aot._package_graph import Arg, ArgKind
        artifact = Path(sys.argv[1])
        expected = np.load(sys.argv[2])
        with Runtime('cuda') as runtime, load_package(runtime, artifact) as code:
            frames = []
            for index, shape in enumerate(((3, 5), (4, 7))):
                pixels = runtime.ndarray('f32', shape)
                pixels.write(np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1)
                image = runtime.native_resource('image', 'sampled',
                    parameters=dict(shape=shape, format='r32f', filter='nearest'), bindings=dict(pixels=pixels))
                model = code.host.Model(*shape)
                model.publish(image, 2.0)
                model.publish(image, 2.0)
                np.testing.assert_array_equal(model.output.to_numpy(), expected['arr_' + str(index)])
                graph = model.graph()
                call = graph.bind(dict(image=image, gain=2.0))
                call()
                np.testing.assert_array_equal(model.output.to_numpy(), expected['arr_' + str(index)])
                frames.append((model, pixels, image, graph, call))
            first, second = frames
            model, pixels, image, graph, old = first
            pixels.write(np.full(pixels.shape, 9, np.float32))
            upload = ExecutionPlan([dict(kind='native', provider='image', operation='upload', version=1,
                parameters={}, bindings=dict(image='image', pixels='pixels'))]).prepare(
                    code._module, dict(image=image, pixels=pixels))
            upload()
            old()
            np.testing.assert_array_equal(model.output.to_numpy(), np.full(pixels.shape, 18, np.float32))
            # Rebinding another image must not rewrite the retained invocation.
            rebound = graph.bind(dict(image=second[2], gain=3.0))
            rebound()
            old()
            np.testing.assert_array_equal(model.output.to_numpy(), np.full(pixels.shape, 18, np.float32))
            second[4]()
            np.testing.assert_array_equal(second[0].output.to_numpy(), expected['arr_1'])
            image.close()
            try:
                old()
            except (ValueError, RuntimeError):
                pass
            else:
                raise AssertionError('Closed image was accepted')
            for rank in (0, 4, True):
                try:
                    Arg(ArgKind.TEXTURE, 'image', ndim=rank).schema()
                except ValueError:
                    pass
                else:
                    raise AssertionError('Invalid sampled texture rank accepted')
        path = artifact / 'package.json'
        original = path.read_text(encoding='utf8')
        manifest = json.loads(original)
        manifest['version'] = 85
        try:
            path.write_text(json.dumps(manifest), encoding='utf8')
            with Runtime('cuda') as runtime:
                try:
                    load_package(runtime, artifact)
                except ValueError as error:
                    assert 'version 86' in str(error)
                else:
                    raise AssertionError('Old format accepted texture arguments')
        finally:
            path.write_text(original, encoding='utf8')
        print('TEXTURE_SOURCE_FREE_OK')
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(output),
        str(tmp_path / 'expected.npz'),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'TEXTURE_SOURCE_FREE_OK' in result.stdout
    ti.reset()
    del model, pixels, image, package
    for name in tuple(sys.modules):
        if name == 'definition_fixture' or name.startswith('definition_fixture.'):
            monkeypatch.delitem(sys.modules, name)
    (source_root / 'definition_fixture/model.py').rename(tmp_path / 'model.producer')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv('FORGE_AOT_PACKAGE_PATH', raising=False)
    ti.init(arch=ti.cuda, execution_mode='hybrid', offline_cache=False)
    from definition_fixture.model import Model
    session = ti.lang.impl.get_runtime()._package_execution_session
    model = Model(3, 5)
    pixels = ti.ndarray(ti.f32, (3, 5))
    image = ti.Texture(ti.Format.r32f, (3, 5))
    pixels.fill(3)
    image.from_ndarray(pixels)
    model.publish(image, 2.0)
    graph = model.graph()
    graph.run(dict(image=image, gain=2.0))
    adapter = session.runtime._package_array_adapter
    borrowed = adapter(image)
    imports = len(adapter._cache)
    pixels.fill(7)
    image.from_ndarray(pixels)
    model.publish(image, 2.0)
    graph.run(dict(image=image, gain=2.0))
    np.testing.assert_array_equal(model.output.to_numpy(), np.full((3, 5), 14, np.float32))
    assert adapter(image) is borrowed and len(adapter._cache) == imports
    ti.reset()


@test_utils.test(arch=ti.vulkan, offline_cache=True)
@pytest.mark.parametrize("resource_kind", ("rw_texture", "acceleration_structure"))
@pytest.mark.parametrize("helper", (False, True))
def test_package_vulkan_resource_parameters_keep_native_abi(tmp_path, monkeypatch, resource_kind, helper):
    from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache

    if resource_kind == "acceleration_structure" and not ti.hardware.ray.is_available():
        pytest.skip("Vulkan ray query features are unavailable")
    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def run(self, image: ti.types.rw_texture(2, fmt=ti.Format.rgba32f), gain: ti.f32):
        for i in range(self.n):
            image.store(ti.Vector([i, 0]), ti.Vector([gain + i, 0.0, 0.0, 1.0]))
    @ti.kernel
    def read(self, image: ti.types.texture(2)):
        for i in range(self.n):
            self.out[i] = image.fetch(ti.Vector([i, 0]), 0).x
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.run, ti.graph.Arg(ti.graph.ArgKind.RWTEXTURE, 'image', ndim=2,
            fmt=ti.Format.rgba32f), ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return builder.compile()
"""
    if resource_kind == "acceleration_structure":
        source = source[:source.index('    @ti.kernel')] + """    @ti.kernel
    def run(self, scene: ti.types.acceleration_structure(), gain: ti.f32):
        for i in range(self.n):
            hit = scene.trace_closest(ti.Vector([0.0, 0.0, 1.0]), ti.Vector([0.0, 0.0, -1.0]))
            self.out[i] = hit.t + gain + i if hit.hit else -1.0
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.run, ti.graph.Arg(ti.graph.ArgKind.ACCELERATION_STRUCTURE, 'image'),
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return builder.compile()
"""
    if helper:
        if resource_kind == "rw_texture":
            helpers = """
@ti.real_func
def store(i: ti.i32, image: ti.types.rw_texture(2, fmt=ti.Format.rgba32f), gain: ti.f32):
    image.store(ti.Vector([i, 0]), ti.Vector([gain + i, 0.0, 0.0, 1.0]))

@ti.real_func
def sample(i: ti.i32, image: ti.types.texture(2)) -> ti.f32:
    return image.fetch(ti.Vector([i, 0]), 0).x

@ti.real_func
def forward(image: ti.types.texture(2), i: ti.i32) -> ti.f32:
    return sample(i, image)
"""
            source = source.replace("image.store(ti.Vector([i, 0]), ti.Vector([gain + i, 0.0, 0.0, 1.0]))",
                                    "store(i, image, gain)").replace("image.fetch(ti.Vector([i, 0]), 0).x",
                                                                    "forward(image, i)")
        else:
            helpers = """
@ti.real_func
def distance(gain: ti.f32, scene: ti.types.acceleration_structure(), i: ti.i32) -> ti.f32:
    hit = scene.trace_closest(ti.Vector([0.0, 0.0, 1.0]), ti.Vector([0.0, 0.0, -1.0]))
    return hit.t + gain + i if hit.hit else -1.0
"""
            source = (source[:source.index("hit = scene.trace")] + "self.out[i] = distance(gain, scene, i)\n"
                      + source[source.index("    def graph"):])
        source = source.replace("@ti.data_oriented", helpers + "\n@ti.data_oriented")
    package = _source_package(tmp_path, monkeypatch, source)
    if resource_kind == "rw_texture":
        resource = ti.Texture(ti.Format.rgba32f, (5, 1))
    else:
        vertices = ti.ndarray(ti.f32, (3, 3))
        indices = ti.ndarray(ti.i32, (1, 3))
        vertices.from_numpy(np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32))
        indices.from_numpy(np.array([[0, 1, 2]], np.int32))
        blas = ti.hardware.ray.TriangleBLAS(vertices, indices)
        resource = ti.hardware.ray.InstanceTLAS([ti.hardware.ray.RayInstance(blas)])
    normal = package.Model(5)
    normal.run(resource, 3.0)
    if resource_kind == "rw_texture":
        normal.read(resource)
    expected = normal.out.to_numpy()
    np.testing.assert_array_equal(expected, np.arange(5) + (3 if resource_kind == "rw_texture" else 4))
    ti.cfg.offline_cache_file_path = str(tmp_path / "native")
    caps = ['spirv_has_ray_query'] if resource_kind == 'acceleration_structure' else None
    cache = tmp_path / "cache"
    ti.aot.export_package(package, tmp_path / "seed", caps=caps, build_cache=cache)
    with Path(package.__file__).open("a", encoding="utf8") as initializer:
        initializer.write("\n# Host-only edit\n")
    restored = []
    restore = PackageBuildCache.restore_capture

    def observe(cache, *args, **kwargs):
        result = restore(cache, *args, **kwargs)
        if result is not None:
            restored.append(result.kernel.func.__name__)
        return result

    monkeypatch.setattr(PackageBuildCache, "restore_capture", observe)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', caps=caps, build_cache=cache)
    assert "run" in restored
    if resource_kind == "rw_texture":
        assert "read" in restored
    assert manifest['version'] == 98
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        image = (runtime.import_texture(resource) if resource_kind == "rw_texture"
                 else runtime.import_acceleration_structure(resource))
        model = code.host.Model(5)
        graph = model.graph()
        for gain in (3.0, 7.0):
            model.run(image, gain)
            model.run(image, gain)
            if resource_kind == "rw_texture":
                model.read(image)
            np.testing.assert_array_equal(model.out.to_numpy(), expected + gain - 3.0)
            call = model.graph().bind(dict(image=image, gain=gain))
            call.run()
            if resource_kind == "rw_texture":
                model.read(image)
            np.testing.assert_array_equal(model.out.to_numpy(), expected + gain - 3.0)
            call.close()
            graph.run(dict(image=image, gain=gain))
            cached = graph._cached_call
            assert cached is not None
            graph.run(dict(image=image, gain=gain))
            assert graph._cached_call is cached
        if resource_kind == "acceleration_structure":
            # Same recovered executable, two TLAS descriptors and independent
            # model storage. Translating the triangle makes the second ray miss.
            away = (1., 0., 0., 8., 0., 1., 0., 0., 0., 0., 1., 0.)
            other_owner = code.host.Model(3)
            with ti.hardware.ray.InstanceTLAS([ti.hardware.ray.RayInstance(blas, transform=away)]) as other:
                other_owner.run(runtime.import_acceleration_structure(other), 7.0)
                np.testing.assert_array_equal(other_owner.out.to_numpy(), [-1.] * 3)
                other_owner.run(image, 3.0)
                np.testing.assert_array_equal(other_owner.out.to_numpy(), expected[:3])
                np.testing.assert_array_equal(model.out.to_numpy(), expected + 4.0)
        graph.close()
    manifest['version'] = 97
    (tmp_path / 'sdk/package.json').write_text(json.dumps(manifest), encoding='utf8')
    with Runtime('vulkan') as runtime:
        with pytest.raises(ValueError, match='version 98'):
            load_package(runtime, tmp_path / 'sdk')
    if resource_kind == "rw_texture":
        edited = source.replace("ti.Format.rgba32f", "ti.Format.rgba16f")
        path = Path(package.model.__file__)
        path.write_text(edited, encoding="utf8")
        exec(compile(edited, str(path), "exec"), vars(package.model))
        package.Model = package.model.Model
        restored.clear()
        ti.aot.export_package(package, tmp_path / "changed", caps=caps, build_cache=cache)
        assert "read" in restored and "run" not in restored


@test_utils.test(arch=ti.vulkan, offline_cache=False)
@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("portable", [False, True])
def test_package_ray_filter_checks_effects_of_nested_array_helper(tmp_path, monkeypatch, write, portable):
    source = """import taichi_forge as ti

@ti.func
def material(flags: ti.types.ndarray(ti.i32, ndim=1), i: ti.i32) -> ti.i32:
    return flags[i]

@ti.func
def accept(hit: ti.template(), flags: ti.template()):
    return material(flags, hit.instance_id) != 0

@ti.kernel
def trace(scene: ti.types.acceleration_structure(), flags: ti.types.ndarray(ti.i32, ndim=1),
          out: ti.types.ndarray(ti.i32, ndim=1)):
    for i in range(out.shape[0]):
        hit = scene.trace_closest_filtered(ti.Vector([0., 0., 1.]), ti.Vector([0., 0., -1.]), accept, args=(flags,))
        out[i] = hit.hit
"""
    if write:
        source = source.replace("    return flags[i]", "    flags[i] = 0\n    return flags[i]")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import trace\n")
    options = dict(arch=["cpu", "cuda", "vulkan"], artifact_format="unified-bc-library",
                   caps={"vulkan": ["spirv_has_ray_query"]}) if portable else dict(caps=["spirv_has_ray_query"])
    if write:
        with pytest.raises(ti.aot.PackageExportError, match="read-only"):
            ti.aot.export_package(package, tmp_path / "sdk", **options)
        return
    ti.aot.export_package(package, tmp_path / "sdk", **options)
    if portable:
        if not ti.hardware.ray.is_available():
            pytest.skip("Vulkan ray query is unavailable on the selected device")
        vertices = ti.ndarray(ti.f32, (3, 3))
        indices = ti.ndarray(ti.i32, (1, 3))
        vertices.from_numpy(np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]], np.float32))
        indices.from_numpy(np.array([[0, 1, 2]], np.int32))
        with ti.hardware.ray.TriangleBLAS(vertices, indices) as blas, \
                ti.hardware.ray.InstanceTLAS([ti.hardware.ray.RayInstance(blas)]) as scene, \
                ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
            resource = runtime.import_acceleration_structure(scene)
            flags = runtime.ndarray("i32", (1,))
            out = runtime.ndarray("i32", (2,))
            for accepted in (1, 0, 1):
                flags.write(np.array([accepted], np.int32))
                code.host.trace(resource, flags, out)
                np.testing.assert_array_equal(np.frombuffer(out.read(), np.int32), [accepted, accepted])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_host_constructs_procedural_aabb_scene(tmp_path, monkeypatch):
    if not ti.hardware.ray.is_available():
        pytest.skip("Vulkan ray queries unavailable")
    source = """
    import taichi_forge as ti

    def make_scene(bounds):
        blas = ti.hardware.ray.AabbBLAS(bounds)
        try:
            scene = ti.hardware.ray.InstanceTLAS([ti.hardware.ray.RayInstance(blas)])
        except Exception:
            blas.close()
            raise
        return blas, scene

    @ti.kernel
    def triangle_distance(scene: ti.types.acceleration_structure(), out: ti.types.ndarray(ti.f32, ndim=1)):
        hit = scene.trace_closest(ti.Vector([0., 0., 0.]), ti.Vector([0., 0., 1.]))
        out[0] = hit.t
    """
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import make_scene, triangle_distance\n")
    path = tmp_path / "sdk"
    ti.aot.export_package(package, path, caps=["spirv_has_ray_query"])
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, path) as code:
        # The projected Host constructs the scene from Runtime-owned arrays.
        bounds = runtime.ndarray("f32", 2, element_shape=(6,))
        bounds.write(np.array([[0, 0, 0, 1, 1, 1], [4, 0, 0, 5, 1, 1]], dtype=np.float32))
        blas, scene = code.host.make_scene(bounds)
        with blas, scene:
            assert scene.instance_count == 1
            with pytest.raises(RuntimeError, match="programmable Vulkan ray query"):
                code.host.triangle_distance(scene, runtime.ndarray("f32", 1))
        with pytest.raises(ValueError, match="AABB bounds"):
            code.host.make_scene(runtime.ndarray("f32", (2, 5)))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_host_texture_constructs_without_frontend(tmp_path, monkeypatch):
    source = SAMPLED_TEXTURE_SOURCE.replace(
        "self.n, self.m = n, m", """self.n, self.m = n, m
        self.image = ti.Texture(ti.Format.rgba32f, (n, m),
            sampler=ti.hardware.sampling.SamplerConfig(address_mode_u='clamp_to_edge'))"""
    ).replace("scope.output =", """self.offset_pixel = False
        scope.static('offset_pixel', choices=(False, True))
        scope.output =""").replace("0).x * gain", """0).x * gain
            if ti.static(self.offset_pixel):
                self.output[i, j] += 4""") + """
    @ti.kernel
    def write(self, image: ti.types.rw_texture(2, fmt=ti.Format.rgba32f), gain: ti.f32):
        for i, j in ti.ndrange(self.n, self.m):
            image.store(ti.Vector([i, j]), ti.Vector([gain + i + j, 0.0, 0.0, 1.0]))
"""
    package = _source_package(tmp_path, monkeypatch, source)
    normal = package.Model(3, 5)
    normal.write(normal.image, 2.0)
    normal.publish(normal.image, 3.0)
    np.save(tmp_path / 'expected.npy', normal.output.to_numpy())
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output)
    sampled = [entry for entry in manifest["entries"].values()
               if any(arg["kind"] == "texture" for arg in entry["arguments"])]
    assert len(sampled) == 1
    assert any(item.get("prepare_static") for item in sampled[0]["captures"])
    probe = tmp_path / 'consume.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc
        import sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime('vulkan') as runtime, load_package(runtime, sys.argv[1]) as code:
            first, second = code.host.Model(3, 5), code.host.Model(4, 7)
            for model in (first, second):
                model.write(model.image, 2.0)
                model.publish(model.image, 3.0)
            np.testing.assert_array_equal(first.output.to_numpy(), np.load(sys.argv[2]))
            graph = first.graph()
            graph.run(dict(image=first.image, gain=3.0))
            cached = graph._cached_call
            assert cached is not None
            call = graph.bind(dict(image=first.image, gain=3.0))
            first.write(first.image, 4.0)
            graph.run(dict(image=first.image, gain=3.0))
            assert graph._cached_call is cached
            call.run()
            np.testing.assert_array_equal(first.output.to_numpy(), np.load(sys.argv[2]) + 6.0)
            np.testing.assert_array_equal(second.output.to_numpy(),
                (2 + np.arange(4)[:, None] + np.arange(7)[None, :]) * 3)
            second.offset_pixel = True
            second.publish(second.image, 3.0)
            shifted = (2 + np.arange(4)[:, None] + np.arange(7)[None, :]) * 3 + 4
            np.testing.assert_array_equal(second.output.to_numpy(), shifted)
            second_graph = second.graph()
            second_graph.run(dict(image=second.image, gain=3.0))
            np.testing.assert_array_equal(second.output.to_numpy(), shifted)
            call.run()
            np.testing.assert_array_equal(first.output.to_numpy(), np.load(sys.argv[2]) + 6.0)
            second_graph.close()
            call.close()
            graph.close()
            first.image.close()
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=False)
    result = _run_package_probe(
        probe,
        str(output),
        str(tmp_path / 'expected.npy'),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_compute_runtime_after_frontend_shutdown(capfd):
    # The frontend may have released its last GLFW context. A standalone
    # compute runtime must not query a window system owned by the frontend.
    ti.reset()
    capfd.readouterr()
    for _ in range(2):
        with Runtime("vulkan") as runtime:
            runtime.wait()
    out, err = capfd.readouterr()
    assert "GLFW Error 65537" not in out + err


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_entry_local_ids_survive_different_literal_pools(tmp_path, monkeypatch):
    # The first entry reuses small constants, the second introduces new ones.
    # A shifted ID on every arithmetic result would dominate the stored delta.
    source = """import taichi_forge as ti
@ti.real_func
def transform(x: ti.i32) -> ti.i32:
    return x * 2 + 3
"""
    for bias in (1, 10):
        source += f"""
@ti.kernel
def step_{bias}(x: ti.i32) -> ti.i32:
    a = transform(x) + {bias}
"""
        for i in range(50):
            source += f"    a = (a * {5 + i} + {bias + i}) % 7919\n"
        source += "    return a\n"
    path = tmp_path / "src" / "literal_pools.py"
    path.parent.mkdir()
    path.write_text(source, encoding="utf8")
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.delitem(sys.modules, "literal_pools", raising=False)
    module = importlib.import_module("literal_pools")
    package = tmp_path / "sdk"
    ti.aot.export_package(module, package, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(package / "code.tcm") as archive:
        links = json.loads(archive.read("metadata.json"))["shader_functions"]
        deltas = [ref for row in links if isinstance(row["value"], list)
                  for ref in row["value"] if ref.get("base_sha256")]
        # Less than one byte per four-byte word in the larger body.
        body = max(deltas, key=lambda ref: ref["size_words"])
        assert 0 < body["relocation_bytes"] < body["size_words"]
    with Runtime("vulkan") as runtime, load_package(runtime, package) as lib:
        for bias in (1, 10):
            expected = 17 + bias
            for i in range(50):
                expected = (expected * (5 + i) + bias + i) % 7919
            assert getattr(lib.host, f"step_{bias}")(7) == expected


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_device_templates_keep_entry_identity(tmp_path, monkeypatch):
    from copy import deepcopy
    from taichi_forge.aot.conventions.gfxruntime140.dr import _decode_kernel_rows
    from taichi_forge_runtime.aot._native_records import DeviceIndex

    source = """import taichi_forge as ti

@ti.real_func
def update(x: ti.i32) -> ti.i32:
    y = x - 1
    if x % 3 == 0:
        y = x * 3 + 5
    return y

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.i32, shape=scope.dim("n"))
"""
    for bias in range(11, 23):
        source += f"""
    @ti.kernel
    def step_{bias}(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = update(i + value + {bias})
"""
    source += """
    @ti.kernel
    def other(self, value: ti.f32):
        for i in range(self.n):
            self.out[i] = ti.cast(value, ti.i32)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    path = tmp_path / "sdk"
    ti.aot.export_package(package, path)
    with zipfile.ZipFile(path / "code.tcm") as archive:
        meta = json.loads(archive.read("metadata.json"))
        rows = meta["kernels"]
        steps = [row for row in rows if row["tasks_attribs"][0]["name"].startswith("step_")]
        assert len(steps) == 12 and sum(row["row_storage"] == 1 for row in steps) == 1
        other = next(row for row in rows if row["tasks_attribs"][0]["name"].startswith("other_"))
        assert other["row_storage"] == 1
        alias = next(i for i, row in enumerate(rows) if row["row_storage"] == 2)
        template = rows[alias]["kernel_template"]
        decoded = _decode_kernel_rows(meta)["kernels"]
        assert len({row["name"] for row in decoded}) == len(rows)
        assert decoded[alias]["tasks_attribs"][0]["name"] != decoded[template]["tasks_attribs"][0]["name"]
        assert decoded[alias]["ctx_attribs"] == decoded[template]["ctx_attribs"]
        assert decoded[alias]["ctx_attribs"] is not decoded[template]["ctx_attribs"]
        links = meta["shader_functions"]
        shared = next(i for i, row in enumerate(links) if type(row["value"]) is int)
        assert any(ref["offset_words"] == 5 for ref in links[links[shared]["value"]]["value"])
        native = DeviceIndex(archive, lambda name: json.loads(archive.read(name)), lambda: pytest.fail("eager slots"))
        for name in native.entries.values():
            assert native.imports[name] and set(native.imports[name]) <= archive.NameToInfo.keys()

        def damaged(kind, mutate):
            metadata = deepcopy(meta)
            mutate(metadata)
            broken = tmp_path / (kind + ".tcm")
            with zipfile.ZipFile(broken, "w") as target:
                for name in archive.namelist():
                    target.writestr(name, json.dumps(metadata) if name == "metadata.json" else archive.read(name))
            return broken

        bad_ref = damaged("ref", lambda m: m["kernels"][alias].update(kernel_template=alias))
        bad_task = damaged("task", lambda m: m["kernels"][alias].update(tasks_attribs=[]))
        bad_links = damaged("links", lambda m: m["shader_functions"][shared].update(value=shared))

    with Runtime("vulkan") as runtime, load_package(runtime, path) as library:
        a, b = library.host.Model(19), library.host.Model(5)
        b.other(3.25)
        for bias in range(11, 23):
            getattr(a, f"step_{bias}")(6)
            x = np.arange(19) + 6 + bias
            np.testing.assert_array_equal(a.out.to_numpy(), np.where(x % 3 == 0, x * 3 + 5, x - 1))
        np.testing.assert_array_equal(b.out.to_numpy(), np.full(5, 3))
        for broken in (bad_ref, bad_task, bad_links):
            with pytest.raises(RuntimeError):
                runtime.load_module(broken).kernel(rows[alias]["name"])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_aliases_keep_consumer_specialization(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def first(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = i + value
    @ti.kernel
    def second(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = i + value
    @ti.kernel
    def incremented(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = i + value
        for i in range(self.n):
            self.out[i] += 1
''')
    original = package.Model(5)
    original.first(3)
    expected = original.out.to_numpy()
    ti.aot.export_package(package, tmp_path / 'sdk')
    with zipfile.ZipFile(tmp_path / 'sdk/code.tcm') as archive:
        metadata = json.loads(archive.read('metadata.json'))
        assert metadata['kernel_aliases']
        assert metadata['shader_aliases']
        from taichi_forge_runtime.aot._native_records import DeviceIndex

        native = DeviceIndex(archive, lambda name: json.loads(archive.read(name)), lambda: pytest.fail("expanded slots"))
        for unit in native.entries.values():
            shaders = native.imports[unit]
            assert shaders and all(name in archive.NameToInfo for name in shaders)
        split = {entry['key'] for entry in metadata.get('shader_functions', ())}
        names = {name.removesuffix('.b4') for name in archive.namelist()}
        assert len(names) == len(archive.infolist())
        assert any(name.endswith('.b4') for name in archive.namelist())
        for alias in metadata['shader_aliases']:
            assert alias['key'] + '.spv' not in names
            assert alias['key'] + '.spvroot' not in names
            suffix = '.spvroot' if alias['value'] in split else '.spv'
            assert alias['value'] + suffix in names
        shaders = [_shader_bytes(archive, name) for name in archive.namelist()
                   if name.removesuffix('.b4').endswith('.spv')]
        assert len(shaders) == len(set(shaders))
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0))
    with Runtime('vulkan', device_index=device) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        owner = code.host.Model(5)
        for entry, increment in ((owner.first, 0), (owner.second, 0), (owner.incremented, 1)):
            for value in (3, 8):
                entry(value)
                entry(value)
                np.testing.assert_array_equal(owner.out.to_numpy(), expected + value - 3 + increment)
        assert all(call.prepared is not None for call in owner._forge_package_calls.values())


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_sampled_texture_rejects_cpu_before_compilation(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, SAMPLED_TEXTURE_SOURCE)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ti.aot.PackageExportError, match='sampled texture arguments require CUDA or Vulkan'):
        ti.aot.export_package(package.model, tmp_path/'sdk')
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


def test_package_graphics_advertises_only_materializable_queues():
    from taichi_forge_runtime.aot._package_graphics import GraphicsAPI
    from taichi_forge_runtime.aot._package_native import NativeGraphDefinition

    definition = NativeGraphDefinition(None)
    assert GraphicsAPI.graph_execution_queues == ("preserve",)
    for queue in GraphicsAPI.graph_execution_queues:
        assert definition.select_execution_recipe(queue=queue).manifest.is_baseline
    with pytest.raises(ValueError, match="preserved execution queue"):
        definition.select_execution_recipe(queue="graphics")
