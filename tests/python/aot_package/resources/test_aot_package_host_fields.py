"""Host field access, buffers, inheritance and target selection."""

import importlib
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import SOURCE, _package_runtime_env, _run_package_probe, _source_package

FIELD_SOURCE = """
import taichi_forge as ti
constructors = 0

@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        global constructors
        constructors += 1
        self.n = n
        self.a = ti.field(ti.f32, shape=(self.n, m))
        self.v = ti.Vector.field(3, ti.f32, shape=n)
        self.mat = ti.Matrix.field(2, 2, ti.f32, shape=m)
        self.total = ti.field(ti.f32, shape=())

    @ti.kernel
    def step(self, gain: ti.f32):
        for i, j in self.a:
            self.a[i, j] += gain * (i * 10 + j)
        for i in self.v:
            self.v[i] += ti.Vector([gain, i, self.a.shape[1]])
        for j in self.mat:
            self.mat[j] += ti.Matrix([[gain, j], [2, 3]])
        self.total[None] += gain * self.n
"""


@pytest.mark.parametrize("real_helper", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_dense_fields_use_native_group_layout_and_dynamic_instances(tmp_path, monkeypatch, real_helper):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    if real_helper and ti.cfg.arch == ti.vulkan:
        pytest.skip("Vulkan does not support real functions")
    source = FIELD_SOURCE
    if real_helper:
        source = source.replace("self.a[i, j] += gain * (i * 10 + j)", "self.touch(i, j, gain)")
        source = source.replace(
            "    @ti.kernel\n    def step",
            """    @ti.real_func
    def touch(self, i: ti.i32, j: ti.i32, gain: ti.f32):
        self.a[i, j] += gain * (i * 10 + j)

    @ti.kernel
    def step""",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7, 3)
    original.step(2.0)
    expected = {name: getattr(original, name).to_numpy() for name in ("a", "v", "mat", "total")}
    root = ti.lang.impl.get_runtime().prog.get_snode_root(original.a.snode.ptr.get_snode_tree_id())
    expected_layout = _compiled_nodes(root)
    result = ti.aot.export_package(package, tmp_path / "sdk")
    original.step(0.0)  # Existing JIT remains callable after structural export.
    np.testing.assert_array_equal(original.a.to_numpy(), expected["a"])
    assert sys.modules["definition_fixture.model"].constructors == 1  # no export-time model
    assert len(result["field_groups"]) == 1
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7, 3), library.host.Model(19, 5)
        group, dimensions = next(iter(a._forge_package_field_groups.values()))
        assert group.layout["nodes"] == expected_layout
        assert dimensions == {
            "_forge_package_extent_arg_n": 7,
            "_forge_package_extent_arg_m": 3,
            "_forge_package_extent_self_n": 7,
        }
        assert a.a._group_owner is a.v._group_owner is a.mat._group_owner is a.total._group_owner
        assert a.a._group_owner is not b.a._group_owner
        assert not np.frombuffer(a.a.read(), np.float32).any()
        a.step(2.0)
        b.step(-3.0)
        for name, data in expected.items():
            actual = np.frombuffer(getattr(a, name).read(), np.float32).reshape(data.shape)
            np.testing.assert_array_equal(actual, data)
        np.testing.assert_array_equal(
            np.frombuffer(b.a.read(), np.float32).reshape(19, 5), -3 * (np.arange(19)[:, None] * 10 + np.arange(5))
        )
        assert np.frombuffer(b.total.read(), np.float32).item() == -57
        b.step(1.0)
        np.testing.assert_array_equal(np.frombuffer(a.a.read(), np.float32).reshape(7, 3), expected["a"])
        registered = set(runtime._resources)
        with pytest.raises((ValueError, RuntimeError)):
            library.host.Model(0, 3)
        assert runtime._resources == registered
    if not real_helper:
        probe = tmp_path / "consume_fields.py"
        probe.write_text(
            textwrap.dedent("""
            import importlib.abc
            import sys
            import numpy as np
            class NoFrontend(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                        raise AssertionError('Private frontend/source import: ' + fullname)
            sys.meta_path.insert(0, NoFrontend())
            from taichi_forge_runtime.aot import Runtime, load_package
            with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as library:
                model = library.host.Model(3, 2)
                model.step(2.0)
                np.testing.assert_array_equal(np.frombuffer(model.a.read(), np.float32), [0, 2, 20, 22, 40, 42])
                assert model.a._group_owner is model.v._group_owner is model.mat._group_owner
                assert np.frombuffer(model.total.read(), np.float32).item() == 6
            print('FIELD_PACKAGE_SOURCE_FREE_OK')
        """),
            encoding="utf8",
        )
        env = _package_runtime_env(resolve=True, no_bytecode=True)
        consumer = _run_package_probe(
            probe,
            str(tmp_path / 'sdk'),
            result['target'],
            cwd=tmp_path,
            env=env,
            timeout=90,
        )
        assert consumer.returncode == 0, consumer.stdout + consumer.stderr
        assert "FIELD_PACKAGE_SOURCE_FREE_OK" in consumer.stdout


@pytest.mark.parametrize(
    "replacement",
    [
        "self.n = n\n        self.n += 1",
        "if n > 0:\n            self.n = n",
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproved_field_extent_aliases(tmp_path, monkeypatch, replacement):
    package = _source_package(tmp_path, monkeypatch, FIELD_SOURCE.replace("self.n = n", replacement))
    with pytest.raises(ti.aot.PackageExportError, match="Field extents require"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_evaluates_sequence_lengths_and_local_extents_at_allocation(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti

        @ti.data_oriented
        class Model:
            def __init__(self, points, widths):
                self.before = ti.field(ti.i32, shape=len(points))
                points.append(0)
                width, height = map(int, widths)
                self.after = ti.field(ti.i32, shape=(len(points), width))
                self.last = ti.field(ti.i32, shape=height)

            @ti.kernel
            def fill(self):
                for i in self.before:
                    self.before[i] = i + 1
                for i, j in self.after:
                    self.after[i, j] = self.before.shape[0] + j
                for i in self.last:
                    self.last[i] = self.after.shape[0]
        """)
    from taichi_forge_runtime.aot import Runtime, load_package

    sdk = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, sdk)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, sdk) as library:
        for count, width, height in ((3, 5, 2), (7, 2, 4)):
            points = [0] * count
            model = library.host.Model(points, (width, height))
            model.fill()
            assert len(points) == count + 1
            np.testing.assert_array_equal(np.frombuffer(model.before.read(), np.int32), np.arange(1, count + 1))
            np.testing.assert_array_equal(np.frombuffer(model.after.read(), np.int32), np.tile(count + np.arange(width), count + 1))
            np.testing.assert_array_equal(np.frombuffer(model.last.read(), np.int32), np.full(height, count + 1))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_keeps_actual_host_field_extent_expressions(tmp_path, monkeypatch):
    source = FIELD_SOURCE.replace("self.n = n", "self.n = n\n        self.bump()")
    source += "\n    def bump(self):\n        self.n += 1\n"
    package = _source_package(tmp_path, monkeypatch, source)
    result = ti.aot.export_package(package, tmp_path / "sdk")
    original = package.Model(7, 3)
    original.step(1.0)
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        model = library.host.Model(7, 3)
        assert model.a.shape == (8, 3) and model.v.shape == (7,)
        model.step(1.0)
        np.testing.assert_array_equal(np.frombuffer(model.a.read(), np.float32).reshape(8, 3), original.a.to_numpy())


@pytest.mark.parametrize(
    "allocation,diagnostic",
    [
        ("ti.field(ti.f32, shape=2147483648)", "positive i32 dimension"),
        ("ti.field(ti.types.struct(x=ti.f32), shape=())", "scalar/vector/matrix elements"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_preflight_rejection_preserves_normal_jit(tmp_path, monkeypatch, allocation, diagnostic):
    source = FIELD_SOURCE.replace("ti.field(ti.f32, shape=())", allocation)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    # Earlier fields in the rejected owner must not leave a pending builder or
    # unplaced fields that break later, otherwise unrelated JIT execution.
    output = ti.field(ti.i32, shape=3)

    @ti.kernel
    def fill():
        for i in output:
            output[i] = i + 7

    fill()
    np.testing.assert_array_equal(output.to_numpy(), [7, 8, 9])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_absolute_and_lazy_imports_keep_their_code_owner(tmp_path, monkeypatch):
    source = SOURCE.replace("from .device_helpers import scale", "from definition_fixture.device_helpers import scale")
    source += """

def imports(x):
    import definition_fixture.unimported
    import definition_fixture.unimported as alias
    from definition_fixture import unimported as from_root
    from definition_fixture.unimported import available_without_a_test as call
    return (definition_fixture.unimported.available_without_a_test(x)
            + alias.available_without_a_test(x) + from_root.available_without_a_test(x) + call(x))
"""
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / "sdk")
    probe = tmp_path / "consume_imports.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError('Private frontend/source import: ' + fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime('cpu') as runtime, load_package(runtime, sys.argv[1]) as a:
            with load_package(runtime, sys.argv[1]) as b:
                assert a.host.model.imports(2) == 40
                assert b.host.model.imports(3) == 60
                assert a.host.unimported is not b.host.unimported
                assert a.host.unimported.available_without_a_test.package is a
                assert b.host.unimported.available_without_a_test.package is b
                assert 'definition_fixture' not in sys.modules
            assert a.host.model.imports(4) == 80
        print('PACKAGE_IMPORT_ISOLATION_OK')
        """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PACKAGE_IMPORT_ISOLATION_OK" in result.stdout


HOST_BUFFER_SOURCE = """
import taichi_forge as ti

@ti.kernel
def update(source: ti.types.ndarray(ti.f32, 1), output: ti.types.ndarray(ti.f32, 1), offset: ti.f32):
    for i in source:
        output[i] = source[i] + offset
        source[i] += 1

@ti.kernel
def transform(values: ti.types.ndarray(ti.types.vector(3, ti.f32), 1)):
    for i in values:
        values[i] += ti.Vector([1, 2, 3])

@ti.kernel
def copy_even(source: ti.types.ndarray(ti.f32, 1), output: ti.types.ndarray(ti.f32, 1)):
    for i in source:
        if i % 2 == 0:
            output[i] = source[i]
"""


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_temporary_host_shapes_keep_live_extents(tmp_path, monkeypatch):
    from contextlib import closing

    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.kernel
def sample(src: ti.types.ndarray(ti.i32, 2), out: ti.types.ndarray(ti.i32, 1), bias: ti.i32):
    for i in range(out.shape[0]):
        out[i] = src[i, src.shape[1] - 1] + bias * src.shape[1]
""", initializer="from .model import sample\n")
    path = tmp_path / "dynamic"
    ti.aot.export_package(package, path, arch=[ti.cfg.arch], artifact_format="unified-bc-library")
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, load_package(runtime, path) as code:
        sample = code.host.sample
        for step, (rows, width) in enumerate(((7, 4), (3, 11), (7, 4), (2, 1))):
            src = np.arange(rows * width, dtype=np.int32).reshape(rows, width) + step
            out = np.empty(rows, dtype=np.int32)
            with ti.compile_profile() as profile:
                sample(src, out, step)
            np.testing.assert_array_equal(out, src[:, -1] + step * width)
            compiled = any(row["path"].endswith("cpp.compile.kernel")
                           for row in profile.records(include_python=False))
            assert compiled == (step == 0)
        with pytest.raises(ValueError, match="overlapping"):
            sample(src, src.ravel(), 1)
        # A persistent input still selects the usual specialized path. Its
        # changing numerical width must not inherit a stale Host binding.
        for width in (4, 11):
            src = np.arange(5 * width, dtype=np.int32).reshape(5, width)
            out = np.empty(5, dtype=np.int32)
            with closing(runtime.ndarray("i32", src.shape)) as device:
                device.from_numpy(src)
                with ti.compile_profile() as profile:
                    sample(device, out, 2)
                assert any(row["path"].endswith("cpp.unified.prepare.compile")
                           for row in profile.records(include_python=False))
                np.testing.assert_array_equal(out, src[:, -1] + 2 * width)
            sample(src, out, -1)
            np.testing.assert_array_equal(out, src[:, -1] - width)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_host_buffers_preserve_types_and_reject_unproved_aliases(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, HOST_BUFFER_SOURCE, initializer="from . import model\n")
    original = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        resources = set(runtime._resources)
        for count in (7, 19):
            expected = np.arange(count, dtype=np.float32)
            expected_output = np.zeros(count, dtype=np.float32)
            original.update(expected, expected_output, 2.0)
            actual = np.arange(count, dtype=np.float32)
            output = np.zeros(count, dtype=np.float32)
            library.host.model.update(actual, output, 2.0)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(output, expected_output)
            separate = np.zeros(count, dtype=np.float32)
            library.host.model.update(actual, separate, -4.0)
            np.testing.assert_array_equal(separate, expected - 4)
            np.testing.assert_array_equal(actual, expected + 1)
            vectors = np.zeros((count, 3), dtype=np.float32)
            library.host.model.transform(vectors)
            np.testing.assert_array_equal(vectors, [[1, 2, 3]] * count)
            assert runtime._resources == resources

        original_data = np.arange(9, dtype=np.float32)
        for a, b in ((original_data, original_data.view()), (original_data[:-1], original_data[1:])):
            with pytest.raises(ValueError, match="Aliased or overlapping Host arrays"):
                library.host.model.update(a, b, 3.0)
        np.testing.assert_array_equal(original_data, np.arange(9, dtype=np.float32))
        with pytest.raises(ValueError, match="dtype"):
            library.host.model.update(np.zeros(7, dtype=np.float64), np.zeros(7, dtype=np.float32), 1.0)
        with pytest.raises(ValueError, match="C-contiguous"):
            library.host.model.update(original_data[::2], original_data[::2], 1.0)
        with pytest.raises(ValueError, match="element shape"):
            library.host.model.transform(np.zeros((7, 2), dtype=np.float32))
        assert runtime._resources == resources

        from taichi_forge_runtime.aot._runtime import NdArray

        downloads = []
        read_into = NdArray.read_into

        def record_download(array, view):
            downloads.append(view.obj)
            return read_into(array, view)

        monkeypatch.setattr(NdArray, "read_into", record_download)
        source = np.arange(8, dtype=np.float32)
        output = np.full_like(source, -1)
        for offset in (1, 3):
            source += offset
            downloads.clear()
            library.host.model.copy_even(source, output)
            np.testing.assert_array_equal(output[::2], source[::2])
            np.testing.assert_array_equal(output[1::2], -1)
            assert len(downloads) == 1 and downloads[0] is output
        entry = library.host.model.copy_even
        for effects in (None, {"precision": "conservative", "arguments": {"0": "read", "1": "write"}}):
            with monkeypatch.context() as patch:
                patch.setitem(entry.contract, "resource_effects", effects)
                downloads.clear()
                source += 1
                entry(source, output)
                assert len(downloads) == 2
                assert downloads[0] is source and downloads[1] is output
                np.testing.assert_array_equal(output[::2], source[::2])
                np.testing.assert_array_equal(output[1::2], -1)
        assert runtime._resources == resources


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_collects_local_dependencies_without_tracing_and_isolates_dynamic_imports(tmp_path, monkeypatch):
    source_root = tmp_path / "src"
    source_root.mkdir()
    dependencies = {
        "sibling_fixture/__init__.py": "initialized = 31\n",
        "sibling_fixture/ops.py": """import taichi_forge as ti
@ti.kernel
def extra(x: ti.i32) -> ti.i32:
    return x * 11
@ti.kernel
def never_called(x: ti.i32) -> ti.i32:
    return x * 13
""",
        "sibling_fixture/lazy.py": """import taichi_forge as ti
@ti.kernel
def calc(x: ti.i32) -> ti.i32:
    return x * 17
""",
        "sibling_fixture/not_selected.py": "raise AssertionError('must not import unspecified dynamic target')\n",
        "ns_fixture/helper.py": "def label(value):\n    return 'item-' + str(value)\n",
    }
    for name, text in dependencies.items():
        path = source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
    source = SOURCE + """

def use_dependencies(x):
    import sibling_fixture.ops
    from ns_fixture import helper
    return sibling_fixture.ops.extra(x), sibling_fixture.initialized, helper.label(x)

from importlib import import_module as late
import importlib as imports
import importlib.util
def literal_late(x):
    return late('sibling_fixture.lazy').calc(x)
def dynamic(name):
    return imports.import_module(name)
def relative_late(x):
    return importlib.import_module('.lazy', 'sibling_fixture').calc(x)
"""
    package = _source_package(source_root, monkeypatch, source)
    with pytest.raises(ValueError, match="outside its application source root"):
        ti.aot.export_package(package, source_root / "sdk", source_root=source_root)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", source_root=source_root)
    assert manifest["version"] == 2
    assert "sibling_fixture.not_selected" not in manifest["application_modules"]
    assert "ns_fixture" in manifest["application_modules"]
    assert {"sibling_fixture.ops.never_called", "sibling_fixture.lazy.calc"} <= {
        entry["definition"] for entry in manifest["entries"].values()
    }
    assert any(edge["kind"] == "literal_dynamic" for edge in manifest["dependencies"]["import_edges"])
    assert manifest["dependencies"]["dynamic_import_sites"]
    probe = tmp_path / "consume_dependencies.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'sibling_fixture', 'ns_fixture'):
                    raise AssertionError('Private source import: ' + fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime('cpu') as runtime, load_package(runtime, sys.argv[1]) as a:
            model = a.host.model
            assert model.use_dependencies(3) == (33, 31, 'item-3')
            assert model.literal_late(2) == 34
            assert model.relative_late(3) == 51
            with load_package(runtime, sys.argv[1]) as b:
                left = model.dynamic('sibling_fixture.ops')
                right = b.host.model.dynamic('sibling_fixture.ops')
                assert left is not right and left.extra.package is a and right.extra.package is b
                assert model.dynamic('math').sqrt(9) == 3
            assert left.never_called(4) == 52
            try:
                model.dynamic('sibling_fixture.not_selected')
            except ImportError as error:
                assert 'was not exported' in str(error)
            else:
                raise AssertionError('Unresolved local dependency fell back to source')
        print('LOCAL_DEPENDENCIES_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LOCAL_DEPENDENCIES_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("storage", ["field", "ndarray"])
@pytest.mark.parametrize("helper_kind", ["func", "real_func", "pyfunc"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_inheritance_uses_actual_method_dependencies_and_shared_code(
    tmp_path, monkeypatch, storage, helper_kind
):
    if helper_kind == "real_func" and ti.cfg.arch == ti.vulkan:
        pytest.skip("Vulkan does not support real functions")
    source = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, gain: float):
        global constructors
        constructors += 1
        self.n = n
        self.gain = gain
        self.values = ti.field(ti.f32, shape=n)
        self.step(1.0)

    @ti.func
    def affine(self, x: ti.f32) -> ti.f32:
        return x * self.gain

    @ti.kernel
    def step(self, amount: ti.f32):
        for i in self.values:
            self.values[i] = self.affine(i) + amount

    @ti.kernel
    def size(self) -> ti.i32:
        return self.n
"""
    if storage == "ndarray":
        source = source.replace("ti.field(ti.f32, shape=n)", "ti.ndarray(ti.f32, shape=n)")
        source = source.replace("self.step(1.0)", "self.step(self.values, 1.0)")
        source = source.replace(
            "def step(self, amount:", "def step(self, values: ti.types.ndarray(dtype=ti.f32, ndim=1), amount:"
        )
        source = source.replace("for i in self.values:", "for i in values:").replace("self.values[i] =", "values[i] =")
    methods = source[source.index("    @ti.kernel\n    def step") :]
    source = source[: source.index("    @ti.kernel\n    def step")]
    constructor = source[source.index("    def __init__") : source.index("    @ti.func")]
    source = source.replace(constructor, "")
    source = source.replace(
        "@ti.data_oriented\nclass Model:",
        "class Storage:\n"
        + constructor
        + "\nclass KernelMethods:\n"
        + methods
        + "\n@ti.data_oriented\nclass Model(Storage, KernelMethods):",
    )
    source = source.replace("@ti.func", "@ti." + helper_kind)
    package = _source_package(tmp_path, monkeypatch, source)
    derived = tmp_path / "definition_fixture/derived.py"
    derived.write_text(
        textwrap.dedent("""
        import taichi_forge as ti
        from .model import Model

        class Unchanged(Model):
            pass

        class Offset:
            @ti.func
            def affine(self, x: ti.f32) -> ti.f32:
                return x * self.gain + 10.0

        class Changed(Offset, Model):
            def __init__(self, n: int, gain: float):
                super().__init__(n, gain)
                self.host_only = 23

        class Fails(Model):
            def __init__(self, n: int, gain: float):
                super().__init__(n, gain)
                raise ValueError('after base allocation')

        class GraphFails(Model):
            def __init__(self, n: int, gain: float):
                super().__init__(n, gain)
                builder = ti.graph.GraphBuilder()
                amount = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'amount', ti.f32)
                builder.dispatch(self.step, amount)
                self.initializer = builder.compile()
                self.initializer.run({'amount': 5.0})
                raise ValueError('after graph initialization')

        class ChildFails:
            def __init__(self, n: int, gain: float):
                scope = ti.experimental.ResourceScope(self)
                scope.child = Model(n, gain)
                raise ValueError('after child initialization')
        """).replace("@ti.func", "@ti." + helper_kind),
        encoding="utf8",
    )
    if storage == "ndarray":
        derived.write_text(derived.read_text(encoding="utf8").replace(
            "builder.dispatch(self.step, amount)",
            "values = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'values', ti.f32, ndim=1)\n"
            "        builder.dispatch(self.step, values, amount)"
        ).replace(
            "self.initializer.run({'amount': 5.0})",
            "self.initializer.run({'values': self.values, 'amount': 5.0})"
        ), encoding="utf8")
    monkeypatch.delitem(sys.modules, "definition_fixture.derived", raising=False)
    importlib.invalidate_caches()
    assert "definition_fixture.derived" not in sys.modules
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    base = sys.modules["definition_fixture.model"]
    assert manifest["version"] >= 3
    classes = sys.modules["definition_fixture.derived"]
    assert base.constructors == 0
    # A new class/Host field does not create another compiled numerical unit.
    by_name = {name: entry for entry in manifest["entries"].values() for name in entry["definitions"]}
    original = by_name["definition_fixture.model.Model.step"]
    assert by_name["definition_fixture.derived.Unchanged.step"] is original
    assert by_name["definition_fixture.derived.Fails.step"] is original
    assert by_name["definition_fixture.derived.Changed.step"] is not original
    assert by_name["definition_fixture.derived.Changed.size"] is by_name["definition_fixture.model.Model.size"]
    if ti.cfg.arch == ti.cpu and helper_kind == "func" and storage == "field":
        base_manifest = ti.aot.export_package(base, tmp_path / "base_sdk")
        base_symbols = {item["definition"]: item["symbol"] for item in base_manifest["entries"].values()}
        assert base_symbols["definition_fixture.model.Model.step"] == original["symbol"]
        assert base.constructors == 0
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        code = [item for item in archive.infolist() if item.filename.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]
        # Outlined helper definitions are dependencies shared by entry bodies.
        entry_code_count = sum(not item.filename.startswith("code_units/") for item in code)
        assert sum(item.file_size for item in code) > 0
    expected = classes.Changed(7, 2.0).values.to_numpy()
    np.testing.assert_array_equal(expected, np.arange(7, dtype=np.float32) * 2 + 11)
    probe = tmp_path / "consume_inheritance.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib
        import importlib.abc
        import sys
        import numpy as np
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            derived = importlib.import_module(code.host.__name__ + '.derived')
            a, b = derived.Changed(7, 2.0), derived.Unchanged(19, -3.0)
            read = lambda owner: np.frombuffer(owner.values.read(), np.float32)
            np.testing.assert_array_equal(read(a), np.arange(7, dtype=np.float32) * 2 + 11)
            np.testing.assert_array_equal(read(b), np.arange(19, dtype=np.float32) * -3 + 1)
            assert a.size() == 7 and b.size() == 19 and a.host_only == 23
            if sys.argv[3] == 'field':
                assert a.values._group_owner is not b.values._group_owner
                a.step(4.0)
            else:
                a.step(a.values, 4.0)
            np.testing.assert_array_equal(read(a), np.arange(7, dtype=np.float32) * 2 + 14)
            np.testing.assert_array_equal(read(b), np.arange(19, dtype=np.float32) * -3 + 1)
            registered = set(runtime._resources)
            caches, arrays = len(code._call_caches), len(code._arrays)
            for constructor, message in (
                (derived.Fails, 'after base allocation'),
                (derived.GraphFails, 'after graph initialization'),
                (derived.ChildFails, 'after child initialization'),
            ):
                for _ in range(2):
                    try:
                        constructor(3, 2.0)
                    except ValueError as error:
                        assert str(error) == message
                    else:
                        raise AssertionError('Original constructor failure disappeared')
                    assert runtime._resources == registered
                    assert len(code._call_caches) == caches
                    assert len(code._arrays) == arrays
            # Rollback must not retire a live sibling's binding or shared code.
            if sys.argv[3] == 'field':
                b.step(1.0)
            else:
                b.step(b.values, 1.0)
            np.testing.assert_array_equal(read(b), np.arange(19, dtype=np.float32) * -3 + 1)
        print('INHERITANCE_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        storage,
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "INHERITANCE_SOURCE_FREE_OK" in result.stdout
    assert entry_code_count == (6 if helper_kind == "pyfunc" else 4)  # changed helper affects only step and public pyfunc


@pytest.mark.parametrize(
    "constructor,diagnostic",
    [
        ("if n > 0:\n            super().__init__(n, m)", "one unconditional"),
        ("super().__init__(n, m)\n        self.other = ti.field(ti.f32, shape=n)", "multiple constructors"),
        ("super().__init__(n, m)\n        self.a = ti.ndarray(ti.f32, shape=n)", "inherited resource/type replacement"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproven_inherited_resource_construction(tmp_path, monkeypatch, constructor, diagnostic):
    source = (
        FIELD_SOURCE + "\nclass Derived(Model):\n    def __init__(self, n: int, m: int):\n        " + constructor + "\n"
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize(
    "host,diagnostic",
    [
        ("super().step(1.0)", "explicit super numerical calls"),
        ("Model.step(self, 1.0)", "unbound numerical references"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unbound_inherited_numerical_calls(tmp_path, monkeypatch, host, diagnostic):
    source = FIELD_SOURCE + "\nclass Derived(Model):\n    def drive(self):\n        " + host + "\n"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_numerical_mixin_without_concrete_receiver(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, FIELD_SOURCE.replace("@ti.data_oriented\n", ""))
    with pytest.raises(ti.aot.PackageExportError, match="no exported concrete"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


TARGET_ERROR_SOURCE = '''
import taichi_forge as ti
from typing import NoReturn
calls = 0
def unsupported(message: str) -> NoReturn:
    global calls
    calls += 1
    raise NotImplementedError(message)

@ti.data_oriented
class Model:
    @ti.kernel
    def cuda_only(self, out: ti.types.ndarray(ti.i32, 1), offset: ti.i32):
        if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
            for i in out:
                out[i] = i + offset
        else:
            unsupported('requires CUDA')

@ti.kernel
def image_only(image: ti.types.rw_texture(2, fmt=ti.Format.rgba32f), owner: ti.template()):
    if ti.static(ti.cfg.arch == ti.vulkan):
        image.store(ti.Vector([0, 0]), ti.Vector([1.0, 2.0, 3.0, 4.0]))
    else:
        unsupported('requires Vulkan storage images')

@ti.kernel
def value(x: ti.i32) -> ti.i32:
    return x + 3
'''


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_static_target_guards_preserve_unavailable_interfaces(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, TARGET_ERROR_SOURCE)
    original = sys.modules['definition_fixture.model']
    manifest = ti.aot.export_package(original, tmp_path/'sdk')
    arch = ti.cfg.arch.name
    assert original.calls == 0
    assert 'definition_fixture.model.image_only' in manifest['error_interfaces']
    assert ('definition_fixture.model.Model.cuda_only' in manifest['error_interfaces']) is (arch != 'cuda')
    assert len(manifest['entries']) == (2 if arch == 'cuda' else 1)
    if arch == 'cuda':
        out = ti.ndarray(ti.i32, 7)
        original.Model().cuda_only(out, 4)
        np.testing.assert_array_equal(out.to_numpy(), np.arange(7) + 4)
    probe = tmp_path/'consume_target_errors.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            assert code.host.value(8) == 11
            try:
                code.host.image_only(None, object())
            except NotImplementedError as error:
                assert 'requires Vulkan' in str(error)
            else:
                raise AssertionError('unsupported interface silently succeeded')
            if sys.argv[2] == 'cuda':
                out = runtime.ndarray('i32', (7,))
                for offset in (4, -3):
                    code.host.Model().cuda_only(out, offset)
                    np.testing.assert_array_equal(out.to_numpy(), np.arange(7) + offset)
            else:
                try:
                    code.host.Model().cuda_only(None, 4)
                except NotImplementedError as error:
                    assert 'requires CUDA' in str(error)
                else:
                    raise AssertionError('unsupported method silently succeeded')
        print('TARGET_ERRORS_SOURCE_FREE_OK')
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        arch,
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'TARGET_ERRORS_SOURCE_FREE_OK' in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('guard', ('ti.cfg.arch == ti.vulkan', 'ti.static(owner.enabled)'))
def test_package_unknown_target_conditions_do_not_hide_numerical_signatures(tmp_path, monkeypatch, guard):
    source = TARGET_ERROR_SOURCE.replace('ti.static(ti.cfg.arch == ti.vulkan)', guard)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError) as error:
        ti.aot.export_package(sys.modules['definition_fixture.model'], tmp_path/'sdk')
    message = str(error.value)
    assert "image_only argument 'image'" in message and 'storage image inputs require Vulkan' in message
    assert "image_only argument 'owner'" in message and 'template input requires a definition-proven owner' in message
    assert not (tmp_path/'sdk').exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_preserves_nonreturning_interfaces_without_numerical_payload(tmp_path, monkeypatch):
    source = """
from __future__ import annotations
import taichi_forge as ti
from typing import NoReturn as NeverReturns
calls = 0

def unsupported(message: str) -> NeverReturns:
    global calls
    calls += 1
    raise NotImplementedError(message)

def broken_contract() -> 'NeverReturns':
    return None

@ti.data_oriented
class Model:
    @ti.kernel
    def clear(self):
        unsupported('implement clear')

    @ti.func
    def missing(self, x):
        unsupported('implement missing')

    @ti.pyfunc
    def alternative(self, x):
        unsupported('implement alternative')

    def drive(self):
        self.missing(3)

class Inherited(Model):
    pass

class Concrete(Model):
    @ti.kernel
    def clear(self) -> ti.i32:
        return 17

@ti.func
def unavailable():
    unsupported('unavailable')

@ti.kernel
def invalid_contract():
    broken_contract()
"""
    # Forge annotations on typed numerical entries are evaluated normally;
    # postpone only the ordinary Host helpers' NoReturn annotations.
    source = source.replace("from __future__ import annotations\n", "").replace(
        "-> NeverReturns:", "-> 'NeverReturns':"
    )
    package = _source_package(tmp_path, monkeypatch, source)
    (tmp_path / "definition_fixture/caller.py").write_text(
        "from .model import unavailable\ndef call():\n    unavailable()\n", encoding="utf8"
    )
    monkeypatch.delitem(sys.modules, "definition_fixture.caller", raising=False)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    original = sys.modules["definition_fixture.model"]
    assert original.calls == 0
    assert original.Concrete().clear() == 17
    assert len(manifest["entries"]) == 2  # concrete implementation and unimported typed kernel
    assert "definition_fixture.model.Model.clear" in manifest["error_interfaces"]
    assert "definition_fixture.model.Inherited.clear" in manifest["error_interfaces"]
    host = (tmp_path / "sdk/host/model.py").read_text(encoding="utf8")
    assert "implement clear" in host and "return 17" not in host
    probe = tmp_path / "consume_errors.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib
        import importlib.abc
        import sys
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime('cpu') as runtime, load_package(runtime, sys.argv[1]) as code:
            model = importlib.import_module(code.host.__name__ + '.model')
            caller = importlib.import_module(code.host.__name__ + '.caller')
            for operation, message in [
                (model.Model().clear, 'implement clear'),
                (model.Inherited().clear, 'implement clear'),
                (model.Inherited().drive, 'implement missing'),
                (lambda: model.Concrete().alternative(1), 'implement alternative'),
                (caller.call, 'unavailable'),
            ]:
                try:
                    operation()
                except NotImplementedError as error:
                    assert str(error) == message
                else:
                    raise AssertionError('Error interface silently succeeded')
            assert model.calls == 5 and model.Concrete().clear() == 17
            try:
                model.invalid_contract()
            except RuntimeError as error:
                assert 'returned unexpectedly' in str(error)
            else:
                raise AssertionError('NoReturn contract silently returned')
        print('ERROR_INTERFACES_SOURCE_FREE_OK')
        """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ERROR_INTERFACES_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "body,annotation",
    [
        ("unsupported(1 + 2)", "NoReturn"),
        ("value = 3\n        unsupported('missing')", "NoReturn"),
        ("unsupported('missing')", "None"),
        ("unsupported('missing')", "invented_NoReturn"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_does_not_misclassify_computation_or_unproven_error_names(tmp_path, monkeypatch, body, annotation):
    source = f"""
import taichi_forge as ti
from typing import NoReturn
invented_NoReturn = object()
def unsupported(value) -> '{annotation}':
    raise NotImplementedError(value)
@ti.data_oriented
class Model:
    @ti.kernel
    def clear(self):
        {body}
"""
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="undeclared global/closure capture 'unsupported'"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
