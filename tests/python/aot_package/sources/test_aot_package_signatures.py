"""Host conversions, tensor signatures and shape checking."""

import ast
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge._lib import utils
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import SOURCE, _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import STRUCT_FIELDS_SOURCE


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_numpy_type_conversion_needs_no_frontend(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
class Model:
    @staticmethod
    def numpy_types():
        return tuple(ti.lang.util.to_numpy_type(dtype) for dtype in
            (ti.f32, ti.f64, ti.i8, ti.i16, ti.i32, ti.i64, ti.u8, ti.u16, ti.u32, ti.u64))
''')
    expected = package.Model.numpy_types()
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 83
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        assert code.host.Model.numpy_types() == expected
    host = (tmp_path / 'sdk/host/model.py').read_text(encoding='utf8')
    assert 'lang.util' not in host


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_host_ndarray_checks_distinguish_field_views(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
from taichi_forge.lang._ndarray import Ndarray as Array

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.values = ti.ndarray(ti.f32, shape=n)
        self.vectors = ti.ndarray(ti.types.vector(2, ti.f32), shape=n)
        scope = ti.experimental.ResourceScope(self)
        count = scope.dim('n')
        scope.field_values = scope.field(ti.f32, shape=count)

    @ti.kernel
    def fill(self, values: ti.types.ndarray(dtype=ti.f32, ndim=1), gain: ti.f32):
        for i in values:
            values[i] = gain * i

    def classify(self, value: Array):
        from taichi_forge.lang._ndarray import Ndarray
        return isinstance(value, Array), isinstance(value, Ndarray), Array is Ndarray

    def bind_arrays(self, graph, arguments):
        from taichi_forge.lang._ndarray import Ndarray
        if not all(isinstance(value, Ndarray) or type(value) in (bool, int, float)
                   for value in arguments.values()):
            return None
        return graph.bind(arguments)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 17
    original = package.Model(3)
    for value, expected in (
        (original.values, True),
        (original.vectors, True),
        (original.field_values, False),
        (3, False),
    ):
        assert original.classify(value) == (expected, expected, True)
    original.fill(original.values, 2.0)
    probe = tmp_path / "consume_resource_types.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        class Graph:
            def bind(self, values):
                return values
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as loaded:
            a, b = loaded.host.Model(3), loaded.host.Model(7)
            for model in (a, b):
                for value, expected in ((model.values, True), (model.vectors, True),
                                        (model.field_values, False), (3, False), (np.ones(3), False)):
                    assert model.classify(value) == (expected, expected, True)
                arguments = {'array': model.values, 'vector': model.vectors, 'n': 2}
                assert model.bind_arrays(Graph(), arguments) is arguments
                assert model.bind_arrays(Graph(), {'field': model.field_values}) is None
                assert model.bind_arrays(Graph(), {'array': np.ones(3)}) is None
            external = runtime.ndarray('f32', (3,))
            assert a.classify(external) == (True, True, True)
            array_type = loaded.module('definition_fixture.model').Array
            for unsupported in (lambda: array_type(), lambda: issubclass(type(external), array_type),
                                lambda: type('Derived', (array_type,), {})):
                try:
                    unsupported()
                except TypeError:
                    pass
                else:
                    raise AssertionError('Unqualified resource implementation API was accepted')
            a.fill(a.values, 2.0)
            b.fill(b.values, -1.0)
            np.testing.assert_array_equal(a.values.to_numpy(), [0, 2, 4])
            np.testing.assert_array_equal(b.values.to_numpy(), -np.arange(7))
        print('HOST_RESOURCE_TYPES_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HOST_RESOURCE_TYPES_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_resource_import_keeps_unprojected_types_rejected(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
@ti.data_oriented
class Model:
    pass
"""
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="frontend submodule imports"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_keeps_cold_producer_paths_explicit_and_scalar_field_io_native(tmp_path, monkeypatch):
    source = STRUCT_FIELDS_SOURCE.replace("LAYOUT", "AOS") + """
class Legacy:
    def allocate(self):
        return ti.field(ti.i32, shape=3)
    def place(self):
        return ti.root.dense(None, 3)
    def allocate_tensor(self):
        return ti.Vector.field(3, ti.f32, shape=3)
    def allocate_record(self):
        return ti.types.struct(**{'x': ti.f32}).field(shape=3)

def classify(value):
    return (isinstance(value, ti.Field), isinstance(value, ti.ScalarField),
            isinstance(value, ti.MatrixField), isinstance(value, ti.StructField))

def scalar_roundtrip(model, value):
    model.total[None] = value
    return model.total[None]

def layout_names():
    return ti.Layout.AOS == ti.Layout.AOS, ti.Layout.AOS != ti.Layout.SOA

def legacy_capability_fallback():
    return getattr(ti, 'experimental', None) is None
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 18
    assert {item["operation"] for item in manifest["producer_only"]} == {
        "field",
        "root",
        "Vector.field",
        "types.struct.field",
    }
    original = package.Model(3)
    original.initialize(2.0)
    expected = original.particles.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        host = loaded.module("definition_fixture.model")
        a, b = loaded.host.Model(3), loaded.host.Model(7)
        a.initialize(2.0)
        b.initialize(-1.0)
        assert host.classify(a.total) == (True, True, False, False)
        assert host.classify(a.particles) == (True, False, False, True)
        assert host.classify(a.particles.position) == (True, False, True, False)
        assert host.classify(runtime.ndarray("f32", (3,))) == (False, False, False, False)
        assert host.layout_names() == (True, True)
        with pytest.raises(RuntimeError, match="frontend capability ti.experimental"):
            host.legacy_capability_fallback()
        assert host.scalar_roundtrip(a, 3.5) == 3.5
        assert b.total[None] == 0.0
        for name, array in a.particles.to_numpy().items():
            np.testing.assert_array_equal(array, expected[name])
        builder = loaded.graph_builder()
        builder.dispatch(a.step, builder.private_scalar("delta", "f32", 2.0))
        builder.compile().run({})
        assert a.total[None] == 4.0
        resources = set(runtime._resources)
        for method in ("allocate", "place", "allocate_tensor", "allocate_record"):
            with pytest.raises(RuntimeError, match="producer resource declaration lowering"):
                getattr(host.Legacy(), method)()
            assert set(runtime._resources) == resources
        with pytest.raises(TypeError, match="zero-dimensional Field"):
            a.particles.mass[None]
        a.total._group_owner.close()
        with pytest.raises((ValueError, RuntimeError)):
            host.scalar_roundtrip(a, 1.0)
        assert host.scalar_roundtrip(b, -4.0) == -4.0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_host_zero_dimensional_tensor_assignment(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.vector = scope.vector_field(3, ti.f32, shape=())
        scope.matrix = scope.matrix_field(2, 2, ti.f32, shape=())
        scope.marker = scope.field(ti.i32, shape=())
    def initialize(self, gain):
        self.marker[None] = 17
        self.vector[None] = ti.Vector([gain, gain + 1, gain + 2])
        self.matrix[None] = ti.Matrix([[gain, 2], [3, gain + 4]])
    @ti.kernel
    def checksum(self) -> ti.f32:
        return self.vector[None].sum() + self.matrix[None].sum() + self.marker[None]
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    original = package.Model()
    original.initialize(2.5)
    expected = original.checksum()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        first, second = loaded.host.Model(), loaded.host.Model()
        first.initialize(2.5)
        second.initialize(-2.0)
        assert first.checksum() == expected
        assert first.marker[None] == second.marker[None] == 17
        np.testing.assert_array_equal(first.vector.to_numpy(), [2.5, 3.5, 4.5])
        np.testing.assert_array_equal(first.matrix.to_numpy(), [[2.5, 2], [3, 6.5]])
        np.testing.assert_array_equal(second.vector.to_numpy(), [-2, -1, 0])
        with pytest.raises(ValueError, match="shape"):
            first.vector[None] = [1, 2]
        with pytest.raises(TypeError, match="zero-dimensional Field"):
            first.vector[0] = [1, 2, 3]
        # A copied NumPy tensor is not a writable Field reference. Keep tensor
        # reads explicit until Host element writeback semantics are supported.
        with pytest.raises(TypeError, match="zero-dimensional Field"):
            first.vector[None]
        assert first.checksum() == expected


@pytest.mark.parametrize("eager", ["value = ti.field(ti.i32, shape=3)", "def setup(value=ti.FieldsBuilder()): pass"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_does_not_defer_eager_unprojected_allocations(tmp_path, monkeypatch, eager):
    source = "import taichi_forge as ti\nclass Model: pass\n" + eager
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="eager Host code"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_declaration_failure_defers_only_unresolved_template_diagnostics(tmp_path, monkeypatch):
    source = """
        import taichi_forge as ti
        class Model: pass
        @ti.kernel
        def store(owner: ti.template(), array: ti.types.ndarray()):
            array[0] = owner.value[None]
    """
    broken = """
        import taichi_forge as ti
        if False:
            @ti.func
            def nested(x):
                return x
    """
    package = _source_package(tmp_path, monkeypatch, source, extra_modules={"broken": broken})
    with pytest.raises(ti.aot.PackageExportError, match="declaration preflight") as failure:
        ti.aot.check_package(package)
    message = str(failure.value)
    assert "definition_fixture.broken:" in message
    assert "store argument 'array': ndarray arguments require" in message
    assert "template input requires" not in message


@pytest.mark.parametrize("array_annotation", ["ti.types.ndarray(ndim=1)", "ti.types.ndarray(dtype=ti.f32)"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_reports_input_signature_gaps_before_numerical_compilation(tmp_path, monkeypatch, array_annotation):
    source = SOURCE + f"""
@ti.kernel
def use_template(data: ti.template()):
    data[0] = 4
@ti.kernel
def use_array(data: {array_annotation}):
    data[0] = 5
"""
    package = _source_package(tmp_path, monkeypatch, source)
    module = sys.modules["definition_fixture.model"]

    def reject_compile(*args, **kwargs):
        raise AssertionError("Signature errors must be collected before numerical compilation")

    monkeypatch.setattr(ti.aot.Component, "compile", reject_compile)
    with pytest.raises(ti.aot.PackageExportError, match="entry signature preflight") as failure:
        ti.aot.export_package(package, tmp_path / "sdk")
    message = str(failure.value)
    assert "use_template argument 'data': template input requires a definition-proven" in message
    assert "use_array argument 'data': ndarray arguments require explicit element type/rank" in message
    assert "object at 0x" not in message
    assert module.constructors == 0
    assert not (tmp_path / "sdk").exists()
    # JIT still uses the actual caller's types; package rejection is not a JIT restriction.
    field = ti.field(ti.i32, shape=3)
    module.use_template(field)
    assert field[0] == 4
    data = ti.ndarray(ti.f32, shape=3)
    module.use_array(data)
    assert data[0] == 5


@pytest.mark.parametrize("helper_kind", ["func", "real_func", "pyfunc"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_compiles_definitions_without_constructor_or_test_trace(tmp_path, monkeypatch, helper_kind):
    source = SOURCE.replace(
        "@ti.func\n    def affine(self, x):", f"@ti.{helper_kind}\n    def affine(self, x: ti.f32) -> ti.f32:"
    )
    package = _source_package(tmp_path, monkeypatch, source)
    assert "definition_fixture.unimported" not in sys.modules
    model_module = sys.modules["definition_fixture.model"]
    result = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert model_module.constructors == 0
    expected_entries = {
        "initialize",
        "add",
        "subtract",
        "unused_public_function",
        "available_without_a_test",
    }
    if helper_kind == "pyfunc":
        expected_entries.add("affine")
    assert {item["definition"].rsplit(".", 1)[-1] for item in result["entries"].values()} == expected_entries
    host = (tmp_path / "sdk/host/model.py").read_text(encoding="utf8")
    assert "scale" not in host
    assert "return x * gain" not in (tmp_path / "sdk/host/device_helpers.py").read_text(encoding="utf8")
    assert not any(
        isinstance(n, ast.FunctionDef) and n.name in {"affine", "initialize", "add", "subtract"}
        for cls in ast.parse(host).body
        if isinstance(cls, ast.ClassDef)
        for n in cls.body
    )
    assert "def step" in host and "def __init__" in host and "def description" in host
    assert not list((tmp_path / "sdk").rglob("*.pyd"))

    # Ordinary JIT continues using the unmodified source class and decorators.
    jit = package.Model(7, 2.0)
    jit.step(False, 1.25)
    np.testing.assert_array_equal(jit.values.to_numpy(), np.arange(7, dtype=np.float32) * 2 - 0.75)

    probe = tmp_path / "consumer.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib
        import importlib.abc
        import json
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError('Private frontend/source import: ' + fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime:
            with load_package(runtime, sys.argv[1]) as code:
                a, b = code.host.Model(7, 2.0), code.host.Model(19, -3.0)
                a.step(False, 1.25)
                b.step(True, 4.0)
                read = lambda model: np.frombuffer(model.values.read(), np.float32)
                np.testing.assert_array_equal(read(a), np.arange(7, dtype=np.float32) * 2 - .75)
                np.testing.assert_array_equal(read(b), np.arange(19, dtype=np.float32) * -3 + 4.5)
                assert a.description() == 'Model with 7 values'
                if sys.argv[3] == 'pyfunc':
                    assert a.affine(3.0) == 6.0 and b.affine(3.0) == -9.0
                module = importlib.import_module(code.host.__name__ + '.model')
                assert module.unused_public_function(5) == 22
                with load_package(runtime, sys.argv[1]) as other:
                    c = other.host.Model(3, 4.0)
                    late = importlib.import_module(code.host.__name__ + '.unimported')
                    assert late.available_without_a_test(4) == 20
                    a.gain = 5.0
                    a.initialize(a.values, offset=2.0)  # bound to a's package, not the active other package
                    np.testing.assert_array_equal(read(a), np.arange(7, dtype=np.float32) * 5 + 2)
                    np.testing.assert_array_equal(read(c), np.arange(3, dtype=np.float32) * 4 + .5)
                assert late.available_without_a_test(7) == 35
                b.step(False, 1.0)
                np.testing.assert_array_equal(read(b), np.arange(19, dtype=np.float32) * -3 + 3.5)
            try:
                a.add(a.values, 1.0)
            except RuntimeError as error:
                assert 'closed' in str(error)
            else:
                raise AssertionError('Retired package accepted invocation')
        assert 'taichi_forge' not in sys.modules and 'taichi' not in sys.modules
        print(json.dumps({'source_free': True, 'instances': 3, 'both_host_branches': True}))
    """),
        encoding="utf8",
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[4] / "packaging/runtime/src"),
        TAICHI_NATIVE_RUNTIME_DIR=str(Path(utils._loaded_native_runtime_path).parent),
        TAICHI_RUNTIME_DIR=utils._runtime_bitcode_dir(),
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), result["target"], helper_kind],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"source_free": true' in result.stdout


@pytest.mark.parametrize(
    "source, diagnostic",
    [
        (
            SOURCE.replace(
                "self.values = ti.ndarray(ti.f32, shape=n)",
                "if n > 0:\n            self.values = ti.ndarray(ti.f32, shape=n)",
            ),
            "conditional",
        ),
        (SOURCE.replace("ti.ndarray(ti.f32, shape=n)", "ti.field(ti.f32, shape=n, order='j')"), "Invalid axis"),
        (SOURCE.replace("ti.ndarray(ti.f32, shape=n)", "ti.field(ti.f32, shape=(n,n), order='ii')"), "axes in order"),
        (SOURCE.replace("ti.ndarray(ti.f32, shape=n)", "ti.field(ti.f32, shape=n, order='ij')"), "dimensionality"),
        (
            SOURCE.replace("ti.ndarray(ti.f32, shape=n)", "ti.field(ti.f32, shape=n, order='i' if n else None)"),
            "literal axis",
        ),
        (SOURCE.replace("range(self.n)", "ti.static(range(self.n))"), "runtime capture"),
        (
            SOURCE.replace('return f"Model with {self.n} values"', "return self.affine(3)"),
            "Host references a device-only helper",
        ),
        (
            SOURCE.replace('return f"Model with {self.n} values"', "return scale(3, self.gain)"),
            "Host references a device-only helper",
        ),
        (
            SOURCE.replace('return f"Model with {self.n} values"', "return ti.f32(self.gain)"),
            "Host scalar casts",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproven_definitions_without_publishing(tmp_path, monkeypatch, source, diagnostic):
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_backend_selection_keeps_live_jit_and_initializes_cold_backend(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch)
    program = ti.lang.impl.get_runtime().prog
    with pytest.raises(ValueError, match="live JIT"):
        ti.aot.export_package(package, tmp_path / "wrong", arch="cuda")
    assert ti.lang.impl.get_runtime().prog is program
    with pytest.raises(ValueError, match="arch must"):
        ti.aot.export_package(package, tmp_path / "unknown", arch="automatic")
    ti.reset()
    result = ti.aot.export_package(package, tmp_path / "cold", arch="cpu")
    assert result["target"] == ti.cpu.name
    assert ti.lang.impl.current_cfg().arch == ti.cpu
