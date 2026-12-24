"""Forward optional query owners without demanding their storage at the call site."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package

from tests import test_utils
from tests.python.aot_package.support.fixtures import _source_package


def test_package_optional_query_members_use_exact_paths_without_repeated_scans():
    from types import SimpleNamespace
    from taichi_forge.aot._component import Array
    from taichi_forge.aot._package_export.owners.optional import project_owned_records
    from taichi_forge.types import primitive_types

    class Unrelated(dict):
        reads = 0

        def get(self, key, default=None):
            if key == 'path':
                self.reads += 1
            return super().get(key, default)

    unrelated = Unrelated(kind='value', path=['other', 'values'])
    schema = {'root': dict(kind='owner_input'), 'other': unrelated}
    arrays = {}
    for i in range(12):
        name, flag = f'view{i}', f'has{i}'
        path = ['root', name]
        schema[flag] = dict(kind='static', path=['root', flag], choices=[('bool', False), ('bool', True)])
        schema[name] = dict(kind='owner', path=path, conditions={flag: True})
        schema[f'a{i}'] = dict(kind='ndarray', path=[*path, 'values'], external=True, conditions={flag: True})
        arrays[f'a{i}'] = Array(primitive_types.f32, 1)
    # An incompatible descendant of view10 must not block view1.
    schema['extra'] = dict(kind='constant', path=['root', 'view10', 'extra', 'tag'])
    paths = {key: tuple(item.get('path', (key,))) for key, item in schema.items()}
    original = dict(schema)
    unrelated.reads = 0
    env = SimpleNamespace(declarations=arrays, _paths=paths, _set_declarations=arrays.update)
    project_owned_records(env, schema, borrowed=True)
    assert unrelated.reads < 12
    assert [item['input_record'] for item in schema.values() if 'input_record' in item] == [
        f'view{i}' for i in range(12) if i != 10
    ]
    assert all('input_record' not in item for item in original.values())


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_optional_owner_template_guard_and_actual_member_access(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Leaf:
    def __init__(self, wide: bool):
        self.wide = wide
        scope = ti.experimental.ResourceScope(self)
        scope.static('wide', choices=(False, True))
        scope.data = scope.field(ti.f64 if self.wide else ti.f32, shape=(), initialization='zero')
@ti.func
def lookup(leaf: ti.template()):
    return ti.cast(leaf.data[None], ti.f32)
@ti.func
def guarded(leaf: ti.template()):
    result = -2.
    if ti.static(leaf is not None):
        result = lookup(leaf)
    return result
@ti.data_oriented
class Model:
    def __init__(self, enabled: bool, wide: bool):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            scope.leaf = Leaf(wide)
        else:
            scope.record('leaf', None, optional=True)
    @ti.func
    def relay(self, child: ti.template()):
        return guarded(child)
    @ti.kernel
    def read(self) -> ti.f32:
        return self.relay(child=self.leaf)
    @ti.kernel
    def required(self) -> ti.f32:
        return lookup(self.leaf)
""")
    output = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, output, artifact_format='unified-bitcode-library')
    entries = [entry['definition'].split('.')[-1] for entry in manifest['base']['entries'].values()]
    assert entries.count('read') == 3
    assert entries.count('required') == 2
    assert package.Model(False, False).read() == -2.
    ti.reset()
    with Runtime('cpu') as runtime, load_package(runtime, output) as code:
        absent = code.host.Model(False, False)
        assert absent.read() == -2.
        with pytest.raises(ValueError):
            absent.required()
        for wide in (False, True):
            model = code.host.Model(True, wide)
            for value in (3., 7.):
                model.leaf.data.from_numpy(np.array(value, np.float64 if wide else np.float32))
                assert model.read() == model.required() == value


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_vector_value_and_disjoint_loop_locals_share_one_body(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
    @ti.kernel
    def read(self, x: ti.f32) -> ti.f32:
        value = ti.Vector([1., 2., 3.])
        for _ in range(1):
            if ti.static(self.enabled):
                value = ti.Vector.zero(ti.f32, 3)
                for i in range(2):
                    delta = ti.Vector([x, x, x])
                    value += delta
            for j in range(3):
                delta = ti.Vector([x, -x])
                value[j] += delta[0]
        return value.sum()
""")
    output = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, output, artifact_format='unified-bitcode-library')
    assert sum(e['definition'].endswith('.Model.read') for e in manifest['base']['entries'].values()) == 1
    expected = {(flag, x): package.Model(flag).read(x) for flag in (False, True) for x in (2., 5.)}
    ti.reset()
    with Runtime('cpu') as runtime, load_package(runtime, output) as code:
        for enabled in (False, True):
            for value in (2., 5.):
                reference = 9 * value if enabled else 6 + 3 * value
                assert code.host.Model(enabled).read(value) == expected[enabled, value] == reference


_EMPTY_TEMPLATE = """
import taichi_forge as ti
from dataclasses import dataclass
@dataclass(frozen=True)
class Adapter:
    value: object

def dispatch(builder, kernel, arguments):
    inputs = {k: v.value if isinstance(v, Adapter) else v for k, v in arguments.items()}
    builder.dispatch(kernel, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.i32),
                     template_args=inputs)

@ti.data_oriented
class Model:
    def __init__(self):
        self.empty = None
        self.hook = None
        scope = ti.experimental.ResourceScope(self)
        scope.constant('empty')
        scope.static('hook', choices=(None,), kernel_only=True)
        scope.value_out = scope.field(ti.i32, shape=(), initialization='zero')

    def source(self):
        return self.hook

    @ti.kernel
    def query(self, hook: ti.template(), gain: ti.i32) -> ti.i32:
        result = gain
        if ti.static(hook is not None):
            result += 10
        return result

    def read(self, gain):
        return self.query(self.source(), gain)

    def fixed(self, gain):
        return self.query(self.empty, gain)

    @ti.kernel
    def write(self, hook: ti.template(), gain: ti.i32):
        self.value_out[None] = gain
        if ti.static(hook is not None):
            self.value_out[None] += 10

    def graph(self):
        builder = ti.graph.GraphBuilder()
        dispatch(builder, self.write, {'self': self, 'hook': self.source()})
        return builder.compile()
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_declared_none_template_checks_actual_host_binding(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, _EMPTY_TEMPLATE)
    output = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, output, artifact_format="unified-bitcode-library")
    assert sum(e["definition"].endswith(".Model.query") for e in manifest["base"]["entries"].values()) == 1
    model = package.Model()
    assert model.fixed(1) == model.read(1) == 1
    model.hook = 2
    assert model.read(1) == 11
    ti.reset()
    with Runtime("cpu") as runtime, load_package(runtime, output) as code:
        model = code.host.Model()
        assert model.fixed(3) == model.read(3) == 3
        graph = model.graph()
        graph.run(dict(gain=8))
        assert model.value_out.to_numpy().item() == 8
        model.hook = 1
        with pytest.raises(ValueError):
            model.read(3)
        with pytest.raises(ValueError):
            model.graph()
        model.hook = None
        assert model.read(4) == 4


@pytest.mark.parametrize("declaration", [
    "",
    "scope.static('hook', choices=(None,))",
    "scope.static('hook', choices=(None, 1), kernel_only=True)",
])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_python_none_initializer_does_not_declare_a_template(tmp_path, monkeypatch, declaration):
    source = _EMPTY_TEMPLATE.replace("scope.static('hook', choices=(None,), kernel_only=True)", declaration)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="unproven template|template input"):
        ti.aot.export_package(package, tmp_path / "sdk", artifact_format="unified-bitcode-library")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_optional_alias_preserves_absent_fallback_in_nested_queries(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.data_oriented
class Query:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.data = scope.field(ti.f32, shape=(), initialization="zero")
    @ti.func
    def read(self):
        return self.data[None]

@ti.data_oriented
class Dome:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.query = Query()

@ti.data_oriented
class Light:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False, True))
        if self.enabled:
            scope.dome = Dome()
        else:
            scope.record("dome", None, optional=True)
        if self.enabled:
            scope.owner_reference("lookup", self.dome.query)
        else:
            scope.record("lookup", None, optional=True)

    @ti.func
    def shade(self, sky):
        value = 0.
        if ti.static(self.lookup is not None):
            value = self.lookup.read()
        if ti.static(self.lookup is None):
            value += sky
        return value

    @ti.kernel
    def local(self, sky: ti.f32) -> ti.f32:
        return self.shade(sky)

@ti.data_oriented
class Model:
    def __init__(self, enabled: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.light = Light(enabled)

    @ti.kernel
    def render(self, sky: ti.f32) -> ti.f32:
        return self.light.shade(sky)
""")
    output = tmp_path / "sdk"
    ti.aot.export_package(package, output, artifact_format="unified-bitcode-library")
    for enabled in (False, True):
        model = package.Model(enabled)
        if enabled:
            model.light.lookup.data[None] = 9.
        expected = 9. if enabled else 3.
        assert model.light.local(3.) == model.render(3.) == expected

    ti.reset()
    with Runtime("cpu") as runtime, load_package(runtime, output) as code:
        for enabled in (False, True):
            model = code.host.Model(enabled)
            if enabled:
                assert model.light.lookup is model.light.dome.query
                model.light.lookup.data.from_numpy(np.array(9., np.float32))
            for sky in (3., 7.):
                expected = 9. if enabled else sky
                assert model.light.local(sky) == model.render(sky) == expected
