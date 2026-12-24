"""Typed owner admission, binding guards and identity across calls."""

import ast
import json
import sys
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import OWNER_INPUT_SOURCE, TYPED_FIELD_INPUT_SOURCE, TYPED_OWNER_INPUT_SOURCE


@pytest.mark.parametrize("annotation", ["Storage", '"Storage"', "'\"Storage\"'"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_owner_input_needs_no_constructor_call_sample(tmp_path, monkeypatch, annotation):
    source = OWNER_INPUT_SOURCE[: OWNER_INPUT_SOURCE.index("class Forward:")]
    source = source.replace("        scope.reader = Reader(self)\n", "").replace(
        "def __init__(self, source):", f"def __init__(self, source: {annotation}):"
    )
    package = _source_package(
        tmp_path, monkeypatch, source, initializer="from .model import Reader as Model, Storage\n"
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    # The same step definition accepts both Storage configurations. Verify
    # admission, the source alias and the selected bias on the loaded package.
    assert sorted(item["definition"] for item in manifest["entries"].values()) == [
        "definition_fixture.model.Reader.step",
        "definition_fixture.model.Storage.clear",
        "definition_fixture.unimported.available_without_a_test",
    ]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n, first, bias in ((7, True, 7), (9, False, 2)):
            storage = code.host.Storage(n, first)
            reader = code.host.Model(storage)
            reader.step(3.0)
            assert reader.alias is storage.values
            np.testing.assert_array_equal(storage.values.to_numpy(), 3 * np.arange(n) + bias)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_protocol_method_uses_follow_the_bound_query(tmp_path, monkeypatch):
    source = """import taichi_forge as ti
@ti.data_oriented
class Offset:
    def __init__(self, level: int):
        self.level = level
        ti.experimental.ResourceScope(self).static('level', choices=(1, 2))
    @ti.func
    def lookup(self, value):
        if ti.static(self.level == 2):
            value += 7
        return value
@ti.data_oriented
class Unrolled:
    def __init__(self, level: int):
        self.level = level
        ti.experimental.ResourceScope(self).static('level', choices=(1, 2))
    @ti.func
    def lookup(self, value):
        for i in ti.static(range(self.level)):
            value += 3
        return value
@ti.data_oriented
class Model:
    def __init__(self, source: Offset | Unrolled):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
    @ti.func
    def sample(self, value):
        return self.source.lookup(value)
    @ti.kernel
    def run(self, value: ti.i32) -> ti.i32:
        return self.sample(value)
"""
    package = _source_package(tmp_path, monkeypatch, source, initializer='from .model import Model, Offset, Unrolled\n')
    artifact_format = 'bc-library' if ti.cfg.arch == ti.cuda else 'bc'
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format=artifact_format)
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.run')]
    assert len(entries) == 3  # One numeric condition and two genuine unroll counts.
    assert sum(any('prepare_static' in capture for capture in e['captures']) for e in entries) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for name in ('Offset', 'Unrolled'):
            for level in (1, 2):
                original = package.Model(getattr(package, name)(level))
                loaded = code.host.Model(getattr(code.host, name)(level))
                for value in (4, -8):
                    assert loaded.run(value) == original.run(value)


def test_package_unresolved_protocol_call_keeps_other_method_uses():
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = """import taichi_forge as ti
class First:
    @ti.func
    def lookup(self):
        return self.offset
class Second:
    @ti.func
    def lookup(self):
        return self.scale
class Reader:
    @ti.kernel
    def run(self, other: ti.template()):
        return self.source.lookup() + other.lookup()
"""
    tree = ast.parse(source)
    proof = StaticPreparation(
        [('model', None, None, source, tree, decorator_resolver(tree), None, None)],
        method_implementations={'model.First': {'lookup': 'model.First.lookup'}},
    )
    uses = proof.entry_uses('model.Reader.run', {(): 'model.Reader', ('source',): 'model.First'})
    assert {'offset', 'scale'} <= uses.keys()


@pytest.mark.parametrize("quoted", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_owner_union_uses_declared_types_without_constructor_samples(tmp_path, monkeypatch, quoted):
    annotation = 'ScalarStorage | VectorStorage'
    if quoted:
        annotation = repr(annotation)
    source = TYPED_OWNER_INPUT_SOURCE.split('@ti.data_oriented\nclass Model:')[0]
    source = source.replace('def __init__(self, source):', f'def __init__(self, source: {annotation}):')
    if quoted:
        source = source.replace("scope.owner_reference('source', source)", 'scope.source = source')
        source = source.replace("        scope.derived_dim('n', scope.owner_dim('source', 'n'))\n", '')
    package = _source_package(tmp_path, monkeypatch, source,
                              initializer='from .model import Reader as Model, ScalarStorage, VectorStorage\n')
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert sys.modules['definition_fixture.model'].constructors == 0
    assert len(manifest['input_families']['definition_fixture.model.Reader']) == 2
    assert sum(item['definition'].endswith('.common') for item in manifest['entries'].values()) == 1
    original_storage = package.VectorStorage(5)
    original_storage.values.from_numpy(np.ones((5, 3), np.float32))
    original = package.Model(original_storage)
    original.step(2.0)
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        scalar, vector = code.host.ScalarStorage(7), code.host.VectorStorage(5)
        a, b = code.host.Model(scalar), code.host.Model(vector)
        vector.values.from_numpy(np.ones((5, 3), np.float32))
        a.step(3.0)
        b.step(2.0)
        np.testing.assert_array_equal(a.output.to_numpy(), 9.0)
        np.testing.assert_array_equal(b.output.to_numpy(), original.output.to_numpy())
        vector.values.from_numpy(np.full((5, 3), 4., np.float32))
        b.step(-2.0)
        np.testing.assert_array_equal(b.output.to_numpy(), -14.0)
        np.testing.assert_array_equal(a.output.to_numpy(), 9.0)
        assert a.source is scalar and b.source is vector
        for wrong in (None, a, scalar.values):
            with pytest.raises(ValueError, match='unique declared'):
                code.host.Model(wrong)
    probe = tmp_path / 'consume_owner_union.py'
    probe.write_text('''
import importlib.abc, sys
import numpy as np
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source unavailable: ' + fullname)
sys.meta_path.insert(0, RejectSource())
from taichi_forge_runtime.aot import Runtime, load_package
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(code.host.ScalarStorage(13)), code.host.Model(code.host.VectorStorage(11))
    a.step(4.0)
    b.step(-2.0)
    np.testing.assert_array_equal(a.output.to_numpy(), 12.0)
    np.testing.assert_array_equal(b.output.to_numpy(), 10.0)
print('OWNER_UNION_SOURCE_FREE_OK')
''', encoding='utf8')
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=True, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'OWNER_UNION_SOURCE_FREE_OK' in result.stdout


@pytest.mark.parametrize('wrong', [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_union_checks_declared_constructor_calls(tmp_path, monkeypatch, wrong):
    source = TYPED_OWNER_INPUT_SOURCE.replace('def __init__(self, source):',
        'def __init__(self, source: ScalarStorage | VectorStorage):')
    if wrong:
        source = source.replace('Reader(self.scalar)', 'Reader(self)')
    package = _source_package(tmp_path, monkeypatch, source)
    if wrong:
        with pytest.raises(ValueError, match='declared source type'):
            ti.aot.export_package(package, tmp_path / 'sdk')
        assert not (tmp_path / 'sdk').exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model(7, 5)
        model.graph().run(dict(gain=2.0))
        np.testing.assert_array_equal(model.first.output.to_numpy(), 6.0)
        np.testing.assert_array_equal(model.second.output.to_numpy(), -10.0)


@pytest.mark.parametrize('implicit_presence', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_owner_union_constructs_absent_without_extra_context(tmp_path, monkeypatch, implicit_presence):
    source = TYPED_OWNER_INPUT_SOURCE.split('@ti.data_oriented\nclass Model:')[0]
    source = source.replace('def __init__(self, source):',
        'def __init__(self, n: int, source: ScalarStorage | VectorStorage | None = None):')
    source = source.replace("        scope.owner_reference('source', source)\n"
                            "        self.n = source.n\n"
                            "        scope.derived_dim('n', scope.owner_dim('source', 'n'))",
        "        self.n = n\n"
        "        self.has_source = source is not None\n"
        "        scope.static('has_source', choices=(False, True))\n"
        "        if self.has_source:\n"
        "            scope.owner_reference('source', source)\n"
        "        else:\n"
        "            scope.record('source', None, optional=True)")
    source = source.replace('            self.output[i] = gain * self.source.read(i)',
        '            self.output[i] = gain\n'
        '            if ti.static(self.has_source):\n'
        '                self.output[i] += self.source.read(i)')
    if implicit_presence:
        source = source.replace("        self.has_source = source is not None\n", '')
        source = source.replace("        scope.static('has_source', choices=(False, True))\n", '')
        source = source.replace('if self.has_source:', 'if source is not None:')
        source = source.replace('ti.static(self.has_source)', 'ti.static(self.source is not None)')
    package = _source_package(tmp_path, monkeypatch, source,
        initializer='from .model import Reader as Model, ScalarStorage, VectorStorage\n')
    expected = []
    for storage in (None, package.ScalarStorage(5), package.VectorStorage(5)):
        original = package.Model(5, storage)
        original.step(2.0)
        expected.append(original.output.to_numpy())
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert len(manifest['input_families']['definition_fixture.model.Reader']) == 2
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        models = [code.host.Model(5), code.host.Model(5, code.host.ScalarStorage(5)),
                  code.host.Model(5, code.host.VectorStorage(5))]
        for model, reference in zip(models, expected):
            model.step(2.0)
            np.testing.assert_array_equal(model.output.to_numpy(), reference)
        models[0].step(-7.0)
        np.testing.assert_array_equal(models[0].output.to_numpy(), -7.0)
        np.testing.assert_array_equal(models[1].output.to_numpy(), expected[1])
        for wrong in (models[0], models[1].source.values, object()):
            with pytest.raises(ValueError, match='unique declared'):
                code.host.Model(5, wrong)
        with load_package(runtime, tmp_path / 'sdk') as other:
            with pytest.raises(ValueError, match='unique declared'):
                code.host.Model(5, other.host.ScalarStorage(5))


@pytest.mark.parametrize('template_field', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_graph_array_exemplar_keeps_runtime_binding(tmp_path, monkeypatch, template_field):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    @ti.kernel
    def write(self, gain: ti.f32, out: ti.types.ndarray(dtype=ti.math.vec3, ndim=1)):
        for i in range(out.shape[0]):
            out[i] = ti.Vector([gain, i, -gain])
    def graph(self, exemplar):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.write,
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32),
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'out', ti.math.vec3, ndim=1),
            template_args={'self': self, 'out': exemplar})
        return builder.compile()
'''
    if template_field:
        source = source.replace('class Model:', '''class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.f32, shape=(), initialization='zero')''')
        source = source.replace('ndim=1)):', 'ndim=1), bias: ti.template()):')
        source = source.replace('out[i] = ti.Vector([gain, i, -gain])',
                                'out[i] = ti.Vector([gain + bias[None], i, -gain])')
        source = source.replace("'out': exemplar}", "'out': exemplar, 'bias': self.bias}")
        source += '''
    def run(self, gain, out):
        self.write(gain, out, self.bias)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    exemplar = ti.Vector.ndarray(3, ti.f32, shape=2)
    output = ti.Vector.ndarray(3, ti.f32, shape=7)
    package.Model().graph(exemplar).run(dict(gain=2.0, out=output))
    expected = output.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model()
        exemplar = runtime.ndarray('f32', (2,), element_shape=(3,))
        output = runtime.ndarray('f32', (7,), element_shape=(3,))
        allocated = set(runtime._resources)
        graph = model.graph(exemplar)
        assert set(runtime._resources) == allocated
        # Recording retains only the ABI. Retiring the compile hint must not
        # retire the actual invocation, whose size/data come from its binding.
        exemplar._memory.close()
        graph.run(dict(gain=2.0, out=output))
        np.testing.assert_array_equal(output.to_numpy(), expected)
        graph.run(dict(gain=-3.0, out=output))
        expected[:, 0], expected[:, 2] = -3.0, 3.0
        np.testing.assert_array_equal(output.to_numpy(), expected)
        wrong = runtime.ndarray('f32', (7,))
        with pytest.raises(ValueError, match="exemplar.*type"):
            model.graph(wrong)
        with pytest.raises(RuntimeError, match='closed'):
            model.graph(exemplar)


@pytest.mark.parametrize("borrowed", [False, True])
def test_package_binding_guard_observes_optional_parent_and_live_host_values(borrowed):
    from types import SimpleNamespace
    from taichi_forge_runtime.aot._package_calls import OwnerGuard
    from taichi_forge_runtime.aot._package_values import HostTensor

    package = SimpleNamespace(_manifest={'owners': {}})
    if borrowed:
        from taichi_forge._lib import core
        package.runtime = SimpleNamespace(_owner_namespace_versions=getattr(core, "_aot_namespace_versions", None))
    owner = SimpleNamespace(child=None, value=0.0, vector=HostTensor([1.0, 2.0]), values=[1])
    contract = dict(captures=[dict(name=name, kind='value', path=path)
                             for name, path in (('child_value', ['child', 'value']),
                                                ('child_vector', ['child', 'vector']),
                                                ('value', ['value']), ('vector', ['vector']),
                                                ('values', ['values']))])
    guard = OwnerGuard.for_graph(package, owner, [contract])
    assert guard.matches(owner)
    owner.child = SimpleNamespace(value=4.0, vector=HostTensor([3.0, 4.0]))
    assert not guard.matches(owner)
    for update in (lambda: setattr(owner, 'value', -0.0),
                   lambda: owner.vector.__setitem__(0, 9.0),
                   lambda: owner.values.__setitem__(0, 2),
                   lambda: setattr(owner.child, 'value', 5.0),
                   lambda: setattr(owner, 'child', None)):
        guard = OwnerGuard.for_graph(package, owner, [contract])
        assert guard.matches(owner)
        update()
        assert not guard.matches(owner)


def test_package_binding_guard_checks_identity_before_value_tokens():
    from types import SimpleNamespace
    from taichi_forge_runtime.aot._package_calls import OwnerGuard

    class Resource:
        def __eq__(self, other):
            raise AssertionError("Resource binding must compare handles by identity")

    package = SimpleNamespace(_manifest={"owners": {}})
    owner = SimpleNamespace(handle=Resource(), scale=float("1.25"), bias=0.0)
    contract = dict(captures=[dict(name=name, kind="value") for name in vars(owner)])
    guard = OwnerGuard.for_graph(package, owner, [contract])
    assert guard.matches(owner)
    owner.scale = float("1.25")
    assert guard.matches(owner)
    owner.bias = -0.0
    assert not guard.matches(owner)
    owner.bias = 0.0
    owner.handle = Resource()
    assert not guard.matches(owner)


def test_package_binding_guard_observes_namespace_and_descriptor_changes():
    from types import SimpleNamespace
    from taichi_forge._lib import core
    from taichi_forge_runtime.aot._package_calls import OwnerGuard

    class Base:
        policy = 2

    class Owner(Base):
        pass

    owner = Owner()
    owner.resource = object()
    runtime = SimpleNamespace(_owner_namespace_versions=getattr(core, "_aot_namespace_versions", None))
    package = SimpleNamespace(runtime=runtime, _manifest={'owners': {}})
    contract = dict(captures=[dict(name=name, kind='value') for name in ('policy', 'optional', 'resource')])
    guard = OwnerGuard.for_graph(package, owner, [contract])
    assert guard.matches(owner)
    vars(owner)['unrelated'] = 5
    assert guard.matches(owner)
    vars(owner)['optional'] = 0
    assert not guard.matches(owner)
    del owner.optional
    assert guard.matches(owner)
    cell = [2]
    Base.policy = property(lambda self: cell[0])
    assert guard.matches(owner)
    cell[0] = 3
    assert not guard.matches(owner)
    Base.policy = 2
    vars(owner)['resource'] = object()
    assert not guard.matches(owner)


def test_package_binding_guard_tracks_nested_namespaces_separately(monkeypatch):
    from types import SimpleNamespace
    from taichi_forge._lib import core
    from taichi_forge_runtime.aot._package_calls import OwnerGuard

    class Owner:
        pass

    owner = Owner()
    owner.child = Owner()
    owner.child.resource = object()
    owner.child.values = [3]
    runtime = SimpleNamespace(_owner_namespace_versions=getattr(core, "_aot_namespace_versions", None))
    package = SimpleNamespace(runtime=runtime, _manifest={"owners": {}})
    contract = dict(captures=[dict(name=name, kind="value", path=["child", name])
                              for name in ("resource", "values", "optional")])
    guard = OwnerGuard.for_graph(package, owner, [contract])
    reads = []
    read = OwnerGuard.read

    def count_reads(guard, obj):
        reads.append(obj)
        return read(guard, obj)

    monkeypatch.setattr(OwnerGuard, "read", count_reads)
    owner.frame = 1
    assert guard.matches(owner)
    if runtime._owner_namespace_versions and runtime._owner_namespace_versions(owner):
        assert owner.child not in reads
    owner.child.values.append(4)
    assert not guard.matches(owner)
    owner.child.values.pop()
    owner.child.optional = 3
    assert not guard.matches(owner)
    del owner.child.optional
    assert guard.matches(owner)
    previous = owner.child
    owner.child = Owner()
    assert not guard.matches(owner)
    del owner.child
    assert not guard.matches(owner)
    owner.child = previous
    assert guard.matches(owner)
    Owner.child = property(lambda self: None)
    assert not guard.matches(owner)


def test_package_binding_guard_uses_dimension_paths_and_observes_deleted_attributes():
    from types import SimpleNamespace
    from taichi_forge_runtime.aot._package_calls import OwnerGuard

    class Owner(SimpleNamespace):
        alias_reads = 0

        def __getattribute__(self, name):
            if name == 'symbol_n':
                type(self).alias_reads += 1
            return super().__getattribute__(name)

    owner = Owner(child=SimpleNamespace(n=4), extent=4, live=7)
    package = SimpleNamespace(_manifest={'owners': {}})
    contract = dict(captures=[
        dict(name='symbol_extent', kind='dimension', dimension_relations={
            'symbol_extent': dict(path=['extent'], kind='extent', expression=['dim', 'symbol_n']),
            'symbol_n': dict(path=['child', 'n'], kind='active', expression=[])}),
        dict(name='live', kind='value'), dict(name='optional', kind='value')])
    guard = OwnerGuard.for_graph(package, owner, [contract])
    Owner.alias_reads = 0
    assert guard.matches(owner)
    assert Owner.alias_reads == 0
    owner.child.n = 5
    assert not guard.matches(owner)
    owner.child.n = 4
    assert guard.matches(owner)
    del owner.live  # The batched present accessor must retain invalidation.
    assert not guard.matches(owner)
    owner.live = 7
    assert guard.matches(owner)
    owner.optional = object()  # A previously missing value must still be read.
    assert not guard.matches(owner)
    del owner.optional
    del owner.child.n
    assert not guard.matches(owner)


def test_package_binding_guard_short_circuits_inactive_inputs():
    from types import SimpleNamespace
    from taichi_forge_runtime.aot._package_calls import OwnerGuard

    class Inactive:
        def __getattr__(self, name):
            raise AssertionError('Inactive owner metadata must not be read')

        @property
        def data(self):
            raise AssertionError('Inactive numerical input must not be read')

    owner = SimpleNamespace(enabled=False, nested=Inactive())
    package = SimpleNamespace(_manifest={'owners': {}})
    contract = dict(captures=[dict(name='data', kind='value', path=['nested', 'data'],
                                 nullable_booleans=[dict(path=['enabled'])])],
                    admission=dict(
                        external_resources=dict(data=dict(
                            path=['nested', 'data'], presence_conditions=[dict(path=['enabled'])])),
                        owner_bindings=dict(nested=dict(
                            path=['nested'], presence_conditions=[dict(path=['enabled'])]))))
    guard = OwnerGuard.for_graph(package, owner, [contract])
    assert guard.matches(owner)
    owner.nested = SimpleNamespace(data=7)
    assert guard.matches(owner)  # Data below a false predicate cannot be consumed.
    owner.enabled = True
    assert not guard.matches(owner)
    guard = OwnerGuard.for_graph(package, owner, [contract])
    assert guard.matches(owner)
    owner.nested.data = 8
    assert not guard.matches(owner)


@test_utils.test(arch=[ti.cpu], offline_cache=False)
def test_managed_parent_preserves_resource_free_sibling_reference(tmp_path, monkeypatch):
    source = TYPED_OWNER_INPUT_SOURCE.split('@ti.data_oriented\nclass VectorStorage:')[0]
    source += """
    @ti.kernel
    def fill(self, value: ti.f32):
        for i in self.values:
            self.values[i] = value + i

class View:
    def __init__(self, source):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
    def write(self, value):
        self.source.fill(value)

class Group:
    def __init__(self, n):
        scope = ti.experimental.ResourceScope(self)
        scope.buffer = ScalarStorage(n)
        scope.view = View(self.buffer)
"""
    package = _source_package(tmp_path, monkeypatch, source, initializer='from .model import Group\n')
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        group = code.host.Group(5)
        assert group.view.source is group.buffer
        group.view.write(2.0)
        np.testing.assert_array_equal(group.buffer.values.to_numpy(), np.arange(5) + 2)


@pytest.mark.parametrize('template_output', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_host_composition_keeps_independent_owner_families(tmp_path, monkeypatch, template_output):
    source = TYPED_OWNER_INPUT_SOURCE.split('@ti.data_oriented\nclass Model:')[0]
    source = source.replace('def __init__(self, source):',
                            'def __init__(self, source: ScalarStorage | VectorStorage):')
    source += '''
class Display:
    def __init__(self, reader: Reader = None):
        scope = ti.experimental.ResourceScope(self)
        self.enabled = reader is not None
        scope.static('enabled', choices=(False, True), kernel_only=False)
        if self.enabled:
            scope.reader = reader
        else:
            scope.record('reader', None, optional=True)
    def run(self, gain):
        if self.enabled:
            self.reader.step(gain)
@ti.data_oriented
class Composer:
    def __init__(self, first: Reader, second: Reader = None):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('first', first)
        scope.second = second
        scope.display = Display(second)
    def run(self, gain):
        self.first.step(gain)
        self.display.run(gain)
    def backend(self):
        arch = ti.lang.impl.current_cfg().arch
        for name in ('cpu', 'cuda', 'vulkan'):
            if getattr(ti, name) == arch:
                return name
        return 'unknown'
'''
    if template_output:
        source = source.replace('def step(self, gain: ti.f32):',
                                'def step(self, gain: ti.f32, out: ti.template()):')
        source = source.replace('self.output[i] = gain', 'out[i] = gain')
        source = source.replace('self.reader.step(gain)', 'self.reader.step(gain, self.reader.output)')
        source = source.replace('self.first.step(gain)', 'self.first.step(gain, self.first.output)')
    package = _source_package(tmp_path, monkeypatch, source,
        initializer='from .model import Reader, ScalarStorage, VectorStorage, Composer\n')
    first, second = package.Reader(package.ScalarStorage(5)), package.Reader(package.VectorStorage(7))
    import inspect

    parameters = tuple(inspect.signature(first.step).parameters)
    assert parameters == (('gain', 'out') if template_output else ('gain',))
    package.Composer(first, second).run(2.0)
    expected = first.output.to_numpy(), second.output.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert len(manifest['input_families']['definition_fixture.model.Reader']) == 2
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        first = code.host.Reader(code.host.ScalarStorage(5))
        second = code.host.Reader(code.host.VectorStorage(7))
        assert tuple(inspect.signature(first.step).parameters) == parameters
        composition = code.host.Composer(first, second)
        assert not hasattr(composition, '_forge_package_owner')
        assert not hasattr(composition.display, '_forge_package_owner')
        assert composition.backend() == ('cpu' if manifest['target'] in ('x64', 'arm64') else manifest['target'])
        composition.run(2.0)
        np.testing.assert_array_equal(first.output.to_numpy(), expected[0])
        np.testing.assert_array_equal(second.output.to_numpy(), expected[1])
        code.host.Composer(first).run(-3.0)
        np.testing.assert_array_equal(first.output.to_numpy(), -9.0)
        np.testing.assert_array_equal(second.output.to_numpy(), expected[1])
        assert first._forge_package_owner is code and second._forge_package_owner is code
        with pytest.raises(TypeError, match='non-null'):
            code.host.Composer(None)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_numerically_captured_composition_stays_managed(tmp_path, monkeypatch):
    source = TYPED_OWNER_INPUT_SOURCE.split('@ti.data_oriented\nclass Reader:')[0]
    source += '''
class Host:
    def __init__(self, source: ScalarStorage):
        scope = ti.experimental.ResourceScope(self)
        scope.source = source
@ti.data_oriented
class Consumer:
    def __init__(self, host: Host):
        scope = ti.experimental.ResourceScope(self)
        scope.host = host
    @ti.kernel
    def read(self) -> ti.f32:
        return self.host.source.read(0)
'''
    package = _source_package(tmp_path, monkeypatch, source,
        initializer='from .model import Host, ScalarStorage, Consumer\n')
    reference = package.Consumer(package.Host(package.ScalarStorage(3))).read()
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        host = code.host.Host(code.host.ScalarStorage(3))
        assert host._forge_package_owner is code
        assert code.host.Consumer(host).read() == reference
        with load_package(runtime, tmp_path / 'sdk') as other:
            with pytest.raises(ValueError, match='source type or identity'):
                code.host.Host(other.host.ScalarStorage(3))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_unions_share_code_for_unused_peer_types(tmp_path, monkeypatch):
    source = TYPED_OWNER_INPUT_SOURCE.split('@ti.data_oriented\nclass Model:')[0]
    source = source.replace('def __init__(self, source):',
        'def __init__(self, source: ScalarStorage | VectorStorage, peer: ScalarStorage | VectorStorage):')
    source = source.replace("scope.owner_reference('source', source)",
        "scope.owner_reference('source', source)\n        scope.owner_reference('peer', peer)")
    package = _source_package(tmp_path, monkeypatch, source,
        initializer='from .model import Reader as Model, ScalarStorage, VectorStorage\n')
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert len(manifest['input_families']['definition_fixture.model.Reader']) == 4
    assert sum(item['definition'].endswith('.step') for item in manifest['entries'].values()) == 2
    assert sum(item['definition'].endswith('.common') for item in manifest['entries'].values()) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        scalar, vector = code.host.ScalarStorage(7), code.host.VectorStorage(5)
        for source in (scalar, vector):
            for peer in (scalar, vector):
                model = code.host.Model(source, peer)
                model.step(2.0)
                np.testing.assert_array_equal(model.output.to_numpy(), 6.0 if source is scalar else -10.0)


@pytest.mark.parametrize('kind', ['builtin', 'default'])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_union_rejects_unproved_member_or_default(tmp_path, monkeypatch, kind):
    source = TYPED_OWNER_INPUT_SOURCE.split('@ti.data_oriented\nclass Model:')[0]
    if kind == 'builtin':
        signature = 'def __init__(self, source: ScalarStorage | int):'
        diagnostic = 'declared package owner'
    else:
        signature = ('def __init__(self, source: ScalarStorage | VectorStorage = None):\n'
                     '        if source is None:\n            source = ScalarStorage(3)')
        diagnostic = 'explicit instance'
    source = source.replace('def __init__(self, source):', signature)
    package = _source_package(tmp_path, monkeypatch, source,
        initializer='from .model import Reader as Model, ScalarStorage, VectorStorage\n')
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / 'sdk')
    assert not (tmp_path / 'sdk').exists()
    assert sys.modules['definition_fixture.model'].constructors == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_catalog_resolves_each_typed_owner_input(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import open_indexed_library

    package = _source_package(tmp_path, monkeypatch, TYPED_OWNER_INPUT_SOURCE)
    out = tmp_path / "sdk"
    ti.aot.export_package(package, out, artifact_format="unified-bitcode-library", arch=["x64"], files_only=True)
    library = open_indexed_library(out)
    owner = "definition_fixture.model.Reader"
    assert library.browse(owner) == {"inputs": 2, "methods": {"common": 1, "step": 2}}
    assert not library._sections
    choices = library.input_bindings(owner)
    assert len(choices) == 2
    for method in ("common", "step"):
        implementations = library.implementations(owner + "." + method)
        selected = set()
        for choice in choices:
            concrete = choice["owner"]
            trace = library.trace(owner + "." + method, "x64", owner=concrete)
            assert trace == library.trace(concrete + "." + method, "x64", owner=concrete)
            selected.update(trace["implementations"])
        assert set(implementations) == selected
    ti.reset()
    with Runtime("cpu") as runtime, load_package(runtime, out) as code:
        model = code.host.Model(13, 11)
        model.first.step(-2.0)
        np.testing.assert_array_equal(model.first.output.to_numpy(), -6.0)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_typed_owner_inputs_share_host_and_keep_method_dependencies(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, TYPED_OWNER_INPUT_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["input_families"]["definition_fixture.model.Reader"]) == 2
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".common")]) == 1
    assert (tmp_path / "sdk/host/model.py").read_text().count("class Reader:") == 1
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        # Three Reader definitions and the fixture's unimported public entry.
        assert len([name for name in archive.namelist() if name.endswith((".ll", ".bc", ".spv"))]) == 4
    original = package.Model(7, 5)
    original.scalar.values.from_numpy(np.arange(7, dtype=np.float32))
    original.vector.values.from_numpy(np.arange(15, dtype=np.float32).reshape(5, 3))
    original.first.step(2.0)
    original.second.step(2.0)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, 5), code.host.Model(13, 11)
        assert type(a.first) is type(a.second) is type(b.first)
        a.scalar.values.from_numpy(np.arange(7, dtype=np.float32))
        a.vector.values.from_numpy(np.arange(15, dtype=np.float32).reshape(5, 3))
        graph = a.graph()
        prepared = graph.bind(dict(gain=2.0))
        prepared.run()
        for current, expected in ((a.first, original.first), (a.second, original.second)):
            np.testing.assert_array_equal(current.output.to_numpy(), expected.output.to_numpy())
        b.first.step(-2.0)
        np.testing.assert_array_equal(b.first.output.to_numpy(), -6.0)
        original_source = a.first.source
        a.first.source = a.vector
        with pytest.raises(ValueError, match="owner|Owner"):
            a.first.step(1.0)
        with pytest.raises(ValueError, match="owner|Owner"):
            graph.bind(dict(gain=1.0))
        prepared.run()
        a.first.source = original_source
        prepared.close()
        assert a.first.common() == a.second.common() == 7
        with pytest.raises(ValueError, match="unique declared"):
            type(a.first)(a.scalar.values)
    probe = tmp_path / "consume_typed_owners.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source unavailable: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(19, 17), code.host.Model(3, 5)
    a.vector.values.from_numpy(np.ones((17, 3), dtype=np.float32))
    a.graph().run(dict(gain=3.0))
    b.graph().run(dict(gain=-2.0))
    np.testing.assert_array_equal(a.first.output.to_numpy(), 9.0)
    np.testing.assert_array_equal(a.second.output.to_numpy(), -6.0)
    np.testing.assert_array_equal(b.first.output.to_numpy(), -6.0)
    np.testing.assert_array_equal(b.second.output.to_numpy(), 10.0)
    assert a.first.output._group_owner is not b.first.output._group_owner
print('TYPED_OWNER_SOURCE_FREE_OK')
""",
        encoding="utf8",
    )
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TYPED_OWNER_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("inherited", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_typed_owner_template_methods_keep_function_projection(tmp_path, monkeypatch, inherited):
    source = TYPED_OWNER_INPUT_SOURCE.replace(
        "def step(self, gain: ti.f32):", "def step(self, gain: ti.f32, bias: ti.template()):"
    ).replace("gain * self.source.read(i)", "gain * self.source.read(i) + bias")
    source = source.replace("builder.dispatch(self.first.step, gain)",
                            "builder.dispatch(self.first.step, gain, template_args={'bias': 2})")
    source = source.replace("builder.dispatch(self.second.step, gain)",
                            "builder.dispatch(self.second.step, gain, template_args={'bias': 2})")
    definition = "definition_fixture.model.Reader.step"
    if inherited:
        begin = source.index("    @ti.kernel\n    def step")
        end = source.index("    @ti.kernel\n    def common", begin)
        method = source[begin:end]
        source = source[:begin] + source[end:]
        source = source.replace("@ti.data_oriented\nclass Reader:",
                                "class ReaderMixin:\n" + method + "\n@ti.data_oriented\nclass Reader(ReaderMixin):")
        definition = "definition_fixture.model.ReaderMixin.step"
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert package.model.constructors == 0
    owners = manifest["input_families"]["definition_fixture.model.Reader"]
    assert len(owners) == 2
    function = manifest["function_entries"][definition]
    assert set(function["owners"]) == {item["owner"] for item in owners}
    assert sum(item["definition"].endswith(".step") for item in manifest["entries"].values()) == 2
    assert sum(item["definition"].endswith(".common") for item in manifest["entries"].values()) == 1
    original = package.Model(7, 5)
    original.first.step(2, 2)
    original.second.step(2, 2)
    expected = [reader.output.to_numpy() for reader in (original.first, original.second)]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, 5), code.host.Model(11, 13)
        with a.graph().bind(dict(gain=2)) as call:
            b.first.step(-2, 2)
            b.second.step(-2, 2)
            call.run()
            for reader, reference in zip((a.first, a.second), expected):
                np.testing.assert_array_equal(reader.output.to_numpy(), reference)
            np.testing.assert_array_equal(b.first.output.to_numpy(), -4)
            np.testing.assert_array_equal(b.second.output.to_numpy(), 12)
            a.scalar.values.from_numpy(np.full(7, 5, dtype=np.float32))
            call.run()
            np.testing.assert_array_equal(a.first.output.to_numpy(), 18)
        assert a.first.common() == a.second.common() == 7
        with pytest.raises(ValueError, match="definition-proven domain"):
            a.first.step(2, 99)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_owner_tuples_do_not_copy_code_for_unused_inputs(tmp_path, monkeypatch):
    source = (
        TYPED_OWNER_INPUT_SOURCE.replace("def __init__(self, source):", "def __init__(self, source, peer):")
        .replace(
            "scope.owner_reference('source', source)",
            "scope.owner_reference('source', source)\n        scope.owner_reference('peer', peer)",
        )
        .replace("Reader(self.scalar)", "Reader(self.scalar, self.vector)")
        .replace(
            "Reader(self.vector)",
            "Reader(self.vector, self.scalar)\n        scope.third = Reader(self.scalar, self.scalar)",
        )
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["input_families"]["definition_fixture.model.Reader"]) == 3
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".step")]) == 2
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".common")]) == 1
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([name for name in archive.namelist() if name.endswith((".ll", ".bc", ".spv"))]) == 4
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(13, 19)
        model.first.step(2.0)
        model.third.step(2.0)
        np.testing.assert_array_equal(model.first.output.to_numpy(), model.third.output.to_numpy())
        with pytest.raises(ValueError, match="unique declared"):
            type(model.first)(model.vector, model.vector)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_owner_inputs_propagate_through_declared_forwarders(tmp_path, monkeypatch):
    source = (
        TYPED_OWNER_INPUT_SOURCE.replace(
            "class Model:",
            """class Forward:
    def __init__(self, source):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.reader = Reader(source)
@ti.data_oriented
class Model:""",
        )
        .replace("Reader(self.scalar)", "Forward(self.scalar)")
        .replace("Reader(self.vector)", "Forward(self.vector)")
    )
    source = source.replace("builder.dispatch(self.first.step, gain)", "builder.dispatch(self.first.reader.step, gain)")
    source = source.replace(
        "builder.dispatch(self.second.step, gain)", "builder.dispatch(self.second.reader.step, gain)"
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["input_families"]["definition_fixture.model.Forward"]) == 2
    assert len(manifest["input_families"]["definition_fixture.model.Reader"]) == 2
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([name for name in archive.namelist() if name.endswith((".ll", ".bc", ".spv"))]) == 4
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(13, 19)
        model.graph().run(dict(gain=2.0))
        np.testing.assert_array_equal(model.first.reader.output.to_numpy(), 6.0)
        np.testing.assert_array_equal(model.second.reader.output.to_numpy(), -10.0)


@pytest.mark.parametrize("static", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_typed_owner_inputs_separate_type_admission_from_identical_code(tmp_path, monkeypatch, static):
    source = TYPED_OWNER_INPUT_SOURCE
    start, end = source.index("@ti.data_oriented\nclass VectorStorage"), source.index("@ti.data_oriented\nclass Reader")
    source = source[:start] + "@ti.data_oriented\nclass VectorStorage(ScalarStorage):\n    pass\n" + source[end:]
    source = source.replace("self.source.read(i)", "self.source.values[i]")
    if static:
        source = source.replace("def __init__(self, source):", "def __init__(self, source, enabled: bool = True):")
        source = source.replace(
            "scope.owner_reference('source', source)",
            "scope.owner_reference('source', source)\n        self.enabled = enabled\n"
            "        scope.static('enabled', choices=(False, True))",
        )
        source = source.replace(
            "self.output[i] = gain * self.source.values[i]",
            "if ti.static(self.enabled):\n                self.output[i] = gain * self.source.values[i]\n"
            "            else:\n                self.output[i] = -1.0",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == (81 if static else 68)  # prepared static input or constructor owner contract
    assert any("prepare_static" in capture for entry in manifest["entries"].values()
               for capture in entry["captures"]) == static
    assert len(manifest["input_families"]["definition_fixture.model.Reader"]) == 2
    assert manifest["entry_bindings"]
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([name for name in archive.namelist() if name.endswith((".ll", ".bc", ".spv"))]) == 3
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(7, 11)
        model.scalar.values.from_numpy(np.arange(7, dtype=np.float32))
        model.vector.values.from_numpy(np.arange(11, dtype=np.float32))
        graph = model.graph()
        prepared = graph.bind(dict(gain=2.0))
        prepared.run()
        np.testing.assert_array_equal(model.first.output.to_numpy(), 2 * np.arange(7))
        np.testing.assert_array_equal(model.second.output.to_numpy(), 2 * np.arange(11))
        model.first.source = model.vector
        with pytest.raises(ValueError, match="owner|Owner"):
            model.first.step(1.0)
        with pytest.raises(ValueError, match="owner|Owner"):
            graph.bind(dict(gain=1.0))
        prepared.run()
        prepared.close()
        np.testing.assert_array_equal(model.first.output.to_numpy(), 2 * np.arange(7))
        if static:
            model.second.enabled = False
            model.second.step(1.0)
            np.testing.assert_array_equal(model.second.output.to_numpy(), -1.0)
    # No binding may target another binding, silently drop a required format,
    # or shadow native code. Reject before importing any retained Host modules.
    if not static:
        binding = next(iter(manifest["entry_bindings"]))
        for change in ("missing", "recursive", "collision", "version", "null"):
            changed = json.loads(json.dumps(manifest))
            if change == "version":
                changed["version"] = 46
            elif change == "null":
                changed["entry_bindings"][binding] = None
            elif change == "collision":
                changed["entry_bindings"][next(iter(changed["entries"]))] = changed["entry_bindings"].pop(binding)
            else:
                changed["entry_bindings"][binding]["code"] = binding if change == "recursive" else "missing"
            (tmp_path / "sdk/package.json").write_text(json.dumps(changed), encoding="utf8")
            with Runtime(manifest["target"]) as runtime, pytest.raises(ValueError, match="binding"):
                load_package(runtime, tmp_path / "sdk")
        (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
        probe = tmp_path / "consume_shared_owner_code.py"
        probe.write_text(
            """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source unavailable: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    model = code.host.Model(19, 17)
    model.scalar.values.from_numpy(np.arange(19, dtype=np.float32))
    model.vector.values.from_numpy(np.arange(17, dtype=np.float32))
    prepared = model.graph().bind(dict(gain=3.0))
    prepared.run()
    np.testing.assert_array_equal(model.first.output.to_numpy(), 3 * np.arange(19))
    np.testing.assert_array_equal(model.second.output.to_numpy(), 3 * np.arange(17))
    prepared.close()
print('SHARED_OWNER_CODE_SOURCE_FREE_OK')
""",
            encoding="utf8",
        )
        result = _run_package_probe(
            probe,
            str(tmp_path / 'sdk'),
            manifest['target'],
            cwd=tmp_path,
            env=_package_runtime_env(resolve=False, no_bytecode=False),
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "SHARED_OWNER_CODE_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("annotation", "contradicts its declared source type"),
        ("model_selection", "one proven source"),
        ("wrong_kind", "resource kind"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_owner_inputs_reject_unproven_domains(tmp_path, monkeypatch, change, diagnostic):
    source = TYPED_OWNER_INPUT_SOURCE
    if change == "annotation":
        source = source.replace("def __init__(self, source):", "def __init__(self, source: ScalarStorage):")
    elif change == "model_selection":
        source = source.replace("Reader(self.scalar)", "Reader(self.scalar if n > 3 else self.vector)")
    else:
        source = source.replace("Reader(self.scalar)", "Reader(self.scalar.values)")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("collection", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_typed_field_inputs_share_host_and_keep_dynamic_models(tmp_path, monkeypatch, collection):
    source = TYPED_FIELD_INPUT_SOURCE
    if collection:
        source = source.replace(
            "scope.first = Checkpoint(self.storage.scalar)\n        scope.second = Checkpoint(self.storage.record)",
            "sources = (self.storage.scalar, self.storage.record)\n"
            "        self.groups = tuple(Checkpoint(value) for value in sources)\n"
            "        scope.owner_sequence('groups', self.groups)\n"
            "        self.first, self.second = self.groups",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert manifest["version"] == (44 if collection else 43)
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 2
    common = [item for item in manifest["entries"].values() if item["definition"].endswith(".common")]
    assert len(common) == 1
    host = (tmp_path / "sdk/host/model.py").read_text()
    assert host.count("class Checkpoint:") == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, 3), code.host.Model(11, 7)
        assert type(a.first) is type(a.second) is type(b.second)
        assert a.first.source is a.storage.scalar
        assert a.second.source is a.storage.record
        for model, n, width in ((a, 5, 3), (b, 11, 7)):
            scalar = np.arange(n, dtype=np.float32)
            record = dict(
                x=scalar * 3,
                v=np.arange(n * width, dtype=np.float32).reshape(n, width),
                id=np.arange(n, dtype=np.int32),
            )
            model.storage.scalar.from_numpy(scalar)
            model.storage.record.from_numpy(record)
            model.first.save()
            model.second.save()
            model.storage.scalar.from_numpy(scalar * 0)
            model.storage.record.x.from_numpy(scalar * 0)
            model.first.restore()
            model.second.restore()
            np.testing.assert_array_equal(model.storage.scalar.to_numpy(), scalar)
            for key, expected in record.items():
                np.testing.assert_array_equal(model.storage.record.to_numpy()[key], expected)
            assert model.first.common() == model.second.common() == 7
        graph = a.graph()
        prepared = graph.bind({})
        original = a.first.source
        a.first.source = b.storage.record
        with pytest.raises(ValueError, match="Borrowed Field"):
            a.first.restore()
        with pytest.raises(ValueError, match="Borrowed Field"):
            graph.bind({})
        prepared.run()
        prepared.close()
        a.first.source = original
        with pytest.raises(ValueError, match="unique declared"):
            type(a.first)(a.storage.record.v)
    probe = tmp_path / "consume_typed_inputs.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source is not available: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(7, 5), code.host.Model(13, 9)
    for model, n, width in ((a, 7, 5), (b, 13, 9)):
        values = np.arange(n, dtype=np.float32)
        vectors = np.arange(n * width, dtype=np.float32).reshape(n, width)
        model.storage.scalar.from_numpy(values)
        model.storage.record.v.from_numpy(vectors)
        model.graph().run({})
        model.storage.scalar.from_numpy(values * 0)
        model.storage.record.v.from_numpy(vectors * 0)
        model.first.restore()
        model.second.restore()
        np.testing.assert_array_equal(model.storage.scalar.to_numpy(), values)
        np.testing.assert_array_equal(model.storage.record.v.to_numpy(), vectors)
    np.testing.assert_array_equal(a.storage.scalar.to_numpy(), np.arange(7))
print('TYPED_INPUT_SOURCE_FREE_OK')
""",
        encoding="utf8",
    )
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TYPED_INPUT_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_backend_query_retains_typed_input_format_requirement(tmp_path, monkeypatch):
    source = TYPED_FIELD_INPUT_SOURCE + "\ndef selected_backend():\n    return ti.lang.impl.current_cfg().arch.name\n"
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cpu)
    assert manifest["version"] >= 43
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 2
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(5, 3)
        values = np.arange(5, dtype=np.float32)
        model.storage.scalar.from_numpy(values)
        model.first.save()
        model.storage.scalar.from_numpy(values * 0)
        model.first.restore()
        np.testing.assert_array_equal(model.storage.scalar.to_numpy(), values)
        assert code.host.model.selected_backend() == ti.cpu.name


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_host_backend_text_matches_normal_policy_input(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.kernel
def entry() -> ti.i32:
    return 1
def policy():
    arch = ti.lang.impl.current_cfg().arch
    data64 = ti.lang.misc.is_extension_supported(ti.cfg.arch, ti.extension.data64)
    return data64, arch.name, str(arch), str(arch).split('.')[-1]
"""
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import policy\n")
    expected = package.policy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        assert code.host.policy() == expected
        assert code.host.policy()[-1] == manifest["target"]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_inputs_use_declared_tuples_without_cartesian_expansion(tmp_path, monkeypatch):
    source = (
        TYPED_FIELD_INPUT_SOURCE.replace("def __init__(self, values):", "def __init__(self, values, peer):")
        .replace(
            "scope.borrow('source', values, source_scope=True)",
            "scope.borrow('source', values, source_scope=True)\n        scope.borrow('peer', peer, source_scope=True)",
        )
        .replace("Checkpoint(self.storage.scalar)", "Checkpoint(self.storage.scalar, self.storage.record)")
        .replace("Checkpoint(self.storage.record)", "Checkpoint(self.storage.record, self.storage.scalar)")
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 2
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".common")]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(7, 5)
        model.first.save()
        model.second.save()
        with pytest.raises(ValueError, match="unique declared"):
            type(model.first)(model.storage.scalar, model.storage.scalar)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_inputs_reject_unproven_host_selection(tmp_path, monkeypatch):
    source = TYPED_FIELD_INPUT_SOURCE.replace(
        "Checkpoint(self.storage.scalar)", "Checkpoint(self.storage.scalar if n > 3 else self.storage.record)"
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="one proven source"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()
