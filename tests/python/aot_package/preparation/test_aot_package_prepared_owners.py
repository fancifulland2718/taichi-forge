"""Preparation of owner references and child bindings."""

import json
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.inventory import INVENTORY_FIELD_INPUT_SOURCE

WRITE_INVENTORY_SOURCE = INVENTORY_FIELD_INPUT_SOURCE.replace(
    "@ti.data_oriented\nclass Checkpoint:",
    """
    @ti.kernel
    def write_scalar(self):
        for i in self.scalar:
            self.scalar[i] = 123.0
    @ti.kernel
    def write_record(self):
        for i in self.record:
            self.record[i].x = 456.0
            for j in range(self.width):
                self.record[i].v[j] = i + j
    def build_graph(self, builder):
        builder.dispatch(self.write_scalar)
        if self.width > 3:
            builder.dispatch(self.write_record)

@ti.data_oriented
class Checkpoint:""",
).replace(
    "self.names, sources = zip(*source_fields(self.storage, mode))",
    "sources = ti.aot.written_resources(self.storage, self.storage.build_graph)",
)


PREPARED_OWNER_INPUT_SOURCE = '''
import taichi_forge as ti
@ti.data_oriented
class Storage:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    @ti.func
    def read(self, i):
        return self.values[i]
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.has_source = False
        scope = ti.experimental.ResourceScope(self)
        scope.static('has_source', choices=(False, True))
        scope.owner_reference('source', None, optional=True)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    def bind(self, source: Storage = None):
        self.has_source = source is not None
        scope = ti.experimental.ResourceScope(self)
        if self.has_source:
            scope.owner_reference('source', source)
        else:
            scope.owner_reference('source', None, optional=True)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            if ti.static(self.source is not None):
                self.out[i] = self.source.read(i)
            else:
                self.out[i] = -1
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
'''


PREPARED_CHILD_REFERENCE_SOURCE = '''
import taichi_forge as ti
preparations = 0
@ti.data_oriented
class Child:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    @ti.func
    def read(self, i):
        return self.values[i]
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.has_child = False
        scope = ti.experimental.ResourceScope(self)
        scope.static('has_child', choices=(False, True))
        scope.owner_reference('active', None, optional=True)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    def prepare(self):
        global preparations
        preparations += 1
        child = Child(self.n)
        self.has_child = True
        scope = ti.experimental.ResourceScope(self)
        scope.static('has_child', choices=(False, True))
        if self.has_child:
            scope.child = child
            scope.owner_reference('active', self.child)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            if ti.static(self.active is not None):
                self.out[i] = self.active.read(i)
            else:
                self.out[i] = -1
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
'''


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_child_reference_keeps_identity_and_old_calls(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, PREPARED_CHILD_REFERENCE_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.preparations == 0
    original = package.Model(5)
    original.prepare()
    original.child.values.fill(7)
    original.step()
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(5), code.host.Model(11)
        a.step()
        np.testing.assert_array_equal(a.out.to_numpy(), -1)
        a.prepare()
        assert a.active is a.child
        old = a.child
        old.values.from_numpy(np.full(5, 7, np.int32))
        a.step()
        np.testing.assert_array_equal(a.out.to_numpy(), original.out.to_numpy())
        saved = a.graph().bind({})
        a.prepare()
        assert a.active is a.child and a.child is not old
        a.child.values.from_numpy(np.full(5, 19, np.int32))
        old.values.from_numpy(np.full(5, 23, np.int32))
        a.step()
        np.testing.assert_array_equal(a.out.to_numpy(), 19)
        saved.run()
        np.testing.assert_array_equal(a.out.to_numpy(), 23)
        b.prepare()
        b.child.values.from_numpy(np.full(11, 31, np.int32))
        b.step()
        np.testing.assert_array_equal(b.out.to_numpy(), 31)
        saved.close()
        # A same-type object from another instance cannot replace the declared path.
        a.active = b.child
        with pytest.raises(ValueError, match='identity|reference|binding'):
            a.step()
        a.active = a.child
        a.step()
        np.testing.assert_array_equal(a.out.to_numpy(), 19)
    probe = tmp_path / 'consume_prepared_child_reference.py'
    probe.write_text('''
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class NoSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, NoSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(3), code.host.Model(3)
    a.step()
    np.testing.assert_array_equal(a.out.to_numpy(), -1)
    for model, values in ((a, [2, 5, 7]), (b, [11, 13, 17])):
        model.prepare()
        assert model.child is model.active
        model.child.values.from_numpy(np.array(values, np.int32))
        model.step()
        np.testing.assert_array_equal(model.out.to_numpy(), values)
    a.active = b.child
    try:
        a.step()
    except ValueError:
        pass
    else:
        raise AssertionError('same-shape wrong-instance alias accepted')
    a.active = a.child
    a.child.values.from_numpy(np.array([19, 23, 29], np.int32))
    a.step()
    np.testing.assert_array_equal(a.out.to_numpy(), [19, 23, 29])
    np.testing.assert_array_equal(b.out.to_numpy(), [11, 13, 17])
print('PREPARED_CHILD_REFERENCE_SOURCE_FREE_OK')
''', encoding='utf8')
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=True),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PREPARED_CHILD_REFERENCE_SOURCE_FREE_OK' in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('case', ['missing_child', 'field_path', 'unguarded_absence'])
def test_package_prepared_child_reference_requires_owner_path_and_presence(tmp_path, monkeypatch, case):
    source = PREPARED_CHILD_REFERENCE_SOURCE
    if case in ('missing_child', 'field_path'):
        source = source.replace("scope.owner_reference('active', self.child)",
                                "scope.owner_reference('active', self." +
                                ('missing' if case == 'missing_child' else 'out') + ")")
    else:
        source = source.replace("        if self.has_child:\n            scope.child = child\n"
                                "            scope.owner_reference('active', self.child)",
                                "        scope.child = child\n        scope.owner_reference('active', self.child)")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match='[Oo]wner input|Repeated construction resource'):
        ti.aot.check_package(package)
    assert package.model.preparations == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0


@pytest.mark.parametrize("guard", ["static", "direct", "forwarded"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_typed_owner_preparation_rebinds_optional_input(tmp_path, monkeypatch, guard):
    source = PREPARED_OWNER_INPUT_SOURCE
    if guard != "static":
        source = "import typing\n" + source.replace("source: Storage = None", "source: 'typing.Optional[Storage]' = None")
        source = source.replace("        self.has_source = False\n", "").replace(
            "        scope.static('has_source', choices=(False, True))\n", "")
        source = source.replace("        self.has_source = source is not None\n", "").replace(
            "if self.has_source:", "if source is not None:")
    if guard == "forwarded":
        start = source.index("        if source is not None:")
        end = source.index("    @ti.kernel", start)
        helper = textwrap.dedent(source[start:end])
        source = (source[:start] + "        declare_owner(scope, source)\n" + source[end:]
                  + "\ndef declare_owner(scope, source):\n" + textwrap.indent(helper, "    "))
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 93  # Nullable owner record used by step.
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model(5)
        first, second = code.host.model.Storage(5), code.host.model.Storage(5)
        first.values.from_numpy(np.full(5, 7, dtype=np.int32))
        second.values.from_numpy(np.full(5, 19, dtype=np.int32))
        for selected, expected in ((None, -1), (first, 7), (second, 19), (None, -1), (first, 7)):
            model.bind(selected)
            model.step()
            np.testing.assert_array_equal(model.out.to_numpy(), np.full(5, expected))
            # Each reference binds before first compilation, as in renderer
            # preparation; JIT template owners do not support live rebinding.
            normal = package.Model(5)
            normal_source = package.model.Storage(5) if selected is not None else None
            if normal_source is not None:
                normal_source.values.fill(expected)
            normal.bind(normal_source)
            normal.step()
            np.testing.assert_array_equal(model.out.to_numpy(), normal.out.to_numpy())
        other = code.host.Model(9)
        other_source = code.host.model.Storage(9)
        other_source.values.from_numpy(np.full(9, 31, dtype=np.int32))
        other.bind(other_source)
        other.step()
        saved = model.graph().bind({})
        model.bind(second)
        first.values.from_numpy(np.full(5, 23, dtype=np.int32))
        model.step()
        np.testing.assert_array_equal(model.out.to_numpy(), 19)
        saved.run()
        np.testing.assert_array_equal(model.out.to_numpy(), 23)
        np.testing.assert_array_equal(other.out.to_numpy(), 31)
        saved.close()
        with pytest.raises(ValueError, match='source type'):
            model.bind(model)
        assert model.source is second
        with load_package(runtime, tmp_path / 'sdk') as foreign:
            with pytest.raises(ValueError, match='source type'):
                model.bind(foreign.host.model.Storage(5))
        assert model.source is second
    probe = tmp_path / 'consume_prepared_owner.py'
    probe.write_text('''
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    model, other = code.host.Model(3), code.host.Model(11)
    source = code.host.model.Storage(3)
    source.values.from_numpy(np.array([3, 5, 8], dtype=np.int32))
    model.bind(source)
    model.step()
    np.testing.assert_array_equal(model.out.to_numpy(), [3, 5, 8])
    other.step()
    np.testing.assert_array_equal(other.out.to_numpy(), -1)
    model.bind(None)
    model.step()
    np.testing.assert_array_equal(model.out.to_numpy(), -1)
print('PREPARED_OWNER_SOURCE_FREE_OK')
''', encoding='utf8')
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=True),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PREPARED_OWNER_SOURCE_FREE_OK' in result.stdout
    manifest['version'] = 92
    (tmp_path / 'sdk/package.json').write_text(json.dumps(manifest), encoding='utf8')
    with Runtime(manifest['target']) as runtime, pytest.raises(ValueError, match='version 93'):
        load_package(runtime, tmp_path / 'sdk')


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_prepared_owner_union_uses_current_implementation(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Positive:
    def __init__(self, n):
        s = ti.experimental.ResourceScope(self)
        s.state = s.field(ti.i32, shape=())
        self.state[None] = n
    @ti.func
    def answer(self):
        return self.state[None]
@ti.data_oriented
class Negative:
    def __init__(self, n):
        s = ti.experimental.ResourceScope(self)
        s.state = s.field(ti.i32, shape=())
        self.state[None] = n
    @ti.func
    def answer(self):
        return -self.state[None]
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.bind(Positive(n))
    def bind(self, selected: Positive | Negative):
        s = ti.experimental.ResourceScope(self)
        s.owner_reference("selected", selected)
    @ti.kernel
    def read(self) -> ti.i32:
        return self.selected.answer()
"""
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Positive, Negative, Model\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(4)
        assert model.read() == 4
        model.bind(code.host.Negative(6))
        assert model.read() == -6
        with pytest.raises(ValueError, match="source type"):
            model.bind(model)
        assert model.read() == -6
        model.bind(code.host.Positive(9))
        assert model.read() == 9
    manifest["version"] = 100
    (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
    with Runtime(manifest["target"]) as runtime, pytest.raises(ValueError, match="version 101"):
        load_package(runtime, tmp_path / "sdk")


@pytest.mark.parametrize('case', ['untyped', 'reassigned', 'missing_binding'])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_prepared_owner_requires_proven_type_and_binding(tmp_path, monkeypatch, case):
    source = PREPARED_OWNER_INPUT_SOURCE
    if case == 'untyped':
        source = source.replace('source: Storage = None', 'source=None')
    elif case == 'reassigned':
        source = source.replace('        self.has_source = source is not None',
                                '        source = self\n        self.has_source = source is not None')
    else:
        start, end = source.index('    def bind('), source.index('    @ti.kernel')
        source = source[:start] + source[end:]
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match='[Oo]wner|[Pp]reparation|[Oo]ptional|ResourceScope use'):
        ti.aot.check_package(package)
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0


@pytest.mark.parametrize('full_owner', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_owner_back_reference_needs_finite_resource_contract(tmp_path, monkeypatch, full_owner):
    source = PREPARED_OWNER_INPUT_SOURCE.replace(
        'def __init__(self, n: int):', 'def __init__(self, n: int, consumer: "Model"):', 1)
    declaration = ("scope.owner_reference('consumer', consumer)" if full_owner else
                   "consumer_scope = scope.record('consumer', consumer)\n"
                   "        consumer_scope.borrow('out', consumer.out, external=True, dtype=ti.i32, "
                   "shape=(consumer_scope.dim('n'),))")
    source = source.replace('        scope.values =', '        ' + declaration + '\n        scope.values =')
    source = source.replace('return self.values[i]',
                            'return self.values[i % self.consumer.n] + self.consumer.out[i]')
    package = _source_package(tmp_path, monkeypatch, source)
    if full_owner:
        with pytest.raises(ValueError, match='Cyclic input resource definitions'):
            ti.aot.export_package(package, tmp_path / 'sdk')
        assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0
        return
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (3, 11):
            model = code.host.Model(n)
            storage = code.host.model.Storage(n, model)
            storage.values.from_numpy(np.arange(n, dtype=np.int32))
            model.bind(storage)
            model.step()
            assert storage.consumer is model
            np.testing.assert_array_equal(model.out.to_numpy(), np.arange(n))
            model.step()
            np.testing.assert_array_equal(model.out.to_numpy(), 2 * np.arange(n))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_owner_sequence_uses_compiler_write_inventory(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, WRITE_INVENTORY_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 5
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".common")]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, 3, 0), code.host.Model(17, 7, 1)
        assert len(a.groups) == 1 and len(b.groups) == 3
        for model, n in ((a, 5), (b, 17)):
            # Inspecting effects must never execute the recorded numerical work.
            np.testing.assert_array_equal(model.storage.scalar.to_numpy(), np.zeros(n))
            values = np.arange(n, dtype=np.float32)
            model.storage.scalar.from_numpy(values)
            model.save()
            model.storage.scalar.from_numpy(values * 0)
            model.restore()
            np.testing.assert_array_equal(model.storage.scalar.to_numpy(), values)
        b.storage.record.v.from_numpy(np.ones((17, 7), dtype=np.float32))
        b.restore()
        np.testing.assert_array_equal(b.storage.record.v.to_numpy(), np.zeros((17, 7)))
    probe = tmp_path / "consume_write_inventory.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(4, 3, 0), code.host.Model(19, 7, 1)
    assert len(a.groups) == 1 and len(b.groups) == 3
    bits = np.array([0x80000000, 0x7fc00123, 0x3f800000, 0xff800000], dtype=np.uint32)
    a.storage.scalar.from_numpy(bits.view(np.float32))
    b.storage.scalar.from_numpy(np.arange(19, dtype=np.float32))
    a.save()
    b.save()
    a.storage.scalar.from_numpy(np.zeros(4, dtype=np.float32))
    a.restore()
    np.testing.assert_array_equal(a.storage.scalar.to_numpy().view(np.uint32), bits)
    np.testing.assert_array_equal(b.storage.scalar.to_numpy(), np.arange(19, dtype=np.float32))
print('WRITE_INVENTORY_SOURCE_FREE_OK')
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
    assert "WRITE_INVENTORY_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change, diagnostic",
    [
        (("self.storage.build_graph)", "self.build_graph)"), "fixed tuple"),
        (
            (
                "ti.aot.written_resources(self.storage, self.storage.build_graph)",
                "ti.aot.written_resources(self.storage.scalar, self.storage.scalar.build_graph)",
            ),
            "not a Field",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_write_inventory_rejects_unproven_owners(tmp_path, monkeypatch, change, diagnostic):
    package = _source_package(tmp_path, monkeypatch, WRITE_INVENTORY_SOURCE.replace(*change))
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("selection", ["identity", "id_set", "id_comprehension"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_write_inventory_filters_only_choose_host_instances(tmp_path, monkeypatch, selection):
    before = "self.groups = tuple(Checkpoint(value) for value in sources)"
    if selection == "identity":
        after = "self.groups = tuple(Checkpoint(value) for value in sources if value is not self.storage.scalar)"
    elif selection == "id_set":
        after = "eligible = {id(self.storage.scalar)}\n        self.groups = tuple(Checkpoint(value) for value in sources if id(value) in eligible)"
    else:
        after = "self.selection = (('scalar', self.storage.scalar),)\n        eligible = {id(field) for _, field in self.selection}\n        self.groups = tuple(Checkpoint(value) for value in sources if id(value) in eligible)"
    package = _source_package(tmp_path, monkeypatch, WRITE_INVENTORY_SOURCE.replace(before, after))
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 5
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, 3, 0), code.host.Model(17, 7, 1)
        assert (len(a.groups), len(b.groups)) == ((0, 2) if selection == "identity" else (1, 1))
        for model in (a, b):
            model.save()
            model.restore()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_write_inventory_filter_rejects_shadowed_identity(tmp_path, monkeypatch):
    source = WRITE_INVENTORY_SOURCE.replace(
        "self.groups = tuple(Checkpoint(value) for value in sources)",
        "id = lambda value: 1\n        eligible = {1}\n        self.groups = tuple(Checkpoint(value) for value in sources if id(value) in eligible)",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="fixed sequence"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize(
    "before, after",
    [
        ("names = ['scalar']", "effect()\n    names = ['scalar']"),
        ("names.append('record')", "names.append(dynamic_name(mode))"),
        ("names.append('record')", "names.append(mode)"),
        ("return tuple(names)", "return names"),
        ("return tuple(names)", "return tuple([names])"),
        ("def source_names(mode):", "def source_names(mode):\n    return source_names(mode)"),
        (
            "self.names, sources = zip(*source_fields(self.storage, mode))",
            "self.names, sources = zip(*source_fields(self.storage, mode))\n        sources = unknown()",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_inventory_rejects_unproven_sources(tmp_path, monkeypatch, before, after):
    package = _source_package(tmp_path, monkeypatch, INVENTORY_FIELD_INPUT_SOURCE.replace(before, after))
    with pytest.raises(ValueError, match="fixed tuple|unproven|Recursive"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_present_field_inputs_do_not_specialize_on_source_presence(tmp_path, monkeypatch):
    source = (
        INVENTORY_FIELD_INPUT_SOURCE.replace(
            "self.n, self.width = n, width",
            "self.n, self.width = n, width\n        self.has_record = width > 0\n        self.record = None",
        )
        .replace("columns = scope.dim('width')", "scope.static('has_record', choices=(False, True))")
        .replace(
            "scope.record = scope.struct_field({'x': ti.f32, 'v': ti.types.vector(self.width, ti.f32), 'id': ti.i32}, shape=scope.dim('n'), initialization='zero')",
            "if self.has_record:\n            scope.record = scope.struct_field({'x': ti.f32, 'v': ti.types.vector(3, ti.f32), 'id': ti.i32}, shape=scope.dim('n'), initialization='zero')",
        )
    )
    source += """
    def restore_graph(self):
        builder = ti.graph.GraphBuilder()
        for group in self.groups:
            builder.dispatch(group.restore)
        return builder.compile()
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 45
    assert not any("domain" in item for item in manifest["entry_families"].values())
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, 0, 0), code.host.Model(13, 3, 1)
        assert a.storage.record is None
        expected = np.arange(13, dtype=np.float32)
        b.storage.record.x.from_numpy(expected)
        b.save()
        graph = b.restore_graph()
        prepared = graph.bind({})
        b.storage.record.x.from_numpy(expected * 0)
        b.storage.has_record = False
        assert b.groups[1].common() == 7
        with pytest.raises(ValueError, match="presence"):
            b.groups[1].restore()
        with pytest.raises(ValueError, match="presence"):
            type(b.groups[1])(b.storage.record)
        prepared.run()
        prepared.close()
        b.storage.has_record = True
        np.testing.assert_array_equal(b.storage.record.x.to_numpy(), expected)
        b.groups[1].source = b.groups[1].backup
        with pytest.raises(ValueError, match="declared allocation"):
            b.groups[1].restore()
        b.groups[1].source = b.storage.record
        assert len(a.groups) == 1
    probe = tmp_path / "consume_present.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(7, 0, 0), code.host.Model(17, 3, 1)
    assert a.storage.record is None and len(a.groups) == 1
    expected = np.arange(17, dtype=np.float32)
    b.storage.record.x.from_numpy(expected)
    b.save()
    b.storage.record.x.from_numpy(expected * 0)
    b.restore_graph().run({})
    np.testing.assert_array_equal(b.storage.record.x.to_numpy(), expected)
print('PRESENT_INPUT_SOURCE_FREE_OK')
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
    assert "PRESENT_INPUT_SOURCE_FREE_OK" in result.stdout
