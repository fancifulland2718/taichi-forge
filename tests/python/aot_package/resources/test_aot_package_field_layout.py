"""Field shape and dtype choices, inheritance and field ordering."""

import json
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
from tests.python.aot_package.support.owners import BORROW_CHOICES_SOURCE, CHILD_CHOICES_SOURCE
from tests.python.aot_package.support.resources import SCOPE_FIELDS_SOURCE

FIELD_SHAPE_CHOICE_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int, packed: bool):
        global constructors
        constructors += 1
        self.n, self.width, self.packed = n, width, packed
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.static('packed', choices=(False, True))
        n, width = scope.dim('n'), scope.dim('width')
        shape = (n,) if self.packed else (n, width)
        scope.values = scope.field(ti.f32, shape=shape, initialization='zero')
        scope.result = scope.field(ti.f32, shape=n, initialization='zero')
        self.tree = fields.finalize()
        scope.reader = Reader(self)
    @ti.kernel
    def fill(self, value: ti.f32):
        for index in ti.grouped(self.values):
            self.values[index] = value
    @ti.kernel
    def read(self):
        for i in self.result:
            if ti.static(self.packed):
                self.result[i] = self.values[i]
            else:
                self.result[i] = self.values[i, self.width - 1]
    @ti.kernel
    def independent(self, value: ti.f32):
        for i in self.result:
            self.result[i] = value

@ti.data_oriented
class Reader:
    def __init__(self, source):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.borrow('alias', self.source.values, source_scope=True)
    @ti.kernel
    def fill(self, value: ti.f32):
        for index in ti.grouped(self.alias):
            self.alias[index] = value

@ti.data_oriented
class Parent:
    def __init__(self, n: int, width: int, packed: bool):
        self.enabled = True
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.child = Model(n, width, packed)
    @ti.kernel
    def fill(self, value: ti.f32):
        for index in ti.grouped(self.child.values):
            self.child.values[index] = value
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_ignores_unread_sibling_extent_in_mixed_capture(tmp_path, monkeypatch):
    source = FIELD_SHAPE_CHOICE_SOURCE.replace(
        "self.n, self.width, self.packed = n, width, packed",
        "self.n, self.width, self.packed = n, width, packed\n        self.touch_values = False",
    ).replace("scope.static('packed',", "scope.static('touch_values', choices=(False, True))\n        scope.static('packed',")
    source = source.replace(
        "self.result[i] = value\n",
        """self.result[i] = value + self.n
        if ti.static(self.touch_values):
            for I in ti.grouped(self.values):
                self.values[I] += value
""",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    entries = [entry for entry in manifest["entries"].values()
               if "definition_fixture.model.Model.independent" in entry["definitions"]]
    # The two touched ranks need distinct code. Both untouched ranks share a
    # single implementation even though it also captures a model dimension.
    assert len(entries) == 3
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for packed in (False, True):
            model = code.host.Model(7, 4, packed)
            for touch in (False, True):
                model.touch_values = touch
                model.independent(5)
                np.testing.assert_array_equal(model.result.to_numpy(), 12)
                np.testing.assert_array_equal(model.values.to_numpy(), 5 if touch else 0)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_shape_choices_share_unaffected_code(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, FIELD_SHAPE_CHOICE_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 70
    assert sys.modules["definition_fixture.model"].constructors == 0
    for method, count in [("fill", 2), ("read", 2), ("independent", 1)]:
        entries = [
            entry
            for entry in manifest["entries"].values()
            if "definition_fixture.model.Model." + method in entry["definitions"]
        ]
        assert len(entries) == count
    expected = {}
    for packed in (False, True):
        original = package.Model(3, 2, packed)
        original.reader.fill(7.25)
        original.read()
        expected[packed] = original.result.to_numpy()
        original.tree.destroy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n, width in [(3, 2), (19, 7)]:
            a, b = code.host.Model(n, width, True), code.host.Model(n, width, False)
            assert a.values.shape == (n,) and b.values.shape == (n, width)
            a.fill(7.25)
            b.reader.fill(7.25)
            a.read()
            b.read()
            np.testing.assert_array_equal(a.result.to_numpy(), np.resize(expected[True], n))
            np.testing.assert_array_equal(b.result.to_numpy(), np.resize(expected[False], n))
            a.independent(-3.5)
            np.testing.assert_array_equal(a.result.to_numpy(), -3.5)
            a.tree.destroy()
            b.independent(11)
            np.testing.assert_array_equal(b.result.to_numpy(), 11)
            b.tree.destroy()
        for packed in (False, True):
            parent = code.module("definition_fixture.model").Parent(5, 4, packed)
            parent.fill(8)
            parent.child.read()
            np.testing.assert_array_equal(parent.child.result.to_numpy(), 8)
            parent.child.tree.destroy()
    probe = tmp_path / "consume_shapes.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            cls = code.module('definition_fixture.model').Parent
            a, b = cls(13, 7, True), cls(67, 3, False)
            a.fill(4)
            b.child.reader.fill(-9)
            a.child.read()
            b.child.read()
            np.testing.assert_array_equal(a.child.result.to_numpy(), 4)
            np.testing.assert_array_equal(b.child.result.to_numpy(), -9)
            a.child.tree.destroy()
            b.child.independent(12)
            np.testing.assert_array_equal(b.child.result.to_numpy(), 12)
            b.child.tree.destroy()
        print('SHAPE_CHOICES_SOURCE_FREE_OK')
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
    assert "SHAPE_CHOICES_SOURCE_FREE_OK" in result.stdout
    old = {**manifest, "version": 69}
    (tmp_path / "sdk" / "package.json").write_text(json.dumps(old), encoding="utf8")
    with Runtime(manifest["target"]) as runtime, pytest.raises(ValueError, match="format 70"):
        load_package(runtime, tmp_path / "sdk")


@pytest.mark.parametrize('kind', ['shape', 'dtype', 'source', 'child', 'two_axes'])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_layout_choices_visit_default_once(tmp_path, monkeypatch, kind):
    from taichi_forge.aot._package_export.compilation import variants as _package_variants

    source = {
        'shape': FIELD_SHAPE_CHOICE_SOURCE,
        'dtype': FIELD_DTYPE_CHOICE_SOURCE,
        'source': BORROW_CHOICES_SOURCE,
        'child': CHILD_CHOICES_SOURCE,
        'two_axes': FIELD_SHAPE_CHOICE_SOURCE,
    }[kind]
    if kind == 'two_axes':
        source = source.replace('packed: bool):', 'packed: bool, wide: bool = False):')
        source = source.replace('self.n, self.width, self.packed = n, width, packed',
                                'self.n, self.width, self.packed, self.wide = n, width, packed, wide')
        source = source.replace("scope.static('packed', choices=(False, True))",
                                "scope.static('packed', choices=(False, True))\n"
                                "        scope.static('wide', choices=(False, True))")
        source = source.replace('scope.values = scope.field(ti.f32,',
                                'scope.values = scope.field(ti.f32 if self.wide else ti.i32,')
    package = _source_package(tmp_path, monkeypatch, source)
    original = _package_variants.compile_static_variants
    visits = []
    method = 'step' if kind in ('source', 'child') else 'fill'

    def observe(environment, entry, arguments, owner, schema, **kwargs):
        if type(owner).__name__ == 'Model' and entry._primal.func.__name__ == method:
            visits.append(dict(kwargs.get('fixed', {})))
        return original(environment, entry, arguments, owner, schema, **kwargs)

    monkeypatch.setattr(_package_variants, 'compile_static_variants', observe)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert len(visits) == (4 if kind == 'two_axes' else 2), visits
    assert package.model.constructors == 0
    # Different layouts and new model sizes remain consumable; avoiding a
    # duplicate default witness must not omit any nondefault combination.
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (3, 11):
            for selected in (False, True):
                for wide in ((False, True) if kind == 'two_axes' else (False,)):
                    args = ((n, selected) if kind in ('source', 'child') else
                            (n, 2, selected, wide) if kind == 'two_axes' else (n, 2, selected))
                    normal, loaded = package.Model(*args), code.host.Model(*args)
                    if kind == 'child':
                        normal.step()
                        loaded.step()
                        expected = 2 * np.arange(n) - 5 if selected else np.arange(n) + 3
                        np.testing.assert_array_equal(loaded.out.to_numpy(), expected)
                        np.testing.assert_array_equal(normal.out.to_numpy(), expected)
                    elif kind == 'source':
                        normal.step(7)
                        loaded.step(7)
                        assert loaded.selected is (loaded.b if selected else loaded.a)
                        expected = np.arange(n * (2 if selected else 1)) + 7
                        np.testing.assert_array_equal(loaded.selected.to_numpy(), expected)
                        np.testing.assert_array_equal(normal.selected.to_numpy(), expected)
                    else:
                        normal.fill(7)
                        loaded.fill(7)
                        normal.read()
                        loaded.read()
                        np.testing.assert_array_equal(loaded.result.to_numpy(), 7)
                        np.testing.assert_array_equal(normal.result.to_numpy(), 7)
                        normal.tree.destroy()
                        loaded.tree.destroy()


FIELD_DTYPE_CHOICE_SOURCE = (
    FIELD_SHAPE_CHOICE_SOURCE.replace("shape = (n,) if self.packed else (n, width)", "shape = (n,)")
    .replace("self.values[i, self.width - 1]", "self.values[i]")
    .replace("ti.f32", "ti.u64")
    .replace(
        "scope.values = scope.field(ti.u64,",
        "word_type = ti.u64 if scope.packed else ti.u32\n        scope.values = scope.field(word_type,",
    )
)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_borrowed_group_witness_reuse(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph

    source = '''
import taichi_forge as ti
@ti.data_oriented
class Copy:
    def __init__(self, source, demand):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('source', source, source_scope=True)
        scope.borrow('demand', demand, source_scope=True)
        scope.backup = scope.field_like(self.source, initialization='zero')
    @ti.kernel
    def save(self):
        for i in self.source:
            self.backup[i] = self.source[i]
    @ti.kernel
    def restore(self):
        for i in self.source:
            if self.demand[0]:
                self.source[i] = self.backup[i]
@ti.data_oriented
class Model:
    def __init__(self, n, m):
        self.n, self.m = n, m
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.dim('m')
        scope.a = scope.field(ti.i32, shape=self.n, initialization='zero')
        scope.b = scope.field(ti.i32, shape=self.m, initialization='zero')
        scope.demand = scope.field(ti.i32, shape=1, initialization='zero')
        self.copies = tuple(Copy(field, self.demand) for field in (self.a, self.b))
        scope.owner_sequence('copies', self.copies)
    @ti.kernel
    def fill(self, value: ti.i32, enabled: ti.i32):
        for i in self.a:
            self.a[i] = value + i
        for i in self.b:
            self.b[i] = value - i
        self.demand[0] = enabled
'''
    package = _source_package(tmp_path, monkeypatch, source)
    borrowed, backups = [], []
    construct = OwnerGraph.construct

    def observed(self, identity, **kwargs):
        result = construct(self, identity, **kwargs)
        if identity == 'definition_fixture.model.Model' and kwargs.get('resource_paths'):
            borrowed.append((kwargs['path'], tuple(sorted(kwargs['resource_paths'])), result))
        if identity.startswith('definition_fixture.model.Copy__input_') and not kwargs.get('path'):
            backups.append(result[0].backup)
            assert result[0].backup is not result[0].source
        return result

    monkeypatch.setattr(OwnerGraph, 'construct', observed)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    # Different borrowed members of one group share its build witness. Distinct
    # argument slots remain separate even though their source layouts coincide.
    by_slot = {}
    for slot, members, result in borrowed:
        by_slot.setdefault(slot, []).append((members, result))
    shared = [values for values in by_slot.values() if len({v[0] for v in values}) > 1]
    assert shared
    for values in shared:
        assert len({id(result[0]) for _, result in values}) == 1
    assert len({id(values[0][1][0]) for values in by_slot.values()}) == len(by_slot)
    # Alternative source contracts reuse the same physical construction witness.
    # n and m happen to have equal producer extents, but stay distinct at use.
    assert len(backups) >= 2
    assert len({id(field) for field in backups}) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        models = [code.host.Model(n, m) for n, m in ((3, 5), (7, 11))]
        for index, model in enumerate(models):
            model.fill(10 + index, 1)
            for checkpoint in model.copies:
                checkpoint.save()
            model.fill(90, 0)
            for checkpoint in model.copies:
                checkpoint.restore()
            np.testing.assert_array_equal(model.a.to_numpy(), 90 + np.arange(model.n))
            model.fill(90, 1)
            for checkpoint in model.copies:
                checkpoint.restore()
            np.testing.assert_array_equal(model.a.to_numpy(), 10 + index + np.arange(model.n))
            np.testing.assert_array_equal(model.b.to_numpy(), 10 + index - np.arange(model.m))
        models[0].fill(100, 1)
        np.testing.assert_array_equal(models[1].a.to_numpy(), 11 + np.arange(7))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_full_borrowed_owner_witness_reuse(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph

    source = '''
import taichi_forge as ti
@ti.data_oriented
class Storage:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.a = scope.field(ti.i32, shape=self.n, initialization='zero')
        scope.b = scope.field(ti.i32, shape=self.n, initialization='zero')
@ti.data_oriented
class Reader:
    def __init__(self, source, peer):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.owner_reference('peer', peer)
    @ti.kernel
    def step(self):
        for i in self.source.a:
            self.source.a[i] += 1
            self.peer.a[i] += 10
            self.peer.b[i] = self.source.a[i] + self.peer.a[i]
@ti.data_oriented
class OtherReader(Reader):
    pass
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.left = Storage(n)
        scope.right = Storage(n)
        scope.first = Reader(self.left, self.right)
        scope.second = OtherReader(self.right, self.left)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    borrowed = {}
    construct = OwnerGraph.construct

    def observed(self, identity, **kwargs):
        result = construct(self, identity, **kwargs)
        if (identity == 'definition_fixture.model.Storage' and kwargs.get('resource_only')
                and kwargs.get('resource_paths') is None):
            borrowed.setdefault(kwargs['path'], []).append(result[0])
        return result

    monkeypatch.setattr(OwnerGraph, 'construct', observed)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    # Both standalone reader definitions borrow the same complete storage view.
    # Different slots retain distinct allocations, including inside each reader.
    for slot in (('source',), ('peer',)):
        assert len(borrowed[slot]) >= 2
        assert len({id(owner) for owner in borrowed[slot]}) == 1
    assert len({id(values[0]) for values in borrowed.values()}) == len(borrowed)
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(3), code.host.Model(7)
        a.first.step()
        a.second.step()
        np.testing.assert_array_equal(a.left.a.to_numpy(), 11)
        np.testing.assert_array_equal(a.right.a.to_numpy(), 11)
        np.testing.assert_array_equal(a.right.b.to_numpy(), 11)
        np.testing.assert_array_equal(a.left.b.to_numpy(), 22)
        np.testing.assert_array_equal(b.left.a.to_numpy(), 0)
        b.second.step()
        np.testing.assert_array_equal(b.left.a.to_numpy(), 10)
        np.testing.assert_array_equal(b.right.a.to_numpy(), 1)
        np.testing.assert_array_equal(a.left.a.to_numpy(), 11)


@pytest.mark.parametrize('policy', ['dtype', 'shape', 'derived_dtype'])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_like_borrowed_layout_policy(tmp_path, monkeypatch, policy):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Copy:
    def __init__(self, values):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('source', values, source_scope=True)
        scope.backup = scope.field_like(self.source, initialization='zero')
    @ti.kernel
    def save(self):
        for i in ti.grouped(self.source):
            self.backup[i] = self.source[i]
    @ti.kernel
    def restore(self):
        for i in ti.grouped(self.source):
            self.source[i] = self.backup[i]

@ti.data_oriented
class Model:
    def __init__(self, n, wide):
        self.n, self.wide = n, wide
        scope = ti.experimental.ResourceScope(self)
        scope.static('wide', choices=(False, True))
        scope.values = scope.field(ti.u64 if scope.wide else ti.u32, shape=scope.dim('n'), initialization='zero')
        scope.local_backup = scope.field_like(self.values, initialization='zero')
        scope.copy = Copy(self.values)
    @ti.kernel
    def fill(self, value: ti.u64):
        for i in ti.grouped(self.values):
            self.values[i] = value
    @ti.kernel
    def save_local(self):
        for i in ti.grouped(self.values):
            self.local_backup[i] = self.values[i]
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.copy.restore, template_args={'self': self.copy})
        return builder.compile()
'''
    if policy == 'shape':
        source = source.replace("ti.u64 if scope.wide else ti.u32", 'ti.u64')
        source = source.replace("shape=scope.dim('n'),", "shape=(scope.dim('n'),) if scope.wide else (scope.dim('n'), 3),")
    elif policy == 'derived_dtype':
        source = source.replace("scope.values = scope.field(ti.u64", "scope.original = scope.field(ti.u64")
        source = source.replace("        scope.local_backup =",
                                "        scope.values = scope.field(self.original.dtype, shape=scope.dim('n'), initialization='zero')\n"
                                "        scope.require_le('fits', scope.dim('n'), scope.dim('n'), when='values')\n"
                                "        scope.local_backup =")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 76
    for method in ('Copy.save', 'Copy.restore'):
        assert sum('definition_fixture.model.' + method in entry['definitions']
                   for entry in manifest['entries'].values()) == 2
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (3, 19):
            models = [code.host.Model(n, wide) for wide in (False, True)]
            for wide, model in zip((False, True), models):
                normal = package.Model(n, wide)
                for obj in (model, normal):
                    obj.fill(2**40 + 9)
                    obj.copy.save()
                    obj.save_local()
                    obj.fill(77)
                    obj.graph().run({})
                np.testing.assert_array_equal(model.values.to_numpy(), normal.values.to_numpy())
                np.testing.assert_array_equal(model.local_backup.to_numpy(), model.values.to_numpy())
                assert model.values.dtype == model.copy.backup.dtype == ('u64' if wide or policy == 'shape' else 'u32')
                assert model.values.shape == model.copy.backup.shape
            models[0].fill(2)
            models[1].copy.restore()
            np.testing.assert_array_equal(models[1].values.to_numpy(), 2**40 + 9)
            models[1].wide = False
            with pytest.raises(ValueError, match='layout configuration changed'):
                models[1].copy.restore()
    probe = tmp_path / 'consume_like_dtype.py'
    probe.write_text('''
import importlib.abc, sys
import numpy as np
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from taichi_forge_runtime.aot import Runtime, load_package
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    for wide in (False, True):
        model = code.host.Model(23, wide)
        model.fill(2**40 + 9)
        model.copy.save()
        model.fill(0)
        model.graph().run({})
        np.testing.assert_array_equal(model.values.to_numpy(), (2**40 if wide or sys.argv[3] == 'shape' else 0) + 9)
print('FIELD_LIKE_DTYPE_SOURCE_FREE_OK')
''', encoding='utf8')
    result = subprocess.run(
        [sys.executable, '-B', str(probe), str(tmp_path / 'sdk'), manifest['target'], policy],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
        env=_package_runtime_env(resolve=True, no_bytecode=True))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'FIELD_LIKE_DTYPE_SOURCE_FREE_OK' in result.stdout
    (tmp_path / 'sdk/package.json').write_text(json.dumps({**manifest, 'version': 75}), encoding='utf8')
    with Runtime(manifest['target']) as runtime, pytest.raises(ValueError, match='format 76'):
        load_package(runtime, tmp_path / 'sdk')


@pytest.mark.parametrize("declaration", ["local", "inline", "derived"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_dtype_choices_share_unaffected_code(tmp_path, monkeypatch, declaration):
    source = FIELD_DTYPE_CHOICE_SOURCE
    if declaration == "inline":
        source = source.replace("word_type = ti.u64 if scope.packed else ti.u32\n        ", "")
        source = source.replace("scope.field(word_type,", "scope.field(ti.u64 if scope.packed else ti.u32,")
    elif declaration == "derived":
        source = source.replace("self.values", "self.mirror")
        source = source.replace("self.source.values", "self.source.mirror")
        source = source.replace("self.child.values", "self.child.mirror")
        source = source.replace(
            "scope.result = scope.field",
            "scope.mirror = scope.field(self.values.dtype, shape=shape, initialization='zero')\n"
            "        scope.result = scope.field",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 72
    assert sys.modules["definition_fixture.model"].constructors == 0
    for method, count in [("fill", 2), ("read", 2), ("independent", 1)]:
        assert (
            sum(
                "definition_fixture.model.Model." + method in entry["definitions"]
                for entry in manifest["entries"].values()
            )
            == count
        )
    wide_value = 2**40 + 9
    expected = {}
    for wide in (False, True):
        original = package.Model(3, 2, wide)
        original.reader.fill(wide_value)
        original.read()
        expected[wide] = original.result.to_numpy()
        original.tree.destroy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n in (3, 19):
            a, b = code.host.Model(n, 7, True), code.host.Model(n, 7, False)
            assert a.values.dtype == "u64" and b.values.dtype == "u32"
            if declaration == "derived":
                assert a.mirror.dtype == "u64" and b.mirror.dtype == "u32"
            a.fill(wide_value)
            b.reader.fill(wide_value)
            a.read()
            b.read()
            np.testing.assert_array_equal(a.result.to_numpy(), np.resize(expected[True], n))
            np.testing.assert_array_equal(b.result.to_numpy(), np.resize(expected[False], n))
            a.tree.destroy()
            b.independent(31)
            np.testing.assert_array_equal(b.result.to_numpy(), 31)
            b.tree.destroy()
    probe = tmp_path / "consume_dtypes.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            cls = code.module('definition_fixture.model').Parent
            a, b = cls(13, 7, True), cls(67, 3, False)
            a.fill(2**40 + 9)
            b.child.reader.fill(2**40 + 9)
            a.child.read()
            b.child.read()
            np.testing.assert_array_equal(a.child.result.to_numpy(), 2**40 + 9)
            np.testing.assert_array_equal(b.child.result.to_numpy(), 9)
            a.child.tree.destroy()
            b.child.independent(12)
            np.testing.assert_array_equal(b.child.result.to_numpy(), 12)
            b.child.tree.destroy()
        print('DTYPE_CHOICES_SOURCE_FREE_OK')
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
    assert "DTYPE_CHOICES_SOURCE_FREE_OK" in result.stdout
    (tmp_path / "sdk" / "package.json").write_text(json.dumps({**manifest, "version": 71}), encoding="utf8")
    with Runtime(manifest["target"]) as runtime, pytest.raises(ValueError, match="format 72"):
        load_package(runtime, tmp_path / "sdk")


@pytest.mark.parametrize("change", ["kernel_only", "model_condition", "unproven_branch", "derived_tensor"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_dtype_rejects_unproven_selection(tmp_path, monkeypatch, change):
    source = FIELD_DTYPE_CHOICE_SOURCE
    if change == "kernel_only":
        source = source.replace("choices=(False, True))", "choices=(False, True), kernel_only=True)")
    elif change == "model_condition":
        source = source.replace("if scope.packed else", "if self.n > 4 else")
    elif change == "unproven_branch":
        source = source.replace("else ti.u32", "else ti.types.vector(3, ti.u32)")
    else:
        source = source.replace(
            "scope.result = scope.field",
            "scope.mirror = scope.vector_field(3, self.values.dtype, shape=shape)\n"
            "        scope.result = scope.field",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="Field dtype (selection|choices)"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("change", ["kernel_only", "model_condition", "unproven_branch"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_shape_rejects_unproven_selection(tmp_path, monkeypatch, change):
    source = FIELD_SHAPE_CHOICE_SOURCE
    if change == "kernel_only":
        source = source.replace("choices=(False, True))", "choices=(False, True), kernel_only=True)")
    elif change == "model_condition":
        source = source.replace("if self.packed else", "if self.n > 4 else")
    else:
        source = source.replace("else (n, width)", "else self.unknown")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Field shape"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("change", ["kernel_only", "runtime_value", "model_condition", "unproven_branch"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_order_rejects_unproven_layout_selection(tmp_path, monkeypatch, change):
    source = SCOPE_FIELDS_SOURCE.replace("        scope =", "        self.tiled = True\n        scope =", 1)
    source = source.replace(
        "        rows, cols =", "        scope.static('tiled', choices=(False, True))\n        rows, cols =", 1
    )
    source = source.replace(
        "shape=(rows.maximum(1), cols))", "shape=(rows.maximum(1), cols), order='ji' if self.tiled else None)"
    )
    if change == "kernel_only":
        source = source.replace("choices=(False, True)", "choices=(False, True), kernel_only=True")
    elif change == "runtime_value":
        source = source.replace("scope.static('tiled', choices=(False, True))", "scope.value('tiled', ti.i32)")
    elif change == "model_condition":
        source = source.replace("if self.tiled else", "if self.n > 4 else")
    else:
        source = source.replace("else None)", "else self.order)")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Field order"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_order_selection_retains_model_tensor_recipe_members(tmp_path, monkeypatch):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, dofs: int, tiled: bool):
        self.n, self.dofs, self.tiled = n, dofs, tiled
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        scope.static('tiled', choices=(False, True))
        scope.dim('dofs')
        scope.values = scope.vector_field(self.dofs, ti.f32,
            shape=(scope.dim('n'), 2), order='ji' if self.tiled else None)
        self.tree = builder.finalize()
    @ti.kernel
    def step(self):
        for i, j in self.values:
            for k in range(self.dofs):
                self.values[i, j][k] = 100 * i + 10 * j + k
"""
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(4, 5, False)
    original.step()
    root = ti.lang.impl.get_runtime().prog.get_snode_root(original.values.snode.ptr.get_snode_tree_id())
    expected_layout = _compiled_nodes(root)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(4, 5, False), code.host.Model(7, 19, True)
        assert a.values._group_owner.layout["nodes"] == expected_layout
        a.step()
        b.step()
        np.testing.assert_array_equal(a.values.to_numpy(), original.values.to_numpy())
        i, j, k = np.indices((7, 2, 19))
        np.testing.assert_array_equal(b.values.to_numpy(), 100 * i + 10 * j + k)
    assert len(manifest["entries"]) == 2


INHERITED_CONSTRUCTION_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        self._allocate()
    def _allocate(self):
        scope = ti.experimental.ResourceScope(self)
        count = scope.dim('n')
        nd = self.n
        element = ti.types.struct(x=ti.f32, **self._members(nd))
        scope.values = scope.struct_field(element.members, shape=count,
            member_initialization={name: 'zero' for name in element.members if name == 'vector'})
        self._extra()
    def _members(self, nd):
        return {}
    def _extra(self):
        pass
    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.values:
            self.values.x[i] = gain * i
    @ti.kernel
    def size(self) -> ti.i32:
        return self.n
class Extended(Model):
    def _members(self, nd):
        return {'vector': ti.types.vector(nd, ti.f32)}
    def _extra(self):
        scope = ti.experimental.ResourceScope(self)
        count = scope.dim('n')
        scope.total = scope.field(ti.f32, shape=count)
    @ti.kernel
    def extended_step(self):
        for i in range(self.n):
            total = 0.0
            for j in range(self.n):
                self.values.vector[i][j] = i + j
                total += self.values.vector[i][j]
            self.total[i] = total
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_inherited_construction_retains_concrete_layout_and_shared_code(tmp_path, monkeypatch):
    package = _source_package(
        tmp_path, monkeypatch, INHERITED_CONSTRUCTION_SOURCE, initializer="from .model import Model, Extended\n"
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    by_name = {name: entry for entry in manifest["entries"].values() for name in entry["definitions"]}
    assert by_name["definition_fixture.model.Model.size"] is by_name["definition_fixture.model.Extended.size"]
    original = package.Extended(7)
    original.step(3.0)
    original.extended_step()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        base, a, b = code.host.Model(4), code.host.Extended(7), code.host.Extended(65)
        assert set(base.values.to_numpy()) == {"x"}
        assert not hasattr(base, "total")
        a.step(3.0)
        a.extended_step()
        np.testing.assert_array_equal(a.values.x.to_numpy(), original.values.x.to_numpy())
        np.testing.assert_array_equal(a.total.to_numpy(), original.total.to_numpy())
        b.extended_step()
        np.testing.assert_array_equal(b.total.to_numpy(), 65 * np.arange(65) + sum(range(65)))
        base.step(-2.0)
        np.testing.assert_array_equal(base.values.x.to_numpy(), -2 * np.arange(4))
        np.testing.assert_array_equal(a.total.to_numpy(), original.total.to_numpy())
        assert (base.size(), a.size(), b.size()) == (4, 7, 65)
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([name for name in archive.namelist() if name.endswith((".ll", ".bc"))]) == len(manifest["entries"])
    probe = tmp_path / "consume_construction.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            base, a, b = code.host.Model(3), code.host.Extended(17), code.host.Extended(33)
            assert not hasattr(base, 'total')
            np.testing.assert_array_equal(a.values.vector.to_numpy(), 0)
            a.extended_step()
            b.extended_step()
            base.step(2.0)
            np.testing.assert_array_equal(base.values.x.to_numpy(), 2 * np.arange(3))
            np.testing.assert_array_equal(a.total.to_numpy(), 17 * np.arange(17) + sum(range(17)))
            np.testing.assert_array_equal(b.total.to_numpy(), 33 * np.arange(33) + sum(range(33)))
        print('INHERITED_CONSTRUCTION_SOURCE_FREE_OK')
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
    assert "INHERITED_CONSTRUCTION_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("side_effect", "one fixed dictionary"),
        ("model", "cannot read model state"),
        ("replace", "cannot be replaced"),
        ("duplicate", "unique valid member names"),
        ("call", "builtin numerical types"),
        ("dimension", "Repeated construction resource declaration"),
        ("super", "lexical class state"),
        ("private", "lexical class state"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_inherited_type_members_reject_unproven_contracts(tmp_path, monkeypatch, change, diagnostic):
    source = INHERITED_CONSTRUCTION_SOURCE
    if change == "side_effect":
        source = source.replace("return {'vector'", "self.changed = 1\n        return {'vector'")
    elif change == "model":
        source = source.replace("ti.types.vector(nd, ti.f32)", "ti.types.vector(self.n, ti.f32)")
    elif change == "replace":
        source = source.replace("self._allocate()", "self._members = lambda n: {}\n        self._allocate()")
    elif change == "duplicate":
        source = source.replace("{'vector':", "{'x':")
    elif change == "call":
        source = source.replace("ti.types.vector(nd, ti.f32)", "dict()")
    elif change == "super":
        source = source.replace("self._allocate()", "super().__init__()\n        self._allocate()")
    elif change == "private":
        source = source.replace("self._allocate()", "self.__secret = 2\n        self._allocate()")
    else:
        source = source.replace(
            "count = scope.dim('n')\n        scope.total",
            "count = scope.derived_dim('n', scope.dim('m'))\n        scope.total",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize(
    "change", ["conditional", "undeclared_guard", "argument", "repeated", "replace", "return", "override", "recursive"]
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_ambiguous_construction_methods(tmp_path, monkeypatch, change):
    source = SCOPE_FIELDS_SOURCE.replace(
        "        scope = ti.experimental.ResourceScope(self)",
        "        self._allocate()\n    def _allocate(self):\n        scope = ti.experimental.ResourceScope(self)",
    )
    if change == "conditional":
        source = source.replace("        self._allocate()", "        if n:\n            self._allocate()")
    elif change == "undeclared_guard":
        source = source.replace("        self._allocate()", "        if self.n:\n            self._allocate()")
    elif change == "argument":
        source = source.replace("self._allocate()", "self._allocate(n)").replace(
            "def _allocate(self)", "def _allocate(self, n)"
        )
    elif change == "repeated":
        source = source.replace("        self._allocate()", "        self._allocate()\n        self._allocate()")
    elif change == "replace":
        source = source.replace(
            "        self._allocate()", "        self._allocate = lambda: None\n        self._allocate()"
        )
    elif change == "return":
        source = source.replace(
            "    def _allocate(self):", "    def _allocate(self):\n        if self.n == 0:\n            return None"
        )
    elif change == "recursive":
        source = source.replace("    def _allocate(self):", "    def _allocate(self):\n        self._allocate()")
    else:
        source += "\nclass Other(Model):\n    def _allocate(self):\n        pass\n"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="[Cc]onstruction"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("statement_form", ["expression", "if", "early_return"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_conditional_construction_preserves_host_return(tmp_path, monkeypatch, statement_form):
    source = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool = True):
        global constructors
        constructors += 1
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if enabled:
            self.n = n
        self.plan = self._allocate() if self.enabled else None
    def _allocate(self):
        scope = ti.experimental.ResourceScope(self, initialization='zero')
        scope.data = scope.field(ti.i32, shape=scope.dim('n'))
        return {'shape': self.data.shape, 'n': self.n}
    @ti.kernel
    def step(self, delta: ti.i32):
        if ti.static(self.enabled):
            for i in self.data:
                self.data[i] += delta * (i + 1)
"""
    if statement_form == "if":
        source = source.replace(
            "        self.plan = self._allocate() if self.enabled else None",
            "        self.plan = None\n        if self.enabled:\n            self.plan = self._allocate()",
        )
    elif statement_form == "early_return":
        source = source.replace("self._allocate() if self.enabled else None", "self._allocate()").replace(
            "def _allocate(self):", "def _allocate(self):\n        if not self.enabled:\n            return"
        )
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7)
    original.step(3)
    expected = original.data.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7), library.host.Model(19)
        before = set(runtime._resources)
        off = library.host.Model(-1, False)
        assert set(runtime._resources) == before
        assert off.plan is None and not hasattr(off, "data") and not hasattr(off, "n")
        assert a.plan == {"shape": (7,), "n": 7}
        assert b.plan == {"shape": (19,), "n": 19}
        a.step(3)
        b.step(5)
        off.step(9)
        np.testing.assert_array_equal(a.data.to_numpy(), expected)
        np.testing.assert_array_equal(b.data.to_numpy(), 5 * np.arange(1, 20))
        a.step(-2)
        np.testing.assert_array_equal(b.data.to_numpy(), 5 * np.arange(1, 20))
    probe = tmp_path / "consume_construction_return.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            off = code.host.Model(-1, False)
            a, b = code.host.Model(7), code.host.Model(19)
            assert off.plan is None and not hasattr(off, 'data') and not hasattr(off, 'n')
            assert a.plan == {'shape': (7,), 'n': 7}
            assert b.plan == {'shape': (19,), 'n': 19}
            a.step(3)
            b.step(5)
            off.step(9)
            np.testing.assert_array_equal(a.data.to_numpy(), 3 * np.arange(1, 8))
            np.testing.assert_array_equal(b.data.to_numpy(), 5 * np.arange(1, 20))
        print('CONSTRUCTION_RETURN_SOURCE_FREE_OK')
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
    assert "CONSTRUCTION_RETURN_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "before,after,diagnostic",
    [
        ("count = (rows + 1) * 2", "count = n * 2", "shape requires declared dimensions"),
        (
            "count = (rows + 1) * 2",
            "count = (rows + 1) * 2\n        count = rows",
            "shape requires declared dimensions",
        ),
        (
            "self.total = ti.field(ti.f32, shape=())",
            "self.a = 7\n        self.total = ti.field(ti.f32, shape=())",
            "one unconditional owner attribute",
        ),
        (
            "rows, cols = scope.dim('n'), scope.dim('m')",
            "if n > 0:\n            rows, cols = scope.dim('n'), scope.dim('m')",
            "unconditional declared boolean owner static",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_scope_fields_reject_unproven_dimensions_and_replacements(
    tmp_path, monkeypatch, before, after, diagnostic
):
    package = _source_package(tmp_path, monkeypatch, SCOPE_FIELDS_SOURCE.replace(before, after))
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0
