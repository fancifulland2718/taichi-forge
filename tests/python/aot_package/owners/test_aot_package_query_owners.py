"""Owner borrowing, nested queries and optional child presence."""

import json
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import _resource_context_fixture


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_owner_borrows_its_guarded_dense_field(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._unified_library import select_manifest

    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, history: bool):
        self.n = n
        self.enabled = enabled
        self.history = history
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False, True))
        scope.static("history", choices=(False, True))
        self.saved = None
        if self.history:
            scope.saved = scope.field(ti.f32, shape=scope.dim("n"))
        scope.out = scope.field(ti.f32, shape=scope.dim("n"))
        scope.velocity = scope.vector_field(3, ti.f32, shape=scope.dim("n"))
        self.force = None
        self.snapshot = None
        if self.enabled:
            scope.force = scope.vector_field(3, ti.f32, shape=scope.dim("n"))
            if self.history:
                scope.snapshot = scope.field(ti.f32, shape=scope.dim("n"))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            value = 1.0
            if ti.static(self.enabled):
                value += self.force[i][1]
            self.out[i] = value
    @ti.kernel
    def save(self):
        for i in range(self.n):
            if ti.static(self.enabled):
                self.force[i] = self.velocity[i]
            self.out[i] = self.velocity[i][1]
    @ti.kernel
    def save_other(self):
        for i in range(self.n):
            if ti.static(self.enabled):
                self.saved[i] = self.velocity[i][1]
    @ti.kernel
    def restore(self, rollback: ti.i32):
        if ti.static(self.enabled and self.history):
            if rollback != 0:
                for i in range(self.n):
                    self.saved[i] = self.snapshot[i]
                self.out[0] = self.snapshot[0]
    @ti.kernel
    def incomplete_guard(self):
        for i in range(self.n):
            if ti.static(self.enabled and self.history):
                self.saved[i] = self.snapshot[i]
            if ti.static(self.enabled):
                self.out[i] = self.snapshot[i]
    @ti.kernel
    def carry(self, run: ti.i32):
        if ti.static(self.history):
            if run != 0:
                for i in range(1, self.n):
                    self.saved[i] = self.saved[i - 1]
    @ti.kernel
    def finish(self):
        for i in range(self.n):
            value = 0.0
            if ti.static(self.enabled):
                value += self.force[i][1]
            if ti.static(self.enabled or self.history):
                value += self.saved[i]
            self.out[i] = value
"""
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / "sdk"
    document = ti.aot.export_package(package, output, artifact_format="unified-bc-library")
    manifest = select_manifest(document, "x64")
    assert sum(entry["definition"].endswith("Model.step") for entry in manifest["entries"].values()) == 1
    assert sum(entry["definition"].endswith("Model.save") for entry in manifest["entries"].values()) == 1
    # "enabled" cannot establish that "saved", allocated under "history", exists.
    assert sum(entry["definition"].endswith("Model.save_other") for entry in manifest["entries"].values()) > 1
    assert sum(entry["definition"].endswith("Model.restore") for entry in manifest["entries"].values()) == 1
    assert sum(entry["definition"].endswith("Model.carry") for entry in manifest["entries"].values()) > 1
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, output) as code:
        off, on = code.host.Model(5, False, False), code.host.Model(4, True, True)
        assert off.force is None and off.saved is None
        for value in (2.0, -3.0):
            on.force.from_numpy(np.full((4, 3), value, dtype=np.float32))
            on.step()
            off.step()
            np.testing.assert_array_equal(on.out.to_numpy(), np.full(4, 1 + value))
            np.testing.assert_array_equal(off.out.to_numpy(), np.ones(5))
        on.saved.from_numpy(np.full(4, 8.0, np.float32))
        on.finish()
        off.finish()
        np.testing.assert_array_equal(on.out.to_numpy(), np.full(4, 5.0))
        np.testing.assert_array_equal(off.out.to_numpy(), np.zeros(5))
        for model, n in ((on, 4), (off, 5)):
            for scale in (1, -2):
                velocity = np.arange(n * 3, dtype=np.float32).reshape(n, 3) * scale
                model.velocity.from_numpy(velocity)
                model.save()
                np.testing.assert_array_equal(model.out.to_numpy(), velocity[:, 1])
                if model.enabled:
                    np.testing.assert_array_equal(model.force.to_numpy(), velocity)
                else:
                    assert model.force is None
        on.save_other()
        off.save_other()
        np.testing.assert_array_equal(on.saved.to_numpy(), on.velocity.to_numpy()[:, 1])
        missing = code.host.Model(3, True, False)
        with pytest.raises(ValueError, match="configuration|presence|compatible definition"):
            missing.save_other()
        with pytest.raises(ValueError, match="configuration|presence|compatible definition"):
            missing.incomplete_guard()
        for instance in (on, off, missing, code.host.Model(6, False, True)):
            n = instance.n
            both = instance.enabled and instance.history
            values = np.arange(n, dtype=np.float32) + 2
            if both:
                instance.snapshot.from_numpy(values)
            if instance.history:
                instance.saved.from_numpy(np.zeros(n, dtype=np.float32))
            instance.out.from_numpy(np.zeros(n, dtype=np.float32))
            for rollback in (0, 1):
                instance.restore(rollback)
                expected = values if both and rollback else np.zeros(n)
                if instance.history:
                    np.testing.assert_array_equal(instance.saved.to_numpy(), expected)
                assert instance.out.to_numpy()[0] == expected[0]
        on.saved.from_numpy(np.arange(4, dtype=np.float32) + 7)
        on.carry(1)
        np.testing.assert_array_equal(on.saved.to_numpy(), np.full(4, 7))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_query_borrows_conditional_fields_from_shared_tree(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Leaf:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
@ti.data_oriented
class Query:
    def __init__(self, n, extra_count, enabled):
        self.n, self.count, self.enabled = n, extra_count, enabled
        self.extra_count = extra_count
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.static('enabled', choices=(False, True))
        scope.base = scope.field(ti.f32, shape=scope.dim('n'))
        self.extra = None
        if self.enabled:
            size = scope.derived_dim('extra_count', scope.dim('count'))
            scope.extra = scope.field(ti.f32, shape=size)
        self.tree = fields.finalize()
        child_scope = ti.experimental.ResourceScope(self)
        child_scope.child = Leaf(n)
    @ti.func
    def sample(self, index) -> ti.f32:
        value = self.base[index % self.n] + self.child.values[index % self.child.n]
        if ti.static(self.enabled):
            for j in range(self.extra_count):
                value += self.extra[j]
        return value
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.f32, shape=scope.dim('n'))
    def bind(self, query: Query):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('query', query)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = self.query.sample(i)
    @ti.kernel
    def required(self) -> ti.i32:
        return self.query.extra_count
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    cases = ((3, -7, False), (4, 2, True), (7, 5, True))
    expected = []
    # Record the original JIT result before exporting or consuming the package.
    for n, extra_count, enabled in cases:
        normal = package.Model(n)
        query = package.model.Query(n, extra_count, enabled)
        query.base.fill(3)
        if enabled:
            query.extra.fill(2)
        normal.bind(query)
        normal.step()
        expected.append(normal.out.to_numpy())
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    entries = [item for item in manifest['entries'].values() if item['definition'].endswith('Model.step')]
    assert len(entries) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        instances = []
        for (n, extra_count, enabled), baseline in zip(cases, expected):
            loaded = code.host.Model(n)
            query = code.host.model.Query(n, extra_count, enabled)
            query.base.from_numpy(np.full(n, 3, np.float32))
            if enabled:
                query.extra.from_numpy(np.full(extra_count, 2, np.float32))
            loaded.bind(query)
            loaded.step()
            loaded.step()
            np.testing.assert_array_equal(loaded.out.to_numpy(), baseline)
            prepared = next(iter(loaded._forge_package_calls.values()))
            assert prepared.specialize and prepared.prepared is not None
            if not enabled:
                with pytest.raises(ValueError, match='configuration|presence'):
                    loaded.required()
            else:
                assert loaded.required() == extra_count
                original_extra = query.extra
                query.extra = None
                try:
                    with pytest.raises(ValueError):
                        loaded.step()
                finally:
                    query.extra = original_extra
            if enabled:
                query.extra.from_numpy(np.full(extra_count, 5, np.float32))
            loaded.graph().run({})
            np.testing.assert_array_equal(loaded.out.to_numpy(), np.full(n, 3 + (5 * extra_count if enabled else 0)))
            instances.append(loaded)
        # A new allocation changes binding, without making its unused extent valid.
        rebound = code.host.model.Query(3, -11, False)
        rebound.base.from_numpy(np.full(3, 9, np.float32))
        instances[-1].bind(rebound)
        instances[-1].step()
        np.testing.assert_array_equal(instances[-1].out.to_numpy(), np.full(7, 9))
        rebound.child.values.from_numpy(np.full(3, 4, np.float32))
        instances[-1].step()
        np.testing.assert_array_equal(instances[-1].out.to_numpy(), np.full(7, 13))
        np.testing.assert_array_equal(instances[0].out.to_numpy(), np.full(3, 3))
    probe = tmp_path / 'consume_shared_query.py'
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
            model = code.host.Model(5)
            for count, enabled in ((-9, False), (2, True)):
                query = code.host.model.Query(3, count, enabled)
                query.base.from_numpy(np.full(3, 4, np.float32))
                if enabled:
                    query.extra.from_numpy(np.full(count, 3, np.float32))
                model.bind(query)
                model.step()
                model.graph().run({})
                assert list(model.out.to_numpy()) == [10.0 if enabled else 4.0] * 5
                if not enabled:
                    try:
                        model.required()
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('absent dimension accepted')
        print('SHARED_QUERY_SOURCE_FREE_OK')
    '''), encoding='utf8')
    result = _run_package_probe(
        probe,
        str(output),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'SHARED_QUERY_SOURCE_FREE_OK' in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_borrow_keeps_unread_presence_predicate(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Reader:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.result = scope.field(ti.f32, shape=())
    @ti.kernel
    def copy(self, model: ti.template()):
        self.result[None] = model.borrowed[0]
    @ti.kernel
    def copy_present(self, model: ti.template()):
        if ti.static(model.enabled):
            self.result[None] = model.borrowed[0]
    def read(self, model: "Model"):
        self.copy(model)
    def read_present(self, model: "Model"):
        self.copy_present(model)
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n = n
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False, True))
        scope.values = scope.field(ti.f32, shape=scope.dim("n"))
        if self.enabled:
            scope.borrow("borrowed", self.values, source_scope=True, dtype=ti.f32, shape=scope.dim("n"))
            scope.reader = Reader()
    def read(self):
        if self.enabled:
            self.reader.read(self)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / "sdk"
    ti.aot.export_package(package, output, arch=(ti.x64,), artifact_format="unified-bc-library")
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, output) as code:
        model = code.host.Model(3, True)
        model.values.from_numpy(np.array([7, 5, 3], np.float32))
        model.read()
        assert model.reader.result[None] == 7
        disabled = code.host.Model(2, False)
        disabled.read()
        model.reader.read_present(disabled)
        assert model.reader.result[None] == 7
        with pytest.raises(ValueError, match="presence is required"):
            model.reader.read(disabled)
        model.values[0] = 4
        model.read()
        assert model.reader.result[None] == 4


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_borrow_owner_choice_keeps_one_port(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, values, external):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow("values", values, external=external, source_scope=not external,
                     dtype=ti.f32, shape=(2,))
        scope.result = scope.field(ti.f32, shape=())

    @ti.kernel
    def read(self):
        self.result[None] = self.values[1]
"""
    module = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / "sdk"
    manifest = ti.aot.export_package(module, output, arch=[ti.x64], artifact_format="unified-bc-library")
    entries = manifest["base"]["entries"].values()
    assert sum(entry["definition"].endswith(".Model.read") for entry in entries) == 1
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, output) as code:
        values = runtime.ndarray("f32", (2,))
        values.from_numpy(np.array([3, 7], np.float32))
        for external in (True, False):
            reader = code.host.Model(values, external)
            reader.read()
            assert reader.result[None] == 7
        with pytest.raises(ValueError, match="Typed external resource"):
            code.host.Model(values, 1)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_paths_bind_nested_fields_on_each_instance(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache

    source = '''
from functools import reduce
from typing import Final
import taichi_forge as ti
PATHS: Final = ((("base",),), (("base",), ("child", "counter")))
@ti.func
def weight(x: ti.i32) -> ti.i32:
    return x * 2
@ti.data_oriented
class Child:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.counter = scope.field(ti.i32, shape=())
        scope.alternate = scope.field(ti.i32, shape=())
@ti.data_oriented
class Model:
    def __init__(self, enabled):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False, True))
        scope.base = scope.field(ti.i32, shape=())
        if self.enabled:
            scope.child = Child()
        else:
            scope.record("child", None, optional=True)
    @ti.kernel
    def read(self) -> ti.i32:
        total = 0
        for path in ti.static(PATHS[self.enabled]):
            field = ti.static(reduce(getattr, path, self))
            total += weight(field[None])
        return total
'''
    src = tmp_path / "src"
    src.mkdir()
    module = _source_package(src, monkeypatch, source)
    divided = source.replace("x * 2", "x // 2")
    ti.reset()  # Use the same producer configuration before and after standalone consumption.
    for label, code, expected in (
        ("base", source, (26, 12, 20, 62)),
        ("formula", divided, (6, 3, 5, 15)),
        ("resource", divided.replace('("child", "counter")', '("child", "alternate")'), (7, 8, 5, 7)),
    ):
        (src / "definition_fixture/model.py").write_text(code, encoding="utf8")
        cache = FrozenBuildCache(tmp_path / "receipt", inputs=[src], toolchain=[], settings="paths",
                                 unified_library=(src, tmp_path / "cache"))
        out = tmp_path / label
        ti.aot.export_package(module, out, arch=[ti.cpu], artifact_format="unified-bc-library",
                              source_root=src, build_cache=cache)
        if label == "formula":
            stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_helpers"] == ["definition_fixture.model.weight"]
            assert stats["helper_caller_relinks"] == stats["unified_root_emissions"] == 0
        ti.reset()
        with Runtime("x64") as runtime, load_package(runtime, out) as package:
            first, second, absent = [package.host.Model(enabled) for enabled in (True, True, False)]
            for model in (first, second, absent):
                model.base[None] = 10
            first.child.counter[None], second.child.counter[None] = 3, -4
            first.child.alternate[None], second.child.alternate[None] = 4, 6
            assert (first.read(), second.read(), absent.read()) == expected[:3]
            first.child.counter[None] = 21
            assert first.read() == expected[3]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_nested_external_query_preserves_parent_guard(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class View:
    def __init__(self, values):
        self.n = values.shape[0]
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('values', values, external=True, dtype=ti.f32, shape=(scope.dim('n'),))
@ti.data_oriented
class Query:
    def __init__(self, values=None):
        scope = ti.experimental.ResourceScope(self)
        if values is not None:
            scope.view = View(values)
        else:
            scope.record('view', None, optional=True)
    @ti.func
    def sample(self) -> ti.f32:
        result = 1.0
        if ti.static(self.view is not None):
            for i in range(self.view.n):
                result += self.view.values[i]
        return result
@ti.data_oriented
class Model:
    def __init__(self, enabled):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.f32, shape=())
    def bind(self, query: Query):
        scope = ti.experimental.ResourceScope(self)
        if self.enabled:
            scope.owner_reference('query', query)
        else:
            scope.record('query', None, optional=True)
    @ti.kernel
    def step(self):
        result = 0.0
        if ti.static(self.enabled):
            result = self.query.sample()
        self.out[None] = result
'''
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    entries = [item for item in manifest['entries'].values() if item['definition'].endswith('Model.step')]
    # Both namespace guards come from the binding. An absent outer owner must
    # short-circuit the inner view before its dimensions or buffers are read.
    assert len(entries) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        values = runtime.ndarray('f32', (4,))
        values.from_numpy(np.full(4, 2, np.float32))
        models = []
        for enabled, present, expected in ((False, False, 0), (True, False, 1), (True, True, 9)):
            model = code.host.Model(enabled)
            model.bind(code.host.model.Query(values if present else None))
            model.step()
            model.step()
            assert model.out.to_numpy() == expected
            models.append(model)
        values.from_numpy(np.full(4, 3, np.float32))
        models[-1].step()
        assert models[-1].out.to_numpy() == 13
        models[-1].query.view.values = None
        with pytest.raises(ValueError):
            models[-1].step()
        models[-1].query.view.values = values
        models[-1].bind(code.host.model.Query())
        models[-1].step()
        assert models[-1].out.to_numpy() == 1
        assert models[0].out.to_numpy() == 0


@pytest.mark.parametrize('layout_variant', [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_optional_query_owners_share_prepared_code(tmp_path, monkeypatch, layout_variant):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Table:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
@ti.data_oriented
class State:
    def __init__(self, n, table: Table, wide):
        self.n, self.wide = n, wide
        self.scale = 3.0
        scope = ti.experimental.ResourceScope(self)
        scope.static('wide', choices=(False, True), kernel_only=True)
        scope.value('scale', ti.f32)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        data = scope.record('data', table)
        size = data.dim('n')
        data.borrow('values', table.values, external=True, dtype=ti.f32, shape=(size,))
    @ti.func
    def sample(self, index) -> ti.f32:
        self.values[index] += self.scale
        value = self.values[index] + self.data.values[index % self.data.n]
        if ti.static(self.wide):
            value *= 2.0
        return value
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n, self.enabled = n, False
        self.state = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
    def bind(self, state: State):
        self.state = state
        self.enabled = state is not None
        scope = ti.experimental.ResourceScope(self)
        if self.enabled:
            scope.owner_reference('state', state)
        else:
            scope.record('state', None, optional=True)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            value = 2.0
            if ti.static(self.state is not None):
                value += self.state.sample(i)
            self.out[i] = value
    @ti.kernel
    def required(self) -> ti.f32:
        return self.state.scale
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
'''
    if layout_variant:
        source = source.replace("scope.static('wide', choices=(False, True), kernel_only=True)",
                                "scope.static('wide', choices=(False, True))")
        source = source.replace("scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')\n        data",
                                "scope.values = scope.field(ti.f64 if self.wide else ti.f32, shape=scope.dim('n'), initialization='zero')\n        data")
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library' if ti.cfg.arch == ti.cuda else 'bc')
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('Model.step')]
    assert len(entries) == (3 if layout_variant else 1)
    if not layout_variant:
        assert manifest['version'] == 93
        captures = entries[0]['captures']
        presence_index = next(i for i, spec in enumerate(captures)
                              if spec.get('path', [spec['name']]) == ['enabled'])
        assert tuple(map(tuple, captures[presence_index]['prepare_static'])) == (('bool', False), ('bool', True))
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        instances = []
        for n, present, wide in ((3, False, False), (5, True, False), (7, True, True)):
            normal, loaded = package.Model(n), code.host.Model(n)
            table, aot_table = package.model.Table(2), code.host.model.Table(2)
            table.values.fill(5)
            aot_table.values.from_numpy(np.full(2, 5, dtype=np.float32))
            normal.bind(package.model.State(n, table, wide) if present else None)
            loaded.bind(code.host.model.State(n, aot_table, wide) if present else None)
            for _ in range(3):
                normal.step()
                loaded.step()
                np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
            ready = next(iter(loaded._forge_package_calls.values()))
            assert ready.specialize and ready.prepared is not None
            if not layout_variant:
                assert presence_index in ready.constant_args
            if present:
                table.values.fill(11)
                aot_table.values.from_numpy(np.full(2, 11, dtype=np.float32))
            graph = loaded.graph()
            graph.run({})
            normal.step()
            np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
            instances.append(loaded)
            if not present:
                # required() reads scale only; State.values' dtype choice is
                # irrelevant, but the missing State must still be rejected.
                with pytest.raises(ValueError, match='presence'):
                    loaded.required()
            else:
                assert loaded.required() == 3.0
                state = loaded.state
                if not layout_variant:
                    loaded.state = loaded
                    try:
                        with pytest.raises(ValueError, match='child owner'):
                            loaded.step()
                    finally:
                        loaded.state = state
                loaded.bind(None)
                loaded.step()
                np.testing.assert_array_equal(loaded.out.to_numpy(), np.full(n, 2))
                loaded.bind(state)
                loaded.step()
                normal.step()
                np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
        np.testing.assert_array_equal(instances[0].out.to_numpy(), np.full(3, 2))
    probe = tmp_path / 'consume_query.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            model = code.host.Model(3)
            table = code.host.model.Table(2)
            state = code.host.model.State(3, table, True)
            model.bind(state)
            model.step()
            assert list(model.out.to_numpy()) == [8.0] * 3
            model.bind(None)
            model.step()
            assert list(model.out.to_numpy()) == [2.0] * 3
        print('QUERY_SOURCE_FREE_OK')
    '''), encoding='utf8')
    result = _run_package_probe(
        probe,
        str(output),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'QUERY_SOURCE_FREE_OK' in result.stdout
    if not layout_variant:
        (output / 'package.json').write_text(json.dumps({**manifest, 'version': 92}), encoding='utf8')
        with Runtime(manifest['target']) as runtime, pytest.raises(ValueError, match='version 93'):
            load_package(runtime, output)


@pytest.mark.parametrize("forwarded", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_constructor_reference_keeps_managed_scope(tmp_path, monkeypatch, forwarded):
    from taichi_forge_runtime.aot._package import _ResourceScope, _construction

    source = '''
import taichi_forge as ti
@ti.data_oriented
class Leaf:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=(), initialization='zero')
@ti.data_oriented
class Model:
    def __init__(self, leaf: Leaf = None):
        self.enabled = leaf is not None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            scope.owner_reference('leaf', leaf)
        else:
            scope.owner_reference('leaf', None, optional=True)
    @ti.kernel
    def read(self) -> ti.f32:
        value = 2.0
        if ti.static(self.enabled):
            value += self.leaf.values[None]
        return value
'''
    if forwarded:
        start, end = source.index("        if self.enabled:"), source.index("    @ti.kernel")
        helper = textwrap.dedent(source[start:end])
        source = (source[:start] + "        declare_leaf(scope, self, leaf)\n" + source[end:]
                  + "\ndef declare_leaf(scope, self, leaf):\n" + textwrap.indent(helper, "    "))
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output)
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        tensor = runtime.ndarray('f32', (3,), element_shape=(2,))
        tensor.fill(1.25)
        np.testing.assert_array_equal(tensor.to_numpy(), np.full((3, 2), 1.25, np.float32))
        absent, leaf = code.host.Model(), code.host.model.Leaf()
        present = code.host.Model(leaf)
        leaf.values.from_numpy(np.array(5, np.float32))
        assert absent.read() == 2 and present.read() == 7
        scope = _ResourceScope(present)
        with pytest.raises(ValueError, match='managed constructor'):
            scope.owner_reference('leaf', None, optional=True)
        token = _construction.set((code, [], absent, None))
        try:
            with pytest.raises(ValueError, match='managed constructor'):
                scope.owner_reference('leaf', None, optional=True)
        finally:
            _construction.reset(token)
        assert present.leaf is leaf and present.read() == 7


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_owner_forwarding_keeps_absent_template_case(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.data_oriented
class Leaf:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.value = scope.field(ti.f32, shape=(), initialization='zero')
    @ti.kernel
    def sample(self, gain: ti.f32) -> ti.f32:
        return self.value[None] + gain
    def read(self, gain):
        return self.sample(gain)
@ti.data_oriented
class Model:
    def __init__(self, leaf: Leaf = None):
        scope = ti.experimental.ResourceScope(self)
        if leaf is not None:
            scope.owner_reference('leaf', leaf)
        else:
            scope.owner_reference('leaf', None, optional=True)
    @ti.kernel
    def query(self, leaf: ti.template(), gain: ti.f32) -> ti.f32:
        result = gain
        if ti.static(leaf is not None):
            result += leaf.value[None]
        return result
    def read(self, gain):
        source = self.leaf
        return self.query(source, gain)
    def via_method(self, gain):
        if self.leaf is not None:
            return self.leaf.read(gain)
        return gain
    def select(self, enabled):
        if enabled:
            return self.leaf
        return None
    def selected(self, enabled, gain):
        return self.query(self.select(enabled), gain)
    @ti.kernel
    def required(self, leaf: ti.template(), gain: ti.f32) -> ti.f32:
        return leaf.value[None] + gain
    def guarded(self, gain):
        source = self.leaf
        if source is not None:
            return self.required(source, gain)
        return gain
''')
    normal_leaf = package.model.Leaf()
    normal_leaf.value[None] = 3.5
    assert package.Model().read(2.) == 2.
    assert package.Model(normal_leaf).read(2.) == 5.5
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        leaf = code.host.model.Leaf()
        leaf.value.from_numpy(np.array(3.5, np.float32))
        absent, present = code.host.Model(), code.host.Model(leaf)
        assert absent.read(2.) == 2.
        assert present.read(2.) == 5.5
        leaf.value.from_numpy(np.array(6.25, np.float32))
        assert present.read(-2.) == 4.25
        assert absent.read(-2.) == -2.
        assert present.via_method(-2.) == 4.25
        assert absent.via_method(-2.) == -2.
        assert present.selected(True, -2.) == 4.25
        assert present.selected(False, -2.) == -2.
        assert absent.selected(True, -2.) == -2.
        assert present.guarded(-2.) == 4.25
        assert absent.guarded(-2.) == -2.
        with pytest.raises(ValueError, match='definition-proven domain'):
            absent.query(present, 2.)


def test_package_nested_presence_checks_dependencies_before_members():
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.owners.optional import ordered_presence_conditions
    from taichi_forge_runtime.aot._package_values import capture_is_absent, check_admission, presence_active

    schema = {'z_outer': {}, 'a_inner': {'conditions': {'z_outer': True}}}
    paths = {name: (name,) for name in schema}
    conditions = ordered_presence_conditions(schema, paths, ('a_inner', 'z_outer'))
    predicates = [{'path': paths[name]} for name in conditions]
    owner = SimpleNamespace(z_outer=False)
    assert not presence_active(owner, {'presence_conditions': predicates})
    assert capture_is_absent(owner, {'nullable_booleans': predicates, 'nullable_record': ['child', 'view']})
    owner.z_outer, owner.a_inner = True, False
    contract = {'admission': {
        'input_records': {name: {'path': [name], 'boolean': True, 'required_when': []} for name in schema},
        'dimensions': {'n': {'path': ['child', 'n'], 'expression': None, 'kind': 'extent'}},
        'constraints': {'capacity': {'when': 'values', 'left': ['dim', 'n'], 'right': ['const', 4]}},
        'constraint_records': {'capacity': 'z_outer'},
        'constraint_conditions': {'capacity': conditions},
    }}
    check_admission(owner, contract)  # No child or dimension exists while the inner branch is absent.
    owner.a_inner, owner.child = True, SimpleNamespace(n=5)
    with pytest.raises(ValueError, match='Dimension constraint'):
        check_admission(owner, contract)
    owner.child.n = 4
    check_admission(owner, contract)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, vk_api_version="1.3")
def test_package_nested_query_inputs_share_code_and_guard_absent_parents(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Table:
    def __init__(self, n):
        self.n, self.capacity = n, n + 1
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        scope.sibling = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
        scope.require_le('fits', scope.dim('n'), scope.dim('capacity'), when='values')
    @ti.func
    def sample(self):
        self.values[0] += 1
        return self.values[0]
@ti.data_oriented
class Query:
    def __init__(self):
        self.enabled = False
        self.table = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.owner_reference('table', None, optional=True)
        scope.required = Table(1)
    def bind(self, table: Table = None):
        self.enabled = table is not None
        scope = ti.experimental.ResourceScope(self)
        if self.enabled:
            scope.owner_reference('table', table)
        else:
            scope.owner_reference('table', None, optional=True)
    @ti.func
    def sample(self):
        value = 2.0 + self.required.values[0]
        if ti.static(self.table is not None):
            value += self.table.sample()
        return value
@ti.data_oriented
class Model:
    def __init__(self):
        self.enabled = False
        self.query = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.owner_reference('query', None, optional=True)
        scope.out = scope.field(ti.f32, shape=(), initialization='zero')
    def bind(self, query: Query = None):
        self.enabled = query is not None
        scope = ti.experimental.ResourceScope(self)
        if self.enabled:
            scope.owner_reference('query', query)
        else:
            scope.owner_reference('query', None, optional=True)
    @ti.kernel
    def step(self):
        value = 1.0
        if ti.static(self.query is not None):
            value += self.query.sample()
        self.out[None] = value
    @ti.kernel
    def required(self) -> ti.f32:
        return self.query.table.values[0]
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    references = []
    for outer, inner in ((False, False), (True, False), (True, True)):
        model = package.Model()
        query = package.model.Query() if outer else None
        if inner:
            query.bind(package.model.Table(3))
        model.bind(query)
        values = []
        for _ in range(3):
            model.step()
            values.append(model.out[None])
        references.append(values)
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format=('bc-library' if ti.cfg.arch == ti.cuda else 'bc' if ti.cfg.arch == ti.cpu else None))
    entries = [entry for entry in manifest['entries'].values() if entry['definition'].endswith('Model.step')]
    assert len(entries) == 1
    assert manifest['version'] == 95  # Includes the required() conditional member read.
    assert entries[0]['admission']['constraint_conditions']
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        for index, (outer, inner) in enumerate(((False, False), (True, False), (True, True))):
            model = code.host.Model()
            query = code.host.model.Query() if outer else None
            if inner:
                query.bind(code.host.model.Table(3))
            model.bind(query)
            for expected in references[index]:
                model.step()
                assert model.out[None] == expected
            if outer:
                required = query.required
                query.required = None
                with pytest.raises(ValueError, match='child owner'):
                    model.step()
                query.required = required
            if not inner:
                with pytest.raises(ValueError, match='presence'):
                    model.required()
            else:
                assert model.required() == 3.0
                query.table.capacity = 2
                with pytest.raises(ValueError, match='Dimension constraint'):
                    model.step()
                query.table.capacity = 4
                query.table.sibling.from_numpy(np.array([8, 9, 10], dtype=np.int32))
                query.table.values.fill(10.)
                np.testing.assert_array_equal(query.table.sibling.to_numpy(), [8, 9, 10])
                model.graph().run({})
                assert model.out[None] == 14.0
                table = query.table
                query.bind(None)
                model.step()
                assert model.out[None] == 3.0
                query.bind(table)
                model.step()
                assert model.out[None] == 15.0
            model.bind(None)
            model.step()
            assert model.out[None] == 1.0
    (output / 'package.json').write_text(json.dumps({**manifest, 'version': 94}), encoding='utf8')
    with Runtime(manifest['target']) as runtime, pytest.raises(ValueError, match='version 95'):
        load_package(runtime, output)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_nested_fixed_rank_ports_share_code_and_live_slots(tmp_path, monkeypatch):
    """Distinct borrowed layouts stay local to ports, not parent combinations."""
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Query:
    BIAS = 0.5
    def __init__(self, n: int, rows: int, slotted: bool):
        self.n, self.rows, self.slotted = n, rows, slotted
        scope = ti.experimental.ResourceScope(self)
        scope.static('slotted', choices=(False, True))
        scope.constant('BIAS')
    def bind(self, values, slot):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('live', None if self.slotted else values, external=True,
                     dtype=ti.math.vec3, shape=(scope.dim('n'),), optional=True)
        scope.borrow('slots', values if self.slotted else None, external=True,
                     dtype=ti.math.vec3, shape=(scope.dim('rows'), scope.dim('n')), optional=True)
        scope.borrow('slot', slot, external=True, dtype=ti.i32, shape=(), optional=True)
    @ti.func
    def read(self) -> ti.math.vec3:
        result = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.slotted):
            result = self.slots[self.slot[None], 0]
        else:
            result = self.live[0]
        return result + self.BIAS
@ti.data_oriented
class Model:
    def __init__(self, left: Query = None, right: Query = None):
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.vector_field(3, ti.f32, shape=())
        self.bind(left, right)
    def bind(self, left: Query = None, right: Query = None):
        self.has_left, self.has_right = left is not None, right is not None
        scope = ti.experimental.ResourceScope(self)
        scope.static('has_left', choices=(False, True))
        scope.static('has_right', choices=(False, True))
        if self.has_left:
            scope.owner_reference('left', left)
        else:
            scope.owner_reference('left', None, optional=True)
        if self.has_right:
            scope.owner_reference('right', right)
        else:
            scope.owner_reference('right', None, optional=True)
    @ti.kernel
    def step(self, gain: ti.f32):
        result = ti.Vector([1.0, 1.0, 1.0])
        if ti.static(self.left is not None):
            result += self.left.read()
        if ti.static(self.right is not None):
            result += self.right.read()
        self.out[None] = gain * result
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return builder.compile()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    cases = ((None, None), (False, None), (None, True), (False, True), (True, False))
    references = []
    for modes in cases:
        queries = []
        for index, mode in enumerate(modes):
            if mode is None:
                queries.append(None)
                continue
            n = 3 + index
            shape = (2, n) if mode else (n,)
            values = ti.Vector.field(3, ti.f32, shape)
            values.from_numpy(np.arange(np.prod(shape) * 3, dtype=np.float32).reshape(*shape, 3))
            slot = ti.field(ti.i32, ()) if mode else None
            if slot is not None:
                slot[None] = 1
            query = package.model.Query(n, 2, mode)
            query.bind(values, slot)
            queries.append(query)
        owner = package.Model(*queries)
        owner.step(2)
        references.append(owner.out.to_numpy())
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('Model.step')]
    assert len(entries) == 1
    assert entries[0]['admission']['constants']
    assert all(item.get('presence_conditions') for item in entries[0]['admission']['constants'].values())
    with Runtime('cuda') as runtime, load_package(runtime, output) as code:
        owners = []
        for expected, modes in zip(references, cases):
            queries = []
            for index, mode in enumerate(modes):
                if mode is None:
                    queries.append(None)
                    continue
                n = 3 + index
                shape = (2, n) if mode else (n,)
                values = runtime.ndarray('f32', shape, element_shape=(3,))
                values.from_numpy(np.arange(np.prod(shape) * 3, dtype=np.float32).reshape(*shape, 3))
                slot = runtime.ndarray('i32', ()) if mode else None
                if slot is not None:
                    slot.from_numpy(np.array(1, np.int32))
                query = code.host.model.Query(n, 2, mode)
                query.bind(values, slot)
                assert (query.live is None) is mode
                assert (query.slots is values) is mode
                queries.append(query)
            owner = code.host.Model(*queries)
            owner.step(2)
            np.testing.assert_array_equal(owner.out.to_numpy(), expected)
            owners.append(owner)
        owner = owners[-1]
        other = owners[-2]
        frozen_other = other.out.to_numpy()
        query = owner.left
        original = query.slots
        graph = owner.graph().bind({'gain': 2})
        query.slot.from_numpy(np.array(0, np.int32))
        original.from_numpy(np.full((2, 3, 3), 7, np.float32))
        graph.run()
        np.testing.assert_array_equal(owner.out.to_numpy(), 2 * (1 + 7.5 + np.arange(3) + .5))
        replacement = runtime.ndarray('f32', (2, 3), element_shape=(3,))
        replacement.from_numpy(np.full((2, 3, 3), 11, np.float32))
        query.bind(replacement, query.slot)
        original.from_numpy(np.full((2, 3, 3), 9, np.float32))
        graph.run()  # Explicit prepared calls retain their old resource lease.
        np.testing.assert_array_equal(owner.out.to_numpy(), 2 * (1 + 9.5 + np.arange(3) + .5))
        owner.step(2)
        np.testing.assert_array_equal(owner.out.to_numpy(), 2 * (1 + 11.5 + np.arange(3) + .5))
        np.testing.assert_array_equal(other.out.to_numpy(), frozen_other)
        query.bind(None, query.slot)
        with pytest.raises(ValueError, match='presence'):
            owner.step(2)
        query.bind(replacement, query.slot)
        query.BIAS = 3.0
        with pytest.raises(ValueError, match='constant'):
            owner.step(2)
        query.BIAS = 0.5
        wrong = runtime.ndarray('f32', (3,), element_shape=(3,))
        with pytest.raises(ValueError, match='shape|rank|ndim'):
            query.bind(wrong, query.slot)
        graph.close()
    # The package Host and compiled code also work without the numerical source.
    probe = tmp_path / 'consume_fixed_ports.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime('cuda') as runtime, load_package(runtime, sys.argv[1]) as code:
            absent = code.host.Model()
            absent.step(1)
            np.testing.assert_array_equal(absent.out.to_numpy(), [1, 1, 1])
            values = runtime.ndarray('f32', (3, 7), element_shape=(3,))
            data = np.arange(63, dtype=np.float32).reshape(3, 7, 3)
            values.from_numpy(data)
            slot = runtime.ndarray('i32', ())
            query = code.host.model.Query(7, 3, True)
            query.bind(values, slot)
            owner = code.host.Model(query, None)
            call = owner.graph().bind({'gain': 2})
            for row in (0, 2, 1):
                slot.from_numpy(np.array(row, np.int32))
                call.run()
                np.testing.assert_array_equal(owner.out.to_numpy(), 2 * (1.5 + data[row, 0]))
            call.close()
        print('FIXED_RANK_PORTS_SOURCE_FREE_OK')
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(output),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'FIXED_RANK_PORTS_SOURCE_FREE_OK' in result.stdout


@pytest.mark.parametrize('optional', [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_conditional_external_read_rejects_absent_layout(tmp_path, monkeypatch, optional):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, enabled: bool, values):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            scope.borrow('values', values, external=True, dtype=ti.f32, shape=(3,), optional=OPTIONAL)
    @ti.kernel
    def read(self) -> ti.f32:
        return self.values[0]
'''.replace('OPTIONAL', repr(optional))
    package = _source_package(tmp_path, monkeypatch, source)
    original = ti.field(ti.f32, 3)
    original.fill(7)
    assert package.Model(True, original).read() == 7
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('Model.read')]
    assert len(entries) == 1  # The absent allocation is not exported as a no-op.
    with Runtime('cuda') as runtime, load_package(runtime, output) as code:
        data = runtime.ndarray('f32', (3,))
        data.from_numpy(np.full(3, 7, np.float32))
        assert code.host.Model(True, data).read() == 7
        with pytest.raises(ValueError):
            code.host.Model(False, None).read()
        data.from_numpy(np.full(3, 9, np.float32))
        assert code.host.Model(True, data).read() == 9


@pytest.mark.parametrize('early_return', [False, True])
@pytest.mark.parametrize('unused_layout', [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_nested_query_presence_with_static_outer_layout(tmp_path, monkeypatch, early_return, unused_layout):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Leaf:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.value = scope.field(ti.f32, shape=(), initialization='zero')
    @ti.func
    def read(self):
        return self.value[None]
@ti.data_oriented
class Query:
    def __init__(self, wide: bool, leaf: Leaf = None):
        self.wide = wide
        self.enabled = leaf is not None
        scope = ti.experimental.ResourceScope(self)
        scope.static('wide', choices=(False, True))
        scope.static('enabled', choices=(False, True))
        scope.bias = scope.field(ti.f64 if self.wide else ti.f32, shape=(), initialization='zero')
        if self.enabled:
            scope.owner_reference('leaf', leaf)
        else:
            scope.owner_reference('leaf', None, optional=True)
    @ti.func
    def read(self):
        result = ti.cast(self.bias[None], ti.f32)
        if ti.static(self.enabled):
            result += self.leaf.read()
        return result
@ti.data_oriented
class Model:
    def __init__(self, query: Query = None):
        self.enabled = query is not None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            scope.owner_reference('query', query)
        else:
            scope.owner_reference('query', None, optional=True)
    @ti.kernel
    def read(self) -> ti.f32:
        result = 1.0
        if ti.static(self.enabled):
            result += self.query.read()
        return result
'''
    if early_return:
        source = source.replace('result += self.leaf.read()', 'return result + self.leaf.read()')
    if unused_layout:
        source = source.replace('scope.bias = scope.field(ti.f64 if self.wide else ti.f32,',
                                'scope.value = scope.field(ti.f64 if self.wide else ti.f32,')
        # Leaf.value is read, but Query.value is producer-only. A leaf-name
        # readset must not make the latter's dtype pin the query's presence.
        source = source.replace('        if self.enabled:\n',
                                "        scope.bias = scope.field(ti.f32, shape=(), initialization='zero')\n        if self.enabled:\n", 1)
    package = _source_package(tmp_path, monkeypatch, source)
    references = []
    for wide, present in ((False, False), (False, True), (True, False), (True, True)):
        leaf = package.model.Leaf() if present else None
        if leaf is not None:
            leaf.value[None] = 5
        query = package.model.Query(wide, leaf)
        query.bias[None] = 2
        references.append(package.Model(query).read())
    assert package.Model().read() == 1
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('Model.read')]
    # Absent parent + two genuinely distinct scalar ABIs. Leaf presence does
    # not multiply either ABI, and absent parents must not read a child flag.
    assert len(entries) == ((3 if early_return else 1) if unused_layout else (5 if early_return else 3))
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        assert code.host.Model().read() == 1
        for expected, (wide, present) in zip(references, ((False, False), (False, True), (True, False), (True, True))):
            leaf = code.host.model.Leaf() if present else None
            if leaf is not None:
                leaf.value.from_numpy(np.array(5, np.float32))
            query = code.host.model.Query(wide, leaf)
            query.bias.from_numpy(np.array(2, np.float64 if wide and not unused_layout else np.float32))
            model = code.host.Model(query)
            assert model.read() == expected
            if leaf is not None:
                leaf.value.from_numpy(np.array(7, np.float32))
                assert model.read() == expected + 2


@pytest.mark.parametrize('implicit_absence', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_owned_numeric_records_share_code(tmp_path, monkeypatch, implicit_absence):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class State:
    def __init__(self, n: int, scale: float):
        self.n, self.scale = n, scale
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.value('scale', ti.f32)
        self.offset = ti.Vector([1.0, 2.0])
        scope.value('offset', ti.types.vector(2, ti.f32))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        self._tree = fields.finalize()
    @ti.func
    def sample(self, index) -> ti.f32:
        self.values[index % self.n] += self.scale
        return self.values[index % self.n] + self.offset[0]
@ti.data_oriented
class Model:
    def __init__(self, n: int, first: bool, second: bool):
        self.n, self.first, self.second = n, first, second
        scope = ti.experimental.ResourceScope(self)
        scope.static('first', choices=(False, True))
        scope.static('second', choices=(False, True))
        scope.out = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        if self.first:
            scope.primary = State(n + 1, 3.0)
        else:
            scope.record('primary', None, optional=True)
        if self.second:
            scope.secondary = State(n + 2, 7.0)
        else:
            scope.record('secondary', None, optional=True)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            value = 2.0
            if ti.static(self.first):
                value += self.primary.sample(i)
            if ti.static(self.secondary is not None):
                value += self.secondary.sample(i)
            self.out[i] = value
    @ti.kernel
    def required(self) -> ti.f32:
        return self.primary.scale
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
'''
    if implicit_absence:
        source = source.replace("        else:\n            scope.record('primary', None, optional=True)\n", '')
    package = _source_package(tmp_path, monkeypatch, source)
    configurations = ((3, False, False), (5, True, False), (7, False, True), (4, True, True))
    baseline = []
    for configuration in configurations:
        normal = package.Model(*configuration)
        normal.step()
        baseline.append(normal.out.to_numpy())
    output = tmp_path / 'sdk'
    artifact_format = 'bc-library' if ti.cfg.arch == ti.cuda else 'bc'
    manifest = ti.aot.export_package(package, output, artifact_format=artifact_format)
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('Model.step')]
    assert len(entries) == 1
    assert manifest['version'] == 93
    # This typed helper is compiled generically before AOT finalization. The
    # final artifact may inline it; its writes and nullable inputs still need
    # the same source-free, prepared and Graph consumer checks below.
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        instances = []
        for index, (n, first, second) in enumerate(configurations):
            normal, loaded = package.Model(n, first, second), code.host.Model(n, first, second)
            instances.append(loaded)
            for step in range(3):
                normal.step()
                loaded.step()
                np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
                if step == 0:
                    np.testing.assert_array_equal(loaded.out.to_numpy(), baseline[index])
            if artifact_format == 'bc-library':
                ready = next(iter(loaded._forge_package_calls.values()))
                assert ready.prepared is not None and ready.specialize
            graph = loaded.graph()
            graph.run({})
            normal.step()
            np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
            assert (getattr(loaded, 'primary', None) is not None) is first
            assert (loaded.secondary is not None) is second
            if not first:
                with pytest.raises(ValueError, match='presence'):
                    loaded.required()
            else:
                assert loaded.required() == normal.required() == 3.0
                expected = loaded.out.to_numpy() + 8.0 + 3.0 + (7.0 if second else 0.0)
                loaded.primary.offset = np.array([9.0, 2.0], dtype=np.float32)
                loaded.step()
                np.testing.assert_array_equal(loaded.out.to_numpy(), expected)
        bad = instances[-1]
        saved = bad.primary
        bad.primary = instances[0]
        try:
            with pytest.raises(ValueError, match='child owner'):
                bad.step()
        finally:
            bad.primary = saved
        del bad.primary
        try:
            with pytest.raises(AttributeError, match='primary'):
                bad.required()
        finally:
            bad.primary = saved
    probe = tmp_path / 'consume_owned.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            for first, second in ((False, False), (True, False), (False, True), (True, True)):
                model = code.host.Model(6, first, second)
                model.step()
                model.graph().run({})
                expected = 2 + (7 if first else 0) + (15 if second else 0)
                assert (model.out.to_numpy() == expected).all()
        print('OWNED_RECORD_SOURCE_FREE_OK')
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(output),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'OWNED_RECORD_SOURCE_FREE_OK' in result.stdout
    (output / 'package.json').write_text(json.dumps({**manifest, 'version': 92}), encoding='utf8')
    with Runtime(manifest['target']) as runtime, pytest.raises(ValueError, match='version 93'):
        load_package(runtime, output)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_optional_owner_boolean_operands_keep_short_circuit_admission(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.data_oriented
class Leaf:
    def __init__(self, built: bool):
        self._built = built
        scope = ti.experimental.ResourceScope(self)
        scope.static('_built', choices=(False, True))
        scope.values = scope.field(ti.f32, shape=1, initialization='zero')
@ti.data_oriented
class Model:
    def __init__(self):
        self._has_leaf = False
        scope = ti.experimental.ResourceScope(self)
        scope.static('_has_leaf', choices=(False, True))
        scope.owner_reference('leaf', None, optional=True)
    def bind(self, leaf: Leaf = None):
        self._has_leaf = leaf is not None
        scope = ti.experimental.ResourceScope(self)
        if self._has_leaf:
            scope.owner_reference('leaf', leaf)
        else:
            scope.owner_reference('leaf', None, optional=True)
    @ti.kernel
    def and_query(self) -> ti.f32:
        result = 2.0
        if ti.static(self.leaf is not None and self.leaf._built):
            result += self.leaf.values[0]
        return result
    @ti.kernel
    def or_query(self) -> ti.f32:
        result = 2.0
        if ti.static(self.leaf is None or not self.leaf._built):
            result = -1.0
        else:
            result += self.leaf.values[0]
        return result
    @ti.kernel
    def required(self) -> ti.f32:
        return self.leaf.values[0]
''')
    references = []
    for built in (None, False, True):
        normal = package.Model()
        if built is not None:
            leaf = package.model.Leaf(built)
            leaf.values.from_numpy(np.array([5], np.float32))
            normal.bind(leaf)
        references.append((normal.and_query(), normal.or_query()))
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    for method in ('and_query', 'or_query', 'required'):
        assert sum(item['definition'].endswith('.Model.' + method) for item in manifest['entries'].values()) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        for built, expected in zip((None, False, True), references):
            model = code.host.Model()
            if built is not None:
                leaf = code.host.model.Leaf(built)
                leaf.values.from_numpy(np.array([5], np.float32))
                model.bind(leaf)
            assert (model.and_query(), model.or_query()) == expected
            if built is None:
                with pytest.raises(ValueError, match='presence'):
                    model.required()
            else:
                assert model.required() == 5
                model.bind(None)
                assert (model.and_query(), model.or_query()) == references[0]
                with pytest.raises(ValueError, match='presence'):
                    model.required()
                model.bind(leaf)
                assert (model.and_query(), model.or_query()) == expected


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_optional_owner_late_field_uses_reachable_read_admission(tmp_path, monkeypatch):
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model='''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Leaf:
    def __init__(self):
        self.enabled = False
        self.extra = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.base = scope.field(ti.f32, shape=(), initialization='zero')
    def prepare(self):
        self._allocate()
        self.extra[None] = 5.0
        self.enabled = True
    def _allocate(self):
        with resource_group(self, 'extra') as fields:
            fields.extra = fields.field(ti.f32, shape=())
@ti.data_oriented
class Model:
    def __init__(self):
        self._has_leaf = False
        scope = ti.experimental.ResourceScope(self)
        scope.static('_has_leaf', choices=(False, True))
        scope.owner_reference('leaf', None, optional=True)
    def bind(self, leaf: Leaf = None):
        self._has_leaf = leaf is not None
        scope = ti.experimental.ResourceScope(self)
        if self._has_leaf:
            scope.owner_reference('leaf', leaf)
        else:
            scope.owner_reference('leaf', None, optional=True)
    @ti.kernel
    def query(self) -> ti.f32:
        result = 2.0
        if ti.static(self.leaf is not None):
            result += self.leaf.base[None]
            if ti.static(self.leaf.enabled):
                result += self.leaf.extra[None]
        return result
''')
    references = []
    for state in ('absent', 'disabled', 'enabled'):
        normal = package.Model()
        if state != 'absent':
            leaf = package.model.Leaf()
            leaf.base[None] = 3
            if state == 'enabled':
                leaf.prepare()
            normal.bind(leaf)
        references.append(normal.query())
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    assert sum(item['definition'].endswith('.Model.query') for item in manifest['entries'].values()) == 1
    assert manifest['version'] == 95
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        model = code.host.Model()
        assert model.query() == references[0]
        leaf = code.host.model.Leaf()
        leaf.base[None] = 3
        model.bind(leaf)
        assert leaf.extra is None and model.query() == references[1]
        leaf.enabled = True
        with pytest.raises(ValueError, match='required'):
            model.query()
        leaf.prepare()
        assert model.query() == references[2]
        owned = leaf.extra
        leaf.extra = runtime.ndarray('f32', ())
        with pytest.raises(ValueError, match='owned Field'):
            model.query()
        leaf.extra = owned
        leaf.extra[None] = 7
        assert model.query() == references[2] + 2
        leaf.enabled = False
        assert model.query() == references[1]
        model.bind(None)
        assert model.query() == references[0]
    manifest['version'] = 94
    (output / 'package.json').write_text(json.dumps(manifest), encoding='utf8')
    with Runtime(manifest['target']) as runtime:
        with pytest.raises(ValueError, match='member read admission'):
            load_package(runtime, output)


@pytest.mark.parametrize("real_helper", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_package_optional_query_helper_preserves_affine_group_dependencies(tmp_path, monkeypatch, real_helper):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Leaf:
    def __init__(self, n: int):
        self.n = n
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        cells = scope.dense(ti.i, scope.dim('n'))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), placement=cells)
        scope.padding = scope.vector_field(3, ti.i32, shape=scope.dim('n'), placement=cells)
        self.tree = fields.finalize()
    @HELPER
    def sample(self, i: ti.i32) -> ti.f32:
        return self.values[i] * 2.0 + 1.0
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n, self._has_child = n, False
        scope = ti.experimental.ResourceScope(self)
        scope.static('_has_child', choices=(False, True))
        scope.owner_reference('child', None, optional=True)
        scope.out = scope.field(ti.f32, shape=scope.dim('n'))
    def bind(self, child: Leaf = None):
        self._has_child = child is not None
        scope = ti.experimental.ResourceScope(self)
        if self._has_child:
            scope.owner_reference('child', child)
        else:
            scope.owner_reference('child', None, optional=True)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            value = -1.0
            if ti.static(self.child is not None):
                value = self.child.sample(i)
            self.out[i] = value
'''
    vulkan = ti.lang.impl.current_cfg().arch == ti.vulkan
    source = source.replace('@HELPER', '@ti.real_func' if real_helper else '@ti.func')
    package = _source_package(tmp_path, monkeypatch, source)
    inputs = [np.arange(7, dtype=np.float32) + offset for offset in (3, -5)]
    references = []
    for values in inputs:
        model, leaf = package.Model(7), package.model.Leaf(7)
        leaf.values.from_numpy(values)
        model.bind(leaf)
        model.step()
        references.append(model.out.to_numpy())
    output = tmp_path / 'sdk'
    options = {} if vulkan else {'artifact_format': 'bc-library'}
    manifest = ti.aot.export_package(package, output, **options)
    entries = [entry for entry in manifest['entries'].values() if entry['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    entry = entries[0]
    capture_index = next(index for index, capture in enumerate(entry['captures'])
                         if capture.get('path') == ['child', 'values'])
    with zipfile.ZipFile(output / 'code.tcm') as archive:
        if vulkan:
            kernels = json.loads(archive.read('metadata.json'))['kernels']
            affine = {kernel['name']: kernel['runtime_affine_arrays'] for kernel in kernels}
        else:
            metadata = json.loads(archive.read('aot_metadata.json'))
            affine = {item['key']: item['value'] for item in metadata['kernel_runtime_affine_arrays']}
            assert any(name.startswith('code_units/') for name in archive.namelist())
    assert [capture_index] in affine[entry['symbol']]
    # The consumer receives projected Host classes; the private helper body is absent.
    assert 'def sample(' not in (output / 'host' / 'model.py').read_text(encoding='utf8')
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        absent = code.host.Model(7)
        absent.step()
        np.testing.assert_array_equal(absent.out.to_numpy(), -1)
        peers = []
        for values, expected in zip(inputs, references):
            model, leaf = code.host.Model(7), code.host.model.Leaf(7)
            leaf.values.from_numpy(values)
            leaf.padding.from_numpy(np.full((7, 3), 91, np.int32))
            model.bind(leaf)
            model.step()
            np.testing.assert_array_equal(model.out.to_numpy(), expected)
            call = next(iter(model._forge_package_calls.values()))
            assert call.specialize and call.prepared is not None
            peers.append((model, leaf, call.prepared))
        model, leaf, prepared = peers[0]
        leaf.values.from_numpy(inputs[0] + 4)
        model.step()
        np.testing.assert_array_equal(model.out.to_numpy(), references[0] + 8)
        np.testing.assert_array_equal(leaf.padding.to_numpy(), 91)
        np.testing.assert_array_equal(peers[1][0].out.to_numpy(), references[1])
        assert next(iter(model._forge_package_calls.values())).prepared is prepared
        model.bind(None)
        model.step()
        np.testing.assert_array_equal(model.out.to_numpy(), -1)
