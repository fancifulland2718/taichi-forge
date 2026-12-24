"""Optional workspaces, reference cycles and boolean preparation."""

import json
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import _resource_context_fixture


@pytest.mark.parametrize("mixed", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_nested_boolean_workspaces_share_code(tmp_path, monkeypatch, mixed):
    from itertools import product

    source = '''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int, motion: bool, rigid: bool, response: bool):
        self.n, self.motion, self.rigid, self.response = n, motion, rigid, response
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        for name in ('motion', 'rigid', 'response'):
            scope.static(name, choices=(False, True))
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.out = fields.field(ti.i32, shape=fields.dim('n'))
        if self.motion:
            with resource_group(self, 'motion', initialization='zero') as fields:
                fields.translation = fields.field(ti.i32, shape=fields.dim('n'))
            if self.rigid:
                with resource_group(self, 'rigid', initialization='zero') as fields:
                    fields.rotation = fields.field(ti.i32, shape=fields.dim('n'))
                if self.response:
                    with resource_group(self, 'response', initialization='zero') as fields:
                        fields.inertia = fields.field(ti.i32, shape=fields.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] += 1
            if ti.static(self.motion):
                self.translation[i] = i + 10
                self.out[i] += self.translation[i]
                if ti.static(self.rigid and not False):
                    self.rotation[i] = i + 20
                    self.out[i] += self.rotation[i]
                    if ti.static(self.response and (not False or self.rigid)):
                        self.inertia[i] = i + 30
                        self.out[i] += self.inertia[i]
    @ti.kernel
    def required(self) -> ti.i32:
        value = 0
        if ti.static(self.motion):
            value = self.inertia[0]
        return value
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
'''
    if mixed:
        source = source.replace(
            "                if self.response:\n                    with resource_group(self, 'response', initialization='zero') as fields:\n",
            "                with resource_group(self, 'response', initialization='zero') as fields:\n                    fields.common = fields.field(ti.i32, shape=fields.dim('n'))\n                    if self.response:\n",
            1,
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    original = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    owner = manifest["owners"]["definition_fixture.model.Model"]
    assert all(bool(owner[name].get("dynamic_storage_condition")) is not mixed
               for name in ("motion", "rigid", "response"))
    if not mixed:
        assert not manifest["entry_families"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        instances = []
        for index, (motion, rigid, response) in enumerate(product((False, True), repeat=3)):
            n = index + 3
            normal = original.Model(n, motion, rigid, response)
            normal.step()
            loaded = code.host.model.Model(n, motion, rigid, response)
            instances.append((loaded, normal.out.to_numpy()))
            loaded.step()
            np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
            assert hasattr(loaded, "translation") == motion
            assert hasattr(loaded, "rotation") == (motion and rigid)
            assert hasattr(loaded, "inertia") == (motion and rigid and response)
            assert len(loaded._forge_package_field_groups) == (
                1 + int(motion) + int(motion and rigid) + int(motion and rigid and (mixed or response)))
            if motion and not (rigid and response):
                with pytest.raises(ValueError, match="presence|variant|configuration|selection"):
                    loaded.required()
            else:
                assert loaded.required() == (30 if motion else 0)
            with loaded.graph().bind({}) as call:
                call.run()
        for loaded, expected in instances:
            np.testing.assert_array_equal(loaded.out.to_numpy(), 2 * expected)
        if not mixed:
            full = instances[-1][0]
            previous = full.inertia
            full.inertia = code.host.model.Model(full.n, True, True, True).inertia
            with pytest.raises(ValueError, match="owned Field"):
                full.step()
            full.inertia = previous
    if not mixed:
        path = tmp_path / "sdk/package.json"
        path.write_text(json.dumps({**manifest, "version": 78}), encoding="utf8")
        with Runtime(manifest["target"]) as runtime, pytest.raises(ValueError, match="definition package version"):
            load_package(runtime, tmp_path / "sdk")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_nested_reference_preserves_borrowed_layout_choice(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Terminal:
    def __init__(self, single):
        self.single = single
        scope = ti.experimental.ResourceScope(self)
        scope.static('single', choices=(False, True))
        scope.value_out = scope.field(ti.i32 if self.single else ti.i64, shape=1, initialization='zero')
@ti.data_oriented
class Storage:
    def __init__(self, single):
        scope = ti.experimental.ResourceScope(self)
        scope.terminal = Terminal(single)
@ti.data_oriented
class Solver:
    def __init__(self, storage: Storage):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('storage', storage)
        scope.owner_reference('terminal', self.storage.terminal)
    @ti.kernel
    def run(self):
        self.terminal.value_out[0] += 7
@ti.data_oriented
class Model:
    def __init__(self, single):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = Storage(single)
        scope.owner_reference('terminal', self.storage.terminal)
        scope.solver = Solver(self.storage)
    @ti.kernel
    def run(self):
        self.terminal.value_out[0] += self.storage.terminal.value_out[0]
"""
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, output, arch=[ti.cpu], artifact_format="unified-bc-library")
    # Both a sliced input (Solver) and its visible owner (Model) have a single layout axis.
    assert sorted(len(f["variants"]) for f in manifest["base"]["entry_families"].values()) == [2, 2]
    ti.reset()
    with Runtime("cpu") as runtime, load_package(runtime, output) as code:
        for single, dtype in ((False, np.int64), (True, np.int32)):
            obj = code.host.Model(single)
            obj.solver.run()
            obj.run()
            values = obj.storage.terminal.value_out.to_numpy()
            assert values.dtype == dtype
            np.testing.assert_array_equal(values, [14])


@pytest.mark.parametrize("shaped", [False, True])
@pytest.mark.parametrize("alternative", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_child_back_reference_shares_static_selection(tmp_path, monkeypatch, alternative, shaped):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Child:
    def __init__(self, parent):
        self.parent = parent
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('parent', parent)
    @ti.func
    def value(self):
        result = 2
        if ti.static(self.parent.enabled):
            result = 20
        return result
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        n = scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=n, initialization='zero')
        scope.child = Child(self)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] += self.child.value()
            if ti.static(self.enabled):
                self.out[i] += 10
            else:
                self.out[i] += 1
'''
    if shaped:
        source = source.replace("shape=n, initialization='zero'", "shape=n if self.enabled else n * 2, initialization='zero'")
    if alternative:
        source = source.replace('@ti.data_oriented\nclass Model:', '''@ti.data_oriented
class Alternate(Child):
    pass
@ti.data_oriented
class Model:''')
        source = source.replace('        scope.child = Child(self)', '''        if self.enabled:
            scope.child = Alternate(self)
        else:
            scope.child = Child(self)''')
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    entries = [entry for entry in manifest['entries'].values()
               if 'definition_fixture.model.Model.step' in entry['definitions']]
    if shaped or alternative:
        assert len(entries) == 2  # One axis chooses a layout or a child implementation.
    else:
        assert len(entries) == 1
        paths = {tuple(c.get("path", (c["name"],))) for c in entries[0]["captures"] if "prepare_static" in c}
        assert paths == {("enabled",), ("child", "parent", "enabled")}
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        first = code.host.Model(7, False)
        second = code.host.Model(19, True)
        for loaded, n, enabled in ((first, 7, False), (second, 19, True)):
            normal = package.Model(n, enabled)
            normal.step()
            loaded.step()
            np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
        first.child.parent = code.host.Model(11, False)
        with pytest.raises(ValueError, match='Owner reference'):
            first.step()
        np.testing.assert_array_equal(second.out.to_numpy(), np.full(19, 30))


@pytest.mark.parametrize("form", ["direct", "alias", "invalid_bool"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_static_optional_field_alias_keeps_presence(tmp_path, monkeypatch, form):
    source = '''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.out = fields.field(ti.f32, shape=fields.dim('n'))
        if self.enabled:
            with resource_group(self, 'optional', initialization='zero') as fields:
                fields.current_a = fields.vector_field(3, ti.f32, shape=fields.dim('n'))
                fields.current_b = fields.vector_field(3, ti.f32, shape=fields.dim('n'))
                fields.previous_a = fields.vector_field(3, ti.f32, shape=fields.dim('n'))
                fields.previous_b = fields.vector_field(3, ti.f32, shape=fields.dim('n'))
    @ti.kernel
    def fill(self):
        if ti.static(self.enabled):
            for i in range(self.n):
                self.previous_a[i] = ti.Vector([i, 2*i, 3*i])
                self.previous_b[i] = ti.Vector([4*i, 5*i, 6*i])
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = 7
            if ti.static(self.enabled):
                for name in ti.static(('a', 'b')):
                    ti.static(getattr(self, 'current_' + name))[i] = ti.static(getattr(self, 'previous_' + name))[i] + 1
                    self.out[i] += ti.static(getattr(self, 'current_' + name))[i].sum()
    @ti.kernel
    def required(self) -> ti.f32:
        return ti.static(getattr(self, 'current_a'))[0].sum()
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
'''
    if form == 'alias':
        source = source.replace(
            "                    ti.static(getattr(self, 'current_' + name))[i] = ti.static(getattr(self, 'previous_' + name))[i] + 1",
            "                    current = ti.static(getattr(self, 'current_' + name))\n"
            "                    previous = ti.static(getattr(self, 'previous_' + name))\n"
            "                    current[i] = previous[i] + 1",
        )
    elif form == 'invalid_bool':
        source = source.replace('if ti.static(self.enabled):', "if ti.static(getattr(self, 'previous_a')):")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    if form == 'invalid_bool':
        with pytest.raises(ti.aot.PackageExportError, match='explicit comparison with None'):
            ti.aot.export_package(package, tmp_path / 'sdk')
        return
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert not manifest['entry_families']
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n, enabled in ((5, True), (11, False)):
            normal = package.model.Model(n, enabled)
            loaded = code.host.model.Model(n, enabled)
            for model in (normal, loaded):
                model.fill()
                model.step()
            expected = 21 * np.arange(n) + 13 if enabled else np.full(n, 7)
            np.testing.assert_array_equal(normal.out.to_numpy(), expected)
            np.testing.assert_array_equal(loaded.out.to_numpy(), expected)
            with loaded.graph().bind({}) as call:
                call.run()
            np.testing.assert_array_equal(loaded.out.to_numpy(), expected)
            if enabled:
                assert loaded.required() == 3
            else:
                assert not hasattr(loaded, 'current_a')
                with pytest.raises(ValueError, match='presence'):
                    loaded.required()


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("membership", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_integer_guard_preserves_optional_workspace(tmp_path, monkeypatch, prepared, membership):
    source = '''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, mode: int):
        self.n, self.enabled, self.mode = n, enabled, mode
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.value('mode', ti.i32, affects_plan=True)
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.out = fields.field(ti.i32, shape=fields.dim('n'))
        if self.enabled:
            with resource_group(self, 'optional', initialization='zero') as fields:
                fields.scratch = fields.field(ti.i32, shape=fields.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] += 1
            if ti.static(self.enabled and self.mode == 2):
                self.scratch[i] = i + 10
                self.out[i] += self.scratch[i]
    @ti.kernel
    def conditional_requirement(self) -> ti.i32:
        value = 0
        if ti.static(self.mode == 2):
            value = self.scratch[0]
        return value
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
'''
    if membership:
        source = source.replace('self.mode == 2', 'self.mode in (-1, 2)')
        source = source.replace('if ti.static(self.mode in (-1, 2)):', 'if ti.static(self.mode not in (0, 7)):')
        source = source.replace('self.out[i] += 1', '''if ti.static(self.mode not in ()):
                self.out[i] += 1
            if ti.static(self.mode in ()):
                self.out[i] += 1000''')
    if not prepared:
        source = source.replace("scope.value('mode', ti.i32, affects_plan=True)", "scope.value('mode', ti.i32)")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    if not prepared:
        with pytest.raises(ti.aot.PackageExportError, match='runtime capture|dynamic'):
            ti.aot.export_package(package, tmp_path / 'sdk')
        return
    original = sys.modules['definition_fixture.model']
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 80 and not manifest['entry_families']
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for enabled in (False, True):
            for mode in (-1, 0, 2, 7):
                normal = original.Model(7, enabled, mode)
                normal.step()
                loaded = code.host.model.Model(7, enabled, mode)
                loaded.step()
                expected = normal.out.to_numpy()
                np.testing.assert_array_equal(loaded.out.to_numpy(), expected)
                assert hasattr(loaded, 'scratch') == enabled
                selected = mode in (-1, 2) if membership else mode == 2
                if selected and not enabled:
                    with pytest.raises(ValueError, match='presence'):
                        loaded.conditional_requirement()
                else:
                    assert loaded.conditional_requirement() == (10 if selected else 0)
                with loaded.graph().bind({}) as bound:
                    loaded.mode = 2 if mode != 2 else 0
                    bound.run()
                np.testing.assert_array_equal(loaded.out.to_numpy(), 2 * expected)
    (tmp_path / 'sdk/package.json').write_text(json.dumps({**manifest, 'version': 79}), encoding='utf8')
    with Runtime(manifest['target']) as runtime, pytest.raises(ValueError, match='format 80'):
        load_package(runtime, tmp_path / 'sdk')


@pytest.mark.parametrize("layout", ["AOS", "SOA"])
@pytest.mark.parametrize("rank", [1, 2])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_struct_group_uses_member_presence(tmp_path, monkeypatch, layout, rank):
    source = '''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Observations:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            with resource_group(self, 'optional', initialization='zero') as fields:
                fields.samples = fields.struct_field(dict(value=ti.i32, vector=ti.types.vector(3, ti.i32)),
                    shape=fields.dim('n'), layout=ti.Layout.LAYOUT)
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.observations = Observations(n, enabled)
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.out = fields.field(ti.i32, shape=fields.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] += 1
            if ti.static(self.observations.enabled):
                self.observations.samples.value[i] += i + 5
                self.observations.samples.vector[i] = ti.Vector([i, 2, 3])
                self.out[i] += self.observations.samples.value[i] + self.observations.samples.vector[i][1]
    @ti.kernel
    def required(self) -> ti.i32:
        return self.observations.samples.value[0]
    @ti.kernel
    def element_type(self) -> ti.i32:
        field = ti.static(getattr(self.observations.samples, 'vector'))
        result = 0
        if ti.static(isinstance(field, ti.MatrixField) and field.dtype == ti.i32):
            result += ti.static(field.n + field.m + field.ndim)
        return result
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
'''.replace('ti.Layout.LAYOUT', 'ti.Layout.' + layout)
    if rank == 2:
        source = source.replace("shape=fields.dim('n'), layout=", "shape=(2, fields.dim('n')), layout=")
        source = source.replace('samples.value[i]', 'samples.value[1, i]')
        source = source.replace('samples.vector[i]', 'samples.vector[1, i]')
        source = source.replace('samples.value[0]', 'samples.value[1, 0]')
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    normal = package.Model(7, True)
    normal.step()
    options = dict(artifact_format='bc-library') if ti.lang.impl.current_cfg().arch == ti.cuda else {}
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', **options)
    assert not manifest['entry_families']
    assert manifest['owners']['definition_fixture.model.Observations']['enabled']['dynamic_storage_condition']
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(7, True), code.host.Model(19, False)
        assert not hasattr(b.observations, 'samples')
        assert not b.observations._forge_package_field_groups
        a.step()
        b.step()
        np.testing.assert_array_equal(a.out.to_numpy(), normal.out.to_numpy())
        np.testing.assert_array_equal(a.observations.samples.vector.to_numpy(), normal.observations.samples.vector.to_numpy())
        np.testing.assert_array_equal(b.out.to_numpy(), 1)
        assert a.required() == 5
        assert a.element_type() == b.element_type() == normal.element_type() == 5
        with pytest.raises(ValueError, match='presence'):
            b.required()
        with a.graph().bind({}) as call:
            a.observations.enabled = False
            call.run()
        a.observations.enabled = True
        normal.step()
        np.testing.assert_array_equal(a.out.to_numpy(), normal.out.to_numpy())
        original = a.observations.samples.value
        a.observations.samples.field_dict['value'] = code.host.Model(7, True).observations.samples.value
        with pytest.raises(ValueError, match='owned Field'):
            a.required()
        a.observations.samples.field_dict['value'] = original
        np.testing.assert_array_equal(b.out.to_numpy(), 1)


@pytest.mark.parametrize(
    "mixed",
    [
        False,
        True,
        "conditional_extent",
        "early_return",
        "early_return_free_domain",
        "early_return_free_allocator",
        "field_loop",
        "grouped_field_loop",
    ],
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_boolean_workspace_reuses_code_without_allocating_absent_groups(
    tmp_path, monkeypatch, mixed
):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        s = ti.experimental.ResourceScope(self)
        s.dim('n')
        s.static('enabled', choices=(False, True))
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.out = fields.field(ti.i32, shape=fields.dim('n'))
        if self.enabled:
            with resource_group(self, 'optional', initialization='zero') as fields:
                fields.workspace = fields.field(ti.i32, shape=fields.dim('n'))
    @ti.real_func
    def store(self, i: ti.i32):
        self.workspace[i] = i + 5
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] += 1
            if ti.static(self.enabled):
                self.store(i)
                self.out[i] += self.workspace[i]
    @ti.kernel
    def required(self) -> ti.i32:
        return self.workspace[0]
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
"""
    if mixed in ("field_loop", "grouped_field_loop"):
        iterator = "ti.grouped(self.workspace)" if mixed == "grouped_field_loop" else "self.workspace"
        index = "j[0]" if mixed == "grouped_field_loop" else "j"
        source = source.replace(
            "    @ti.kernel\n    def step(self):\n        for i in range(self.n):\n"
            "            self.out[i] += 1\n            if ti.static(self.enabled):\n"
            "                self.store(i)\n                self.out[i] += self.workspace[i]",
            "    @ti.func\n    def optional_step(self):\n"
            "        if ti.static(self.enabled):\n"
            f"            for j in {iterator}:\n"
            f"                self.store({index})\n"
            f"                self.out[{index}] += self.workspace[{index}]\n"
            "    @ti.kernel\n    def step(self):\n"
            "        for i in range(self.n):\n            self.out[i] += 1\n"
            "        self.optional_step()",
        )
        mixed = False
    returns_early = mixed in (
        "early_return", "early_return_free_domain", "early_return_free_allocator"
    )
    if returns_early:
        free_allocator = mixed == "early_return_free_allocator"
        source = source.replace(
            "@ti.data_oriented\nclass Model:",
            "class Prepared:\n"
            "    def prepare(self, unused):\n"
            "        def status():\n"
            "            return 'prepared'\n"
            "        if not self.enabled:\n"
            "            return\n"
            "        with resource_group(self, 'optional', initialization='zero') as fields:\n"
            "            fields.workspace = fields.field(ti.i32, shape=fields.dim('n'))\n"
            "        return status()\n"
            "@ti.data_oriented\nclass Model(Prepared):",
        )
        source = source.replace(
            "        if self.enabled:\n            with resource_group(self, 'optional', initialization='zero') as fields:\n                fields.workspace = fields.field(ti.i32, shape=fields.dim('n'))",
            "        self.prepare_status = self.prepare(None)",
        )
        if mixed == "early_return_free_domain":
            source = source.replace("        s.static('enabled', choices=(False, True))", "        configure(self)")
            source += (
                "\ndef configure(owner):\n"
                "    scope = ti.experimental.ResourceScope(owner)\n"
                "    scope.static('enabled', choices=(False, True))\n"
            )
        if free_allocator:
            source = source.replace("class Model(Prepared):", "class Model:")
            source = source.replace("self.prepare(None)", "allocate_optional(self)")
            source += (
                "\ndef allocate_optional(owner):\n"
                "    if not owner.enabled:\n"
                "        return\n"
                "    with resource_group(owner, 'optional', initialization='zero') as fields:\n"
                "        fields.workspace = fields.field(ti.i32, shape=fields.dim('n'))\n"
                "    return 'prepared'\n"
            )
        mixed = False
    if mixed is True:
        source = source.replace(
            "        if self.enabled:\n            with resource_group(self, 'optional', initialization='zero') as fields:\n",
            "        with resource_group(self, 'optional', initialization='zero') as fields:\n            fields.common = fields.field(ti.i32, shape=fields.dim('n'))\n            if self.enabled:\n",
        )
    elif mixed == "conditional_extent":
        source = source.replace(
            "        if self.enabled:\n",
            "        if self.enabled:\n            self.optional_n = n + 2\n",
        )
        source = source.replace(
            "fields.workspace = fields.field(ti.i32, shape=fields.dim('n'))",
            "fields.workspace = fields.field(ti.i32, shape=fields.derived_dim('optional_n', fields.dim('n') + 2))",
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    original = sys.modules["definition_fixture.model"]
    reference = original.Model(7, True)
    reference.step()
    expected = reference.out.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    owner = manifest["owners"]["definition_fixture.model.Model"]
    assert bool(owner["enabled"].get("dynamic_storage_condition")) is not bool(mixed)
    if not mixed:
        assert manifest["version"] == 78 and not manifest["entry_families"]
        entries = [
            entry
            for entry in manifest["entries"].values()
            if any(
                name.startswith("definition_fixture.model.Model.")
                for name in entry["definitions"]
            )
        ]
        assert {tuple(entry["definitions"]) for entry in entries} == {
            ("definition_fixture.model.Model." + method,)
            for method in ("step", "required")
        }
    with (
        Runtime(manifest["target"]) as runtime,
        load_package(runtime, tmp_path / "sdk") as code,
    ):
        a, b = code.host.model.Model(7, True), code.host.model.Model(19, False)
        if returns_early:
            assert a.prepare_status == 'prepared' and b.prepare_status is None
        assert not hasattr(b, "workspace")
        assert len(b._forge_package_field_groups) == (2 if mixed is True else 1)
        a.step()
        b.step()
        np.testing.assert_array_equal(a.out.to_numpy(), expected)
        np.testing.assert_array_equal(b.out.to_numpy(), 1)
        assert a.required() == 5
        with pytest.raises(
            ValueError, match="presence|variant|configuration|selection"
        ):
            b.required()
        with a.graph().bind({}) as call:
            call.run()
        np.testing.assert_array_equal(a.out.to_numpy(), 2 * expected)
        np.testing.assert_array_equal(b.out.to_numpy(), 1)
        if not mixed:
            old = a.workspace
            a.workspace = code.host.model.Model(7, True).workspace
            with pytest.raises(ValueError, match="owned Field"):
                a.step()
            a.workspace = old
    if not mixed:
        probe = tmp_path / "consume_boolean_workspace.py"
        probe.write_text(
            textwrap.dedent("""
            import importlib.abc, sys, numpy as np
            class NoSource(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, NoSource())
            from taichi_forge_runtime.aot import Runtime, load_package
            with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
                a, b = code.host.model.Model(13, True), code.host.model.Model(31, False)
                a.step(); b.step()
                assert not hasattr(b, 'workspace') and len(b._forge_package_field_groups) == 1
                np.testing.assert_array_equal(a.out.to_numpy(), np.arange(13) + 6)
                np.testing.assert_array_equal(b.out.to_numpy(), 1)
                with a.graph().bind({}) as call:
                    a.enabled = False
                    call.run()
                # The bound graph retains its enabled workspace. A fresh call
                # uses the disabled branch without touching that allocation.
                np.testing.assert_array_equal(a.out.to_numpy(), 2 * (np.arange(13) + 6))
                a.step()
                np.testing.assert_array_equal(a.out.to_numpy(), 2 * (np.arange(13) + 6) + 1)
                b.enabled = True
                try:
                    b.step()
                except (ValueError, AttributeError) as error:
                    assert 'presence' in str(error) or 'workspace' in str(error)
                else:
                    raise AssertionError('Missing enabled workspace admitted')
                a.enabled = True
                a.step()
                np.testing.assert_array_equal(a.out.to_numpy(), 3 * (np.arange(13) + 6) + 1)
            print('BOOLEAN_WORKSPACE_SOURCE_FREE_OK')
        """),
            encoding="utf8",
        )
        result = _run_package_probe(
            probe,
            str(tmp_path / 'sdk'),
            manifest['target'],
            cwd=tmp_path,
            env=_package_runtime_env(resolve=True, no_bytecode=True),
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "BOOLEAN_WORKSPACE_SOURCE_FREE_OK" in result.stdout
        path = tmp_path / "sdk/package.json"
        path.write_text(json.dumps({**manifest, "version": 77}), encoding="utf8")
        with (
            Runtime(manifest["target"]) as runtime,
            pytest.raises(ValueError, match="format 78"),
        ):
            load_package(runtime, tmp_path / "sdk")


@pytest.mark.parametrize('form', ['and', 'or', 'not', 'expression'])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_predicate_folds_static_child_absence(tmp_path, monkeypatch, form):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Child:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    @ti.func
    def value(self, i):
        self.values[i] += 3
        return self.values[i]
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, policy: int):
        self.n, self.enabled, self.policy = n, enabled, policy
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.value('policy', ti.i32, affects_plan=True)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
        if self.enabled:
            scope.child = Child(n)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            if ti.static(self.policy and self.enabled):
                self.out[i] = self.child.value(i)
            else:
                self.out[i] = 2
            # Truth folding must not change Python operand-selection values.
            self.out[i] += ti.static(self.policy or 7)
            self.out[i] += ti.static(self.policy and 0)
            if ti.static((self.policy and False and self.missing) or (self.policy or True or self.missing)):
                self.out[i] += 11
            else:
                self.out[i] = self.missing[0]
'''
    if form == 'or':
        source = source.replace('self.policy and self.enabled', 'self.policy or not self.enabled')
        source = source.replace('self.out[i] = self.child.value(i)', 'self.out[i] = 2')
        source = source.replace('            else:\n                self.out[i] = 2',
                                '            else:\n                self.out[i] = self.child.value(i)', 1)
    elif form == 'not':
        source = source.replace('self.policy and self.enabled', 'not (not self.policy or not self.enabled)')
    elif form == 'expression':
        source = source.replace('''            if ti.static(self.policy and self.enabled):
                self.out[i] = self.child.value(i)
            else:
                self.out[i] = 2''', '''            self.out[i] = self.child.value(i) if ti.static(self.policy and self.enabled) else 2''')
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    entries = [entry for entry in manifest['entries'].values()
               if 'definition_fixture.model.Model.step' in entry['definitions']]
    assert len(entries) == 2  # Presence is static; policy values never multiply exports.
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        instances = []
        for enabled in (False, True):
            for policy in (-3, 0, 2):
                n = len(instances) + 3
                normal = package.Model(n, enabled, policy)
                loaded = code.host.Model(n, enabled, policy)
                normal.step()
                loaded.step()
                instances.append(loaded)
                expected = (3 if enabled and (policy == 0 if form == 'or' else policy != 0) else 2)
                expected += (policy or 7) + 11
                np.testing.assert_array_equal(normal.out.to_numpy(), np.full(n, expected))
                np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
                assert hasattr(loaded, 'child') == enabled


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_nullable_workspace_retains_cooperative_launch_choice(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled, self.launch = n, enabled, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.static('launch', choices=(False, True), kernel_only=True)
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.out = fields.field(ti.i32, shape=fields.dim('n'))
        if self.enabled:
            with resource_group(self, 'workspace', initialization='zero') as fields:
                fields.scratch = fields.field(ti.i32, shape=fields.dim('n'))
    @ti.func
    def cooperative(self):
        ti.loop_config(block_dim=32)
        for i in range(self.n):
            shared = ti.simt.block.SharedArray(32, ti.i32)
            lane = i % 32
            shared[lane] = i + 1
            self.scratch[i] = 2 * i
            ti.simt.block.sync()
            self.out[i] = shared[lane] + self.scratch[i]
    @ti.kernel
    def step(self):
        if ti.static(self.launch):
            self.cooperative()
        else:
            for i in range(self.n):
                self.out[i] = -i
'''
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    schema = manifest['owners']['definition_fixture.model.Model']
    assert schema['enabled']['dynamic_storage_condition']
    assert not schema['launch'].get('dynamic_storage_condition')
    assert sum('definition_fixture.model.Model.step' in entry['definitions']
               for entry in manifest['entries'].values()) == 2
    original = sys.modules['definition_fixture.model']
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n, enabled in ((64, False), (96, True), (128, True)):
            normal = original.Model(n, enabled)
            normal.step()
            loaded = code.host.model.Model(n, enabled)
            loaded.step()
            expected = 3 * np.arange(n) + 1 if enabled else -np.arange(n)
            np.testing.assert_array_equal(normal.out.to_numpy(), expected)
            np.testing.assert_array_equal(loaded.out.to_numpy(), expected)
            assert hasattr(loaded, 'scratch') == enabled
            assert len(loaded._forge_package_field_groups) == 1 + int(enabled)
            if not enabled:
                loaded.launch = True
                with pytest.raises(ValueError, match='presence|requires|input'):
                    loaded.step()
