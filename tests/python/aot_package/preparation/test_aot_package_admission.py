"""Preparation and specialization admission across child scopes."""

import json
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import RESOURCE_FACTORY_SOURCE, _resource_context_fixture

CHILD_REGISTRATION_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Child:
    def __init__(self, parent):
        global constructors
        constructors += 1
        scope = SCOPE(parent).child('child', self)
        scope.owner_reference('parent', parent)
        n = scope.owner_dim('parent', 'n')
        scope.values = scope.field(ti.i32, shape=n, initialization='zero')
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.values:
            self.values[i] = i + bias
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.child = Child(self)
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("factory", [False, True])
def test_package_child_registration_preserves_owned_layout_and_source_free_host(tmp_path, monkeypatch, factory):
    source = CHILD_REGISTRATION_SOURCE.replace(
        "SCOPE", "resource_scope" if factory else "ti.experimental.ResourceScope"
    )
    if factory:
        source = RESOURCE_FACTORY_SOURCE + source
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 66
    original = sys.modules["definition_fixture.model"]
    assert original.constructors == 0
    model = original.Model(7)
    model.child.step(3)
    np.testing.assert_array_equal(model.child.values.to_numpy(), np.arange(7) + 3)
    probe = tmp_path / "consume_child_registration.py"
    probe.write_text(
        textwrap.dedent("""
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
            a, b = code.host.Model(7), code.host.Model(19)
            assert a.child.parent is a and b.child.parent is b
            assert a.child.values._group_owner is not b.child.values._group_owner
            a.child.step(3)
            b.child.step(-2)
            np.testing.assert_array_equal(a.child.values.to_numpy(), np.arange(7) + 3)
            np.testing.assert_array_equal(b.child.values.to_numpy(), np.arange(19) - 2)
            saved = a.child
            registered = set(runtime._resources)
            try:
                code.host.model.Child(a)
            except ValueError as error:
                assert 'cannot be replaced' in str(error)
            else:
                raise AssertionError('Child ownership was silently replaced')
            assert a.child is saved and runtime._resources == registered
        print('CHILD_REGISTRATION_SOURCE_FREE_OK')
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
    assert "CHILD_REGISTRATION_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize(
    "replacement",
    [
        "parent = self\n        scope = SCOPE(parent).child('child', self)",
        "scope = SCOPE(parent).child('child', parent)",
        "scope = SCOPE(parent).child(str(parent), self)",
    ],
)
def test_package_child_registration_rejects_unproven_parent_and_name(tmp_path, monkeypatch, replacement):
    source = CHILD_REGISTRATION_SOURCE.replace("scope = SCOPE(parent).child('child', self)", replacement)
    source = source.replace("SCOPE", "ti.experimental.ResourceScope")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Child ResourceScope requires"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_derived_groups_use_inherited_owner_dimensions(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
constructors = 0
@ti.data_oriented
class Storage:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
@ti.data_oriented
class Base:
    def __init__(self, storage: Storage):
        global constructors
        constructors += 1
        with resource_group(self, 'base', initialization='zero') as scope:
            scope.owner_reference('storage', storage)
            scope.base = scope.field(ti.i32, shape=scope.owner_dim('storage', 'n'))
class Derived(Base):
    def __init__(self, storage: Storage, fail=False):
        super().__init__(storage)
        with resource_group(self, 'derived', initialization='zero') as scope:
            scope.extra = scope.field(ti.i32, shape=scope.owner_dim('storage', 'n'))
        if fail:
            raise ValueError('after both groups')
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.extra:
            self.base[i] = i + bias
            self.extra[i] = self.base[i] * 2
class Model(Derived):
    pass
"""
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] >= 67
    original = sys.modules["definition_fixture.model"]
    assert original.constructors == 0
    reference = original.Model(original.Storage(7))
    reference.step(3)
    expected = reference.extra.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        module = code.host.model
        a = module.Model(module.Storage(7))
        b = module.Model(module.Storage(19))
        assert a.base._group_owner is not a.extra._group_owner
        assert a.extra._group_owner is not b.extra._group_owner
        a.step(3)
        b.step(-2)
        np.testing.assert_array_equal(a.extra.to_numpy(), expected)
        np.testing.assert_array_equal(b.extra.to_numpy(), (np.arange(19) - 2) * 2)
        storage = module.Storage(3)
        registered = set(runtime._resources)
        with pytest.raises(ValueError, match="after both groups"):
            module.Model(storage, True)
        assert runtime._resources == registered
    probe = tmp_path / "consume_inherited_groups.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            m = code.host.model
            a, b = m.Model(m.Storage(7)), m.Model(m.Storage(19))
            a.step(3)
            b.step(-2)
            np.testing.assert_array_equal(a.extra.to_numpy(), (np.arange(7) + 3) * 2)
            np.testing.assert_array_equal(b.extra.to_numpy(), (np.arange(19) - 2) * 2)
        print('INHERITED_GROUPS_SOURCE_FREE_OK')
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
    assert "INHERITED_GROUPS_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("layout_constant", [False, True])
def test_package_cooperative_constructor_uses_concrete_receiver_contract(tmp_path, monkeypatch, layout_constant):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
constructors = 0
@ti.data_oriented
class Storage:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
@ti.data_oriented
class Layout:
    def __init__(self, storage: Storage):
        with resource_group(self, 'base', initialization='zero') as scope:
            scope.owner_reference('storage', storage)
            scope.base = scope.field(ti.i32, shape=scope.owner_dim('storage', 'n'))
@ti.data_oriented
class Mixin:
    def __init__(self, storage: Storage):
        super().__init__(storage)
        global constructors
        constructors += 1
        with resource_group(self, 'extra', initialization='zero') as scope:
            scope.extra = scope.field(ti.i32, shape=scope.owner_dim('storage', 'n'))
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.extra:
            self.base[i] = i + bias
            self.extra[i] = self.base[i] * 2
@ti.data_oriented
class Model(Mixin, Layout):
    pass
class Other(Model):
    pass
"""
    if layout_constant:
        source = source.replace("scope.dim('n')", "scope.dim('n')\n        self.m = n + 2\n        scope.dim('m')")
        source = source.replace(
            "@ti.data_oriented\nclass Mixin:",
            """
class WithError(Layout):
    def __init__(self, storage: Storage):
        super().__init__(storage)
        with resource_group(self, 'error', initialization='zero') as scope:
            scope.error = scope.field(ti.i32, shape=scope.owner_dim('storage', 'm'))
@ti.data_oriented
class Mixin:""",
        )
        source = source.replace(
            "        with resource_group(self, 'extra'",
            "        record = ti.experimental.ResourceScope(self)\n        record.constant('owns_error')\n        with resource_group(self, 'extra'",
        )
        source = source.replace(
            "            scope.extra = scope.field(ti.i32, shape=scope.owner_dim('storage', 'n'))",
            "            scope.extra = scope.field(ti.i32, shape=scope.owner_dim('storage', 'n'))\n            if self.owns_error:\n                scope.error = scope.field(ti.i32, shape=scope.owner_dim('storage', 'm'))",
        )
        source = source.replace(
            "class Model(Mixin, Layout):\n    pass", "class Model(Mixin, WithError):\n    owns_error = False"
        )
        source = source.replace("class Other(Model):\n    pass", "class Other(Mixin, Layout):\n    owns_error = True")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 68
    assert "definition_fixture.model.Mixin" not in manifest["owners"]
    assert manifest["construction_owners"]["definition_fixture.model.Mixin"] == [
        "definition_fixture.model.Model",
        "definition_fixture.model.Other",
    ]
    step = [
        entry for entry in manifest["entries"].values() if "definition_fixture.model.Model.step" in entry["definitions"]
    ]
    assert len(step) == 1
    if not layout_constant:
        assert "definition_fixture.model.Other.step" in step[0]["definitions"]
    else:
        for cls, value in (("Model", False), ("Other", True)):
            declaration = manifest["owners"]["definition_fixture.model." + cls]["owns_error"]
            assert declaration["kind"] == "constant" and declaration["value"] == ("bool", value)
            assert "choices" not in declaration
    original = sys.modules["definition_fixture.model"]
    assert original.constructors == 0
    expected = original.Model(original.Storage(7))
    expected.step(3)
    np.testing.assert_array_equal(expected.extra.to_numpy(), (np.arange(7) + 3) * 2)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        module = code.host.model
        a, b = module.Model(module.Storage(7)), module.Other(module.Storage(19))
        assert a.base._group_owner is not a.extra._group_owner
        assert a.extra._group_owner is not b.extra._group_owner
        if layout_constant:
            assert not a.owns_error and b.owns_error
            assert a.error.shape == (9,) and b.error.shape == (21,)
            assert a.extra._group_owner is not a.error._group_owner
            assert b.extra._group_owner is b.error._group_owner
            storage = module.Storage(5)
            registered = set(runtime._resources)
            module.Other.owns_error = False
            try:
                with pytest.raises(ValueError, match="Definition constant.*changed"):
                    module.Other(storage)
            finally:
                module.Other.owns_error = True
            assert runtime._resources == registered
        a.step(3)
        b.step(-2)
        np.testing.assert_array_equal(a.extra.to_numpy(), expected.extra.to_numpy())
        np.testing.assert_array_equal(b.extra.to_numpy(), (np.arange(19) - 2) * 2)
        with pytest.raises(TypeError):
            module.Mixin(module.Storage(3))
    probe = tmp_path / "consume_cooperative.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            m = code.host.model
            a, b = m.Model(m.Storage(7)), m.Other(m.Storage(19))
            a.step(3)
            b.step(-2)
            np.testing.assert_array_equal(a.extra.to_numpy(), (np.arange(7) + 3) * 2)
            np.testing.assert_array_equal(b.extra.to_numpy(), (np.arange(19) - 2) * 2)
        print('COOPERATIVE_SOURCE_FREE_OK')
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
    assert "COOPERATIVE_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_cooperative_constructor_requires_concrete_receiver(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        super().__init__(n)
        self.n = n
    @ti.kernel
    def step(self) -> ti.i32:
        return self.n
"""
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="cooperative constructor has no exported concrete receiver"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


def test_package_specialization_policy_uses_native_task_and_format_contract(tmp_path):
    from taichi_forge_runtime.aot._package_calls import specialization_entries

    metadata = dict(
        kernel_format="bc",
        device_range_dispatch=[dict(name="device", version=1, tasks=[0])],
        kernel_aliases=[dict(key="alias", value="device")],
    )
    path = tmp_path / "aot_metadata.json"
    path.write_text(json.dumps(metadata))
    entries = {name: dict(arguments=[], captures=[]) for name in ("ordinary", "device", "alias")}
    entries["writable"] = dict(arguments=[dict(kind="rw_texture")], captures=[])
    entries["sampled"] = dict(arguments=[], captures=[dict(kind="texture")])
    assert specialization_entries(tmp_path, "cuda", entries) == {"ordinary"}
    metadata["kernel_format"] = "ptx"
    path.write_text(json.dumps(metadata))
    assert not specialization_entries(tmp_path, "cuda", entries)
    # Vulkan aliases index physical kernels. LLVM uses a name-to-name map.
    graphics = dict(
        kernels=[dict(name="device")],
        kernel_aliases=[dict(name="alias", kernel_index=0)],
        device_range_dispatch=metadata["device_range_dispatch"],
    )
    (tmp_path / "metadata.json").write_text(json.dumps(graphics))
    assert specialization_entries(tmp_path, "vulkan", entries) == {"ordinary", "sampled"}
    del metadata["device_range_dispatch"]
    path.write_text(json.dumps(metadata))
    assert not specialization_entries(tmp_path, "x64", entries)


def test_package_prepare_consults_declarations_only_for_integer_scalars():
    from taichi_forge_runtime.aot._package_calls import specialization_constant_args

    class Schema(dict):
        def items(self):
            raise AssertionError("unexpected nested declaration search")

    schema = Schema(flag=dict(kind="value", dtype="u8", input_presence=True))
    contract = dict(arguments=[dict(name="n", kind="value", dtype="i32")], captures=[
        dict(name="rows", kind="dimension", dtype="i32"),
        dict(name="field", kind="dense_field", path=["child", "field"]),
        dict(name="gain", kind="value", dtype="f32", path=["child", "gain"]),
        dict(name="vector", kind="value", dtype="i32", element_shape=[2]),
        dict(name="fixed", kind="value", dtype="i32", prepare_static=[["int", 1]]),
        dict(name="flag", kind="value", dtype="u8"),
    ])
    assert specialization_constant_args(contract, schema, {}) == (1, 5, 6)
    schema["flag"]["input_presence"] = False
    assert specialization_constant_args(contract, schema, {}) == (1, 5)


def test_package_specialization_skips_ineligible_owner_lookups():
    from taichi_forge_runtime.aot._package_calls import specialization_constant_args

    class NoLookup(dict):
        def get(self, name, default=None):
            raise AssertionError(name)

    captures = [dict(name="field", kind="dense_field", dtype="i32"),
                dict(name="gain", kind="value", dtype="f32"),
                dict(name="tensor", kind="value", dtype="i32", element_shape=[2]),
                dict(name="fixed", kind="value", dtype="f32", prepare_static=0),
                dict(name="size", kind="dimension", dtype="i32")]
    assert specialization_constant_args(dict(arguments=[], captures=captures), NoLookup(), {}) == (3, 4)


def test_package_graph_specialization_shares_only_declared_positions(monkeypatch):
    from types import SimpleNamespace
    from taichi_forge_runtime.aot import _package_calls
    from taichi_forge_runtime.aot._package_graph import Graph, ExecutionPlan

    policy = dict(name="mode", kind="value", dtype="i32")
    entry = dict(arguments=[dict(name="delta", kind="value", dtype="i32")], captures=[policy])
    owners = dict(Fixed=dict(mode=dict(policy, affects_plan=True)), Live=dict(mode=policy))
    package = SimpleNamespace(runtime=SimpleNamespace(arch="x64"), _graphs=set(), _specialization_entries={"step"},
                              _manifest=dict(entries=dict(step=entry), owners=owners))
    captures = {key: (SimpleNamespace(_forge_package_contract=kind), policy)
                for key, kind in (("a", "Fixed"), ("b", "Live"), ("c", "Fixed"))}

    def step(name):
        return dict(kind="kernel", entry="step", arguments=["delta", name])

    plan = ExecutionPlan([step("b"), step("c")], initialization=[step("a")])
    graph = Graph(package, plan, {}, captures)
    select = _package_calls.specialization_constant_args
    calls = []

    def observe(contract, schema, schemas):
        calls.append(schema)
        return select(contract, schema, schemas)

    monkeypatch.setattr(_package_calls, "specialization_constant_args", observe)

    def positions():
        doc = json.loads(graph._specialized_plan(plan).to_json())
        return [op["specialization"]["constant_args"] for op in doc["initialization"] + doc["operations"]]

    assert positions() == [[1], [], [1]]
    assert len(calls) == 2
    assert "specialization" not in plan.to_json()
    captures["a"][0]._forge_package_contract = "Live"
    assert positions() == [[], [], [1]]
    assert len(calls) == 4


def test_package_fixed_policy_requires_matching_scalar_declaration():
    from taichi_forge_runtime.aot._package_calls import specialization_constant_args

    captures = [dict(name='n', kind='dimension', dtype='i32'),
                dict(name='policy', path=['settings', 'mode'], kind='value', dtype='i32'),
                dict(name='live', kind='value', dtype='i32'),
                dict(name='gain', kind='value', dtype='f32'),
                dict(name='tensor', kind='value', dtype='i32', element_shape=[2])]
    contract = dict(arguments=[dict(name='delta', kind='value', dtype='i32')], captures=captures)
    schema = {item['name']: dict(item, affects_plan=True) for item in captures[1:]}
    del schema['live']['affects_plan']
    assert specialization_constant_args(contract, schema) == (1, 2)
    schema['policy']['path'] = ['other', 'mode']
    assert specialization_constant_args(contract, schema) == (1,)
    schema['policy']['path'] = ['settings', 'mode']
    schema['policy']['dtype'] = 'u32'
    assert specialization_constant_args(contract, schema) == (1,)
    assert specialization_constant_args(contract, {}) == (1,)
    schema['policy']['dtype'] = 'i32'
    nested = dict(settings=dict(kind='owner_input', owner_type='Settings'))
    settings = dict(mode=dict(kind='value', dtype='i32', affects_plan=True),
                    live=dict(kind='value', dtype='i32'))
    assert specialization_constant_args(contract, nested, {'Settings': settings}) == (1, 2)
    settings['mode']['dtype'] = 'u32'
    assert specialization_constant_args(contract, nested, {'Settings': settings}) == (1,)
    settings['mode'] = dict(kind='value', dtype='i32', input_presence=True)
    assert specialization_constant_args(contract, nested, {'Settings': settings}) == (1, 2)
    settings['mode']['input_presence'] = False
    assert specialization_constant_args(contract, nested, {'Settings': settings}) == (1,)
    settings['mode'] = dict(kind='static', dynamic_storage_condition=True,
                            choices=[['bool', False], ['bool', True]])
    assert specialization_constant_args(contract, nested, {'Settings': settings}) == (1, 2)
    settings['mode']['dynamic_storage_condition'] = False
    assert specialization_constant_args(contract, nested, {'Settings': settings}) == (1,)


@pytest.mark.parametrize('graph', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, vk_api_version="1.3")
def test_package_fixed_policy_specialization_keeps_live_values_and_instances(tmp_path, monkeypatch, graph):
    from taichi_forge_runtime.aot import _plan

    source = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, policy: int):
        self.n, self.policy, self.live = n, policy, 2
        scope = ti.experimental.ResourceScope(self)
        scope.value('policy', ti.i32, affects_plan=True)
        scope.value('live', ti.i32)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    @ti.kernel
    def step(self, delta: ti.i32):
        for i in range(self.n):
            if self.policy == 0:
                self.out[i] += self.live + delta
            else:
                self.out[i] += 3 * self.live + delta
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.i32),
                         template_args={'self': self})
        return builder.compile()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', arch=ti.cfg.arch,
                                    artifact_format='bc-library' if ti.cfg.arch == ti.cuda else None)
    entries = [item for item in manifest['entries'].values()
               if 'definition_fixture.model.Model.step' in item['definitions']]
    assert len(entries) == 1  # Policy values do not multiply producer implementations.
    contract = entries[0]
    expected = tuple(1 + i for i, item in enumerate(contract['captures'])
                     if item['kind'] == 'dimension' or item['name'] == 'policy')
    plans = []
    original_prepare = _plan.ExecutionPlan.prepare
    def prepare(plan, *args, **kwargs):
        plans.append(json.loads(plan.to_json()))
        return original_prepare(plan, *args, **kwargs)
    monkeypatch.setattr(_plan.ExecutionPlan, 'prepare', prepare)
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(7, 0), code.host.Model(7, 1)
        ga, gb = (a.graph(), b.graph()) if graph else (None, None)
        if graph:
            operation = json.loads(ga.plan.to_json())['operations'][0]
            assert 'specialization' not in operation  # Public plan remains reusable in other domains.

        def step(owner, plan, delta):
            if graph:
                plan.run(dict(delta=delta))
            else:
                owner.step(delta)

        for _ in range(2):
            step(a, ga, 1)
            step(b, gb, 1)
        if graph:
            assert plans and plans[0]['version'] == 28
            assert tuple(plans[0]['operations'][0]['specialization']['constant_args']) == expected
        if not graph:
            ready = next(iter(a._forge_package_calls.values()))
            assert ready.prepared is not None and ready.constant_args == expected
        np.testing.assert_array_equal(a.out.to_numpy(), np.full(7, 6))
        np.testing.assert_array_equal(b.out.to_numpy(), np.full(7, 14))
        a.out.from_numpy(np.full(7, 100, np.int32))
        a.live = 5
        step(a, ga, 4)
        step(a, ga, 4)
        np.testing.assert_array_equal(a.out.to_numpy(), np.full(7, 118))
        np.testing.assert_array_equal(b.out.to_numpy(), np.full(7, 14))
        old = ga.bind(dict(delta=2)) if graph else None
        a.policy = 1
        if graph:
            with pytest.raises(ValueError, match='Plan parameter.*changed'):
                ga.run(dict(delta=2))
            ga = a.graph()
        for _ in range(2):
            step(a, ga, 2)
        np.testing.assert_array_equal(a.out.to_numpy(), np.full(7, 152))
        if old is not None:
            old.run()  # Already bound graph retains its original policy/value snapshot.
            old.close()
            np.testing.assert_array_equal(a.out.to_numpy(), np.full(7, 159))
        np.testing.assert_array_equal(b.out.to_numpy(), np.full(7, 14))

        if graph:
            from taichi_forge_runtime.aot._package_graph import Arg, ArgKind

            # One declaration selects constant positions. Repeated uses in the
            # same plan must still specialize for each instance's shape and policy.
            small, large = code.host.Model(5, 0), code.host.Model(9, 1)
            builder = code.graph_builder()
            for owner in (small, large, small):
                builder.dispatch(owner.step, Arg(ArgKind.SCALAR, "delta", "i32"))
            mixed = builder.compile()
            mixed.run(dict(delta=1))
            np.testing.assert_array_equal(small.out.to_numpy(), np.full(5, 6))
            np.testing.assert_array_equal(large.out.to_numpy(), np.full(9, 7))
            large.policy = 0
            with pytest.raises(ValueError, match="Plan parameter.*changed"):
                mixed.run(dict(delta=1))
            large.policy = 1
            small.live = 5
            mixed.run(dict(delta=2))
            np.testing.assert_array_equal(small.out.to_numpy(), np.full(5, 20))
            np.testing.assert_array_equal(large.out.to_numpy(), np.full(9, 15))
            mixed.close()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_core_consumes_caller_jit_storage_without_allocation_sources(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.kernel
def solve(values: ti.types.ndarray(ti.f32, 1), output: ti.types.ndarray(ti.f32, 1), gain: ti.f32):
    for i in output:
        output[i] = values[i] * gain + 3
def graph():
    builder = ti.graph.GraphBuilder()
    values = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'values', ti.f32, ndim=1)
    output = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'output', ti.f32, ndim=1)
    gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
    builder.dispatch(solve, values, output, gain)
    return builder.compile()
"""
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import solve, graph\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["owners"] == {}  # All application storage belongs to the caller.
    assert len([entry for entry in manifest["entries"].values() if entry["definition"].endswith(".solve")]) == 1
    assert "output[i]" not in (tmp_path / "sdk/host/model.py").read_text()
    # The private numerical package is unavailable; the caller's JIT frontend
    # and its own preparation kernels remain deliberately available.
    del package
    for name in tuple(sys.modules):
        if name == "definition_fixture" or name.startswith("definition_fixture."):
            monkeypatch.delitem(sys.modules, name)
    (tmp_path / "definition_fixture").rename(tmp_path / "producer_sources")

    @ti.kernel
    def prepare(values: ti.types.ndarray(ti.f32, 1), output: ti.types.ndarray(ti.f32, 1), offset: ti.f32):
        for i in range(values.shape[0]):
            values[i] = i + offset
            output[i] = -7

    @ti.kernel
    def finish(output: ti.types.ndarray(ti.f32, 1)):
        for i in range(output.shape[0]):
            output[i] += 5

    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        graph = code.host.graph()
        frames = []
        for n, field_storage in ((7, False), (33, True), (129, False)):
            tree = None
            if field_storage:
                builder = ti.FieldsBuilder()
                values, output = ti.field(ti.f32), ti.field(ti.f32)
                builder.dense(ti.i, n).place(values, output)
                tree = builder.finalize()
                inputs = runtime.import_dense_view(ti.experimental.ndarray_view(values))
                outputs = runtime.import_dense_view(ti.experimental.ndarray_view(output))
            else:
                values, output = ti.ndarray(ti.f32, n), ti.ndarray(ti.f32, n)
                inputs, outputs = runtime.import_ndarray(values), runtime.import_ndarray(output)
            call = graph.bind(dict(values=inputs, output=outputs, gain=2))
            frames.append((n, values, output, inputs, outputs, call, tree))

        for step in range(2):
            for n, values, output, inputs, outputs, call, tree in reversed(frames):
                jit_values = ti.experimental.ndarray_view(values) if tree is not None else values
                jit_output = ti.experimental.ndarray_view(output) if tree is not None else output
                prepare(jit_values, jit_output, step + 0.5)
                # Same Program/backend, explicit ordering at the caller boundary.
                ti.sync()
                call.run()
                runtime.wait()
                finish(jit_output)
                np.testing.assert_array_equal(output.to_numpy(), 2 * (np.arange(n) + step + 0.5) + 8)

        bad = ti.ndarray(ti.i32, 7)
        wrong_dtype = runtime.import_ndarray(bad)
        try:
            with pytest.raises((ValueError, RuntimeError), match="type|dtype|32"):
                graph.bind(dict(values=wrong_dtype, output=frames[0][4], gain=2))
        finally:
            wrong_dtype.close()
        n, values, output, inputs, outputs, call, tree = frames[1]
        tree.destroy()
        with pytest.raises((ValueError, RuntimeError), match="retir|destroy|invalid|closed|released"):
            call.run()
        for _, _, _, inputs, outputs, call, _ in frames:
            call.close()
            inputs.close()
            outputs.close()
    # AOT borrower retirement must leave the calling JIT Program usable.
    finish(frames[0][2])
    np.testing.assert_array_equal(frames[0][2].to_numpy(), 2 * (np.arange(7) + 1.5) + 13)


@pytest.mark.parametrize("cross_module", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_inherited_preparation_binds_concrete_ports(tmp_path, monkeypatch, cross_module):
    mixin = """
import taichi_forge as dsl
class Ports:
    def prepare(self, values):
        scope = dsl.experimental.ResourceScope(self)
        scope.borrow('values', values, external=True, dtype=dsl.f32, shape=scope.dim('n'))
        self.scale = 1.0
        scope.value('scale', dsl.f32)
"""
    model = """
import taichi_forge as ti
@ti.data_oriented
class Model(Ports):
    def __init__(self, n: int):
        self.n = n
        self.values = None
    @ti.kernel
    def update(self, gain: ti.f32):
        for i in self.values:
            self.values[i] += self.scale * gain * (i + 1)
@ti.data_oriented
class Other(Ports):
    def __init__(self, n: int):
        self.n = n
        self.values = None
    @ti.kernel
    def update(self, gain: ti.f32):
        for i in self.values:
            self.values[i] -= self.scale * gain * (i + 1)
"""
    source = ("from .ports import Ports\n" if cross_module else mixin) + model
    package = _source_package(tmp_path, monkeypatch, source, initializer="")
    if cross_module:
        (tmp_path / "definition_fixture/ports.py").write_text(mixin, encoding="utf8")
        monkeypatch.delitem(sys.modules, "definition_fixture.ports", raising=False)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    origin = "definition_fixture." + ("ports" if cross_module else "model") + ".Ports"
    assert manifest["version"] == 62
    assert manifest["preparation_owners"][origin] == [
        "definition_fixture.model.Model",
        "definition_fixture.model.Other",
    ]
    assert origin not in manifest["owners"]
    assert manifest["field_groups"] == {}
    # Hide private solver definitions while leaving caller-side JIT available.
    for name in tuple(sys.modules):
        if name == "definition_fixture" or name.startswith("definition_fixture."):
            monkeypatch.delitem(sys.modules, name)
    (tmp_path / "definition_fixture").rename(tmp_path / "producer_sources")
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        module = code.module("definition_fixture.model")
        instances = []
        for n, cls, sign in ((3, module.Model, 1), (17, module.Other, -1)):
            caller = ti.field(ti.f32, shape=n)
            caller.fill(2)
            view = runtime.import_dense_view(ti.experimental.ndarray_view(caller))
            current = cls(n)
            current.prepare(view)
            current.update(3)
            instances.append((current, caller, view, sign))
        for current, caller, view, sign in reversed(instances):
            current.update(2)
            np.testing.assert_array_equal(caller.to_numpy(), 2 + sign * 5 * (np.arange(current.n) + 1))
            invalid = runtime.ndarray("i32", (current.n,))
            try:
                with pytest.raises(ValueError, match="dtype"):
                    current.prepare(invalid)
            finally:
                invalid.close()
            assert current.values is view
        for _, _, view, _ in instances:
            view.close()
