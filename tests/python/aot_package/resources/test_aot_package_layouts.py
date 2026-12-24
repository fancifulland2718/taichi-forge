"""Resource factories, constants and conditional layout sharing."""

import ast
import importlib
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import _assert_present_only_entry
from tests.python.aot_package.support.resources import (
    CONDITIONAL_LAYOUT_SOURCE,
    EXPLICIT_GROUP_SOURCE,
    RESOURCE_FACTORY_SOURCE,
)

CONSTANT_SOURCE = """
import taichi_forge as ti
GROUP_SIZE = 4
constructors = 0
def declare_constant(scope, name):
    method = getattr(type(scope), 'constant', None)
    if method is not None:
        method(scope, name)
    else:
        scope.static(name, choices=(getattr(scope, name),), kernel_only=True)
@ti.data_oriented
class Model:
    group_size = GROUP_SIZE
    unused = 99
    def __init__(self, n: int, mode: bool = False):
        global constructors
        constructors += 1
        self.n = n
        self.mode = mode
        self.scale = 2.0
        scope = ti.experimental.ResourceScope(self)
        declare_constant(scope, 'group_size')
        scope.constant('scale')
        scope.constant('unused')
        scope.static('mode', choices=(False, True))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def step(self):
        for i in self.values:
            value = self.scale
            for j in ti.static(range(self.group_size)):
                value += j
            if ti.static(self.mode):
                value += 10
            self.values[i] = value + i
    @ti.kernel
    def clear(self):
        for i in self.values:
            self.values[i] = 0
    def graph(self):
        graph = ti.graph.GraphBuilder()
        graph.dispatch(self.step)
        return graph.compile()
class Wider(Model):
    group_size = 6
"""


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("name_source", ["inline", "module", "qualified", "scope_extent", "scope_receiver"])
def test_package_definition_constants_preserve_dependencies_and_snapshots(tmp_path, monkeypatch, name_source):
    source, modules = CONSTANT_SOURCE, None
    if name_source == "scope_extent":
        source = source.replace(
            "scope.values = scope.field(ti.f32, shape=scope.dim('n'))",
            "scope.values = scope.field(ti.f32, shape=scope.dim('n'))\n"
            "        fields = ti.FieldsBuilder()\n"
            "        fixed = ti.experimental.ResourceScope(self, builder=fields)\n"
            "        width = fixed.group_size\n"
            "        fixed.scratch = fixed.field(ti.i32, shape=(fixed.dim('n'), width))\n"
            "        self.scratch_tree = fields.finalize()",
        )
    elif name_source == "scope_receiver":
        begin = source.index("        scope = ti.experimental.ResourceScope(self)")
        end = source.index("    @ti.kernel", begin)
        source = source[:begin] + source[begin:end].replace("scope", "self") + source[end:]
    elif name_source != "inline":
        declarations = "        declare_constant(scope, 'group_size')\n        scope.constant('scale')\n        scope.constant('unused')"
        if name_source == "module":
            source = "NAMES = ('group_size', 'scale', 'unused')\n" + source
            names = "NAMES"
        else:
            source = "from . import definitions\n" + source
            modules = {"definitions": "NAMES = ('group_size', 'scale', 'unused')\n"}
            names = "definitions.NAMES"
        source = source.replace(
            declarations, f"        for name in {names}:\n            declare_constant(scope, name)"
        )
    package = _source_package(
        tmp_path, monkeypatch, source, initializer="from .model import Model, Wider\n", extra_modules=modules
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] >= 68
    assert sys.modules["definition_fixture.model"].constructors == 0
    entries = [entry for entry in manifest["entries"].values() if ".model." in entry["definition"]]
    steps = [entry for entry in entries if entry["definition"].endswith(".step")]
    if any("prepare_static" in cap for entry in steps for cap in entry["captures"]):
        # Each owner's definition constants specialize its code. The consumer
        # selects the Boolean mode without a second copy of either step.
        assert len(entries) == 3 and len(steps) == 2
        for entry in steps:
            mode = next(cap for cap in entry["captures"] if cap["name"] == "mode")
            assert set(map(tuple, mode["prepare_static"])) == {("bool", False), ("bool", True)}
    else:
        assert len(entries) == 5 and len(steps) == 4
    assert all(set(family["domain"]) == {"mode"} for family in manifest["entry_families"].values())
    clear = next(entry for entry in manifest["entries"].values() if entry["definition"].endswith(".clear"))
    assert not clear.get("admission")
    assert len(clear["definitions"]) == 2
    for entry in manifest["entries"].values():
        if entry["definition"].endswith(".step"):
            assert set(entry["admission"]["constants"]) == {"group_size", "scale"}
    original = package.Wider(5, True)
    original.step()
    np.testing.assert_array_equal(original.values.to_numpy(), np.arange(5) + 27)
    probe = tmp_path / "consume_constants.py"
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
            a, b = code.host.Model(3), code.host.Wider(5, True)
            if sys.argv[3] == 'scope_extent':
                assert a.scratch.shape == (3, 4) and b.scratch.shape == (5, 6), (a.scratch.shape, b.scratch.shape)
            graph = a.graph()
            with graph.bind({}) as prepared:
                a.unused = 101
                a.step()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 8)
                b.step()
                np.testing.assert_array_equal(b.values.to_numpy(), np.arange(5) + 27)
                a.group_size = 6
                for operation in (a.step, lambda: graph.bind({})):
                    try:
                        operation()
                    except ValueError as error:
                        assert 'Definition constant' in str(error)
                    else:
                        raise AssertionError('changed constant accepted')
                a.clear()  # Unread constants do not guard unrelated entries.
                prepared.run()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 8)
            code.host.Wider.group_size = 9
            before = set(runtime._resources)
            try:
                code.host.Wider(7)
            except ValueError as error:
                assert 'Definition constant' in str(error)
            else:
                raise AssertionError('changed class constant accepted')
            assert set(runtime._resources) == before
        print('DEFINITION_CONSTANTS_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        name_source,
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DEFINITION_CONSTANTS_OK" in result.stdout


@pytest.mark.parametrize("change", ["model", "call", "rebound", "conditional", "descriptor", "setter"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_definition_constants_reject_unproven_sources(tmp_path, monkeypatch, change):
    source = CONSTANT_SOURCE
    if change == "model":
        source = source.replace("self.scale = 2.0", "self.scale = n")
    elif change == "call":
        source = source.replace("self.scale = 2.0", "self.scale = float(2)")
    elif change == "rebound":
        source = source.replace("self.scale = 2.0", "self.scale = 2.0\n        self.scale = 3.0")
    elif change == "conditional":
        source = source.replace("self.scale = 2.0", "if mode:\n            self.scale = 2.0")
    elif change == "setter":
        source = source.replace(
            "    unused = 99",
            """    unused = 99
    @property
    def scale(self):
        raise AssertionError('getter evaluated')
    @scale.setter
    def scale(self, value):
        raise AssertionError('setter evaluated')""",
        )
    else:
        source = source.replace(
            "group_size = GROUP_SIZE",
            "@property\n    def group_size(self):\n        raise AssertionError('getter evaluated')",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Definition constant"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


def _resource_factory_fixture(
    tmp_path,
    monkeypatch,
    factory_source=RESOURCE_FACTORY_SOURCE,
    *,
    requires="dense",
    extra_argument="",
    model_source=EXPLICIT_GROUP_SOURCE,
):
    (tmp_path / "resource_factories.py").write_text(textwrap.dedent(factory_source), encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "resource_factories", raising=False)
    source = model_source.replace(
        "import taichi_forge as ti", "import taichi_forge as ti\nfrom resource_factories import resource_scope"
    )
    source = source.replace(
        "ti.experimental.ResourceScope(self, builder=fields, initialization='zero')",
        f"resource_scope(self, {extra_argument}builder=fields, requires=('{requires}',), initialization='zero')",
    )
    source = source.replace(
        "ti.experimental.ResourceScope(self, builder=separate)", "resource_scope(self, builder=separate)"
    )
    if ti.cfg.arch == ti.vulkan:
        source = source.replace("ti.f64", "ti.f32")
    return _source_package(tmp_path, monkeypatch, source)


def test_factory_source_is_reused_only_within_one_declaration_pass(monkeypatch):
    from taichi_forge.aot._package_export.sources.factories import factory_source, reuse_factory_sources

    def first():
        return 1

    def second():
        return 2

    with reuse_factory_sources():
        _, tree = factory_source(first)
        assert factory_source(first)[1] is tree
        monkeypatch.setattr(first, "__code__", second.__code__)
        _, changed = factory_source(first)
        assert changed.body[0].body[0].value.value == 2
    with reuse_factory_sources():
        assert factory_source(first)[1] is not changed


def test_preflight_factory_query_reuses_paths_and_resolves_current_bindings(tmp_path, monkeypatch):
    from types import ModuleType
    from taichi_forge.aot._package_export.sources import factories

    def helper(owner):
        return ti.experimental.ResourceScope(owner)

    frontend = ti
    namespace = ModuleType("without_scope")
    monkeypatch.setitem(helper.__globals__, "ti", namespace)
    call = ast.parse("helper(self)", mode="eval").body
    with factories.reuse_factory_sources(tmp_path):
        assert factories.prove_factory(helper, call) is None
    monkeypatch.setattr(factories, "_scope_references", lambda *_: pytest.fail("unchanged helper rescanned"))
    monkeypatch.setitem(helper.__globals__, "ti", frontend)
    with factories.reuse_factory_sources(tmp_path):
        assert factories.prove_factory(helper, call)._package_role == "experimental.ResourceScope"
        monkeypatch.setitem(helper.__globals__, "ti", namespace)
        assert factories.prove_factory(helper, call) is None


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_cached_module_syntax_resolves_rebound_factory(tmp_path, monkeypatch):
    from taichi_forge.aot import _package

    package = _resource_factory_fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    options = dict(build_cache=cache, artifact_format="bc")
    ti.aot.export_package(package, tmp_path / "first", **options)

    replacement = RESOURCE_FACTORY_SOURCE.replace("    factory =", "    effects.append(1)\n    factory =", 1)
    (tmp_path / "changed_factory.py").write_text(textwrap.dedent(replacement), encoding="utf8")
    monkeypatch.delitem(sys.modules, "changed_factory", raising=False)
    factory = importlib.import_module("changed_factory")
    monkeypatch.setattr(package.model, "resource_scope", factory.resource_scope)
    monkeypatch.setattr(_package, "_module_syntax", lambda *args: pytest.fail("unchanged source was rescanned"))
    with pytest.raises(ti.aot.PackageExportError, match="factory forwarding is unproven"):
        ti.aot.export_package(package, tmp_path / "changed", **options)
    assert not factory.effects
    assert not (tmp_path / "changed").exists()


@pytest.mark.parametrize("static_probe", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_proves_imported_resource_factory_without_running_it(tmp_path, monkeypatch, static_probe):
    source = RESOURCE_FACTORY_SOURCE
    if static_probe:
        source = source.replace(
            "    factory = getattr(getattr(ti,",
            "    import inspect\n    factory = getattr(inspect.getattr_static(ti,",
        )
    package = _resource_factory_fixture(tmp_path, monkeypatch, factory_source=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["declaration_factories"]) == 2
    assert {d["definition"] for d in manifest["declaration_factories"]} == {"resource_factories.resource_scope"}
    host = (tmp_path / "sdk/host/model.py").read_text()
    assert "from resource_factories import" not in host
    original = package.Model(7, 3)
    original.step(2.0)
    probe = tmp_path / "consume_factory.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi','taichi_forge','definition_fixture','resource_factories'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a,b = code.host.Model(7,3),code.host.Model(19,2)
            a.step(2.)
            b.step(-1.)
            np.testing.assert_array_equal(a.a.to_numpy(), 2*np.arange(7))
            np.testing.assert_array_equal(b.a.to_numpy(), -np.arange(19))
        print('RESOURCE_FACTORY_OK')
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
    assert "RESOURCE_FACTORY_OK" in result.stdout


@pytest.mark.parametrize("change", ["effect", "model", "global", "missing", "argument", "dropped", "early_return"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproven_resource_factory_paths(tmp_path, monkeypatch, change):
    source = RESOURCE_FACTORY_SOURCE
    if change == "effect":
        source = source.replace("    if initialization", "    effects.append(1)\n    if initialization", 1)
    if change == "model":
        source = source.replace("    factory =", "    if owner.n > 3:\n        effects.append(1)\n    factory =", 1)
    if change == "global":
        source = "runtime_choice = True\n" + source.replace(
            "    factory =", "    if runtime_choice:\n        effects.append(1)\n    factory =", 1
        )
    if change == "early_return":
        source = source.replace(
            "    factory =", "    if initialization == 'zero':\n        return None\n    factory =", 1
        )
    extra_argument = ""
    if change in ("argument", "dropped"):
        source = source.replace("requires=(),", "requires=(), ignored=None,")
        extra_argument = "ignored=self.observe(), " if change == "argument" else "ignored=self, "
    package = _resource_factory_fixture(
        tmp_path,
        monkeypatch,
        source,
        requires="missing" if change == "missing" else "dense",
        extra_argument=extra_argument,
    )
    with pytest.raises(ti.aot.PackageExportError, match="factory forwarding is unproven"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["resource_factories"].effects == []
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("binding", ["parameter", "assignment"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_shadowed_resource_factory(tmp_path, monkeypatch, binding):
    source = EXPLICIT_GROUP_SOURCE
    if binding == "parameter":
        source = source.replace("n: int, m: int):", "n: int, m: int, resource_scope=None):")
    else:
        source = source.replace(
            "fields = ti.FieldsBuilder()", "resource_scope = None\n        fields = ti.FieldsBuilder()"
        )
    package = _resource_factory_fixture(tmp_path, monkeypatch, model_source=source)
    with pytest.raises(ti.aot.PackageExportError, match="factory binding is shadowed"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


LAYOUT_SHARING_SOURCE = """
import taichi_forge as ti
constructors = 0

class Methods:
    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.values:
            self.values[i] = gain * (i + 1)

@ti.data_oriented
class Model(Methods):
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        cells = scope.dense(ti.i, scope.dim('n'))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), placement=cells)
        scope.padding = scope.field(ti.i32, shape=scope.dim('n'), placement=cells)
        self.tree = fields.finalize()

@ti.data_oriented
class Expanded(Methods):
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        cells = scope.dense(ti.i, scope.dim('n'))
        scope.padding = scope.vector_field(3, ti.i32, shape=scope.dim('n'), placement=cells)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), placement=cells)
        self.tree = fields.finalize()
"""


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_layout_contracts_do_not_duplicate_compatible_numerical_code(tmp_path, monkeypatch):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    package = _source_package(
        tmp_path, monkeypatch, LAYOUT_SHARING_SOURCE, initializer="from .model import Model, Expanded\n"
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    groups = manifest["field_groups"]
    assert len(groups) == 2
    assert (
        groups["definition_fixture.model.Model:builder_fields"]
        != groups["definition_fixture.model.Expanded:builder_fields"]
    )
    # Different complete layout/binding contracts remain explicit. Both access
    # ABIs are affine, so the original native builder stores their code once.
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        code = [item for item in archive.infolist() if item.filename.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]
        assert len(code) == 2  # shared step + unimported public entry
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        a, b = loaded.host.Model(7), loaded.host.Expanded(19)
        assert a.values._group_owner is not b.values._group_owner
        a.step(2.0)
        b.step(-3.0)
        np.testing.assert_array_equal(a.values.to_numpy(), 2 * (np.arange(7) + 1))
        np.testing.assert_array_equal(b.values.to_numpy(), -3 * (np.arange(19) + 1))
        for cls, instance, n in ((package.Model, a, 7), (package.Expanded, b, 19)):
            original = cls(n)
            original.step(1.0)
            root = ti.lang.impl.get_runtime().prog.get_snode_root(original.values.snode.ptr.get_snode_tree_id())
            assert instance.values._group_owner.layout["nodes"] == _compiled_nodes(root)
        a.tree.destroy()
        b.step(4.0)
        np.testing.assert_array_equal(b.values.to_numpy(), 4 * (np.arange(19) + 1))
        with pytest.raises(RuntimeError):
            a.step(1.0)


CONDITIONAL_VALUES_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, mode: int = 0, gain: float = 2.0):
        global constructors
        constructors += 1
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            self.mode, self.gain, self.size = mode, gain, n + 1
            scope.static('mode', choices=(0, 1))
            scope.value('gain', ti.f32)
            scope.derived_dim('size', scope.dim('n') + 1)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        if self.enabled:
            scope.extra = scope.field(ti.f32, shape=scope.dim('size'), initialization='zero')
        else:
            scope.record('extra', None, optional=True)

    @ti.kernel
    def step(self):
        if ti.static(self.enabled):
            for i in range(self.size):
                self.extra[i] = self.gain * (i + ti.static(self.mode))
        else:
            for i in self.values:
                self.values[i] = -i

    @ti.kernel
    def common(self):
        for i in self.values:
            self.values[i] = i + 1

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_conditional_values_and_domains_follow_actual_guards(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, CONDITIONAL_VALUES_SOURCE)
    original = package.Model(7, True, 1, 3.0)
    original.step()
    expected = original.extra.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 37
    assert sys.modules["definition_fixture.model"].constructors == 1
    assert len(manifest["entries"]) == 5  # Three step paths, common, unimported public entry.
    (family,) = manifest["entry_families"].values()
    assert len(family["variants"]) == 3
    assert family["conditions"] == {"mode": {"enabled": True}}
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b, c = code.host.Model(7, True, 1, 3.0), code.host.Model(19, True, 0, -2.0), code.host.Model(5, False)
        assert not hasattr(c, "mode") and not hasattr(c, "gain") and not hasattr(c, "size")
        a.step()
        b.step()
        c.step()
        np.testing.assert_array_equal(a.extra.to_numpy(), expected)
        np.testing.assert_array_equal(b.extra.to_numpy(), -2 * np.arange(20))
        np.testing.assert_array_equal(c.values.to_numpy(), -np.arange(5))
        assert c.extra is None
        assert a.extra._group_owner is not b.extra._group_owner
        plan = a.graph()
        prepared = plan.bind({})
        a.gain = 7.0
        prepared.run()
        np.testing.assert_array_equal(a.extra.to_numpy(), expected)
        a.step()
        np.testing.assert_array_equal(a.extra.to_numpy(), 7 * (np.arange(8) + 1))
        a.mode = 9
        with pytest.raises(ValueError, match="outside its declared package domain"):
            a.step()
        a.common()  # Unused optional configuration does not enter this code.
        np.testing.assert_array_equal(a.values.to_numpy(), np.arange(7) + 1)
        a.mode = 1
        a.size = 3
        with pytest.raises(ValueError, match="[Dd]erived dimension"):
            a.step()
        prepared.close()
    probe = tmp_path / "consume_conditional_values.py"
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
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(17, True, 1, 3.0), code.host.Model(33, False)
            a.step()
            b.step()
            np.testing.assert_array_equal(a.extra.to_numpy(), 3 * (np.arange(18) + 1))
            np.testing.assert_array_equal(b.values.to_numpy(), -np.arange(33))
            assert not hasattr(b, 'mode') and b.extra is None
        print('CONDITIONAL_VALUES_SOURCE_FREE_OK')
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
    assert "CONDITIONAL_VALUES_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("declared", [False, True])
def test_package_static_domain_rejection_precedes_backend_export(declared):
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants

    exported = []
    code = SimpleNamespace(static={"unknown": ("bool", True)}, objects={})
    environment = SimpleNamespace(compile=lambda *args, **kwargs: code)
    owner = SimpleNamespace(enabled=True)
    schema = {"enabled": {"kind": "static", "choices": [("bool", False), ("bool", True)]}} if declared else {}
    with pytest.raises(ValueError, match="outside the declared package domain"):
        compile_static_variants(environment, SimpleNamespace(_primal=object()), (), owner, schema,
                                on_compiled=exported.append)
    assert exported == []
    assert owner.enabled is True


@pytest.mark.parametrize("expression", ["self.gain", "self.size", "0 + ti.static(self.mode)"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_values_require_their_numerical_guard(tmp_path, monkeypatch, expression):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    exported = []
    original = PackageCompilation.compile

    def observed(compilation, code):
        exported.append(code.kernel.func.__name__)
        return original(compilation, code)

    monkeypatch.setattr(PackageCompilation, "compile", observed)
    begin = CONDITIONAL_VALUES_SOURCE.index("    @ti.kernel\n    def step")
    end = CONDITIONAL_VALUES_SOURCE.index("    @ti.kernel\n    def common")
    source = (
        CONDITIONAL_VALUES_SOURCE[:begin]
        + "    @ti.kernel\n    def step(self):\n"
        + f"        for i in self.values:\n            self.values[i] = {expression}\n\n"
        + CONDITIONAL_VALUES_SOURCE[end:]
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="requires its declared static guard"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert "step" not in exported


def _conditional_struct_source(layout):
    return (
        CONDITIONAL_LAYOUT_SOURCE.replace("fields = ti.FieldsBuilder()", "# Original implicit groups")
        .replace("ti.experimental.ResourceScope(self, builder=fields)", "ti.experimental.ResourceScope(self)")
        .replace("        cells = scope.dense(ti.i, scope.dim('n'))\n", "")
        .replace(", placement=cells", "")
        .replace("        self.tree = fields.finalize()\n", "")
        .replace(
            "scope.vector_field(3, ti.f32, shape=scope.dim('n'))",
            "scope.struct_field(dict(x=ti.f32, v=ti.types.vector(3, ti.f32)), "
            f"shape=scope.dim('n'), layout=ti.Layout.{layout}, initialization='zero')",
        )
        .replace(
            "self.extra[i] = ti.Vector([i, i + 1, i + 2])",
            "self.extra.x[i] = 2 * i\n                self.extra.v[i] = ti.Vector([i, i + 1, i + 2])",
        )
    )


@pytest.mark.parametrize("layout", ["AOS", "SOA"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_conditional_struct_fields_preserve_layout_and_independent_code(tmp_path, monkeypatch, layout):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    package = _source_package(tmp_path, monkeypatch, _conditional_struct_source(layout))
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    counts = {}
    for item in manifest["entries"].values():
        counts[item["definition"].rsplit(".", 1)[-1]] = counts.get(item["definition"].rsplit(".", 1)[-1], 0) + 1
    assert counts == dict(common=1, first_step=2, second_step=2, available_without_a_test=1)
    assert len(manifest["entry_families"]) == 2
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        instances = []
        for first, second in ((False, False), (False, True), (True, False), (True, True)):
            n = 7 + len(instances)
            original, current = package.Model(n, 13, first, second), code.host.Model(n, 13, first, second)
            instances.append(current)
            for instance in (original, current):
                instance.common(3.0)
                instance.first_step()
                instance.second_step()
            np.testing.assert_array_equal(current.values.to_numpy(), original.values.to_numpy())
            if first:
                for name in ("x", "v"):
                    np.testing.assert_array_equal(
                        getattr(current.extra, name).to_numpy(), getattr(original.extra, name).to_numpy()
                    )
            else:
                assert current.extra is None
            root = ti.lang.impl.get_runtime().prog.get_snode_root(original.values.snode.ptr.get_snode_tree_id())
            assert current.values._group_owner.layout["nodes"] == _compiled_nodes(root)
        builder = code.graph_builder()
        builder.dispatch(instances[-1].first_step)
        with builder.compile().bind({}) as prepared:
            instances[-1].first = False
            prepared.run()
            with pytest.raises(ValueError, match="layout configuration changed"):
                instances[-1].common(1.0)
        assert len({id(value.values._group_owner) for value in instances}) == 4
    probe = tmp_path / "consume_conditional_struct.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(5, 3, False, False), code.host.Model(17, 11, True, True)
    a.common(3.0)
    b.first_step()
    b.second_step()
    assert a.extra is None and a.other is None
    np.testing.assert_array_equal(a.values.to_numpy(), 3 * (np.arange(5) + 1))
    np.testing.assert_array_equal(b.extra.x.to_numpy(), 2 * np.arange(17))
    np.testing.assert_array_equal(b.extra.v.to_numpy(), np.arange(17)[:, None] + np.arange(3))
    np.testing.assert_array_equal(b.other.to_numpy(), 3 * np.arange(11))
print('CONDITIONAL_STRUCT_SOURCE_FREE_OK')
""",
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=False, no_bytecode=False)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CONDITIONAL_STRUCT_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("read", ["self.extra.x[0]", "len(ti.static(self.extra.keys))"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_struct_requires_valid_presence(tmp_path, monkeypatch, read):
    source = _conditional_struct_source("SOA").replace("self.values[i] = gain * (i + 1)", f"self.values[i] = {read}")
    package = _source_package(tmp_path, monkeypatch, source)
    if read != "self.extra.x[0]":
        with pytest.raises(ti.aot.PackageExportError, match="NoneType|Conditional"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert sys.modules["definition_fixture.model"].constructors == 0
        assert not (tmp_path / "sdk").exists()
        return

    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    _assert_present_only_entry(manifest, "common", "first")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        present = code.host.Model(7, 9, True, False)
        present.extra.x.from_numpy(np.arange(7, dtype=np.float32) + 4)
        present.common(2.0)
        np.testing.assert_array_equal(present.values.to_numpy(), np.full(7, 4))
        absent = code.host.Model(5, 9, False, True)
        absent.first_step()
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            absent.common(2.0)
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            code.graph_builder().dispatch(absent.common, 2.0)
        np.testing.assert_array_equal(absent.values.to_numpy(), np.full(5, 10))


@pytest.mark.parametrize("layout,record", [("AOS", False), ("AOS", True), ("SOA", True), ("placement", False)])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_conditional_model_tensors_preserve_native_layout(tmp_path, monkeypatch, layout, record):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source = (
        _conditional_struct_source(layout)
        .replace("ti.types.vector(3, ti.f32)", "ti.types.vector(self.m, ti.f32)")
        .replace("        if self.first:", "        scope.dim('m')\n        if self.first:", 1)
        .replace(
            "self.extra.v[i] = ti.Vector([i, i + 1, i + 2])",
            "for j in range(self.m):\n                    self.extra.v[i][j] = i + j",
        )
    )
    if not record:
        source = (
            source.replace(
                "scope.struct_field(dict(x=ti.f32, v=ti.types.vector(self.m, ti.f32)),",
                "scope.vector_field(self.m, ti.f32,",
            )
            .replace(", layout=ti.Layout.AOS", "")
            .replace("                self.extra.x[i] = 2 * i\n", "")
            .replace("self.extra.v[i]", "self.extra[i]")
        )
    if layout == "placement":
        source = (
            CONDITIONAL_LAYOUT_SOURCE.replace("scope.vector_field(3,", "scope.vector_field(self.m,")
            .replace("        if self.first:", "        scope.dim('m')\n        if self.first:", 1)
            .replace(
                "self.extra[i] = ti.Vector([i, i + 1, i + 2])",
                "for j in range(self.m):\n                    self.extra[i][j] = i + j",
            )
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 46
    assert sys.modules["definition_fixture.model"].constructors == 0
    counts = {}
    for item in manifest["entries"].values():
        method = item["definition"].rsplit(".", 1)[-1]
        counts[method] = counts.get(method, 0) + 1
    assert counts == dict(common=1, first_step=2, second_step=2, available_without_a_test=1)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        instances = []
        for n, m, first, second in ((5, 0, False, False), (7, 5, True, False), (3, 13, True, True)):
            original, current = package.Model(n, m, first, second), code.host.Model(n, m, first, second)
            instances.append(current)
            for instance in (original, current):
                instance.common(4.0)
                instance.first_step()
                instance.second_step()
            root = ti.lang.impl.get_runtime().prog.get_snode_root(original.values.snode.ptr.get_snode_tree_id())
            assert current.values._group_owner.layout["nodes"] == _compiled_nodes(root)
            np.testing.assert_array_equal(current.values.to_numpy(), original.values.to_numpy())
            if first:
                actual = current.extra.v if record else current.extra
                expected = original.extra.v if record else original.extra
                np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
                np.testing.assert_array_equal(actual.to_numpy(), np.arange(n)[:, None] + np.arange(m))
            else:
                assert current.extra is None
        builder = code.graph_builder()
        builder.dispatch(instances[1].first_step)
        with builder.compile().bind({}) as prepared:
            instances[1].first = False
            prepared.run()
            with pytest.raises(ValueError, match="layout configuration changed"):
                instances[1].common(1.0)
        assert len({id(instance.values._group_owner) for instance in instances}) == 3
    probe = tmp_path / "consume_conditional_model.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    absent = code.host.Model(5, 0, False, False)
    current = code.host.Model(3, 129, True, True)
    absent.common(2.0)
    current.first_step()
    current.second_step()
    value = current.extra.v if int(sys.argv[3]) else current.extra
    np.testing.assert_array_equal(value.to_numpy(), np.arange(3)[:, None] + np.arange(129))
    np.testing.assert_array_equal(absent.values.to_numpy(), 2 * (np.arange(5) + 1))
    assert absent.extra is None and absent.other is None
print('CONDITIONAL_MODEL_SOURCE_FREE_OK')
""",
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=False, no_bytecode=False)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        str(int(record)),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CONDITIONAL_MODEL_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_model_tensor_rejects_unguarded_reads(tmp_path, monkeypatch):
    source = (
        _conditional_struct_source("SOA")
        .replace("ti.types.vector(3, ti.f32)", "ti.types.vector(self.m, ti.f32)")
        .replace("        if self.first:", "        scope.dim('m')\n        if self.first:", 1)
        .replace(
            "self.extra.v[i] = ti.Vector([i, i + 1, i + 2])",
            "for j in range(self.m):\n                    self.extra.v[i][j] = i + j",
        )
    )
    source = source.replace("self.values[i] = gain * (i + 1)", "self.values[i] = self.extra.v[i][0]")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        absent = code.host.Model(5, 0, False, False)
        absent.first_step()
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            absent.common(1.)
        np.testing.assert_array_equal(absent.values.to_numpy(), np.full(5, 10.))
        present = code.host.Model(5, 7, True, False)
        present.first_step()
        present.common(1.)
        np.testing.assert_array_equal(present.values.to_numpy(), np.arange(5))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_struct_in_child_keeps_qualified_guards(tmp_path, monkeypatch):
    source = _conditional_struct_source("SOA") + """
@ti.data_oriented
class Wrapper:
    def __init__(self, n: int, enabled: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.child = Model(n, 1, enabled, False)
    @ti.kernel
    def read(self) -> ti.f32:
        value = -1.0
        if ti.static(self.child.first):
            self.child.extra.x[0] = 9.0
            value = self.child.extra.x[0]
        return value
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        cls = code.module("definition_fixture.model").Wrapper
        a, b = cls(7, False), cls(13, True)
        assert a.read() == -1.0 and b.read() == 9.0
        assert a.child.extra is None
        assert a.read() == -1.0
