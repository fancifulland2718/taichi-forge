"""Child construction, inherited and borrowed resources."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import (
    BORROWED_FIELDS_SOURCE,
    DECLARED_CHILD_SOURCE,
    _assert_present_only_entry,
    _borrowed_alias_source,
)
from tests.python.aot_package.support.resources import _resource_context_fixture

CONDITIONAL_CHILD_SOURCE = (
    DECLARED_CHILD_SOURCE[
        : DECLARED_CHILD_SOURCE.index("@ti.data_oriented\nclass Model:")
    ]
    + """
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, first: bool = False):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        self.child = None
        if self.enabled:
            scope.child = Group(n, n + 1, first, False)

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.values:
            if ti.static(self.enabled):
                self.values[i] = self.child.left.values[i] + gain * self.child.left.bias()
            else:
                self.values[i] = -gain * i

    @ti.kernel
    def common(self):
        for i in self.values:
            self.values[i] = 2 * i

    def graph(self):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(self.step, gain)
        return builder.compile()
"""
)


@pytest.mark.parametrize("absence", ["initial", "record"])
@pytest.mark.parametrize("reference", [False, True, "field", "model_field"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_conditional_children_keep_local_state_and_code_domains(tmp_path, monkeypatch, absence, reference):
    source = CONDITIONAL_CHILD_SOURCE
    if absence == "record":
        source = source.replace("        self.child = None\n", "").replace(
            "            scope.child = Group(n, n + 1, first, False)",
            "            scope.child = Group(n, n + 1, first, False)\n"
            "        else:\n            scope.record('child', None, optional=True)",
        )
    if reference is True:
        source = source.replace(
            "self.child.left.values[i] + gain * self.child.left.bias()",
            "self.selected.values[i] + gain * self.selected.bias()",
        )
        source = source.replace(
            "            scope.child = Group(n, n + 1, first, False)",
            "            scope.child = Group(n, n + 1, first, False)\n"
            "            scope.owner_reference('selected', self.child.left)",
        )
    elif reference in ("field", "model_field"):
        source = source.replace("self.child.left.values[i] + gain", "self.alias[i] + gain")
        source = source.replace(
            "            scope.child = Group(n, n + 1, first, False)",
            "            scope.child = Group(n, n + 1, first, False)\n"
            "            scope.borrow('alias', self.child.left.values, source_scope=True, dimensions={'n': scope.dim('n')})",
        )
        if reference == "model_field":
            source = source.replace(
                "scope.values = scope.field(ti.f32, shape=rows)",
                "scope.values = scope.vector_field(self.n, ti.f32, shape=rows)",
            )
            source = source.replace(
                "for i in self.values:\n            self.values[i] = gain * i",
                "for i, j in ti.ndrange(self.n, self.n):\n            self.values[i][j] = gain * i + j",
            )
            source = source.replace("self.alias[i] + gain", "self.alias[i][0] + gain")
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7, True, True)
    original.child.fill(3.0)
    original.step(2.0)
    expected = original.values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] >= 81  # prepare_static on the child flag
    assert sys.modules["definition_fixture.model"].constructors == 2
    entries = manifest["entries"]
    steps = [e for e in entries.values() if e["definition"].endswith(".Model.step")]
    other = [e["definition"].split(".")[-1] for e in entries.values() if not e["definition"].endswith(".Model.step")]
    assert sorted(other) == ["available_without_a_test", "common", "fill"]
    # The child flag is fixed by Prepare, independent of the parent layout.
    (flag,) = [c for step in steps for c in step["captures"] if tuple(c.get("path", ())[-1:]) == ("first",)]
    assert tuple(map(tuple, flag["prepare_static"])) == (("bool", False), ("bool", True))
    if reference is True:
        # A nullable owner reference can represent both parent layouts in one ABI.
        assert len(steps) == 1 and not manifest["entry_families"]
        assert tuple(flag["path"]) == ("selected", "first")
        assert tuple(flag["nullable_boolean"]) == ("enabled",)
        assert any(c["name"] == "enabled" and c.get("prepare_static") for c in steps[0]["captures"])
        # The inactive branch need not construct the alias, even as None.
        reference_binding = steps[0]["admission"]["owner_bindings"]["selected"]
        assert tuple(reference_binding["reference_path"]) == ("child", "left")
        assert [tuple(g["path"]) for g in reference_binding["presence_conditions"]] == [("enabled",)]
    else:
        assert len(steps) == 2
        (family,) = manifest["entry_families"].values()
        assert set(family["domain"]) == {"enabled"}
        assert len(family["variants"]) == 2
        paths = {tuple(v["selection"]["enabled"]): entries[v["symbol"]] for v in family["variants"]}
        assert [c["name"] for c in paths[("bool", False)]["captures"]] == ["values"]
        assert flag in paths[("bool", True)]["captures"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b, c = code.host.Model(7, True, True), code.host.Model(19, True), code.host.Model(5, False)
        assert c.child is None
        a.child.fill(3.0)
        b.child.fill(-2.0)
        a.step(2.0)
        b.step(4.0)
        c.step(2.0)
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        np.testing.assert_array_equal(b.values.to_numpy(), -2 * np.arange(19) + 8)
        np.testing.assert_array_equal(c.values.to_numpy(), -2 * np.arange(5))
        assert a.child.left.values._group_owner is not b.child.left.values._group_owner
        if reference is True:
            saved_reference = a.selected
            a.selected = b.selected
            with pytest.raises(ValueError, match="Owner reference"):
                a.step(2.0)
            a.selected = saved_reference
        elif reference in ("field", "model_field"):
            saved_alias = a.alias
            a.alias = b.alias
            with pytest.raises(ValueError, match="Borrowed Field"):
                a.step(2.0)
            a.alias = saved_alias
        prepared = a.graph().bind(dict(gain=2.0))
        saved = a.child
        a.child, a.enabled = None, False
        prepared.run()
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        a.step(2.0)
        np.testing.assert_array_equal(a.values.to_numpy(), -2 * np.arange(7))
        a.enabled = True
        with pytest.raises((ValueError, AttributeError)):
            a.step(2.0)
        a.common()
        np.testing.assert_array_equal(a.values.to_numpy(), 2 * np.arange(7))
        a.child = saved
        prepared.close()
    probe = tmp_path / "consume_conditional_child.py"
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
            a, b = code.host.Model(17, True, True), code.host.Model(33, False)
            a.child.fill(3.0)
            a.step(2.0)
            b.step(2.0)
            np.testing.assert_array_equal(a.values.to_numpy(), 3 * np.arange(17) + 14)
            np.testing.assert_array_equal(b.values.to_numpy(), -2 * np.arange(33))
            assert b.child is None
        print('CONDITIONAL_CHILD_SOURCE_FREE_OK')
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
    assert "CONDITIONAL_CHILD_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("expression", ["self.child.left.values[i]", "self.child.left.bias()"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_child_capture_requires_parent_guard(tmp_path, monkeypatch, expression):
    source = CONDITIONAL_CHILD_SOURCE.replace("self.values[i] = 2 * i", f"self.values[i] = {expression}")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    _assert_present_only_entry(manifest, "common", "enabled")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        present = code.host.Model(7, True, True)
        present.child.fill(3.0)
        present.common()
        expected = 3 * np.arange(7) if "values" in expression else np.full(7, 7)
        np.testing.assert_array_equal(present.values.to_numpy(), expected)
        absent = code.host.Model(5, False)
        absent.step(2.0)
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            absent.common()
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            code.graph_builder().dispatch(absent.common)
        np.testing.assert_array_equal(absent.values.to_numpy(), -2 * np.arange(5))


@pytest.mark.parametrize(
    "reference,diagnostic",
    [
        ("self.child.missing", "resolved declared owner path"),
        ("self.child.left.values", "object source"),
        ("self.unknown", "named constructor parameter or declared owner path"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_alias_rejects_unproven_sources(tmp_path, monkeypatch, reference, diagnostic):
    source = CONDITIONAL_CHILD_SOURCE.replace(
        "            scope.child = Group(n, n + 1, first, False)",
        "            scope.child = Group(n, n + 1, first, False)\n"
        f"            scope.owner_reference('selected', {reference})",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize("branch", ["outside", "opposite"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_owner_borrow_requires_source_presence(tmp_path, monkeypatch, branch):
    call = "scope.borrow('alias', self.child.left.values, source_scope=True)"
    suffix = f"\n        {call}" if branch == "outside" else f"\n        else:\n            {call}"
    source = CONDITIONAL_CHILD_SOURCE.replace(
        "            scope.child = Group(n, n + 1, first, False)",
        "            scope.child = Group(n, n + 1, first, False)" + suffix,
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="original allocation presence guards"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize(
    "before,after,diagnostic",
    [
        ("scope.left = Storage(n, first)", "scope.left = Group(n, n, first, first)", "cyclic"),
        ("scope.left = Storage(n, first)", "scope.left = list()", "supported resource declaration"),
        ("second: bool, fail=False):", "second: bool, fail=False, Storage=None):", "unshadowed"),
        ("scope.left = Storage(n, first)", "if first:\n            scope.left = Storage(n, first)", "unconditional"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_declared_children_reject_unproven_construction(tmp_path, monkeypatch, before, after, diagnostic):
    package = _source_package(tmp_path, monkeypatch, DECLARED_CHILD_SOURCE.replace(before, after))
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_child_capture_checks_original_conditional_layout(tmp_path, monkeypatch):
    source = DECLARED_CHILD_SOURCE.replace(
        "self.tree = builder.finalize()",
        "if self.first:\n            scope.extra = scope.field(ti.f32, shape=rows)\n        self.tree = builder.finalize()",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a = code.host.Model(7, 11, True, False)
        a.step(3.0)
        a.child.left.first = False
        with pytest.raises(ValueError, match="Conditional layout configuration changed"):
            a.step(3.0)


INHERITED_OWNER_SOURCE = '''
import taichi_forge as ti
from resource_contexts import resource_group
constructors = 0
@ti.data_oriented
class Storage:
    def __init__(self, n):
        self.n = n
        ti.experimental.ResourceScope(self).dim('n')
@ti.data_oriented
class Base:
    def __init__(self, storage):
        global constructors
        constructors += 1
        with resource_group(self, 'base') as fields:
            fields.owner_reference('storage', storage)
            fields.values = fields.field(ti.i32, shape=fields.owner_dim('storage', 'n'))
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.values:
            self.values[i] = i + bias
@ti.data_oriented
class Layer:
    def __init__(self, storage):
        super().__init__(storage)
        with resource_group(self, 'layer') as fields:
            fields.extra = fields.field(ti.i32, shape=fields.owner_dim('storage', 'n'))
@ti.data_oriented
class Model(Layer, Base):
    pass
@ti.data_oriented
class Root:
    def __init__(self, n):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = Storage(n)
        scope.model = Model(self.storage)
'''


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize('cooperative', [False, True])
def test_package_infers_base_owner_input_from_cooperative_constructor(tmp_path, monkeypatch, cooperative):
    source = INHERITED_OWNER_SOURCE
    if not cooperative:
        start = source.index('@ti.data_oriented\nclass Layer:')
        end = source.index('@ti.data_oriented\nclass Root:')
        source = source[:start] + '@ti.data_oriented\nclass Model(Base):\n    pass\n' + source[end:]
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    original = sys.modules['definition_fixture.model']
    assert original.constructors == 0
    normal = original.Root(5)
    normal.model.step(7)
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.model.Root(5), code.host.model.Root(13)
        assert a.model.storage is a.storage and b.model.storage is b.storage
        a.model.step(7)
        b.model.step(-3)
        np.testing.assert_array_equal(a.model.values.to_numpy(), normal.model.values.to_numpy())
        np.testing.assert_array_equal(b.model.values.to_numpy(), np.arange(13) - 3)
        a.model.values._group_owner.close()
        b.model.step(9)
        np.testing.assert_array_equal(b.model.values.to_numpy(), np.arange(13) + 9)
    probe = tmp_path / 'consume_inherited_owner.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            owner = code.host.model.Root(17)
            assert owner.model.storage is owner.storage
            owner.model.step(2)
            np.testing.assert_array_equal(owner.model.values.to_numpy(), np.arange(17) + 2)
        print('INHERITED_OWNER_SOURCE_FREE_OK')
    '''), encoding='utf8')
    result = subprocess.run(
        [sys.executable, '-B', str(probe), str(tmp_path / 'sdk'), manifest['target']],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
        env=_package_runtime_env(resolve=True, no_bytecode=True))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'INHERITED_OWNER_SOURCE_FREE_OK' in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('case', ['unbound', 'mutated', 'same_line_mutated', 'shadowed_super'])
def test_package_rejects_unproven_inherited_owner_sources(tmp_path, monkeypatch, case):
    source = INHERITED_OWNER_SOURCE
    if case == 'unbound':
        source = source[:source.index('@ti.data_oriented\nclass Root:')]
    elif case == 'mutated':
        source = source.replace('super().__init__(storage)', 'storage = None\n        super().__init__(storage)')
    elif case == 'same_line_mutated':
        source = source.replace('super().__init__(storage)', 'storage = None; super().__init__(storage)')
    else:
        source = source.replace('super().__init__(storage)', 'super = object\n        super().__init__(storage)')
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ValueError, match='source dimension|source type|input'):
        ti.aot.export_package(package, tmp_path / 'sdk')
    assert sys.modules['definition_fixture.model'].constructors == 0
    assert not (tmp_path / 'sdk').exists()


@pytest.mark.parametrize("struct_member", [False, True])
@pytest.mark.parametrize("alias_form", ["direct", "mapping", "method", "relations"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_borrowed_fields_preserve_source_layout_and_instance_binding(
    tmp_path, monkeypatch, struct_member, alias_form
):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source = BORROWED_FIELDS_SOURCE
    if struct_member:
        source = source.replace(
            "scope.values = scope.field(ti.f32, shape=rows)",
            "scope.values = scope.struct_field({'x': ti.f32, 'v': ti.types.vector(2, ti.f32)}, shape=rows)",
        )
        source = source.replace("self.values, source_scope", "self.values.x, source_scope")
        source = source.replace("self.values[i]", "self.values.x[i]")
        source = source.replace("in self.values:", "in self.values.x:")
    if alias_form == "relations":
        source += "\ndef relations(scope):\n    return {name: scope.dim('m') for name in ('n',)}\n"
        source = source.replace(
            "        scope.borrow('alias', self.values", "        dims = relations(scope)\n        scope.borrow('alias', self.values"
        ).replace("dimensions={'n': cols}", "dimensions=dims")
        # Use an ordinary helper-returned mapping, retaining the actual local
        # dictionary and Runtime's per-binding relation check.
    elif alias_form != "direct":
        source = _borrowed_alias_source(source, struct_member, alias_form)
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7, 7)
    original.step(3.0)
    original_field = original.values.x if struct_member else original.values
    expected = original_field.to_numpy()
    root = ti.lang.impl.get_runtime().prog.get_snode_root(original_field.snode.ptr.get_snode_tree_id())
    layout = _compiled_nodes(root)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == (20 if alias_form in ("direct", "relations") else 36)
    assert sys.modules["definition_fixture.model"].constructors == 1
    assert len(manifest["field_groups"]) == 1
    assert len(manifest["entries"]) == 3  # step, clear and the unimported public definition
    clear = next(item for item in manifest["entries"].values() if item["definition"].endswith("Model.clear"))
    assert "admission" not in clear  # Unused aliases cannot add per-entry guards or code.
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, 7), code.host.Model(19, 19)
        assert a.alias is (a.values.x if struct_member else a.values)
        assert a.alias._group_owner.layout["nodes"] == layout
        assert a.alias._group_owner is a.sibling._group_owner
        assert a.alias._group_owner is not b.alias._group_owner
        a.step(3.0)
        np.testing.assert_array_equal(a.alias.to_numpy(), expected)
        b.step(-2.0)
        np.testing.assert_array_equal(b.alias.to_numpy(), -2 * np.arange(19) + 2)
        registered = set(runtime._resources)
        if alias_form != "method":
            with pytest.raises(ValueError, match="constraint|Constraint"):
                code.host.Model(5, 6)
        assert runtime._resources == registered
        a.m = 6
        if alias_form != "method":
            with pytest.raises(ValueError, match="constraint|Constraint"):
                a.step(3.0)
        a.clear()
        a.m = 7
        plan = a.graph()
        prepared = plan.bind(dict(gain=4.0))
        saved = a.alias
        a.alias = b.alias
        with pytest.raises(ValueError, match="Borrowed Field"):
            a.step(1.0)
        with pytest.raises(ValueError, match="Borrowed Field"):
            plan.bind(dict(gain=1.0))
        prepared.run()
        np.testing.assert_array_equal(saved.to_numpy(), 4 * np.arange(7) + 2)
        np.testing.assert_array_equal(b.alias.to_numpy(), -2 * np.arange(19) + 2)
        a.alias = saved
        a.tree.destroy()
        with pytest.raises((ValueError, RuntimeError)):
            a.step(1.0)
        b.step(1.0)
        np.testing.assert_array_equal(b.alias.to_numpy(), np.arange(19) + 2)
        prepared.close()
        if alias_form in ("mapping", "method"):
            from types import MappingProxyType

            original_mapping = (
                code.host.Model._bind_aliases.__globals__
                if alias_form == "method"
                else code.host.Model.__init__.__wrapped__.__globals__
            )
            # Host-side edits cannot silently change or remove declared aliases.
            saved_mapping = original_mapping["ALIASES"]
            original_mapping["ALIASES"] = MappingProxyType({})
            resources = set(runtime._resources)
            with pytest.raises(ValueError, match="Alias mapping differs"):
                code.host.Model(3, 3)
            assert runtime._resources == resources
            original_mapping["ALIASES"] = saved_mapping
    probe = tmp_path / "consume_borrows.py"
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
            a, b = code.host.Model(3, 3), code.host.Model(13, 13)
            a.step(7.0)
            b.step(-1.0)
            np.testing.assert_array_equal(a.alias.to_numpy(), 7 * np.arange(3) + 2)
            np.testing.assert_array_equal(b.alias.to_numpy(), -np.arange(13) + 2)
            assert a.alias._group_owner is not b.alias._group_owner
        print('BORROW_SOURCE_FREE_OK')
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
    assert "BORROW_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("mutation", ["dims['n'] = rows", "dims.clear()"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_borrowed_relation_alias_checks_actual_host_mapping(tmp_path, monkeypatch, mutation):
    source = BORROWED_FIELDS_SOURCE.replace("n: int, m: int):", "n: int, m: int, corrupt=False):")
    source = source.replace(
        "        scope.borrow('alias', self.values",
        "        dims = {'n': cols}\n        if corrupt:\n            " + mutation
        + "\n        scope.borrow('alias', self.values",
    ).replace("dimensions={'n': cols}", "dimensions=dims")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(7, 7)
        model.step(3.0)
        np.testing.assert_array_equal(model.alias.to_numpy(), 3 * np.arange(7) + 2)
        resources = set(runtime._resources)
        with pytest.raises(ValueError, match="Borrowed (dimensions|target relation)"):
            code.host.Model(7, 7, True)
        assert runtime._resources == resources
        model.clear()


@pytest.mark.parametrize(
    "before,after,diagnostic",
    [
        ("self.values, source_scope", "unknown, source_scope", "unmodified constructor parameter"),
        ("source_scope=True", "source_scope=False", "source_scope=True"),
        ("source_scope=True", "source_scope=True, external=True", "source_scope=True"),
        ("{'n': cols}", "{'unknown': cols}", "allocation namespace"),
        ("{'n': cols}", "{'n': m}", "declaration namespace"),
        ("scope.borrow('alias'", "scope.borrow('values'", "replace an existing"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_borrowed_fields_reject_unproven_sources(tmp_path, monkeypatch, before, after, diagnostic):
    package = _source_package(tmp_path, monkeypatch, BORROWED_FIELDS_SOURCE.replace(before, after))
    with pytest.raises((ti.aot.PackageExportError, ValueError), match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_constructor_calls_parameterized_resource_group_method(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int, seed: int):
        self.n = n
        self.prepare(seed)
    def prepare(self, seed: int):
        with resource_group(self, 'state', initialization='zero') as scope:
            scope.values = scope.field(ti.i32, shape=scope.dim('n'))
        self.values.fill(seed)
    @ti.kernel
    def step(self, delta: ti.i32):
        for i in self.values:
            self.values[i] += delta * (i + 1)
"""
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    original = package.Model(7, 3)
    original.step(2)
    expected = original.values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(7, 3), code.host.Model(11, -5)
        a.step(2)
        b.step(4)
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        np.testing.assert_array_equal(b.values.to_numpy(), -5 + 4 * (np.arange(11) + 1))


@pytest.mark.parametrize('nested', ['raw', 'recursive'])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_grouped_constructor_keeps_nested_allocation_checks(tmp_path, monkeypatch, nested):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.prepare(n)
    def prepare(self, n):
        with resource_group(self, 'state', initialization='zero') as scope:
            scope.values = scope.field(ti.i32, shape=scope.dim('n'))
        self.forward()
    def forward(self):
        self.hidden()
    def hidden(self):
        self.other = ti.field(ti.i32, shape=self.n)
    @ti.kernel
    def step(self):
        for i in self.values:
            self.values[i] = i
"""
    if nested == 'recursive':
        source = source.replace('self.other = ti.field(ti.i32, shape=self.n)', 'self.prepare(self.n)')
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match='[Cc]onstruction'):
        ti.aot.export_package(package, tmp_path / 'sdk')
    assert not (tmp_path / 'sdk').exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_typed_grid_uses_supplied_field_or_owned_default(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
Grid = ti.types.ndarray(dtype=ti.types.vector(3, ti.f32), ndim=1)
@ti.data_oriented
class Model:
    def __init__(self, count):
        self.count = count
        scope = ti.experimental.ResourceScope(self)
        count = scope.dim("count")
        scope.source = scope.vector_field(3, ti.f32, shape=count)
        scope.output = scope.vector_field(3, ti.f32, shape=count)

    @ti.kernel
    def copy(self, source: ti.template()):
        for i in range(self.count):
            self.output[i] = source[0] + i

    def step(self, source: Grid = None):
        field = self.source if source is None else source
        self.copy(field)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package, sdk, arch=ti.cpu, artifact_format="unified-bc-library")

    def check(constructor):
        first, second = constructor(2), constructor(5)
        for number in (1, 4):
            first.source.fill(number)
            second.source.fill(2 * number)
            first.step()
            second.step(first.source)
            for model in (first, second):
                expected = np.repeat((number + np.arange(model.count))[:, None], 3, axis=1)
                np.testing.assert_array_equal(model.output.to_numpy(), expected)
            second.step()
            expected = np.repeat((2 * number + np.arange(5))[:, None], 3, axis=1)
            np.testing.assert_array_equal(second.output.to_numpy(), expected)


    check(package.Model)
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        check(code.host.Model)


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("templated", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_fixed_subclass_without_inherited_diagnostics(tmp_path, monkeypatch, direct, templated):
    source = """
import taichi_forge as ti

@ti.data_oriented
class Base:
    def __init__(self, enabled):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False, True))
        scope.value_out = scope.field(ti.i32, shape=())
        if self.enabled:
            scope.history = scope.field(ti.i32, shape=())

    @ti.kernel
    def write(self, value: ti.i32):
        self.value_out[None] = value

    @ti.kernel
    def record(self):
        self.history[None] = self.value_out[None]

@ti.data_oriented
class Child(Base):
    def __init__(self):
        self.enabled = False
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False,))
        scope.value_out = scope.field(ti.i32, shape=())
        if self.enabled:
            scope.history = scope.field(ti.i32, shape=())
"""
    if direct:
        source += """
    @ti.kernel
    def record(self):
        self.history[None] = self.value_out[None]
"""
    if templated:
        source = source.replace("def record(self):", "def record(self, offset: ti.template()):")
        source = source.replace("= self.value_out[None]", """= self.value_out[None] + offset

    def save(self):
        self.record(3)""")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Base, Child\n")
    sdk = tmp_path / "sdk"
    if direct:
        with pytest.raises(ti.aot.PackageExportError, match="no admissible"):
            ti.aot.export_package(package, sdk, arch=ti.cpu, artifact_format="unified-bc-library")
        return
    ti.aot.export_package(package, sdk, arch=ti.cpu, artifact_format="unified-bc-library")
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, sdk) as loaded:
        base, child = loaded.host.Base(True), loaded.host.Child()
        base.write(7)
        if templated:
            base.save()
        else:
            base.record()
        assert base.history[None] == (10 if templated else 7)
        child.write(11)
        assert child.value_out[None] == 11
        assert not hasattr(child, "history")
        with pytest.raises(ValueError, match="missing or ambiguous"):
            if templated:
                child.save()
            else:
                child.record()


@pytest.mark.parametrize("case", ("direct", "repeated", "shadowed", "opaque_condition"))
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_derived_constructor_calls_inherited_allocation_without_base_constructor(tmp_path, monkeypatch, case):
    base = """
import taichi_forge as ti
@ti.data_oriented
class Base:
    def __init__(self, n, m):
        self.n = n
        self.m = m
        self._allocate_grid()
        own = ti.experimental.ResourceScope(self)
        own.base_status = own.field(ti.i32, shape=own.dim("m"))

    def _allocate_grid(self):
        group = ti.experimental.ResourceScope(self)
        group.grid = group.field(ti.f32, shape=group.dim("n"))

    @ti.kernel
    def advance(self, delta: ti.f32):
        for i in range(self.n):
            self.grid[i] += (1 + i) * delta
"""
    derived = """
from .base import Base
class Model(Base):
    def __init__(self, n):
        self.n = n
        self._allocate_grid()
        scope = ti.experimental.ResourceScope(self)
        scope.status = scope.field(ti.i32, shape=())
    @ti.kernel
    def read_status(self) -> ti.i32:
        return self.status[None]
"""
    derived = "import taichi_forge as ti\n" + derived
    if case == "repeated":
        derived = derived.replace("        self._allocate_grid()", "        self._allocate_grid()\n        self._allocate_grid()")
    elif case == "shadowed":
        derived = derived.replace("        self._allocate_grid()", "        self._allocate_grid = lambda: None\n        self._allocate_grid()")
    elif case == "opaque_condition":
        derived = derived.replace("        self._allocate_grid()", "        if n > 3:\n            self._allocate_grid()")
    package = _source_package(tmp_path, monkeypatch, derived, extra_modules={"base": base})
    if case != "direct":
        with pytest.raises(ti.aot.PackageExportError, match="one call site|ordinary self-only construction call"):
            ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cpu, artifact_format="unified-bc-library")
        return
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package, sdk, arch=ti.cpu, artifact_format="unified-bc-library")

    def check(constructor):
        for n in (2, 5):
            owner = constructor(n)
            assert not hasattr(owner, "base_status")
            owner.status[None] = n
            assert owner.read_status() == n
            owner.grid.fill(1)
            owner.advance(3)
            np.testing.assert_array_equal(owner.grid.to_numpy(), 1 + 3 * np.arange(1, n + 1))

    check(package.Model)
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        check(code.host.Model)


@pytest.mark.parametrize("declaration", ("Final[int] = 2", "int = 2", "Final[list] = [2]"))
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_template_selection_accepts_only_final_scalars(tmp_path, monkeypatch, declaration):
    source = """
from typing import Final
import taichi_forge as ti
KIND: DECLARATION
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.output = scope.field(ti.i32, shape=scope.dim("n"))
    @ti.kernel
    def update(self, kind: ti.template()):
        for i in range(self.n):
            self.output[i] = i + ti.static(kind)
    def advance(self):
        self.update(KIND)
""".replace("DECLARATION", declaration)
    package = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "sdk"
    if declaration != "Final[int] = 2":
        with pytest.raises(ti.aot.PackageExportError, match="unproven template input|definition-proven"):
            ti.aot.export_package(package, sdk, arch=ti.cpu, artifact_format="unified-bc-library")
        return
    ti.aot.export_package(package, sdk, arch=ti.cpu, artifact_format="unified-bc-library")
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        solver = code.host.Model(3)
        solver.advance()
        np.testing.assert_array_equal(solver.output.to_numpy(), [2, 3, 4])
