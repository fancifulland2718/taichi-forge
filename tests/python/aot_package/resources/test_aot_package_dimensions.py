"""Conditional contexts, loop allocation and dimension relations."""

from pathlib import Path
import subprocess
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _device_code, _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import _resource_context_fixture

CONDITIONAL_CONTEXT_SOURCE = """
import taichi_forge as ti
from resource_contexts import resource_group, read_events
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int, first=False, second=False):
        global constructors
        constructors += 1
        self.n, self.m = n, m
        self.first, self.second = first, second
        self.a = self.b = None
        if self.first:
            with resource_group(self, 'a', initialization='zero') as scope:
                n = scope.dim('n')
                scope.a = scope.field(ti.i32, shape=n)
        if self.second:
            with resource_group(self, 'b', initialization='zero') as scope:
                scope.b = scope.field(ti.i32, shape=scope.dim('m'))
        with resource_group(self, 'base', initialization='zero') as scope:
            scope.static('first', choices=(False, True))
            scope.static('second', choices=(False, True))
            scope.total = scope.field(ti.i32, shape=())
    @ti.kernel
    def common(self):
        self.total[None] += 1
    @ti.kernel
    def first_step(self):
        self.total[None] += 2
        if ti.static(self.first):
            for i in self.a:
                self.a[i] += 3
    @ti.kernel
    def second_step(self):
        self.total[None] += 4
        if ti.static(self.second):
            for i in self.b:
                self.b[i] += 5
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_contexts_prepare_only_enabled_native_groups(tmp_path, monkeypatch):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=CONDITIONAL_CONTEXT_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["field_groups"]) == 3
    # Each conditional step has one body with its own nullable storage input.
    entries = manifest["entries"]
    names = sorted(e["definition"].split(".")[-1] for e in entries.values())
    assert names == ["available_without_a_test", "common", "first_step", "second_step"]
    for flag, member in (("first", "a"), ("second", "b")):
        (entry,) = [e for e in entries.values() if e["definition"].endswith(f".Model.{flag}_step")]
        captures = {c["name"]: c for c in entry["captures"]}
        assert set(captures) == {"total", flag, member}
        assert tuple(captures[member]["nullable_boolean"]) == (flag,)
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        kernels = [Path(n).stem for n in _device_code(archive, (".ll", ".bc"))]
        assert sorted(kernels) == sorted(entries)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        instances = []
        for first, second in ((False, False), (True, False), (False, True), (True, True)):
            # Inactive group extents are deliberately invalid and never evaluated.
            n, m = (3 if first else -17), (19 if second else -29)
            original = package.Model(n, m, first, second)
            original.common()
            original.first_step()
            original.second_step()
            current = code.host.Model(n, m, first, second)
            instances.append(current)
            assert len(current._forge_package_field_groups) == 1 + first + second
            assert (current.a is not None) is first and (current.b is not None) is second
            current.common()
            current.first_step()
            current.second_step()
            for name in ("total", "a", "b"):
                field = getattr(current, name)
                if field is not None:
                    expected = getattr(original, name)
                    np.testing.assert_array_equal(field.to_numpy(), expected.to_numpy())
                    root = ti.lang.impl.get_runtime().prog.get_snode_root(expected.snode.ptr.get_snode_tree_id())
                    assert field._group_owner.layout["nodes"] == _compiled_nodes(root)
        instances[-1].a._group_owner.close()
        instances[-1].common()
        instances[-1].second_step()
        np.testing.assert_array_equal(instances[-1].b.to_numpy(), 10)
        instances[1].first_step()
        np.testing.assert_array_equal(instances[1].a.to_numpy(), 6)


@pytest.mark.parametrize("change", ["missing", "conditional_domain", "reassign_extent", "loop"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_contexts_reject_unproven_domains(tmp_path, monkeypatch, change):
    model = CONDITIONAL_CONTEXT_SOURCE
    if change == "missing":
        model = model.replace("            scope.static('first', choices=(False, True))", "            pass")
    elif change == "conditional_domain":
        model = model.replace(
            "            scope.static('first', choices=(False, True))",
            "            if self.first:\n                scope.static('first', choices=(False, True))",
        )
    elif change == "reassign_extent":
        model = model.replace(
            "                n = scope.dim('n')", "                n = scope.dim('n')\n                n = 9"
        )
    else:
        model = model.replace("        if self.first:", "        for ignored in (1,):", 1)
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    with pytest.raises(ti.aot.PackageExportError, match="declared boolean|declared dimensions|conditional branches"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_direct_scoped_field_aliases_preserve_original_storage(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        with resource_group(self, 'state', initialization='zero') as scope:
            scope.values = scope.field(ti.i32, shape=scope.dim('n'))
            scope.alias = scope.values
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.alias:
            self.alias[i] = i + bias
"""
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    normal = package.Model(7)
    normal.step(4)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7), code.host.Model(19)
        assert a.values is a.alias
        a.step(4)
        np.testing.assert_array_equal(a.values.to_numpy(), normal.values.to_numpy())
        np.testing.assert_array_equal(b.values.to_numpy(), 0)
        a.tree.destroy()
        b.step(-3)
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(19) - 3)
    probe = tmp_path / "consume_scope_alias.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3), code.host.Model(11)
            assert a.values is a.alias
            a.step(5); b.step(-1)
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 5)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(11) - 1)
        print('SCOPE_ALIAS_OK')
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
    assert "SCOPE_ALIAS_OK" in result.stdout


@pytest.mark.parametrize("conditional", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_direct_scope_alias_requires_a_present_declared_source(tmp_path, monkeypatch, conditional):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n, enabled):
        self.n, self.enabled = n, enabled
        with resource_group(self, 'state', initialization='zero') as scope:
            scope.static('enabled', choices=(False, True))
            scope.header = scope.field(ti.i32, shape=())
            if self.enabled:
                scope.values = scope.field(ti.i32, shape=scope.dim('n'))
            scope.alias = scope.values
    @ti.kernel
    def step(self):
        for i in self.alias:
            self.alias[i] = i
"""
    if not conditional:
        source = source.replace("scope.alias = scope.values", "scope.alias = scope.missing")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match="presence guards|ResourceScope use"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


FIELD_LOOP_SOURCE = """
import taichi_forge as ti
from resource_contexts import resource_group, read_events
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        with resource_group(self, 'state', initialization='zero') as scope:
            cells = scope.dense(ti.i, scope.dim('n'))
            for name in ('values', 'weights'):
                setattr(scope, name, scope.field(ti.i32, shape=scope.dim('n'), placement=cells))
            self.last_member = name
            for name in ('vectors', 'unused_vectors'):
                setattr(scope, name, scope.vector_field(3, ti.f32, shape=scope.dim('n'), placement=cells))
            self.last_vector = name
    @ti.kernel
    def step(self):
        for i in self.values:
            self.values[i] += 1
            self.vectors[i] = ti.Vector([i, 2 * i, 3 * i])
"""


@pytest.mark.parametrize("before", [True, False])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_resource_loop_normalization_starts_at_scope_binding(tmp_path, monkeypatch, before):
    source = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, labels=None):
        global constructors
        constructors += 1
        self.n = n
        for name, value in (labels or {}).items():
            setattr(self, name, value)
        self = ti.experimental.ResourceScope(self, initialization='zero')
        for name in ('values', 'weights'):
            setattr(self, name, self.field(ti.i32, shape=self.dim('n')))
    @ti.kernel
    def step(self):
        for i in self.values:
            self.values[i] += i + 1
"""
    if not before:
        binding = "        self = ti.experimental.ResourceScope(self, initialization='zero')\n"
        source = source.replace(binding, "").replace("        for name, value", binding + "        for name, value")
    package = _source_package(tmp_path, monkeypatch, source)
    if not before:
        with pytest.raises(ti.aot.PackageExportError, match="Field-name loop|ResourceScope|Fixed Field rows"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert sys.modules["definition_fixture.model"].constructors == 0
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    original = package.Model(7, {"label": "jit"})
    original.step()
    assert original.label == "jit"
    host = (tmp_path / "sdk/host/model.py").read_text()
    assert "setattr(self, name, value)" in host
    assert "labels" in host
    with (
        Runtime(manifest["target"]) as runtime,
        load_package(runtime, tmp_path / "sdk") as code,
    ):
        a = code.host.Model(7, {"label": "aot", "other": 19})
        b = code.host.Model(19, {"label": "independent"})
        assert (a.label, a.other, b.label) == ("aot", 19, "independent")
        a.step()
        np.testing.assert_array_equal(a.values.to_numpy(), original.values.to_numpy())
        np.testing.assert_array_equal(b.values.to_numpy(), 0)
        b.step()
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(1, 20))


@pytest.mark.parametrize(
    "names", ["literal", "prefix", "formatted", "global_tuple", "global_star", "alias", "slice", "dimension_name"]
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_literal_field_name_loops_preserve_layout_and_host_order(tmp_path, monkeypatch, names):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source, prefix = FIELD_LOOP_SOURCE, "" if names == "literal" else "state_"
    if prefix:
        expression = "f'state_{name}'" if names == "formatted" else "'state_' + name"
        source = source.replace("setattr(scope, name,", "setattr(scope, " + expression + ",")
        for name in ("values", "vectors"):
            source = source.replace("self." + name, "self." + prefix + name)
    if names == "global_tuple":
        source = source.replace("constructors = 0", "MEMBERS = ('values', 'weights')\nconstructors = 0")
        source = source.replace("for name in ('values', 'weights'):", "for name in MEMBERS:")
    elif names == "global_star":
        source = source.replace("constructors = 0", "MEMBERS = ('values',)\nconstructors = 0")
        source = source.replace("for name in ('values', 'weights'):", "for name in (*MEMBERS, 'weights'):")
    elif names == "alias":
        source = source.replace(
            "            self.last_member = name",
            """            self.last_member = name
            for name in ('values', 'weights'):
                setattr(scope, f'alias_{name}', getattr(self, 'state_' + name))""",
        )
        source = source.replace("self.state_values[i] += 1", "self.alias_values[i] += 1")
    elif names == "slice":
        source = source.replace(
            "constructors = 0", "MEMBERS = ('before', 'values', 'weights', 'after')\nconstructors = 0"
        )
        source = source.replace("for name in ('values', 'weights'):", "for name in MEMBERS[-3:-1]:")
    elif names == "dimension_name":
        source = source.replace("            cells = scope.dense(ti.i, scope.dim('n'))\n", "")
        source = source.replace(
            "        self.n = n",
            "        self.n = n\n        self.values_capacity = n\n        self.weights_capacity = n\n"
            "        self.vectors_capacity = n\n        self.unused_vectors_capacity = n",
        ).replace("shape=scope.dim('n'), placement=cells", "shape=scope.dim(name + '_capacity')")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["entries"]) == 2
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([n for n in archive.namelist() if n.endswith((".ll", ".bc", ".spv"))]) == 2
    original = package.Model(7)
    original.step()
    root = ti.lang.impl.get_runtime().prog.get_snode_root(
        getattr(original, prefix + "values").snode.ptr.get_snode_tree_id()
    )
    nodes = _compiled_nodes(root)
    expected = np.arange(7)[:, None] * np.arange(1, 4)[None, :]
    np.testing.assert_array_equal(getattr(original, prefix + "vectors").to_numpy(), expected)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7), code.host.Model(19)
        if names == "alias":
            assert original.alias_values is original.state_values
            assert a.alias_values is a.state_values
            assert b.alias_values is b.state_values
        values, vectors = getattr(a, prefix + "values"), getattr(a, prefix + "vectors")
        assert values._group_owner.layout["nodes"] == nodes
        assert a.last_member == original.last_member == "weights"
        assert a.last_vector == original.last_vector == "unused_vectors"
        assert values._group_owner is vectors._group_owner
        a.step()
        b.step()
        np.testing.assert_array_equal(vectors.to_numpy(), expected)
        np.testing.assert_array_equal(getattr(a, prefix + "weights").to_numpy(), 0)
        np.testing.assert_array_equal(getattr(a, prefix + "unused_vectors").to_numpy(), 0)
        a.tree.destroy()
        b.step()
        np.testing.assert_array_equal(getattr(b, prefix + "values").to_numpy(), 2)
    if names in ("global_tuple", "global_star", "alias", "slice", "dimension_name"):
        probe = tmp_path / "consume_member_names.py"
        probe.write_text(
            textwrap.dedent("""
            import importlib.abc, sys
            import numpy as np
            class NoSource(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, NoSource())
            from taichi_forge_runtime.aot import Runtime, load_package
            with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
                a, b = code.host.Model(5), code.host.Model(11)
                a.step(); b.step(); a.step()
                np.testing.assert_array_equal(a.state_values.to_numpy(), 2)
                np.testing.assert_array_equal(b.state_values.to_numpy(), 1)
                np.testing.assert_array_equal(a.state_vectors.to_numpy(), np.arange(5)[:, None] * np.arange(1, 4)[None, :])
                assert a.last_member == 'weights'
            print('MEMBER_NAMES_SOURCE_FREE_OK')
        """),
            encoding="utf8",
        )
        env = _package_runtime_env(resolve=True, no_bytecode=True)
        result = subprocess.run(
            [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "MEMBER_NAMES_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change",
    [
        "dynamic",
        "duplicate",
        "name_use",
        "mangled",
        "shadow",
        "effect",
        "computed",
        "same_name",
        "mutable_names",
        "mutable_expansion",
        "model_expansion",
        "alias_shadow",
        "alias_dynamic",
        "alias_source",
        "slice_bound",
        "slice_stride",
        "dimension_call",
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_name_loops_reject_unproven_declarations(tmp_path, monkeypatch, change):
    model = FIELD_LOOP_SOURCE
    if change == "dynamic":
        model = model.replace("('values', 'weights')", "self.names")
    elif change == "duplicate":
        model = model.replace("('values', 'weights')", "('values', 'values')")
    elif change == "name_use":
        model = model.replace("shape=scope.dim('n'), placement=cells", "shape=name, placement=cells")
    elif change == "dimension_call":
        model = model.replace("shape=scope.dim('n'), placement=cells", "shape=scope.dim(name.upper()), placement=cells")
    elif change == "mangled":
        model = model.replace("('values', 'weights')", "('__values', 'weights')")
    elif change == "shadow":
        model = model.replace("self, n: int):", "self, n: int, setattr=None):")
    elif change == "computed":
        model = model.replace("setattr(scope, name,", "setattr(scope, name.upper(),")
    elif change == "same_name":
        model = model.replace("setattr(scope, name,", "setattr(scope, 'same',")
    elif change == "mutable_names":
        model = model.replace("constructors = 0", "MEMBERS = ['values', 'weights']\nconstructors = 0")
        model = model.replace("for name in ('values', 'weights'):", "for name in MEMBERS:")
    elif change == "mutable_expansion":
        model = model.replace("constructors = 0", "MEMBERS = ['values']\nconstructors = 0")
        model = model.replace("for name in ('values', 'weights'):", "for name in (*MEMBERS, 'weights'):")
    elif change == "model_expansion":
        model = model.replace("for name in ('values', 'weights'):", "for name in (*self.names, 'weights'):")
    elif change.startswith("slice_"):
        model = model.replace("constructors = 0", "MEMBERS = ('values', 'weights')\nconstructors = 0")
        selection = "MEMBERS[:self.n]" if change == "slice_bound" else "MEMBERS[::0]"
        model = model.replace("for name in ('values', 'weights'):", "for name in " + selection + ":")
    elif change.startswith("alias_"):
        model = model.replace(
            "            self.last_member = name",
            """            self.last_member = name
            for name in ('values', 'weights'):
                setattr(scope, f'alias_{name}', getattr(self, name))""",
        )
        if change == "alias_shadow":
            model = model.replace("self, n: int):", "self, n: int, getattr=None):")
        elif change == "alias_dynamic":
            model = model.replace("getattr(self, name)", "getattr(self, self.member)")
        else:
            model = model.replace("getattr(self, name)", "getattr(self.make_source(), name)")
    else:
        model = model.replace(
            "                setattr(scope, name, scope.field",
            "                print(name)\n                setattr(scope, name, scope.field",
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    with pytest.raises(ti.aot.PackageExportError, match="Field-name loop|ResourceScope|Field alias|Borrow"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


SHARED_DIMENSION_RELATION_SOURCE = """
import taichi_forge as ti
from resource_contexts import resource_group
def allocate_first(owner):
    with resource_group(owner, 'first', initialization='zero') as scope:
        count = scope.dim('n')
        scope.values = scope.field(ti.i32, shape=count)
def allocate_second(owner):
    with resource_group(owner, 'second', initialization='zero') as scope:
        count = scope.derived_dim('n', scope.dim('base') + scope.dim('padding'))
        scope.other = scope.field(ti.i32, shape=count)
@ti.data_oriented
class Model:
    def __init__(self, base, padding, wrong=False):
        self.base, self.padding = base, padding
        self.n = base + padding + int(wrong)
        allocate_first(self)
        allocate_second(self)
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.values:
            self.values[i] = i + bias
            self.other[i] = 2 * i - bias
"""


@pytest.mark.parametrize("reverse", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_preparation_helpers_share_dimension_relations(tmp_path, monkeypatch, reverse):
    source = SHARED_DIMENSION_RELATION_SOURCE
    if reverse:
        plain, derived = (
            "count = scope.dim('n')",
            "count = scope.derived_dim('n', scope.dim('base') + scope.dim('padding'))",
        )
        source = (
            source.replace(plain, "COUNT_PLACEHOLDER").replace(derived, plain).replace("COUNT_PLACEHOLDER", derived)
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    normal = package.Model(5, 2)
    normal.step(4)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, 2), code.host.Model(17, 2)
        a.step(4)
        b.step(-3)
        np.testing.assert_array_equal(a.values.to_numpy(), normal.values.to_numpy())
        np.testing.assert_array_equal(a.other.to_numpy(), normal.other.to_numpy())
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(19) - 3)
        before = set(runtime._resources)
        with pytest.raises(ValueError, match="does not match"):
            code.host.Model(3, 2, wrong=True)
        assert set(runtime._resources) == before

    probe = tmp_path / "consume_shared_dimension.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3, 2), code.host.Model(11, 4)
            a.step(5); b.step(-1)
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(5) + 5)
            np.testing.assert_array_equal(b.other.to_numpy(), 2 * np.arange(15) + 1)
        print('SHARED_DIMENSION_OK')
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
    assert "SHARED_DIMENSION_OK" in result.stdout


@pytest.mark.parametrize("cycle", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_preparation_helpers_reject_conflicting_dimension_relations(tmp_path, monkeypatch, cycle):
    source = SHARED_DIMENSION_RELATION_SOURCE.replace(
        "count = scope.dim('n')",
        "count = scope.derived_dim('n', scope.dim('base') + scope.dim('padding'))",
    )
    last = source.index("def allocate_second")
    source = source[:last] + source[last:].replace(
        "count = scope.derived_dim('n', scope.dim('base') + scope.dim('padding'))",
        (
            "count = scope.derived_dim('base', scope.dim('n') - scope.dim('padding'))"
            if cycle
            else "count = scope.derived_dim('n', scope.dim('base') + scope.dim('padding') + 1)"
        ),
    )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match="Cyclic derived|Repeated construction resource"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


EXTENT_RELATION_SOURCE = """
import taichi_forge as ti
effects = []
constructors = 0
LABELS = ('first', 'second', 'third')

def chunk_capacity(jobs, candidates, width=32):
    chunks = (jobs + width - 1) // width + candidates - 1
    if hasattr(jobs, 'minimum'):
        return jobs.minimum(chunks).maximum(1)
    return max(1, min(jobs, chunks))

@ti.data_oriented
class Model:
    def __init__(self, jobs, candidates):
        global constructors
        constructors += 1
        self.jobs, self.candidates = jobs, candidates
        self.capacity = chunk_capacity(jobs, candidates)
        scope = ti.experimental.ResourceScope(self)
        count = scope.derived_dim('capacity', chunk_capacity(scope.dim('jobs'), scope.dim('candidates')))
        scope.values = scope.field(ti.i32, shape=count)
        scope.labels = scope.field(ti.i32, shape=len(LABELS))

    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.values:
            self.values[i] = i + bias
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_extent_relation_helper_preserves_symbolic_counts(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, EXTENT_RELATION_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["entries"]) == 2  # One step plus the existing unimported public root.
    assert "def chunk_capacity" in (tmp_path / "sdk/host/model.py").read_text()
    normal = package.Model(73, 5)
    normal.step(7)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(73, 5), code.host.Model(257, 2)
        assert a.labels.shape == b.labels.shape == (3,)
        a.step(7)
        b.step(-2)
        np.testing.assert_array_equal(a.values.to_numpy(), normal.values.to_numpy())
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(10) - 2)
        a.step(-5)
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(10) - 2)
    probe = tmp_path / "consume_extent_relation.py"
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
            a, b = code.host.Model(97, 3), code.host.Model(1, 1)
            a.step(4)
            b.step(-3)
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(6) + 4)
            np.testing.assert_array_equal(b.values.to_numpy(), [-3])
        print('EXTENT_RELATION_OK')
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
    assert "EXTENT_RELATION_OK" in result.stdout


@pytest.mark.parametrize("change", ["effect", "model", "shadow", "mutable_labels", "shadow_len"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_extent_relation_helper_rejects_unproven_computation(tmp_path, monkeypatch, change):
    source = EXTENT_RELATION_SOURCE
    if change == "effect":
        source = source.replace("    chunks =", "    effects.append(1)\n    chunks =")
    elif change == "model":
        source = source.replace("    chunks =", "    if jobs > 5:\n        return jobs\n    chunks =")
    elif change == "shadow":
        source = source.replace(
            "    return max(1, min(jobs, chunks))",
            "    hasattr = lambda *args: False\n    return max(1, min(jobs, chunks))",
        )
    elif change == "mutable_labels":
        source = source.replace("LABELS = ('first', 'second', 'third')", "LABELS = ['first', 'second', 'third']")
    else:
        source = source.replace("        scope.labels =", "        len = lambda value: 7\n        scope.labels =")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="declared dimension.*algebra"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].effects == []
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


DERIVED_FIELDS_SOURCE = """
import taichi_forge as ti
from resource_factories import declare_extent
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, wrong=False):
        global constructors
        constructors += 1
        self.n = n
        self.work = 2 * n + 1 + int(wrong)
        self.capacity = 1 << (self.work - 1).bit_length()
        scope = ti.experimental.ResourceScope(self)
        work = declare_extent(scope, 'work', 2 * scope.dim('n') + 1)
        scope.dim('work')
        capacity = scope.power_of_two_dim('capacity', work)
        scope.values = scope.field(ti.i32, shape=capacity)

    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.values:
            self.values[i] = i + bias if i < self.work else -1

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'bias', ti.i32),
                         template_args={'self': self})
        return builder.compile()
"""


DERIVED_HELPER_SOURCE = """
effects = []
def declare_extent(scope, name, expression):
    method = getattr(type(scope), 'derived_dim', None)
    return method(scope, name, expression) if method is not None else scope.dim(name)
"""


@pytest.mark.parametrize("forwarded", [False, True, "nested"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_derived_dimensions_preserve_relations_without_model_execution(tmp_path, monkeypatch, forwarded):
    helper = DERIVED_HELPER_SOURCE
    if forwarded == "nested":
        helper += """
def declare_layout(scope):
    size = 2 * scope.dim('n') + 1
    return declare_extent(scope, 'work', size.maximum(1))
"""
    (tmp_path / "resource_factories.py").write_text(textwrap.dedent(helper), encoding="utf8")
    monkeypatch.delitem(sys.modules, "resource_factories", raising=False)
    source = DERIVED_FIELDS_SOURCE
    if forwarded == "nested":
        source = source.replace("import declare_extent", "import declare_layout")
        source = source.replace("declare_extent(scope, 'work', 2 * scope.dim('n') + 1)", "declare_layout(scope)")
    if not forwarded:
        source = source.replace("declare_extent(scope, 'work',", "scope.derived_dim('work',").replace(
            "from resource_factories import declare_extent\n", ""
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 15
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["entries"]) == 2  # One implementation plus the unimported public entry.
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([item for item in archive.infolist() if item.filename.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]) == 2
    assert len(manifest["declaration_factories"]) == int(bool(forwarded))
    assert "from resource_factories import" not in (tmp_path / "sdk/host/model.py").read_text()
    original = package.Model(7)
    original.step(5)
    np.testing.assert_array_equal(original.values.to_numpy(), [*range(5, 20), -1])
    with pytest.raises(ValueError, match="does not match"):
        package.Model(7, wrong=True)
    probe = tmp_path / "consume_derived.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_factories'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3), code.host.Model(19)
            empty = code.host.Model(0)
            empty.step(9)
            np.testing.assert_array_equal(empty.values.to_numpy(), [9])
            a.step(5)
            b.step(-2)
            np.testing.assert_array_equal(a.values.to_numpy(), [*range(5, 12), -1])
            np.testing.assert_array_equal(b.values.to_numpy(), [*range(-2, 37), *([-1] * 25)])
            registered = set(runtime._resources)
            try:
                code.host.Model(7, wrong=True)
            except ValueError as error:
                assert 'does not match' in str(error)
            else:
                raise AssertionError('Incorrect Host dimension relation accepted')
            assert set(runtime._resources) == registered
            graph = a.graph()
            call = graph.bind({'bias': 11})
            a.work += 1
            for operation in (lambda: a.step(2), lambda: graph.bind({'bias': 2})):
                try:
                    operation()
                except ValueError as error:
                    assert 'does not match' in str(error)
                else:
                    raise AssertionError('Mutated derived count accepted')
            call.run()
            np.testing.assert_array_equal(a.values.to_numpy(), [*range(11, 18), -1])
            call.close()
            b.step(4)
            np.testing.assert_array_equal(b.values.to_numpy()[:39], np.arange(39) + 4)
        print('DERIVED_PACKAGE_OK')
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
    assert "DERIVED_PACKAGE_OK" in result.stdout


@pytest.mark.parametrize("change", ["cycle", "effect", "model", "drop", "literal"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_derived_dimension_proof_rejects_unsafe_helpers(tmp_path, monkeypatch, change):
    helper, source = DERIVED_HELPER_SOURCE, DERIVED_FIELDS_SOURCE
    if change == "cycle":
        source = source.replace("2 * scope.dim('n') + 1", "scope.dim('work') + 1")
    elif change == "literal":
        source = source.replace("2 * scope.dim('n') + 1", "3")
    elif change == "effect":
        helper = helper.replace("    method =", "    effects.append(1)\n    method =")
    elif change == "model":
        helper = helper.replace("    method =", "    if scope.n:\n        return scope.dim(name)\n    method =")
    else:
        helper = helper.replace("method(scope, name, expression)", "scope.dim(name)")
    (tmp_path / "resource_factories.py").write_text(textwrap.dedent(helper), encoding="utf8")
    monkeypatch.delitem(sys.modules, "resource_factories", raising=False)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(
        ti.aot.PackageExportError, match="Cyclic derived|factory forwarding is unproven|declared dimension algebra"
    ):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["resource_factories"].effects == []
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()
