"""Allocation helpers, name sources and optional storage."""

import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import CONDITIONAL_LAYOUT_SOURCE


def _allocation_helper_source(method=False):
    source = CONDITIONAL_LAYOUT_SOURCE.replace(
        "        if self.second:\n            scope.other = scope.field(ti.f32, shape=scope.dim('m'))",
        "        def optional_field(dtype, shape):\n"
        "            return scope.field(dtype, shape=shape) if self.second else None\n"
        "        scope.other = optional_field(shape=scope.dim('m'), dtype=ti.f32)",
    )
    if method:
        source = source.replace("@ti.data_oriented\nclass Model:", """class ResourceMixin:
    def allocate(self, field, resources):
        extent = resources.dim('m')
        resources.other = field(ti.f32, extent)
@ti.data_oriented
class Model(ResourceMixin):""").replace(
            "scope.other = optional_field(shape=scope.dim('m'), dtype=ti.f32)",
            "self.allocate(optional_field, scope)",
        )
    return source


@pytest.mark.parametrize("change", ["escape", "rebound", "side_effect", "override", "receiver"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_allocation_helpers_reject_unproven_forwarding(tmp_path, monkeypatch, change):
    source = _allocation_helper_source(method=True)
    if change == "escape":
        source = source.replace("        self.allocate(", "        self.saved = optional_field\n        self.allocate(")
    elif change == "rebound":
        source = source.replace("        self.allocate(", "        optional_field = None\n        self.allocate(")
    elif change == "side_effect":
        source = source.replace("        extent = resources.dim", "        self.changed = 1\n        extent = resources.dim")
    elif change == "override":
        source += "\nclass Derived(Model):\n    def allocate(self, field, resources):\n        pass\n"
    elif change == "receiver":
        source = source.replace("        self.allocate(", "        self.allocate = None\n        self.allocate(")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="[Aa]llocation|reassigned"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("placement", ["implicit", "conditional", "declarations", "expression", "helper", "methodhelper"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_conditional_dense_layouts_share_code_and_native_rules(tmp_path, monkeypatch, placement):
    import itertools
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source = CONDITIONAL_LAYOUT_SOURCE
    if placement == "conditional":
        source = source.replace(
            "if self.second:", "if self.second:\n            other_cells = scope.dense(ti.i, scope.dim('m'))"
        )
    if placement == "conditional":
        source = source.replace("shape=scope.dim('m'))", "shape=scope.dim('m'), placement=other_cells)")
        source = source.replace(
            "other_cells = scope.dense(ti.i, scope.dim('m'))",
            "other_count, = (scope.dim(name) for name in ('m',))\n            other_cells = scope.dense(ti.i, other_count)",
        )
    if placement == "declarations":
        source = source.replace(
            "        scope.static('first', choices=(False, True))\n        scope.static('second', choices=(False, True))",
            "        for name in ('first', 'second'):\n            scope.static(name, choices=(False, True))\n"
            "        self.last_declared = name",
        )
    if placement == "expression":
        source = source.replace(
            "        if self.first:\n            scope.extra = scope.vector_field(3, ti.f32, shape=scope.dim('n'), placement=cells)",
            "        scope.extra = scope.vector_field(3, ti.f32, shape=scope.dim('n'), placement=cells) if self.first else None",
        ).replace(
            "        if self.second:\n            scope.other = scope.field(ti.f32, shape=scope.dim('m'))",
            "        scope.other = scope.field(ti.f32, shape=scope.dim('m')) if self.second else None",
        )
    if placement in ("helper", "methodhelper"):
        source = _allocation_helper_source(method=placement == "methodhelper")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == (35 if placement.endswith("helper") else 13 if placement == "expression" else 12)
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["field_groups"]) == 1  # one conditional topology, not four layout products
    assert sorted(len(family["variants"]) for family in manifest["entry_families"].values()) == [2, 2]
    assert all(len(family["domain"]) == 1 for family in manifest["entry_families"].values())
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        code = [item for item in archive.infolist() if item.filename.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]
        assert len(code) == 6  # common + two per actual static dependency + public entry
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        instances = []
        for first, second in itertools.product((False, True), repeat=2):
            # A disabled branch must not evaluate its invalid, unused extent.
            m = 5 if second or placement.endswith("helper") else -3
            original, current = package.Model(7, m, first, second), loaded.host.Model(7, m, first, second)
            if placement == "declarations":
                assert original.last_declared == current.last_declared == "second"
            instances.append(current)
            for instance in (original, current):
                instance.first_step()
                instance.second_step()
                instance.common(2.0)
            for name in ("values", "extra", "other"):
                left, right = getattr(original, name), getattr(current, name)
                if left is None:
                    assert right is None
                else:
                    np.testing.assert_array_equal(right.to_numpy(), left.to_numpy())
            root = ti.lang.impl.get_runtime().prog.get_snode_root(original.values.snode.ptr.get_snode_tree_id())
            assert current.values._group_owner.layout["nodes"] == _compiled_nodes(root)
        assert len({id(instance.values._group_owner) for instance in instances}) == 4
        assert instances[0].values._group_owner.nbytes < instances[-1].values._group_owner.nbytes
        builder = loaded.module("definition_fixture.model").ti.graph.GraphBuilder()
        builder.dispatch(instances[-1].first_step)
        with builder.compile().bind({}) as prepared:
            instances[0].tree.destroy()
            prepared.run()
        instances[-1].first = False
        with pytest.raises(ValueError, match="layout configuration changed"):
            instances[-1].common(1.0)
        with pytest.raises(ValueError, match="layout configuration changed"):
            builder.dispatch(instances[-1].common)
        instances[1].first = True
        with pytest.raises(ValueError, match="layout configuration changed"):
            instances[1].first_step()
        resources = set(runtime._resources)
        with pytest.raises((ValueError, RuntimeError)):
            loaded.host.Model(7, -3, False, True)
        if placement.endswith("helper"):
            # The call's argument is evaluated before entering its disabled
            # helper body, unlike a direct conditional Field expression.
            with pytest.raises((ValueError, RuntimeError)):
                loaded.host.Model(7, -3, False, False)
        assert set(runtime._resources) == resources
    probe = tmp_path / "consume_conditional.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'definition_fixture','taichi','taichi_forge'}:
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a,b=code.host.Model(3,-1,False,False),code.host.Model(19,11,True,True)
            a.common(2.0)
            b.common(-1.0)
            b.first_step()
            b.second_step()
            np.testing.assert_array_equal(a.values.to_numpy(),2*(np.arange(3)+1))
            np.testing.assert_array_equal(b.values.to_numpy(),-(np.arange(19)+1))
            np.testing.assert_array_equal(b.other.to_numpy(),3*np.arange(11))
            assert a.extra is None and a.other is None
            a.tree.destroy()
            b.common(4.0)
        print('CONDITIONAL_LAYOUT_OK')
    """).replace("Model(3,-1", "Model(3,1" if placement.endswith("helper") else "Model(3,-1"),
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
    assert "CONDITIONAL_LAYOUT_OK" in result.stdout


@pytest.mark.parametrize(
    "change, diagnostic",
    [
        ("missing_declaration", "unconditional declared boolean"),
        ("kernel_only", "unconditional declared boolean"),
        ("empty_placement", "requires a member whenever its branch is active"),
        ("escaped_dimension", "Dimension alias must remain within its declaration branch"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_layouts_reject_unproven_guards(tmp_path, monkeypatch, change, diagnostic):
    source = CONDITIONAL_LAYOUT_SOURCE
    if change == "missing_declaration":
        source = source.replace("scope.static('first', choices=(False, True))", "pass")
    elif change == "kernel_only":
        source = source.replace("'first', choices=(False, True)", "'first', choices=(False, True), kernel_only=True")
    elif change == "empty_placement":
        source = source.replace(
            "if self.second:", "other_cells = scope.dense(ti.i, scope.dim('m'))\n        if self.second:"
        )
        source = source.replace("shape=scope.dim('m'))", "shape=scope.dim('m'), placement=other_cells)")
    elif change == "escaped_dimension":
        source = source.replace("if self.first:", "if self.first:\n            only_here = scope.dim('n')")
        source = source.replace(
            "self.tree = fields.finalize()",
            "scope.invalid = scope.field(ti.f32, shape=only_here)\n        self.tree = fields.finalize()",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_required_field_restricts_only_its_entry(tmp_path, monkeypatch):
    source = CONDITIONAL_LAYOUT_SOURCE.replace("if ti.static(self.first):", "if ti.static(True):")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        on = code.host.Model(7, 9, True, False)
        on.first_step()
        np.testing.assert_array_equal(on.extra.to_numpy(), np.arange(7)[:, None] + np.arange(3))
        off = code.host.Model(7, 9, False, False)
        off.common(3.0)
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            off.first_step()
        np.testing.assert_array_equal(off.values.to_numpy(), 3.0 * np.arange(1, 8))
        on.first_step()
        np.testing.assert_array_equal(on.extra.to_numpy(), np.arange(7)[:, None] + np.arange(3))


@pytest.mark.parametrize("names", ["('first', 'first')", "tuple(('first', 'second'))", "('first', n)"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_declaration_loops_require_fixed_distinct_names(tmp_path, monkeypatch, names):
    source = CONDITIONAL_LAYOUT_SOURCE.replace(
        "        scope.static('first', choices=(False, True))\n        scope.static('second', choices=(False, True))",
        f"        for name in {names}:\n            scope.static(name, choices=(False, True))",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="fixed literal names"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("case", ["mutable", "parameter", "local", "duplicate", "descriptor"])
def test_package_declaration_name_sources_require_fixed_module_tuples(tmp_path, monkeypatch, case):
    source = "NAMES = ('first', 'second')\n" + CONDITIONAL_LAYOUT_SOURCE
    source = source.replace(
        "        scope.static('first', choices=(False, True))\n        scope.static('second', choices=(False, True))",
        "        for name in NAMES:\n            scope.static(name, choices=(False, True))",
    )
    if case == "mutable":
        source = source.replace("NAMES = ('first', 'second')", "NAMES = ['first', 'second']")
    elif case == "duplicate":
        source = source.replace("NAMES = ('first', 'second')", "NAMES = ('first', 'first')")
    elif case == "local":
        source = source.replace(
            "        for name in NAMES:", "        NAMES = ('first', 'second')\n        for name in NAMES:"
        )
    elif case == "parameter":
        source = source.replace("def __init__(self,", "def __init__(self, NAMES,")
    else:
        source = """
class Hidden:
    @property
    def names(self):
        raise AssertionError('a declaration must not evaluate this descriptor')
holder = Hidden()
""" + source
        source = source.replace("for name in NAMES:", "for name in holder.names:")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="fixed literal names"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("model_name", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_literal_member_names_keep_values_dynamic(tmp_path, monkeypatch, model_name):
    source = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, mask: int, shift: int):
        global constructors
        constructors += 1
        self.n, self.key_mask, self.key_shift = n, mask, shift
        scope = ti.experimental.ResourceScope(self)
        for name in ('key',):
            scope.value(f'{name}_mask', ti.u32, affects_plan=True)
            scope.value(f'{name}_shift', ti.i32, affects_plan=True)
        scope.data = scope.field(ti.u32, shape=scope.dim('n'))
    @ti.kernel
    def step(self, seed: ti.u32):
        for i in self.data:
            self.data[i] = ((seed + ti.cast(i, ti.u32)) & self.key_mask) << self.key_shift
"""
    if model_name:
        source = source.replace("f'{name}_mask'", "f'{name}_{n}_mask'")
    package = _source_package(tmp_path, monkeypatch, source)
    if model_name:
        with pytest.raises(ti.aot.PackageExportError, match="literal attribute name"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert sys.modules["definition_fixture.model"].constructors == 0
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sum(e.get("definition") == "definition_fixture.model.Model.step" for e in manifest["entries"].values()) == 1
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7, 0xFFFFFFFF, 0), library.host.Model(19, 0xF, 3)
        for model, n, mask, shift in ((a, 7, 0xFFFFFFFF, 0), (b, 19, 0xF, 3)):
            for _ in range(2):
                model.step(0x80000001)
            expected = ((np.arange(n, dtype=np.uint32) + np.uint32(0x80000001)) & np.uint32(mask)) << shift
            np.testing.assert_array_equal(model.data.to_numpy(), expected)
        a.key_mask, a.key_shift = 7, 1
        a.step(2)
        np.testing.assert_array_equal(a.data.to_numpy(), ((np.arange(7) + 2) & 7) << 1)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, vk_api_version="1.3")
def test_package_kernel_only_plan_guards_follow_dispatch(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n, self.mask, self.steps = n, 15, 2
        scope = ti.experimental.ResourceScope(self)
        scope.value('mask', ti.i32, affects_plan=True, kernel_only=True)
        scope.value('steps', ti.i32, affects_plan=True)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    @ti.kernel
    def fill(self):
        for i in range(self.n):
            self.out[i] = i
    @ti.kernel
    def masked(self):
        for i in range(self.n):
            self.out[i] = i & self.mask
    def graph(self, use_mask: bool):
        builder = ti.graph.GraphBuilder()
        if use_mask:
            builder.dispatch(self.masked, template_args={'self': self})
        else:
            builder.dispatch(self.fill, template_args={'self': self})
        return builder.compile()
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch,
                                     artifact_format="bc-library" if ti.cfg.arch == ti.cuda else None)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(19)
        unmasked, masked = model.graph(False), model.graph(True)
        model.mask = 3
        unmasked.run({})
        np.testing.assert_array_equal(model.out.to_numpy(), np.arange(19))
        with pytest.raises(ValueError, match="mask"):
            masked.run({})
        model.graph(True).run({})
        np.testing.assert_array_equal(model.out.to_numpy(), np.arange(19) & 3)
        model.steps = 4
        with pytest.raises(ValueError, match="steps"):
            unmasked.run({})


def _optional_layout_source():
    source = CONDITIONAL_LAYOUT_SOURCE
    for flag, field in (("first", "extra"), ("second", "other")):
        source = source.replace(f"        scope.static('{flag}', choices=(False, True))\n", "")
        source = source.replace(f"if self.{flag}:", f"if {flag}:")
        source = source.replace(f"if ti.static(self.{flag}):", f"if ti.static(self.{field} is not None):")
    source = source.replace(
        "        if second:",
        "        else:\n            scope.record('extra', None, optional=True)\n        if second:",
    )
    source = source.replace(
        "        self.tree = fields.finalize()",
        "        else:\n            scope.record('other', None, optional=True)\n        self.tree = fields.finalize()",
    )
    constructor = source[source.index("    def __init__") : source.index("    @ti.kernel")]
    # The original method object first compiles against an always-present
    # declaration. A later optional receiver must not reuse that presence fact.
    always = source.replace("class Model:", "class Always:").replace("        self.extra = self.other = None\n", "")
    for flag, field in (("first", "extra"), ("second", "other")):
        always = always.replace(f"        if {flag}:\n            scope.{field}", f"        scope.{field}")
        always = always.replace(f"        else:\n            scope.record('{field}', None, optional=True)\n", "")
    return always + "\nclass Model(Always):\n" + constructor


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_optional_fields_infer_presence_without_new_declarations(tmp_path, monkeypatch):
    import itertools

    package = _source_package(tmp_path, monkeypatch, _optional_layout_source())
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 13
    assert sys.modules["definition_fixture.model"].constructors == 0
    families = manifest["entry_families"]
    assert sorted(len(family["variants"]) for family in families.values()) == [2, 2]
    assert all(len(family["domain"]) == 1 for family in families.values())
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([item for item in archive.infolist() if item.filename.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]) == 6
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        for first, second in itertools.product((False, True), repeat=2):
            original, current = package.Model(7, 5, first, second), loaded.host.Model(7, 5, first, second)
            for owner in (original, current):
                owner.first_step()
                owner.second_step()
                owner.common(4.0)
            for field in ("values", "extra", "other"):
                expected, actual = getattr(original, field), getattr(current, field)
                if expected is None:
                    assert actual is None
                else:
                    np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
        resources = set(runtime._resources)
        with pytest.raises(ValueError, match="requires a boolean"):
            loaded.host.Model(7, 5, 1, False)
        assert resources == set(runtime._resources)
    probe = tmp_path / "consume_optional.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'definition_fixture','taichi','taichi_forge'}:
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a,b=code.host.Model(3,-1,False,False),code.host.Model(19,11,True,True)
            a.first_step()
            b.first_step()
            a.second_step()
            b.second_step()
            np.testing.assert_array_equal(a.values.to_numpy(),20)
            np.testing.assert_array_equal(b.other.to_numpy(),3*np.arange(11))
            assert a.extra is None and a.other is None
            a.tree.destroy()
            b.common(4.0)
            np.testing.assert_array_equal(b.values.to_numpy(),4*(np.arange(19)+1))
        print('OPTIONAL_LAYOUT_OK')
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
    assert "OPTIONAL_LAYOUT_OK" in result.stdout


@pytest.mark.parametrize("change", ["wrong_absence", "mutated_parameter", "unknown_domain"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_fields_reject_ambiguous_presence(tmp_path, monkeypatch, change):
    source = _optional_layout_source()
    if change == "wrong_absence":
        source = source.replace(
            "scope.record('extra', None, optional=True)", "scope.record('different', None, optional=True)"
        )
    elif change == "mutated_parameter":
        source = source.replace("        if first:", "        first = not first\n        if first:")
    else:
        source = source.replace("first: bool", "first")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="unconditional declared boolean"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_fields_reuse_explicit_and_negated_presence(tmp_path, monkeypatch):
    source = _optional_layout_source()
    constructor = source.index("class Model(Always)")
    source = source[:constructor] + source[constructor:].replace(
        "        if first:", "        scope.static('first', choices=(False, True))\n        if not self.first:"
    ).replace("        if second:", "        scope.static('second', choices=(False, True))\n        if self.second:")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 13
    assert not any("presence_parameter" in item for owner in manifest["owners"].values() for item in owner.values())
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        a, b = loaded.host.Model(3, 2, False, False), loaded.host.Model(7, 5, True, True)
        a.first_step()
        b.first_step()
        assert b.extra is None
        np.testing.assert_array_equal(b.values.to_numpy(), 10)
        np.testing.assert_array_equal(a.extra.to_numpy(), np.arange(3)[:, None] + np.arange(3)[None, :])
