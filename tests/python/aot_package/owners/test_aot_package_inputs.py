"""Owner and field arguments, optional presence and declarations."""

import ast
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import (
    BORROWED_FIELDS_SOURCE,
    DECLARED_CHILD_SOURCE,
    FIELD_HELPER_SOURCE,
    OWNER_INPUT_SOURCE,
    TYPED_FIELD_INPUT_SOURCE,
    _borrowed_alias_source,
)
from tests.python.aot_package.support.resources import _resource_context_fixture


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_retire_view_storage_without_closing_its_source(tmp_path, monkeypatch):
    import gc
    import weakref

    package = _source_package(
        tmp_path, monkeypatch, OWNER_INPUT_SOURCE + """
def view_storage():
    return getattr(ti, "package_storage_scope", None)()

def pixels(n):
    return ti.ndarray(ti.f32, shape=n)

@ti.kernel
def copy_color(img: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in img:
        img[i] = 2.0 * i
""", initializer="from .model import Model, view_storage, pixels, copy_color\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        source = code.host.Model(5, True)
        source.step(1.0)
        source.step(2.0)
        baseline = len(code._arrays), len(code._call_caches)
        waits = []
        wait = runtime.wait

        def count_wait():
            waits.append(1)
            return wait()

        monkeypatch.setattr(runtime, "wait", count_wait)
        for size in (7, 9, 7):
            storage = code.host.view_storage()
            with storage.capture():
                view = code.host.Model(size, False)
            with storage.capture():
                pixels = code.host.pixels(size)
            view.step(3.0)
            view.step(4.0)
            code.host.copy_color(pixels)
            code.host.copy_color(pixels)
            np.testing.assert_array_equal(pixels.to_numpy(), 2 * np.arange(size))
            ref = weakref.ref(view.storage)
            waits.clear()
            storage.close()
            storage.close()
            assert len(waits) == 1
            with pytest.raises(RuntimeError, match="scope is closed"), storage.capture():
                pass
            assert (len(code._arrays), len(code._call_caches)) == baseline
            with pytest.raises(RuntimeError, match="closed"):
                pixels.to_numpy()
            del view, pixels
            gc.collect()
            assert ref() is None
            source.step(5.0)
            np.testing.assert_array_equal(source.storage.values.to_numpy(), 5 * np.arange(5) + 7)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_ui_tokens_do_not_require_ui_runtime(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.kernel
def value() -> ti.i32:
    return 7
def tokens():
    import taichi_forge as ti
    return ti.ui.RMB, ti.ui.SHIFT, ti.ui.PRESS
"""
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import tokens\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        assert code.host.tokens() == package.tokens() == ("RMB", "Shift", "Press")


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False, kernel_specialization_limit=1)
def test_package_export_is_not_limited_by_jit_resident_budget(tmp_path, monkeypatch):
    @ti.kernel
    def existing() -> ti.i32:
        return 3

    @ti.kernel
    def new_jit() -> ti.i32:
        return 5

    assert existing() == 3
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.kernel
def first() -> ti.i32:
    return 7
@ti.kernel
def second() -> ti.i32:
    return 11
""", initializer="from .model import first, second\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert {"definition_fixture.model.first", "definition_fixture.model.second"} <= {
        entry["definition"] for entry in manifest["entries"].values()
    }
    assert ti.lang.impl.get_runtime().kernel_specialization_limit == 1
    assert existing() == 3
    with pytest.raises(ti.TaichiRuntimeError, match="resident specialization budget"):
        new_jit()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        assert code.host.first() == 7
        assert code.host.second() == 11


@pytest.mark.parametrize("expressions", [600, 7, 1])
def test_package_host_allocation_family_does_not_nest_source_choices(monkeypatch, expressions):
    from types import SimpleNamespace
    from taichi_forge.aot._package import _host_projection
    from taichi_forge_runtime.aot import _package as runtime_package

    module = "many_allocation_sources"
    tree = ast.parse("class Model:\n    def allocate(self):\n        self.values = None\n")
    site = tree.body[0].body[0].body[0]
    families = [{"owner": f"{module}.Source{i}"} for i in range(600)]
    tree._package_input_families = {"Model": families}
    tree._package_factory_declarations = []
    schemas = {f"Source{i}": {"values": dict(kind="dense_field", allocation=[site.lineno, site.col_offset],
                                             dimension_sources={"n": f"self.n{i % expressions}"})} for i in range(600)}
    source, _, _, _ = _host_projection(module, tree, lambda node: None, schemas, [], {},
                                       module, set(), False, {}, None)
    assert source.count("_forge_package_runtime.field(") == expressions
    calls = []
    runtime = SimpleNamespace(
        managed_class=lambda cls: cls,
        owner_contract=lambda owner, key: owner.selected,
        field=lambda key, name, dimensions: calls.append((key, name, dimensions)) or dimensions["n"],
    )
    monkeypatch.setattr(runtime_package, "bind_module", lambda name: runtime)
    namespace = {"__name__": module}
    exec(compile(source, "<large allocation family>", "exec"), namespace)
    for index in (0, 299, 599):
        owner = namespace["Model"]()
        owner.selected = families[index]["owner"]
        setattr(owner, f"n{index % expressions}", index + 3)
        owner.allocate()
        assert owner.values == index + 3
        assert calls[-1] == (owner.selected, "values", {"n": index + 3})
    assert len(calls) == 3
    owner.selected = "unknown"
    with pytest.raises(ValueError, match="no allocation"):
        owner.allocate()


FIELD_INPUT_SOURCE = (
    OWNER_INPUT_SOURCE.replace("scope.reader = Reader(self)", "scope.reader = Reader(self.values, n)")
    .replace("def __init__(self, source):", "def __init__(self, values, n):")
    .replace(
        "scope.owner_reference('source', source)",
        "self.n = n\n        extent = scope.dim('n')",
    )
    .replace(
        "scope.borrow('alias', self.source.values, source_scope=True)",
        "scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)",
    )
    .replace("gain * i + self.source.bias()", "gain * i")
    .replace(
        "scope.reader = Reader(source)",
        "scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)\n"
        "        scope.reader = Reader(values, n)",
    )
    .replace("Forward(self.storage)", "Forward(self.storage.values, n)")
    .replace("self.n, self.first = n, first", "self.n, self.first = n, first\n        self.m = n + 2")
    .replace(
        "self.tree = fields.finalize()",
        "scope.spare = scope.field(ti.f32, shape=scope.dim('m'))\n        self.tree = fields.finalize()",
    )
)


OPTIONAL_FIELD_INPUT_SOURCE = (
    FIELD_INPUT_SOURCE.replace("def __init__(self, values, n):", "def __init__(self, values=None, n=0):")
    .replace(
        "scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)",
        "if values is None:\n            scope.record('alias', None, optional=True)\n"
        "        else:\n            scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)",
    )
    .replace("Forward(self.storage.values, n)", "Forward(self.storage.values if first else None, n)")
    .replace(
        "def step(self, gain: ti.f32):\n        for i in self.alias:\n            self.alias[i] = gain * i",
        "def step(self, gain: ti.f32) -> ti.i32:\n        result = 0\n"
        "        if ti.static(self.alias is not None):\n            for i in self.alias:\n"
        "                self.alias[i] = gain * i\n            result = self.alias.shape[0]\n        return result",
    )
)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("helper", [False, True])
def test_package_optional_field_inputs_keep_only_used_presence_variants(tmp_path, monkeypatch, helper):
    source = OPTIONAL_FIELD_INPUT_SOURCE
    if helper:
        source = (
            source.replace(
                "if values is None:\n            scope.record('alias', None, optional=True)\n"
                "        else:\n            scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)",
                "declare_source(scope, 'alias', values, dimensions={'n': extent})",
            )
            + FIELD_HELPER_SOURCE
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 24
    assert len(manifest["entries"]) == 4
    assert len(manifest["field_groups"]) == 1
    assert len(manifest["entry_families"]) == 1
    assert len(next(iter(manifest["entry_families"].values()))["domain"]) == 1
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Model(13, False)
        present, absent = a.reader.reader, b.reader.reader
        assert present.step(3.0) == 7 and absent.step(3.0) == 0
        np.testing.assert_array_equal(a.storage.values.to_numpy(), 3 * np.arange(7))
        assert absent.alias is None and absent._forge_package_field_groups == {}
        # Absence does not allocate or require even a live source owner.
        b.storage.tree.destroy()
        assert absent.step(4.0) == 0
        assert type(absent)().step(4.0) == 0
        prepared = absent.graph().bind(dict(gain=9.0))
        absent.alias = a.storage.values
        with pytest.raises(ValueError, match="presence changed"):
            absent.step(1.0)
        prepared.run()
        np.testing.assert_array_equal(a.storage.values.to_numpy(), 3 * np.arange(7))
        absent.alias = None
        present.alias = None
        with pytest.raises(ValueError, match="presence changed"):
            present.step(1.0)
        prepared.close()
    for entry in manifest["entries"].values():
        if any(not item["present"] for item in entry.get("admission", {}).get("input_presence", {}).values()):
            assert not entry["captures"]
    probe = tmp_path / "consume_optional_input.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'taichi', 'taichi_forge', 'definition_fixture'}:
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3, True), code.host.Model(13, False)
            assert a.reader.reader.step(4.0) == 3
            assert b.reader.reader.step(4.0) == 0
            np.testing.assert_array_equal(a.storage.values.to_numpy(), 4 * np.arange(3))
            b.storage.tree.destroy()
            assert b.reader.reader.step(1.0) == 0
        print('OPTIONAL_INPUT_SOURCE_FREE_OK')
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
    assert "OPTIONAL_INPUT_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_independent_optional_inputs_do_not_multiply_each_others_code(tmp_path, monkeypatch):
    source = OPTIONAL_FIELD_INPUT_SOURCE.replace(
        "class Reader:\n    def __init__(self, values=None, n=0):",
        "class Reader:\n    def __init__(self, values=None, n=0, other=None):",
    )
    source = source.replace(
        "scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)",
        "scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)\n"
        "        if other is None:\n            scope.record('other', None, optional=True)\n"
        "        else:\n            scope.borrow('other', other, dimensions={'n': extent}, source_scope=True)",
        1,
    )
    source = source.replace("Reader(self.values, n)", "Reader(self.values, n, self.values)")
    source = source.replace("Reader(values, n)", "Reader(values, n, values)")
    source = source.replace(
        "    def graph(self):",
        """    @ti.kernel
    def second(self, value: ti.f32) -> ti.i32:
        result = 0
        if ti.static(self.other is not None):
            for i in self.other:
                self.other[i] = value
            result = self.other.shape[0]
        return result
    def graph(self):""",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["entries"]) == 6
    assert len(manifest["entry_families"]) == 2
    assert all(len(item["domain"]) == 1 and len(item["variants"]) == 2 for item in manifest["entry_families"].values())
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(7, True)
        reader = type(model.reader.reader)
        for first in (None, model.storage.values):
            for second in (None, model.storage.values):
                value = reader(first, 7, second)
                assert value.step(3.0) == (0 if first is None else 7)
                assert value.second(9.0) == (0 if second is None else 7)


@pytest.mark.parametrize(
    "change, diagnostic",
    [
        ("wrong_guard", "non-None branch"),
        ("mutated_parameter", "unconditional declared boolean"),
        ("unknown_source", "proven source"),
        ("wrong_prior_binding", "replace an existing"),
        ("unproven_absence_helper", "proven absence declaration"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_inputs_reject_unproven_presence_or_source(tmp_path, monkeypatch, change, diagnostic):
    source = OPTIONAL_FIELD_INPUT_SOURCE
    if change == "wrong_guard":
        source = source.replace("if values is None:", "if values is not None:")
    elif change == "mutated_parameter":
        source = source.replace("        if values is None:", "        values = None\n        if values is None:")
    elif change == "unknown_source":
        source = source.replace("self.storage.values if first else None", "self.storage.values if first else n")
    elif change == "wrong_prior_binding":
        source = source.replace("        if values is None:", "        self.alias = None\n        if values is None:")
    else:
        source = source.replace(
            "if values is None:\n            scope.record('alias', None, optional=True)\n"
            "        else:\n            scope.borrow('alias', values, dimensions={'n': extent}, source_scope=True)",
            "declare_source(scope, 'alias', values, dimensions={'n': extent})",
        )
        source += FIELD_HELPER_SOURCE.replace("scope.record(name, None, optional=True)", "application_side_effect()")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk/package.json").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_metadata_helpers_require_proven_allocation_inputs(tmp_path, monkeypatch):
    source = FIELD_INPUT_SOURCE.replace("scope.borrow('alias', values,", "declare_source(scope, 'alias', values,")
    source = source.replace(", source_scope=True)", ")") + FIELD_HELPER_SOURCE
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["entries"]) == 3
    facts = manifest["declaration_factories"]
    assert len(facts) == 2 and {item["definition"] for item in facts} == {"definition_fixture.model.declare_source"}
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Model(13, False)
        a.step(3.0)
        b.step(-2.0)
        np.testing.assert_array_equal(a.storage.values.to_numpy(), 3 * np.arange(7))
        np.testing.assert_array_equal(b.storage.values.to_numpy(), -2 * np.arange(13))


@pytest.mark.parametrize(
    "before, after",
    [
        ("borrow(scope, name, field, dimensions=dimensions, source_scope=True)", "return"),
        ("source_scope=True)", "external=True)"),
        ("borrow(scope, name, field,", "borrow(scope, name, dimensions,"),
        ("import inspect", "import inspect\n    application_side_effect(field)"),
        ("declare_source(scope, 'alias', values,", "result = declare_source(scope, 'alias', values,"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_metadata_helpers_cannot_drop_obligations_or_side_effects(tmp_path, monkeypatch, before, after):
    source = FIELD_INPUT_SOURCE.replace("scope.borrow('alias', values,", "declare_source(scope, 'alias', values,")
    source = source.replace(", source_scope=True)", ")") + FIELD_HELPER_SOURCE
    package = _source_package(tmp_path, monkeypatch, source.replace(before, after))
    with pytest.raises(ValueError, match="unproven"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk/package.json").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_field_inputs_retain_source_group_without_host_combination_code(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, FIELD_INPUT_SOURCE)
    original = package.Model(7, True)
    original.step(3.0)
    expected = original.storage.values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 23
    assert sys.modules["definition_fixture.model"].constructors == 1
    assert len(manifest["entries"]) == 3
    assert not manifest.get("entry_families")
    assert len(manifest["field_groups"]) == 1
    assert len(next(iter(manifest["field_groups"].values()))["dimensions"]) == 2
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([n for n in archive.namelist() if n.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]) == 3
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Model(19, False)
        reader = a.reader.reader
        assert reader.alias is a.storage.values
        assert reader._forge_package_field_groups == {}
        a.step(3.0)
        np.testing.assert_array_equal(a.storage.values.to_numpy(), expected)
        b.step(-2.0)
        np.testing.assert_array_equal(b.storage.values.to_numpy(), -2 * np.arange(19))
        with pytest.raises(ValueError, match="constraint"):
            type(reader)(a.storage.values, 6)
        with pytest.raises(ValueError, match="allocation member"):
            type(reader)(a.storage.spare, 9)
        with load_package(runtime, tmp_path / "sdk") as foreign:
            source = foreign.host.Model(7, True).storage
            with pytest.raises(ValueError, match="child owner"):
                type(reader)(source.values, 7)
        prepared = reader.graph().bind(dict(gain=4.0))
        reader.alias = b.storage.values
        with pytest.raises(ValueError, match="Borrowed Field"):
            reader.step(1.0)
        prepared.run()
        np.testing.assert_array_equal(a.storage.values.to_numpy(), 4 * np.arange(7))
        reader.alias = a.storage.values
        a.storage.tree.destroy()
        with pytest.raises((ValueError, RuntimeError)):
            reader.step(1.0)
        b.step(1.0)
        np.testing.assert_array_equal(b.storage.values.to_numpy(), np.arange(19))
        prepared.close()
    probe = tmp_path / "consume_fields.py"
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
            a, b = code.host.Model(3, True), code.host.Model(13, False)
            assert a.storage.values is a.reader.reader.alias
            assert a.reader.reader._forge_package_field_groups == {}
            a.step(4.0)
            b.step(-2.0)
            np.testing.assert_array_equal(a.storage.values.to_numpy(), 4 * np.arange(3))
            np.testing.assert_array_equal(b.storage.values.to_numpy(), -2 * np.arange(13))
        print('FIELD_INPUT_SOURCE_FREE_OK')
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
    assert "FIELD_INPUT_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("kind", ["vector", "matrix", "struct_member"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_input_uses_original_tensor_member_layout(tmp_path, monkeypatch, kind):
    source = FIELD_INPUT_SOURCE
    if kind == "vector":
        source = source.replace("scope.values = scope.field(ti.f32,", "scope.values = scope.vector_field(2, ti.f32,")
    elif kind == "matrix":
        source = source.replace("scope.values = scope.field(ti.f32,", "scope.values = scope.matrix_field(2, 2, ti.f32,")
    else:
        source = (
            source.replace(
                "scope.values = scope.field(ti.f32,",
                "scope.values = scope.struct_field({'x': ti.f32, 'v': ti.types.vector(2, ti.f32)},",
            )
            .replace("self.values", "self.values.x")
            .replace("self.storage.values", "self.storage.values.x")
        )
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7, False)
    original.step(3.0)
    original_values = original.storage.values.x if kind == "struct_member" else original.storage.values
    expected = original_values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["entries"]) == 3
    assert len(manifest["field_groups"]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        owner = code.host.Model(7, True)
        owner.step(3.0)
        values = owner.storage.values.x if kind == "struct_member" else owner.storage.values
        assert owner.reader.reader.alias is values
        assert values._group_owner is owner.storage.spare._group_owner
        np.testing.assert_array_equal(values.to_numpy(), expected)


@pytest.mark.parametrize(
    "change, diagnostic",
    [
        (("Reader(self.values, n)", "Reader(None, n)"), "proven source"),
        (
            (
                "scope = ti.experimental.ResourceScope(self)\n        self.n = n",
                "values = None\n        scope = ti.experimental.ResourceScope(self)\n        self.n = n",
            ),
            "unmodified constructor parameter",
        ),
        (
            ("class Model:", "def unproven(values):\n    return Reader(values, 7)\n\nclass Model:"),
            "Unscoped constructor input",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_input_rejects_missing_or_conflicting_source(tmp_path, monkeypatch, change, diagnostic):
    package = _source_package(tmp_path, monkeypatch, FIELD_INPUT_SOURCE.replace(*change))
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk/package.json").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_input_retains_distinct_source_dimension_relations(tmp_path, monkeypatch):
    package = _source_package(
        tmp_path,
        monkeypatch,
        FIELD_INPUT_SOURCE.replace("Reader(self.values, n)", "Reader(self.spare, self.m)").replace(
            "dimensions={'n': extent}, ", ""
        ),
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["input_families"]["definition_fixture.model.Reader"]) == 2
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(7, True)
        model.storage.reader.step(2.0)
        model.reader.step(-3.0)
        np.testing.assert_array_equal(model.storage.spare.to_numpy(), 2 * np.arange(9))
        np.testing.assert_array_equal(model.storage.values.to_numpy(), -3 * np.arange(7))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_field_inputs_preserve_declared_dimension_rejections(tmp_path, monkeypatch):
    package = _source_package(
        tmp_path, monkeypatch, FIELD_INPUT_SOURCE.replace("Reader(self.values, n)", "Reader(self.spare, self.m)")
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        with pytest.raises(ValueError, match="constraint"):
            code.host.Model(7, True)
        assert code._arrays == []


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_constructor_inputs_share_source_allocation_without_combination_code(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, OWNER_INPUT_SOURCE)
    original = package.Model(7, True)
    original.step(3.0)
    expected = original.storage.values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    # Other required contracts (such as shared input references) may raise the
    # package version above the minimum for constructor owner inputs.
    assert manifest["version"] >= 22
    assert sys.modules["definition_fixture.model"].constructors == 1
    definitions = [entry["definition"] for entry in manifest["entries"].values()]
    assert sorted(definitions) == [
        "definition_fixture.model.Reader.step",
        "definition_fixture.model.Storage.clear",
        "definition_fixture.unimported.available_without_a_test",
    ]
    assert len(manifest["field_groups"]) == 1
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([n for n in archive.namelist() if n.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]) == 3
    reader = next(entry for entry in manifest["entries"].values() if entry["definition"].endswith("Reader.step"))
    flag, = [capture for capture in reader["captures"] if capture.get("path") == ["source", "first"]]
    assert tuple(map(tuple, flag["prepare_static"])) == (("bool", False), ("bool", True))
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Model(19, False)
        assert a.storage.reader.source is a.reader.source is a.storage
        assert a.reader.reader.source is a.storage
        assert a.storage.reader._forge_package_field_groups == a.reader.reader._forge_package_field_groups == {}
        a.step(3.0)
        np.testing.assert_array_equal(a.storage.values.to_numpy(), expected)
        b.step(-2.0)
        np.testing.assert_array_equal(b.storage.values.to_numpy(), -2 * np.arange(19) + 2)
        inner = a.reader.reader
        prepared = inner.graph().bind(dict(gain=4.0))
        inner.source = b.storage
        with pytest.raises(ValueError, match="Borrowed Field"):
            inner.step(1.0)
        prepared.run()
        np.testing.assert_array_equal(a.storage.values.to_numpy(), 4 * np.arange(7) + 7)
        inner.source = a.storage
        with load_package(runtime, tmp_path / "sdk") as foreign:
            source = foreign.host.Model(7, True).storage
            with pytest.raises(ValueError, match="declared source type or identity"):
                type(inner)(source)
        a.storage.tree.destroy()
        with pytest.raises((ValueError, RuntimeError)):
            inner.step(1.0)
        b.step(1.0)
        np.testing.assert_array_equal(b.storage.values.to_numpy(), np.arange(19) + 2)
        prepared.close()
    probe = tmp_path / "consume_inputs.py"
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
            a, b = code.host.Model(3, True), code.host.Model(13, False)
            assert a.storage.reader.source is a.reader.reader.source is a.storage
            assert a.reader.reader._forge_package_field_groups == {}
            a.step(4.0)
            b.step(-2.0)
            np.testing.assert_array_equal(a.storage.values.to_numpy(), 4 * np.arange(3) + 7)
            np.testing.assert_array_equal(b.storage.values.to_numpy(), -2 * np.arange(13) + 2)
        print('OWNER_INPUT_SOURCE_FREE_OK')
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
    assert "OWNER_INPUT_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_owner_dimensions_preserve_source_relations_before_allocation(tmp_path, monkeypatch):
    source = (
        OWNER_INPUT_SOURCE.replace("def __init__(self, source):", "def __init__(self, source, offset: int = 0):")
        .replace(
            "scope.borrow('alias', self.source.values, source_scope=True)",
            "scope.borrow('alias', self.source.values, source_scope=True)\n"
            "        self.count = source.n * 2 + offset\n"
            "        scope.derived_dim('count', scope.owner_dim('source', 'n') * 2)\n"
            "        scope.scratch = scope.field(ti.f32, shape=scope.dim('count'), initialization='zero')",
        )
        .replace(
            "        for i in self.alias:",
            "        for j in range(self.count):\n            self.scratch[j] = gain * j\n        for i in self.alias:",
        )
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    # Reader also consumes a Prepare-time predicate on its source. Its
    # version floor supersedes the older owner-dimension format.
    assert manifest["version"] >= 81
    reader = manifest["owners"]["definition_fixture.model.Reader"]
    assert any(item.get("owner_dimension") == ["source", "n"] for item in reader.values())
    assert any(c.get("prepare_static") for entry in manifest["entries"].values()
               if entry["definition"].endswith(".Reader.step") for c in entry["captures"])
    assert sys.modules["definition_fixture.model"].constructors == 0
    original = package.Model(7, True)
    original.step(3.0)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Model(11, True)
        a.step(3.0)
        b.step(-2.0)
        np.testing.assert_array_equal(a.reader.reader.scratch.to_numpy(), original.reader.reader.scratch.to_numpy())
        np.testing.assert_array_equal(b.reader.reader.scratch.to_numpy(), -2 * np.arange(22))
        prepared = a.reader.reader.graph().bind(dict(gain=4.0))
        a.reader.reader.count += 1
        with pytest.raises(ValueError, match="dimension|Dimension"):
            a.step(1.0)
        prepared.run()
        np.testing.assert_array_equal(a.reader.reader.scratch.to_numpy(), 4 * np.arange(14))
        prepared.close()
        assert b.reader.reader.count == 22
        with pytest.raises(ValueError, match="Derived dimension"):
            type(b.reader.reader)(b.storage, 1)
        b.step(2.0)
        np.testing.assert_array_equal(b.reader.reader.scratch.to_numpy(), 2 * np.arange(22))
    probe = tmp_path / "consume_owner_dimensions.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source is unavailable: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(5, True), code.host.Model(13, True)
    a.step(3.0)
    b.step(-2.0)
    np.testing.assert_array_equal(a.reader.reader.scratch.to_numpy(), 3 * np.arange(10))
    np.testing.assert_array_equal(b.reader.reader.scratch.to_numpy(), -2 * np.arange(26))
print('OWNER_DIMENSION_SOURCE_FREE_OK')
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
    assert "OWNER_DIMENSION_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("change", ["missing", "value", "unbound", "computed"])
@test_utils.test(arch=ti.cpu)
def test_package_owner_dimension_requires_declared_source(tmp_path, monkeypatch, change):
    source = OWNER_INPUT_SOURCE.replace(
        "scope.borrow('alias', self.source.values, source_scope=True)",
        "scope.borrow('alias', self.source.values, source_scope=True)\n" "        scope.owner_dim('source', 'n')",
    )
    if change == "missing":
        source = source.replace("owner_dim('source', 'n')", "owner_dim('source', 'missing')")
    elif change == "value":
        source = source.replace("shape=scope.dim('n')", "shape=3")
    elif change == "unbound":
        source = source.replace("owner_dim('source', 'n')", "owner_dim('alias', 'n')")
    else:
        source = source.replace("owner_dim('source', 'n')", "owner_dim('source', str('n'))")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="owner_dim|Referenced dimension"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_owner_inputs_allow_same_or_distinct_resource_instances(tmp_path, monkeypatch):
    source = (
        OWNER_INPUT_SOURCE.replace("Reader(self)", "Reader(self, self)")
        .replace("Reader(source)", "Reader(source, source)")
        .replace(
            "class Reader:\n    def __init__(self, source):", "class Reader:\n    def __init__(self, source, other):"
        )
        .replace("scope.borrow('alias'", "scope.owner_reference('other', other)\n        scope.borrow('alias'")
        .replace(
            "self.alias[i] = gain * i + self.source.bias()",
            "self.alias[i] = gain * i + self.source.bias()\n            self.other.values[i] += 1",
        )
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    # Instance aliasing and a prepared bias choice share the numerical body.
    steps = [e for e in manifest["entries"].values() if e["definition"].endswith(".Reader.step")]
    assert len(steps) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Model(7, False)
        a.step(3.0)
        np.testing.assert_array_equal(a.storage.values.to_numpy(), 3 * np.arange(7) + 8)
        b.step(3.0)
        np.testing.assert_array_equal(b.storage.values.to_numpy(), 3 * np.arange(7) + 3)
        b.storage.clear()
        distinct = type(a.storage.reader)(a.storage, b.storage)
        distinct.step(2.0)
        np.testing.assert_array_equal(a.storage.values.to_numpy(), 2 * np.arange(7) + 7)
        np.testing.assert_array_equal(b.storage.values.to_numpy(), 1)


@pytest.mark.parametrize("change", ["mutable", "model", "shadowed", "path", "rebind"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_fixed_alias_mapping_rejects_unproven_inputs(tmp_path, monkeypatch, change):
    source = _borrowed_alias_source(BORROWED_FIELDS_SOURCE, False, "mapping")
    if change == "mutable":
        source = source.replace("MappingProxyType({'alias': ('values',)})", "{'alias': ('values',)}")
    elif change == "model":
        source = source.replace("for name, (member,) in ALIASES.items():", "for name, (member,) in self.aliases.items():")
    elif change == "shadowed":
        source = source.replace("constructors = 0", "getattr = lambda *a: None\nconstructors = 0")
    elif change == "path":
        source = source.replace("('values',)", "['values']")
    else:
        source = source.replace("for name, (member,)", "ALIASES = self.aliases\n        for name, (member,)")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Alias"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize(
    "before,after,diagnostic",
    [
        ("Reader(self)", "Reader(None)", "every declared constructor call"),
        ("Forward(self.storage)", "Forward(self)", "Borrowed source member is absent"),
        (
            "scope.owner_reference('source', source)",
            "scope.owner_reference('source', source, optional=True)",
            "named constructor parameter or declared owner path",
        ),
        ("scope.reader = Reader(source)", "scope.reader = Reader(*[source])", "explicit arguments"),
        (
            "class Forward:",
            "def make_reader(source):\n    return Reader(source)\n\nclass Forward:",
            "Unscoped constructor input",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_inputs_reject_unproven_source_types(tmp_path, monkeypatch, before, after, diagnostic):
    package = _source_package(tmp_path, monkeypatch, OWNER_INPUT_SOURCE.replace(before, after))
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_input_keeps_struct_member_allocation_scope(tmp_path, monkeypatch):
    source = (
        OWNER_INPUT_SOURCE.replace(
            "scope.values = scope.field(ti.f32, shape=scope.dim('n'))",
            "scope.values = scope.struct_field({'x': ti.f32, 'v': ti.types.vector(2, ti.f32)}, shape=scope.dim('n'))",
        )
        .replace("self.source.values, source_scope", "self.source.values.x, source_scope")
        .replace("self.values[i]", "self.values.x[i]")
        .replace("in self.values:", "in self.values.x:")
    )
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7, True)
    original.step(3.0)
    expected = original.storage.values.x.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert {entry["definition"] for entry in manifest["entries"].values()} == {
        "definition_fixture.model.Storage.clear",
        "definition_fixture.model.Reader.step",
        "definition_fixture.unimported.available_without_a_test",
    }
    assert len(manifest["field_groups"]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a = code.host.Model(7, True)
        a.step(3.0)
        assert a.reader.reader.alias is a.storage.values.x
        assert a.reader.reader.alias._group_owner is a.storage.values.v._group_owner
        np.testing.assert_array_equal(a.storage.values.x.to_numpy(), expected)
        b = code.host.Model(7, False)
        b.step(3.0)
        np.testing.assert_array_equal(b.storage.values.x.to_numpy(), 3 * np.arange(7) + 2)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_scoped_owner_parameter_uses_proven_type_and_instance(tmp_path, monkeypatch):
    source = OWNER_INPUT_SOURCE[: OWNER_INPUT_SOURCE.index("class Forward:")]
    source = source.replace("        scope.reader = Reader(self)\n", "").replace(
        "def __init__(self, source):", "def __init__(self, source: Storage):"
    ).replace("scope.owner_reference('source', source)", "scope.source = source")
    package = _source_package(tmp_path, monkeypatch, source,
                              initializer="from .model import Reader as Model, Storage\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Storage(5, True), code.host.Storage(9, False)
        left, right = code.host.Model(a), code.host.Model(b)
        left.step(3.0)
        right.step(-2.0)
        np.testing.assert_array_equal(a.values.to_numpy(), 3 * np.arange(5) + 7)
        np.testing.assert_array_equal(b.values.to_numpy(), -2 * np.arange(9) + 2)
        assert left.source is a and right.source is b
        with pytest.raises(ValueError):
            code.host.Model(left)


@pytest.mark.parametrize("change", ["untyped", "reassigned", "duplicate"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_scoped_owner_parameter_rejects_unproven_source(tmp_path, monkeypatch, change):
    source = OWNER_INPUT_SOURCE[: OWNER_INPUT_SOURCE.index("class Forward:")]
    source = source.replace("        scope.reader = Reader(self)\n", "").replace(
        "def __init__(self, source):", "def __init__(self, source: Storage):"
    ).replace("scope.owner_reference('source', source)", "scope.source = source")
    if change == "untyped":
        source = source.replace("source: Storage", "source")
    elif change == "reassigned":
        source = source.replace("scope.source = source", "source = None\n        scope.source = source")
    else:
        source = source.replace("scope.source = source", "scope.source = source\n        self.source = None")
    package = _source_package(tmp_path, monkeypatch, source,
                              initializer="from .model import Reader as Model, Storage\n")
    with pytest.raises(ValueError):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


def _default_owner_source(annotation=""):
    source = OWNER_INPUT_SOURCE[: OWNER_INPUT_SOURCE.index("class Forward:")]
    source = source.replace("        scope.reader = Reader(self)\n", "").replace(
        "def __init__(self, source):",
        f"def __init__(self, n, first, source{annotation}=None):\n"
        "        if source is None:\n"
        "            source = Storage(n, first)",
    )
    return source + """
class Model:
    def __init__(self, n, first):
        scope = ti.experimental.ResourceScope(self)
        scope.reader = Reader(n, first)
"""


@pytest.mark.parametrize("annotation", ["", ": Storage"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_owner_input_default_reuses_the_same_numerical_definition(tmp_path, monkeypatch, annotation):
    source = _default_owner_source(annotation)
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Reader, Storage\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["entries"]) == 4 and len(manifest["field_groups"]) == 1
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([name for name in archive.namelist() if name.endswith((".ll", ".bc"))]) == 4
    original = package.Model(7, True)
    original.reader.step(3.0)
    expected = original.reader.source.values.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Reader(19, False)
        shared = code.host.Reader(7, True, a.reader.source)
        assert shared.source is a.reader.source
        assert shared.alias is a.reader.alias
        a.reader.step(3.0)
        np.testing.assert_array_equal(shared.alias.to_numpy(), expected)
        b.step(-2.0)
        np.testing.assert_array_equal(b.alias.to_numpy(), -2 * np.arange(19) + 2)
        shared.step(4.0)
        np.testing.assert_array_equal(a.reader.alias.to_numpy(), 4 * np.arange(7) + 7)
        np.testing.assert_array_equal(b.alias.to_numpy(), -2 * np.arange(19) + 2)
        # Loaded Host constructors and the numerical dependency use only the
        # projected package, including the default constructor's allocation.
        assert type(a.reader.source).__module__ != type(original.reader.source).__module__
        assert "@ti.kernel" not in (tmp_path / "sdk/host/model.py").read_text(encoding="utf8")
    if not annotation:
        probe = tmp_path / "consume_default_owner.py"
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
                a, b = code.host.Model(3, True), code.host.Reader(13, False)
                alias = code.host.Reader(3, True, a.reader.source)
                alias.step(2.0)
                b.step(4.0)
                np.testing.assert_array_equal(a.reader.alias.to_numpy(), 2 * np.arange(3) + 7)
                np.testing.assert_array_equal(b.alias.to_numpy(), 4 * np.arange(13) + 2)
                assert alias.source is a.reader.source
            print('DEFAULT_OWNER_SOURCE_FREE_OK')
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
        assert "DEFAULT_OWNER_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("condition", "named constructor parameter or declared owner path"),
        ("rebind", "named constructor parameter or declared owner path"),
        ("delete", "named constructor parameter or declared owner path"),
        ("shadow", "unshadowed source name"),
        ("factory", "declared owner constructor"),
        ("type", "contradicts its declared source type"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_input_default_rejects_unproven_factories(tmp_path, monkeypatch, change, diagnostic):
    source = _default_owner_source(": Storage")
    if change == "condition":
        source = source.replace("if source is None:", "if first:")
    elif change == "rebind":
        source = source.replace("source = Storage(n, first)", "source = Storage(n, first)\n        source = None")
    elif change == "delete":
        source = source.replace(
            "scope.owner_reference('source', source)", "del source\n        scope.owner_reference('source', source)"
        )
    elif change == "shadow":
        source = source.replace("if source is None:", "Storage = type(self)\n        if source is None:")
    elif change == "factory":
        source = source.replace("constructors = 0", "constructors = 0\ndef create(n, first): return Storage(n, first)")
        source = source.replace("source = Storage(n, first)", "source = create(n, first)")
    else:
        source = source.replace("source: Storage", "source: 'Reader'")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_declared_owner_graph_shares_children_and_keeps_instance_bindings(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, DECLARED_CHILD_SOURCE)
    original = package.Model(7, 11, True, False)
    original.step(3.0)
    expected = original.alias.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 81
    assert sys.modules["definition_fixture.model"].constructors == 2
    assert len(manifest["field_groups"]) == 1
    assert len(manifest["entries"]) == 3
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([n for n in archive.namelist() if n.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]) == 3
    step = next(row for row in manifest["entries"].values() if row["definition"].endswith(".Model.step"))
    choice, = (c for c in step["captures"] if "prepare_static" in c)
    assert choice["path"] == ["child", "left", "first"]
    assert choice["prepare_static"] == [("bool", False), ("bool", True)]
    host = (tmp_path / "sdk/host/model.py").read_text(encoding="utf8")
    assert "self.left.fill(gain)" in host and "scope.left = Storage(n, first)" in host
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, 11, True, False), code.host.Model(19, 3, False, True)
        a.step(3.0)
        np.testing.assert_array_equal(a.alias.to_numpy(), expected)
        b.step(-2.0)
        np.testing.assert_array_equal(b.alias.to_numpy(), -2 * np.arange(19) + 2)
        assert a.alias is a.child.left.values
        assert a.alias._group_owner is not a.child.right.values._group_owner
        assert a.alias._group_owner is not b.alias._group_owner
        a.n = 6
        with pytest.raises(ValueError, match="constraint|Constraint"):
            a.step(3.0)
        a.n = 7
        a.child.fill(5.0)
        np.testing.assert_array_equal(a.child.right.values.to_numpy(), -5 * np.arange(11))
        prepared = a.graph().bind(dict(gain=4.0))
        saved = a.child
        a.child = b.child
        with pytest.raises(ValueError, match="Borrowed Field"):
            a.step(1.0)
        prepared.run()
        np.testing.assert_array_equal(saved.left.values.to_numpy(), 4 * np.arange(7) + 7)
        a.child = saved
        registered = set(runtime._resources)
        with pytest.raises(ValueError, match="requested constructor failure"):
            code.host.Model(5, 6, False, False, True)
        assert runtime._resources == registered
        with load_package(runtime, tmp_path / "sdk") as foreign:
            a.child = foreign.host.Model(7, 11, True, False).child
            with pytest.raises(ValueError, match="child owner"):
                a.step(1.0)
        a.child = saved
        a.child.left.tree.destroy()
        with pytest.raises((ValueError, RuntimeError)):
            a.step(1.0)
        b.step(1.0)
        np.testing.assert_array_equal(b.alias.to_numpy(), np.arange(19) + 2)
        prepared.close()
    probe = tmp_path / "consume_children.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class BlockSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, BlockSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3, 5, True, False), code.host.Model(13, 7, False, True)
            a.step(4.0)
            b.step(-2.0)
            np.testing.assert_array_equal(a.alias.to_numpy(), 4 * np.arange(3) + 7)
            np.testing.assert_array_equal(b.alias.to_numpy(), -2 * np.arange(13) + 2)
            assert a.alias._group_owner is not b.alias._group_owner
            a.child.fill(9.0)
            np.testing.assert_array_equal(a.child.right.values.to_numpy(), -9 * np.arange(5))
        print('CHILD_DEFINITIONS_SOURCE_FREE_OK')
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
    assert "CHILD_DEFINITIONS_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_like_keeps_explicit_group_ownership(tmp_path, monkeypatch):
    source = TYPED_FIELD_INPUT_SOURCE.replace(
        "import taichi_forge as ti",
        "import taichi_forge as ti\nfrom resource_contexts import resource_group",
    ).replace(
        "        scope = ti.experimental.ResourceScope(self)\n"
        "        scope.borrow('source', values, source_scope=True)\n"
        "        scope.backup = scope.field_like(self.source, layout=ti.Layout.SOA, initialization='zero')",
        "        with resource_group(self, 'copies', initialization='zero') as scope:\n"
        "            scope.borrow('source', values, source_scope=True)\n"
        "            scope.backup = scope.field_like(self.source, layout=ti.Layout.SOA, initialization='zero')\n"
        "            scope.scratch = scope.field_like(self.source, initialization='zero')",
    )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        models = (code.host.Model(5, 3), code.host.Model(17, 7))
        for model in models:
            expected = np.arange(model.storage.n, dtype=np.float32)
            model.storage.scalar.from_numpy(expected)
            model.graph().run({})
            assert len(model.first._forge_package_field_groups) == 1
            assert len(model.second._forge_package_field_groups) == 1
            np.testing.assert_array_equal(model.first.scratch.to_numpy(), expected * 0)
            model.storage.scalar.from_numpy(expected * 0)
            model.first.restore()
            np.testing.assert_array_equal(model.storage.scalar.to_numpy(), expected)
        models[0].first.tree.destroy()
        with pytest.raises(RuntimeError):
            models[0].first.backup.to_numpy()
        np.testing.assert_array_equal(models[0].storage.scalar.to_numpy(), np.arange(5))
        np.testing.assert_array_equal(models[1].first.backup.to_numpy(), np.arange(17))
        models[0].second.save()
    probe = tmp_path / "consume_group_copies.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
            raise ImportError('Numerical source is unavailable: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    model = code.host.Model(11, 9)
    values = np.arange(99, dtype=np.float32).reshape(11, 9)
    model.storage.record.v.from_numpy(values)
    model.graph().run({})
    model.storage.record.v.from_numpy(values * 0)
    model.second.restore()
    np.testing.assert_array_equal(model.storage.record.v.to_numpy(), values)
    assert len(model.second._forge_package_field_groups) == 1
    model.second.tree.destroy()
    np.testing.assert_array_equal(model.storage.record.v.to_numpy(), values)
print('GROUP_COPIES_SOURCE_FREE_OK')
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
    assert "GROUP_COPIES_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_field_locations_survive_owner_input_resolution(tmp_path, monkeypatch):
    source = TYPED_FIELD_INPUT_SOURCE.replace(
        "        columns = scope.dim('width')",
        "        self.has_optional = n > 5\n"
        "        scope.static('has_optional', choices=(False, True))\n"
        "        scope.optional = scope.field(ti.i32, shape=scope.dim('n')) if self.has_optional else None\n"
        "        columns = scope.dim('width')",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(3, 2), code.host.Model(11, 7)
        assert a.storage.optional is None
        assert b.storage.optional.shape == (11,)
        for model in (a, b):
            expected = np.arange(model.storage.n, dtype=np.float32)
            model.storage.scalar.from_numpy(expected)
            model.graph().run({})
            model.storage.scalar.from_numpy(expected * 0)
            model.first.restore()
            np.testing.assert_array_equal(model.storage.scalar.to_numpy(), expected)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_like_rejects_finalized_builder(tmp_path, monkeypatch):
    source = TYPED_FIELD_INPUT_SOURCE.replace(
        "        scope = ti.experimental.ResourceScope(self)\n        scope.borrow('source', values, source_scope=True)",
        "        fields = ti.FieldsBuilder()\n"
        "        scope = ti.experimental.ResourceScope(self, builder=fields)\n"
        "        scope.borrow('source', values, source_scope=True)\n"
        "        self.tree = fields.finalize()",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="field_like requires one unconditional"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()
