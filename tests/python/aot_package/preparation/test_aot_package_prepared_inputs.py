"""Prepared field aliases, free inputs and resource presence."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.inventory import (
    RECORD_HELPER_SOURCE,
    RECORD_RESOURCES_SOURCE,
    _record_helper_fixture,
)
from tests.python.aot_package.support.owners import FIELD_HELPER_SOURCE, _assert_present_only_entry
from tests.python.aot_package.support.resources import _resource_context_fixture

RECORD_BORROW_SOURCE = """
from dataclasses import dataclass
import taichi_forge as ti
from resource_contexts import resource_group
constructors = 0
preparations = 0
@dataclass(frozen=True)
class Binding:
    n: int
    values: object
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.storage = scope.field(ti.i32, shape=scope.dim('n'))
    def prepare(self, binding):
        global preparations
        preparations += 1
        scope = ti.experimental.ResourceScope(self)
        record = scope.record('binding', binding, optional=True)
        if binding is not None:
            size = record.dim('n')
            record.borrow('values', self.storage, source_scope=True, dimensions={'n': size})
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.output = fields.field(ti.i32, shape=fields.dim('n'))
    @ti.kernel
    def step(self, delta: ti.i32):
        for i in self.output:
            self.output[i] = -1
        if ti.static(self.binding is not None):
            for i in range(self.binding.n):
                self.output[i] = self.binding.values[i] + delta
    def graph(self):
        builder = ti.graph.GraphBuilder()
        delta = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.i32)
        builder.dispatch(self.step, delta)
        return builder.compile()
"""


def _optional_prepared_input_source():
    source = _prepared_input_source().replace("    values: object", "    values: object\n    unused: object = None")
    source = source.replace(
        "record = scope.record('binding', binding, optional=True)", "record = scope.record('binding', binding)"
    )
    source = source.replace(
        "        if binding is not None:\n            size = record.dim('n')",
        "        size = record.dim('n')\n        if binding.values is not None:",
    )
    source = source.replace(
        "        with resource_group(self, 'output'",
        "        if binding.unused is not None:\n            record.borrow('unused', binding.unused, source_scope=True)\n"
        "        with resource_group(self, 'output'",
    )
    source = source.replace("ti.static(self.binding is not None)", "ti.static(self.binding.values is not None)")
    source = source.replace(
        "def make_binding(source):\n    return Binding(source.n, source.storage)",
        "def make_binding(source, enabled, unused):\n    return Binding(source.n, source.storage if enabled else None, source.other if unused else None)",
    )
    return source.replace(
        "    def prepare(self):\n        binding = make_binding(self.source)",
        "    def prepare(self, enabled=True, unused=False):\n        binding = make_binding(self.source, enabled, unused)",
    )


def _nested_prepared_input_source():
    source = _optional_prepared_input_source()
    start = source.index("        size = record.dim('n')")
    end = source.index("        with resource_group(self, 'output'", start)
    source = source[:start] + "        declare_members(record, binding)\n" + source[end:]
    return source + FIELD_HELPER_SOURCE + """
def declare_members(record, binding):
    dimensions = {'n': record.dim('n')}
    for name in ('values', 'unused'):
        declare_source(record, name, getattr(binding, name), dimensions=dimensions)
"""


@pytest.mark.parametrize(
    "form",
    [
        "guard",
        "helper",
        "conditional_source",
        "constraint",
        "helper_loop",
        "guard_loop",
        "parent_loop",
        "nested_helper",
    ],
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_prepared_field_inputs_reuse_presence_contract(tmp_path, monkeypatch, form):
    source = _optional_prepared_input_source()
    if form == "nested_helper":
        source = _nested_prepared_input_source()
    elif form in ("helper_loop", "guard_loop", "parent_loop"):
        start = source.index("        if binding.values is not None:")
        end = source.index("        with resource_group(self, 'output'", start)
        body = (
            "            declare_source(record, name, getattr(binding, name), dimensions={'n': size})\n"
            if form in ("helper_loop", "parent_loop")
            else "            if getattr(binding, name) is not None:\n"
            "                record.borrow(name, getattr(binding, name), source_scope=True, dimensions={'n': size})\n"
        )
        source = source[:start] + "        for name in ('values', 'unused'):\n" + body + source[end:]
        source += FIELD_HELPER_SOURCE
        if form == "parent_loop":
            source = source.replace("size = record.dim('n')", "record.dim('n')\n        size = record.parent_dim('n')")
    elif form == "constraint":
        source = source.replace("    unused: object = None", "    unused: object = None\n    limit: int = 0")
        source = source.replace(
            "record.borrow('values', binding.values, source_scope=True, dimensions={'n': size})",
            "record.borrow('values', binding.values, source_scope=True, dimensions={'n': size})\n"
            "            record.require_le('fits', record.dim('limit'), size, when='values')",
        )
    elif form == "helper":
        source = (
            source.replace(
                "        if binding.values is not None:\n            record.borrow('values', binding.values, source_scope=True, dimensions={'n': size})",
                "        declare_source(record, 'values', binding.values, dimensions={'n': size})",
            ).replace(
                "        if binding.unused is not None:\n            record.borrow('unused', binding.unused, source_scope=True)",
                "        declare_source(record, 'unused', binding.unused)",
            )
            + FIELD_HELPER_SOURCE
        )
    elif form == "conditional_source":
        source = source.replace(
            "class Source:\n    def __init__(self, n: int):",
            "class Source:\n    def __init__(self, n: int, enabled: bool = True):",
        )
        source = source.replace(
            "        scope.storage = scope.field(ti.i32, shape=scope.dim('n'))",
            "        size = scope.dim('n')\n        if enabled:\n            scope.storage = scope.field(ti.i32, shape=size)\n"
            "        else:\n            scope.record('storage', None, optional=True)",
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    module = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] >= 57  # optional input presence
    schema = manifest["owners"]["definition_fixture.model.Model"]
    presence = {
        tuple(item["path"]): item["input_presence_attribute"]
        for item in schema.values() if item.get("input_presence_attribute") and item.get("path")
    }
    assert set(presence) == {("binding", "values"), ("binding", "unused")}
    assert module.constructors == module.preparations == 0
    reference = module.Harness(7)
    reference.source.storage.from_numpy(np.arange(7, dtype=np.int32))
    reference.prepare(True, False)
    reference.consumer.step(3)
    expected = reference.consumer.output.to_numpy()
    # The unused optional binding does not multiply the actual numerical code.
    family = next(value for value in manifest["entry_families"].values() if len(value["variants"]) > 1)
    assert len(family["variants"]) == 2
    assert set(family["domain"]) == {presence[("binding", "values")]}
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.model.Harness(7), code.host.model.Harness(31)
        a.source.storage.from_numpy(np.arange(7, dtype=np.int32))
        b.source.storage.from_numpy(np.arange(31, dtype=np.int32) * 2)
        a.prepare(True, False)
        a.consumer.step(3)
        np.testing.assert_array_equal(a.consumer.output.to_numpy(), expected)
        b.prepare(False, True)
        b.consumer.step(9)
        np.testing.assert_array_equal(b.consumer.output.to_numpy(), np.full(31, -1))
        previous = a.consumer.output
        saved = a.consumer.graph().bind({"delta": 5})
        a.prepare(False, True)
        a.consumer.step(3)
        np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.full(7, -1))
        saved.run()
        np.testing.assert_array_equal(previous.to_numpy(), np.arange(7) + 5)
        saved.close()
        a.prepare(True, True)
        a.consumer.step(11)
        np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.arange(7) + 11)
        if form == "constraint":
            Binding = code.host.model.Binding
            a.consumer.binding = Binding(7, a.source.storage, limit=8)
            with pytest.raises(ValueError, match="Dimension constraint"):
                a.consumer.step(0)
            with pytest.raises(ValueError, match="Dimension constraint"):
                a.consumer.prepare(Binding(7, a.source.storage, limit=8))
            a.consumer.prepare(Binding(7, None, limit=8))
            a.consumer.step(0)
            np.testing.assert_array_equal(a.consumer.output.to_numpy(), -1)
            a.prepare(True, True)
        a.consumer.binding = code.host.model.Binding(7, None)
        with pytest.raises(ValueError, match="presence|source|alias|allocation"):
            a.consumer.step(0)
        if form == "conditional_source":
            missing = code.host.model.Source(19, False)
            a.consumer.prepare(code.host.model.make_binding(missing, True, False))
            a.consumer.step(3)
            np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.full(19, -1))
    probe = tmp_path / "consume_optional_prepared.py"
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
            a, b = code.host.model.Harness(19), code.host.model.Harness(67)
            a.source.storage.from_numpy(np.arange(19, dtype=np.int32))
            a.prepare(True, True); b.prepare(False, False)
            a.consumer.step(4); b.consumer.step(9)
            np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.arange(19) + 4)
            np.testing.assert_array_equal(b.consumer.output.to_numpy(), np.full(67, -1))
        print('OPTIONAL_PREPARED_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OPTIONAL_PREPARED_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change",
    ["wrong_guard", "unknown_factory", "no_source", "unguarded_numerics", "unrelated_constraint", "foreign_dimension"],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_prepared_inputs_reject_unproven_sources(tmp_path, monkeypatch, change):
    source = _optional_prepared_input_source()
    if change == "wrong_guard":
        source = source.replace("if binding.values is not None:", "if binding.unused is not None:")
    elif change == "foreign_dimension":
        source = source.replace("size = record.dim('n')", "size = record.dim('n')\n        size = scope.dim('n')")
    elif change == "unrelated_constraint":
        source = source.replace(
            "record.borrow('values', binding.values, source_scope=True, dimensions={'n': size})",
            "record.borrow('values', binding.values, source_scope=True, dimensions={'n': size})\n"
            "            record.require_le('fits', size, size, when='unused')",
        )
    elif change == "unknown_factory":
        source = source.replace("source.storage if enabled else None", "unknown(source) if enabled else None")
        source += '\ndef unknown(source):\n    raise AssertionError("must not run")\n'
    elif change == "no_source":
        source = source.replace("source.storage if enabled else None", "None")
    else:
        source = source.replace("if ti.static(self.binding.values is not None):", "if ti.static(True):")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    if change != "unguarded_numerics":
        with pytest.raises(ti.aot.PackageExportError):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert not (tmp_path / "sdk").exists()
        assert sys.modules["definition_fixture.model"].constructors == 0
        return

    # This source is proven. Only instances missing the required binding are invalid.
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    model = sys.modules["definition_fixture.model"]
    assert model.constructors == model.preparations == 0
    schema = manifest["owners"]["definition_fixture.model.Model"]
    (source,) = [s for s in schema.values() if tuple(s.get("path", ())) == ("binding", "values")]
    _assert_present_only_entry(manifest, "step", source["input_presence_attribute"])
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        instance = code.host.model.Harness(7)
        instance.source.storage.from_numpy(np.arange(7, dtype=np.int32))
        instance.prepare(False, True)
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            instance.consumer.step(3)
        with pytest.raises(ValueError, match="missing or ambiguous package code"):
            instance.consumer.graph().bind({"delta": 3})
        np.testing.assert_array_equal(instance.consumer.output.to_numpy(), np.zeros(7))
        instance.prepare(True, False)
        instance.consumer.step(3)
        np.testing.assert_array_equal(instance.consumer.output.to_numpy(), np.arange(7) + 3)


@pytest.mark.parametrize("change", ["model_names", "duplicate_names", "shadowed_getattr"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_prepared_input_member_loops_require_fixed_names(tmp_path, monkeypatch, change):
    source = _optional_prepared_input_source()
    start = source.index("        if binding.values is not None:")
    end = source.index("        with resource_group(self, 'output'", start)
    names = (
        "binding.names"
        if change == "model_names"
        else "('values', 'values')" if change == "duplicate_names" else "('values', 'unused')"
    )
    source = (
        source[:start]
        + (
            f"        for name in {names}:\n"
            "            record.borrow(name, getattr(binding, name), source_scope=True, dimensions={'n': size})\n"
        )
        + source[end:]
    )
    if change == "shadowed_getattr":
        source = source.replace(
            "        size = record.dim('n')",
            "        getattr = lambda owner, key: None\n        size = record.dim('n')",
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match="fixed|unshadowed"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize("change", ["model_names", "shadowed_getattr", "getattr_default"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_nested_borrow_helpers_require_literal_members(tmp_path, monkeypatch, change):
    source = _nested_prepared_input_source()
    if change == "model_names":
        source = source.replace("for name in ('values', 'unused'):", "for name in binding.names:")
    elif change == "shadowed_getattr":
        source = source.replace(
            "def declare_members(record, binding):", "def declare_members(record, binding, getattr=None):"
        )
    else:
        source = source.replace("getattr(binding, name)", "getattr(binding, name, None)")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match="factory forwarding is unproven"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


def _prepared_input_source():
    source = RECORD_BORROW_SOURCE.replace(
        "record.borrow('values', self.storage,", "record.borrow('values', binding.values,"
    )
    source = source.replace("        scope.storage = scope.field(ti.i32, shape=scope.dim('n'))", "")
    source = source.replace("        scope = ti.experimental.ResourceScope(self)\n", "", 1)
    source = source.replace("        preparations += 1", "        preparations += 1\n        self.n = binding.n")
    source += """
@ti.data_oriented
class Source:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.storage = scope.field(ti.i32, shape=scope.dim('n'))
        scope.other = scope.field(ti.i32, shape=scope.dim('n'))
def make_binding(source):
    return Binding(source.n, source.storage)
class Harness:
    def __init__(self, n):
        scope = ti.experimental.ResourceScope(self)
        scope.source = Source(n)
        scope.consumer = Model(n)
    def prepare(self):
        binding = make_binding(self.source)
        self.consumer.prepare(binding)
"""
    return source


def _prepared_field_alias_source(*, cross_method=False):
    source = _prepared_input_source()
    source = source.replace(
        "        self.n = binding.n", "        self.n = binding.n\n        self.input = binding.values"
    )
    source = source.replace(
        "record = scope.record('binding', binding, optional=True)", "record = scope.record('binding', binding)"
    )
    source = source.replace(
        "        if binding is not None:\n            size = record.dim('n')\n"
        "            record.borrow('values', binding.values, source_scope=True, dimensions={'n': size})",
        "        record.dim('n')\n        scope.borrow('input', self.input, source_scope=True, dimensions={'n': scope.dim('n')})",
    )
    source = source.replace("self.binding.values[i]", "self.input[i]")
    if cross_method:
        source = source.replace("        constructors += 1", "        constructors += 1\n        self.input = None")
        source = source.replace("        self.input = binding.values", "        self.bind_input(binding.values)")
        source = source.replace(
            "@ti.data_oriented\nclass Source:",
            "    def bind_input(self, field):\n        self.input = field\n\n@ti.data_oriented\nclass Source:",
        )
    return source


def _free_prepared_input_source(source):
    start = source.index("    def prepare(self, binding):")
    end = source.index("    @ti.kernel", start)
    preparation = textwrap.dedent(source[start:end]).replace(
        "prepare(self, binding)", "prepare_external(owner, binding)"
    ).replace("self", "owner")
    return (source[:start] + "    def prepare(self, binding):\n"
            "        prepare_external(self, binding)\n" + source[end:] + "\n" + preparation)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_self_type_borrow_keeps_allocation_scope(tmp_path, monkeypatch):
    source = RECORD_BORROW_SOURCE.replace(
        "record.borrow('values', self.storage,", "record.borrow('values', binding.values,"
    ).replace(
        "        scope.storage = scope.field(ti.i32, shape=scope.dim('n'))",
        "        scope.storage = scope.field(ti.i32, shape=scope.dim('n'))\n"
        "        scope.sibling = scope.field(ti.f32, shape=scope.dim('n'))\n"
        "    def initialize(self):\n"
        "        self.prepare(make_binding(self))",
    )
    source += "\ndef make_binding(source):\n    return Binding(source.n, source.storage)\n"
    source = source.replace("builder.dispatch(self.step, delta)",
                            "builder.dispatch(self.step, delta, template_args={'self': self})")
    source = _free_prepared_input_source(source)
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n in (3, 19):
            for external in (False, True):
                results = []
                for host in (sys.modules["definition_fixture.model"], code.module("definition_fixture.model")):
                    model, other = host.Model(n), host.Model(n)
                    model.storage.from_numpy(np.arange(n, dtype=np.int32))
                    other.storage.from_numpy(np.arange(n, dtype=np.int32) + 40)
                    model.sibling.from_numpy(np.full(n, 7, dtype=np.float32))
                    # Same declared source type does not mean the same instance.
                    if external:
                        model.prepare(host.make_binding(other))
                    else:
                        model.initialize()
                    model.step(2)
                    np.testing.assert_array_equal(model.output.to_numpy(), np.arange(n) + 2 + 40 * external)
                    model.graph().run({"delta": -3})
                    np.testing.assert_array_equal(model.output.to_numpy(), np.arange(n) - 3 + 40 * external)
                    np.testing.assert_array_equal(model.storage.to_numpy(), np.arange(n))
                    np.testing.assert_array_equal(model.sibling.to_numpy(), np.full(n, 7))
                    results.append(model.output.to_numpy())
                np.testing.assert_array_equal(*results)


@pytest.mark.parametrize("preparation", ["method", "free", "module", "helper", "cross_method"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_inputs_accept_late_callers_with_known_contract(tmp_path, monkeypatch, preparation):
    source = (_prepared_field_alias_source(cross_method=True)
              if preparation == "cross_method" else _prepared_input_source())
    source += """
    def external(self, binding):
        self.consumer.prepare(binding)
    def explicit(self, binding):
        Model.prepare(self.consumer, binding)
"""
    extra = {}
    if preparation in ("free", "module", "helper"):
        source = _free_prepared_input_source(source)
    if preparation == "helper":
        start = source.index("    record = scope.record('binding', binding, optional=True)")
        end = source.index("    with resource_group(owner, 'output'", start)
        helper = source[start:end].replace(
            "        record.borrow('values', binding.values, source_scope=True, dimensions={'n': size})",
            "        dimensions = {'n': size}\n"
            "        record.borrow('values', binding.values, source_scope=True, dimensions=dimensions)",
        )
        source = (source[:start] + "    declare_binding(scope, binding)\n" + source[end:]
                  + "\ndef declare_binding(scope, binding):\n" + helper)
    if preparation == "module":
        start = source.index("def prepare_external(owner,")
        extra["preparation"] = (
            "import taichi_forge as ti\nfrom resource_contexts import resource_group\npreparations = 0\n"
            + source[start:].replace("owner", "target")
        )
        source = "from .preparation import prepare_external\n" + source[:start]
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source, extra_modules=extra)
    model = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert model.constructors == model.preparations == 0
    reference = model.Harness(7)
    reference.source.storage.from_numpy(np.arange(7, dtype=np.int32))
    reference.external(model.make_binding(reference.source))
    reference.consumer.step(3)
    expected = reference.consumer.output.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        host = code.host.model
        a, b = host.Harness(7), host.Harness(19)
        a.source.storage.from_numpy(np.arange(7, dtype=np.int32))
        b.source.storage.from_numpy(np.arange(19, dtype=np.int32) * 2)
        a.external(host.make_binding(a.source))
        a.consumer.step(3)
        np.testing.assert_array_equal(a.consumer.output.to_numpy(), expected)
        b.explicit(host.make_binding(b.source))
        b.consumer.step(5)
        np.testing.assert_array_equal(b.consumer.output.to_numpy(), np.arange(19) * 2 + 5)
        saved = a.consumer.graph().bind({"delta": 11})
        old = a.consumer.output
        a.explicit(host.make_binding(b.source))
        a.consumer.step(9)
        saved.run()
        np.testing.assert_array_equal(old.to_numpy(), np.arange(7) + 11)
        np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.arange(19) * 2 + 9)
        np.testing.assert_array_equal(b.consumer.output.to_numpy(), np.arange(19) * 2 + 5)
        saved.close()
        for binding, message in ((host.Binding(19, b.source.other), "declared allocation member"),
                                 (host.Binding(18, b.source.storage), "Dimension constraint")):
            resources = set(runtime._resources)
            with pytest.raises(ValueError, match=message):
                a.external(binding)
            assert set(runtime._resources) == resources
        with load_package(runtime, tmp_path / "sdk") as foreign:
            field = foreign.host.model.Source(19).storage
            with pytest.raises(ValueError, match="child owner"):
                a.explicit(host.Binding(19, field))
    probe = tmp_path / "consume_late_input.py"
    probe.write_text(textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            host = code.host.model
            a, b = host.Harness(11), host.Harness(23)
            b.source.storage.from_numpy(np.arange(23, dtype=np.int32))
            a.external(host.make_binding(b.source))
            a.consumer.step(4)
            np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.arange(23) + 4)
        print('LATE_INPUT_SOURCE_FREE_OK')
    """), encoding="utf8")
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LATE_INPUT_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("alias", [False, True, "explicit", "cross_method", "mapping_reader", "optional_reader", "local_optional_reader"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_inputs_follow_record_factory_sources(tmp_path, monkeypatch, alias):
    source = _prepared_input_source()
    if alias in (True, "cross_method"):
        source = _prepared_field_alias_source(cross_method=alias == "cross_method")
    elif alias == "explicit":
        source = source.replace("self.consumer.prepare(binding)", "Model.prepare(self.consumer, binding)")
    elif alias in ("mapping_reader", "optional_reader", "local_optional_reader"):
        source = "from collections.abc import Mapping\n" + source
        source = source.replace(
            "return Binding(source.n, source.storage)",
            "return Binding(read_member(source, 'n'), read_member(source, 'storage'))",
        )
        source += "\ndef read_member(owner, name):\n    if isinstance(owner, Mapping):\n        return owner.get(name)\n    return getattr(owner, name)\n"
        if alias in ("optional_reader", "local_optional_reader"):
            source = source.replace(
                "def make_binding(source):\n    return Binding(read_member(source, 'n'), read_member(source, 'storage'))",
                "def make_binding(source, prefix='stor', enabled=True):\n"
                "    if not enabled:\n        return None\n"
                "    return Binding(read_member(source, 'n'), read_member(source, prefix + 'age'))",
            ).replace("binding = make_binding(self.source)", "binding = make_binding(self.source, enabled=self.enabled)")
            source = source.replace("class Harness:\n    def __init__(self, n):", "class Harness:\n    def __init__(self, n):\n        self.enabled = True")
            source = source.replace("        self.n = binding.n", "        if binding is not None:\n            self.n = binding.n")
        if alias == "local_optional_reader":
            start = source.index("    def prepare(self, binding):")
            end = source.index("    @ti.kernel", start)
            body = source[start:end].replace("binding", "selected")
            body = body.replace("def prepare(self, selected):", "def prepare(self, binding):\n        selected = select_binding(binding)")
            # Preserve the public record attribute while its local source is optional.
            body = body.replace("scope.record('selected'", "scope.record('binding'")
            source = source[:start] + body + source[end:]
            source += "\ndef select_binding(binding):\n    if binding is None:\n        return None\n    if binding.n < 0:\n        return None\n    return binding\n"
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    module = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 56
    assert module.constructors == module.preparations == 0
    reference = module.Harness(7)
    reference.source.storage.from_numpy(np.arange(7, dtype=np.int32))
    reference.prepare()
    reference.consumer.step(3)
    expected = reference.consumer.output.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        host = code.host.model
        a, b = host.Harness(7), host.Harness(31)
        assert not hasattr(a.consumer, "output")
        a.source.storage.from_numpy(np.arange(7, dtype=np.int32))
        b.source.storage.from_numpy(np.arange(31, dtype=np.int32) * 2)
        a.prepare()
        b.prepare()
        a.consumer.step(3)
        np.testing.assert_array_equal(a.consumer.output.to_numpy(), expected)
        saved = a.consumer.graph().bind({"delta": 5})
        previous = a.consumer.output
        # Rebind the consumer to another valid Source instance of a new size.
        # Already prepared work retains both the old input and output groups.
        a.consumer.prepare(host.make_binding(b.source))
        a.consumer.step(9)
        saved.run()
        np.testing.assert_array_equal(previous.to_numpy(), np.arange(7) + 5)
        np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.arange(31) * 2 + 9)
        saved.close()
        resources = set(runtime._resources)
        with pytest.raises(ValueError, match="declared allocation member"):
            a.consumer.prepare(host.Binding(31, b.source.other))
        assert set(runtime._resources) == resources
        a.consumer.prepare(host.make_binding(b.source))
        resources = set(runtime._resources)
        with pytest.raises(ValueError, match="Dimension constraint"):
            a.consumer.prepare(host.Binding(6, a.source.storage))
        assert set(runtime._resources) == resources
        contract = next(
            item
            for item in manifest["owners"]["definition_fixture.model.Model"].values()
            if item.get("input_method") == ("bind_input" if alias == "cross_method" else "prepare")
        )
        assert getattr(a.consumer, contract["source_path"][0]) is b.source
        a.consumer.prepare(host.make_binding(b.source))
        if alias in (True, "cross_method"):
            a.consumer.input = b.source.other
        else:
            a.consumer.binding = host.Binding(31, b.source.other)
        with pytest.raises(ValueError, match="source|alias|allocation"):
            a.consumer.step(0)
        with load_package(runtime, tmp_path / "sdk") as foreign:
            other_source = foreign.host.model.Source(13)
            resources = set(runtime._resources)
            with pytest.raises(ValueError, match="child owner"):
                a.consumer.prepare(host.Binding(13, other_source.storage))
            assert set(runtime._resources) == resources
            assert getattr(a.consumer, contract["source_path"][0]) is b.source
        if alias in ("optional_reader", "local_optional_reader"):
            a.enabled = False
            a.prepare()
            a.consumer.step(17)
            np.testing.assert_array_equal(a.consumer.output.to_numpy(), -1)
            a.enabled = True
            a.prepare()
            a.consumer.step(17)
            np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.arange(7) + 17)
    probe = tmp_path / "consume_prepared_input.py"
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
            a, b = code.host.model.Harness(19), code.host.model.Harness(67)
            a.source.storage.from_numpy(np.arange(19, dtype=np.int32))
            b.source.storage.from_numpy(np.arange(67, dtype=np.int32) * 2)
            a.prepare(); b.prepare()
            a.consumer.step(4); b.consumer.step(9)
            np.testing.assert_array_equal(a.consumer.output.to_numpy(), np.arange(19) + 4)
            np.testing.assert_array_equal(b.consumer.output.to_numpy(), np.arange(67) * 2 + 9)
        print('PREPARED_INPUT_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PREPARED_INPUT_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("change", ["second_writer", "conditional_writer", "unknown_source"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_cross_method_inputs_require_unique_proven_binding(tmp_path, monkeypatch, change):
    source = _prepared_field_alias_source(cross_method=True)
    if change == "second_writer":
        source = source.replace(
            "@ti.data_oriented\nclass Source:",
            "    def rebind(self, field):\n        self.input = field\n\n@ti.data_oriented\nclass Source:",
        )
    elif change == "conditional_writer":
        source = source.replace(
            "        self.input = field", "        if field is not None:\n            self.input = field"
        )
    else:
        source = source.replace("        self.input = field", "        self.input = unknown(field)")
        source += "\ndef unknown(field):\n    raise AssertionError('must not execute')\n"
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match="ordinary binding method|prepared Field input"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize("change", ["two_sources", "conditional_sources", "unreachable", "mutable"])
@pytest.mark.parametrize("free_preparation", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_prepared_inputs_require_one_source_contract(tmp_path, monkeypatch, change, free_preparation):
    source = _prepared_input_source()
    if change == "two_sources":
        source += "\n    def other(self):\n        self.consumer.prepare(Binding(self.source.n, self.source.other))\n"
    elif change == "conditional_sources":
        source = source.replace(
            "def make_binding(source):\n    return Binding(source.n, source.storage)",
            "def make_binding(source):\n    if source.use_other:\n"
            "        return Binding(source.n, source.other)\n    return Binding(source.n, source.storage)",
        )
    elif change == "unreachable":
        source = source.replace("        self.consumer.prepare(binding)", "        pass")
    else:
        source = source.replace("@dataclass(frozen=True)", "@dataclass")
    if free_preparation:
        source = _free_prepared_input_source(source)
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match="prepared Field input requires"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_prepared_record_borrows_preserve_source_layout(tmp_path, monkeypatch):
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=RECORD_BORROW_SOURCE)
    module = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 55
    assert module.constructors == module.preparations == 0
    Binding = module.Binding
    reference = package.Model(7)
    reference.storage.from_numpy(np.arange(7, dtype=np.int32))
    reference.prepare(Binding(7, reference.storage))
    reference.step(3)
    expected = reference.output.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7), code.host.Model(31)
        a.storage.from_numpy(np.arange(7, dtype=np.int32))
        a.prepare(Binding(7, a.storage))
        b.prepare(None)
        a.step(3)
        b.step(8)
        np.testing.assert_array_equal(a.output.to_numpy(), expected)
        np.testing.assert_array_equal(b.output.to_numpy(), -1)
        old = a.output
        saved = a.graph().bind({"delta": 5})
        a.prepare(None)
        a.step(99)
        saved.run()
        np.testing.assert_array_equal(old.to_numpy(), np.arange(7) + 5)
        np.testing.assert_array_equal(a.output.to_numpy(), -1)
        saved.close()
        resources = set(runtime._resources)
        with pytest.raises(ValueError, match="record member"):
            a.prepare(Binding(7, b.storage))
        assert set(runtime._resources) == resources
        with pytest.raises(ValueError, match="Dimension constraint"):
            a.prepare(Binding(6, a.storage))
        assert set(runtime._resources) == resources
        a.prepare(Binding(7, a.storage))
        a.binding = Binding(7, b.storage)
        with pytest.raises(ValueError, match="alias|source|allocation"):
            a.step(1)
    probe = tmp_path / "consume_record_borrow.py"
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
            Model = code.host.Model
            Binding = sys.modules[Model.__module__].Binding
            a, b = Model(19), Model(67)
            a.storage.from_numpy(np.arange(19, dtype=np.int32))
            b.storage.from_numpy(np.arange(67, dtype=np.int32) * 2)
            a.prepare(Binding(19, a.storage)); b.prepare(Binding(67, b.storage))
            a.step(4); b.step(9)
            np.testing.assert_array_equal(a.output.to_numpy(), np.arange(19) + 4)
            np.testing.assert_array_equal(b.output.to_numpy(), np.arange(67) * 2 + 9)
            a.prepare(None)
            a.step(0)
            np.testing.assert_array_equal(a.output.to_numpy(), -1)
        print('RECORD_BORROW_SOURCE_FREE_OK')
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
    assert "RECORD_BORROW_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("change", ["effect", "condition", "loop", "call", "shadow"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_declaration_helpers_reject_unproven_execution(tmp_path, monkeypatch, change):
    helper = RECORD_HELPER_SOURCE
    if change == "effect":
        helper = helper.replace("    count =", "    effects.append(1)\n    count =")
    elif change == "condition":
        helper = helper.replace("if bounded:", "if layout.n:")
    elif change == "loop":
        helper = helper.replace("('mode', 'ignored')", "layout.names")
    elif change == "call":
        helper = helper.replace("return count", "return layout.compute(count)")
    source = _record_helper_fixture(tmp_path, monkeypatch, helper)
    if change == "shadow":
        source = source.replace(
            "        parent = declare_layout",
            "        declare_layout = layout.compute\n        parent = declare_layout",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    reason = ("Conditional resources require an unconditional declared boolean owner static"
              if change == "condition" else "factory forwarding is unproven|binding is shadowed")
    with pytest.raises(ti.aot.PackageExportError, match=reason):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["declaration_helpers"].effects == []
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize(
    "change", ["recursive", "effect", "local_shadow", "argument_shadow", "argument_order", "model_dictionary"]
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_nested_declaration_helpers_reject_unproven_dependencies(tmp_path, monkeypatch, change):
    helper = RECORD_HELPER_SOURCE.replace("def declare_layout(", "def declare_record(")
    helper += """
def declare_layout(scope, layout, capacity, dtype, *, bounded=True):
    return declare_record(scope, layout, capacity, dtype, bounded=bounded)
"""
    if change == "recursive":
        helper = helper.replace(
            "    count = scope.dim('capacity')", "    count = declare_layout(scope, layout, capacity, dtype)"
        )
    elif change == "effect":
        helper = helper.replace("    count =", "    effects.append(1)\n    count =")
    elif change == "local_shadow":
        helper += "    declare_record = layout\n"
    elif change == "argument_shadow":
        helper = helper.replace(
            "def declare_layout(scope, layout, capacity, dtype, *, bounded=True):",
            "def declare_layout(scope, layout, capacity, dtype, *, bounded=True, declare_record=None):",
        )
    elif change == "argument_order":
        helper = helper.replace(
            "return declare_record(scope, layout, capacity, dtype, bounded=bounded)",
            "return scope.require_le('bound', layout.n, declare_record(scope, layout, capacity, dtype), when='capacity')",
        )
    else:
        helper = helper.replace(
            "    count =", "    sizes = {name: scope.dim(name) for name in layout.names}\n    count ="
        )
    source = _record_helper_fixture(tmp_path, monkeypatch, helper)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="factory forwarding is unproven"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["declaration_helpers"].effects == []
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("attribute", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_declaration_helper_preserves_unused_argument_evaluation(tmp_path, monkeypatch, attribute):
    helper = RECORD_HELPER_SOURCE.replace("bounded=True", "bounded=True, unused=None")
    missing = "layout.missing_input" if attribute else "missing_input"
    error = AttributeError if attribute else NameError
    source = _record_helper_fixture(tmp_path, monkeypatch, helper).replace(
        "scope, layout, capacity, Scalar)", f"scope, layout, capacity, Scalar, unused={missing})"
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    Layout = sys.modules["definition_fixture.model"].Layout
    with pytest.raises(error, match="missing_input"):
        package.Model(7, Layout(5, 2.5))
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        registered = set(runtime._resources)
        with pytest.raises(error, match="missing_input"):
            library.host.Model(7, Layout(5, 2.5))
        assert set(runtime._resources) == registered


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_declaration_helper_reads_attribute_arguments_once_in_order(tmp_path, monkeypatch):
    helper = RECORD_HELPER_SOURCE.replace("bounded=True", "bounded=True, first=None, second=None")
    source = _record_helper_fixture(tmp_path, monkeypatch, helper).replace(
        "capacity: int, layout):", "capacity: int, layout, inputs):"
    ).replace("scope, layout, capacity, Scalar)",
              "scope, layout, capacity, Scalar, first=inputs.first, second=inputs.second)")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    Layout = sys.modules["definition_fixture.model"].Layout

    class Inputs:
        def __init__(self):
            self.reads = []

        @property
        def first(self):
            self.reads.append("first")
            return 1

        @property
        def second(self):
            self.reads.append("second")
            return 2

    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        for constructor in (package.Model, library.host.Model):
            inputs = Inputs()
            constructor(7, Layout(5, 2.5), inputs)
            assert inputs.reads == ["first", "second"]


@pytest.mark.parametrize(
    "change, message",
    [
        ("alias", "Record declaration requires"),
        ("allocation", "cannot allocate Fields"),
        ("unknown", "requires declared dimensions|declared dimension algebra"),
        ("parent", "parent_dim requires"),
        ("scope", "cannot escape their ResourceScope"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_records_reject_unsafe_declaration_paths(tmp_path, monkeypatch, change, message):
    source = RECORD_RESOURCES_SOURCE
    if change == "alias":
        source = source.replace("        count =", "        record = layout\n        count =")
    elif change == "allocation":
        source = source.replace(
            "        count =", "        record.extra = record.field(ti.i32, shape=())\n        count ="
        )
    elif change == "unknown":
        source = source.replace("count, outer, when=", "count, layout.n, when=")
    elif change == "scope":
        source = source.replace("shape=parent", "shape=outer")
    else:
        source = source.replace("scope.dim('capacity')", "scope.parent_dim('capacity')")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=message):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0
