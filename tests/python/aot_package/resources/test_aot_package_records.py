"""Record helpers, optional layouts and resource borrowing."""

import importlib
import json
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
from tests.python.aot_package.support.resources import _resource_context_fixture


@pytest.mark.parametrize("forwarded", [False, True, "attribute", "nested"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_records_preserve_paths_static_projection_and_parent_constraints(tmp_path, monkeypatch, forwarded):
    source = _record_helper_fixture(tmp_path, monkeypatch) if forwarded else RECORD_RESOURCES_SOURCE
    if forwarded == "nested":
        helper = RECORD_HELPER_SOURCE.replace(
            "def declare_layout(scope, layout, capacity, dtype, *, bounded=True):",
            "def declare_record(scope, layout, capacity, dtype, *, bounded=True):",
        )
        helper += """
def declare_layout(scope, layout, capacity, dtype, *, bounded=True):
    return declare_record(scope, layout, capacity, dtype, bounded=bounded)
"""
        helper = helper.replace(
            "    return count", "    sizes = {name: scope.dim(name) for name in ('capacity',)}\n    return count"
        )
        source = _record_helper_fixture(tmp_path, monkeypatch, helper)
    if forwarded == "attribute":
        source = source.replace(
            "        self.capacity = capacity", "        self.input_layout = layout\n        self.capacity = capacity"
        )
        source = source.replace(
            "declare_layout(scope, layout, capacity, Scalar)",
            "declare_layout(scope, self.input_layout, self.capacity, Scalar)",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 19
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["entries"]) == 4  # two step variants, common clear, unimported public entry
    family = next(iter(manifest["entry_families"].values()))
    assert list(family["paths"].values()) == [["layout", "mode"]]
    if forwarded:
        assert sys.modules["declaration_helpers"].effects == []
        assert manifest["declaration_factories"][0]["kind"] == "declaration_helper"
        if forwarded == "nested":
            dependency = manifest["declaration_factories"][0]["dependencies"][0]
            assert dependency["definition"] == "declaration_helpers.declare_record"
            assert len(dependency["sha256"]) == 64
        assert "from declaration_helpers" not in (tmp_path / "sdk/host/model.py").read_text()
    original = package.Model(7, sys.modules["definition_fixture.model"].Layout(5, 2.5, True))
    original.clear()
    original.step()
    np.testing.assert_array_equal(original.values.to_numpy(), [5, 6, 7, 8, 9, -1, -1])
    consumer = tmp_path / "consume_records.py"
    consumer.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'declaration_helpers'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as library:
            Model = library.host.Model
            Layout = sys.modules[Model.__module__].Layout
            layout = Layout(5, 2.5, True)
            a = Model(7, layout)
            b = Model(23, Layout(23, 1.5, False, True))
            assert a.layout is layout
            a.clear(); b.clear()
            a.step(); b.step()
            np.testing.assert_array_equal(a.values.to_numpy(), [5,6,7,8,9,-1,-1])
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(23) + 1.5)
            graph = a.graph()
            prepared = graph.bind({})
            a.layout = Layout(8, 99., True)
            for operation in (a.step, lambda: graph.bind({})):
                try:
                    operation()
                except ValueError as error:
                    assert 'Dimension constraint' in str(error)
                else:
                    raise AssertionError('Out of bounds record dimension accepted')
            a.clear()  # This entry does not use layout.n or its constraint.
            prepared.run()
            np.testing.assert_array_equal(a.values.to_numpy(), [5,6,7,8,9,-1,-1])
            prepared.close()
            existing = set(runtime._resources)
            try:
                Model(3, Layout(4, 1.))
            except ValueError as error:
                assert 'Dimension constraint' in str(error)
            else:
                raise AssertionError('Invalid constructor relation accepted')
            assert set(runtime._resources) == existing
            a.layout = Layout(2, 4., False, True)
            a.step()
            np.testing.assert_array_equal(a.values.to_numpy()[:2], [4, 5])
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(23) + 1.5)
        print('PACKAGE_RECORDS_OK')
    """),
        encoding="utf8",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(consumer), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=True, no_bytecode=True),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PACKAGE_RECORDS_OK" in result.stdout


def _record_workspace_source():
    source = (
        _optional_record_source()
        .replace(
            "import taichi_forge as ti",
            "import taichi_forge as ti\nfrom resource_contexts import resource_group",
        )
        .replace(
            "    def __init__(self, capacity: int, layout):",
            "    def __init__(self):\n        pass\n"
            "    def prepare(self, capacity: int, layout, fail=False, skip=False):\n"
            "        if skip:\n            return",
        )
    )
    source = source.replace(
        "        unused = scope.record('unused', layout, optional=True)",
        "            with resource_group(self, 'workspace', initialization='zero') as fields:\n"
        "                fields.workspace = fields.field(ti.f32, shape=fields.dim('capacity'))\n"
        "        unused = scope.record('unused', layout, optional=True)",
    )
    source = source.replace(
        "        scope.values = scope.field(ti.f32, shape=parent)",
        "        with resource_group(self, 'state', initialization='zero') as fields:\n"
        "            fields.values = fields.field(ti.f32, shape=fields.dim('capacity'))\n"
        "            if fail:\n"
        "                raise ValueError('preparation failure')",
    )
    source = source.replace(
        "self.values[i] = i + gain", "self.workspace[i] = i + gain\n                self.values[i] = self.workspace[i]"
    )
    source += """
@ti.data_oriented
class Reader:
    def __init__(self, values):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('alias', values, source_scope=True)
    @ti.kernel
    def step(self):
        for i in self.alias:
            self.alias[i] += 1

class Root:
    def __init__(self, capacity):
        scope = ti.experimental.ResourceScope(self)
        scope.source = Model()
        self.source.prepare(capacity, Layout(capacity, 0.))
        scope.reader = Reader(self.source.workspace)
"""
    return source


def _check_optional_layout_selection(manifest):
    # Only layout presence changes the resource ABI. Prepare supplies mode on
    # the present path. Unread records and members do not enter either domain.
    assert manifest["version"] == 81
    assert len(manifest["entry_families"]) == 1
    family = next(iter(manifest["entry_families"].values()))
    assert family["record_presence"] == ["layout"]
    assert len(family["variants"]) == 2
    selected = set()
    for variant in family["variants"]:
        assert set(variant["selection"]) == {"layout"}
        present = tuple(variant["selection"]["layout"])
        selected.add(present)
        captures = manifest["entries"][variant["symbol"]]["captures"]
        prepared = [(item["path"], tuple(map(tuple, item["prepare_static"])))
                    for item in captures if "prepare_static" in item]
        if present[1]:
            assert prepared == [(["layout", "mode"], (("bool", False), ("bool", True)))]
        else:
            assert not prepared
    assert selected == {("bool", False), ("bool", True)}


@pytest.mark.parametrize("alias", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_record_prepares_only_its_workspace(tmp_path, monkeypatch, alias):
    source = _record_workspace_source()
    if alias:
        source = source.replace("if skip:\n            return", "if skip:\n            return None")
        source += "\n@dataclass(frozen=True)\nclass Input:\n    layout: object\n"
        source = source.replace(
            "        record = scope.record('layout', layout, optional=True)",
            "        incoming = Input(layout)\n        self.layout = incoming.layout\n"
            "        record = scope.record('layout', incoming.layout, optional=True)",
        )
        source = source.replace("        if layout is not None:", "        if self.layout is not None:")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    module = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    _check_optional_layout_selection(manifest)
    assert module.constructors == 0
    reference = module.Model()
    reference.prepare(7, module.Layout(5, 2.5, True))
    reference.step()
    expected = reference.values.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        Model, Layout = code.host.model.Model, code.host.model.Layout
        a, b = Model(), Model()
        a.prepare(7, Layout(5, 2.5, True))
        b.prepare(31, None)
        assert not hasattr(b, "workspace")
        assert len(b._forge_package_field_groups) == 1
        assert len(a._forge_package_field_groups) == 2
        a.step()
        b.step()
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        np.testing.assert_array_equal(b.values.to_numpy(), -5)
        root = code.host.model.Root(11)
        root.reader.step()
        np.testing.assert_array_equal(root.source.workspace.to_numpy(), 1)
        root.source.layout = None
        with pytest.raises(ValueError, match="presence changed"):
            root.reader.step()
        with pytest.raises(ValueError, match="presence changed"):
            type(root.reader)(root.source.workspace)
        previous = a.values
        workspace = a.workspace
        saved = a.graph().bind({})
        registered = set(runtime._resources)
        groups = dict(a._forge_package_field_groups)
        a.prepare(19, None, skip=True)
        assert a.values is previous and a.workspace is workspace
        assert a._forge_package_field_groups == groups
        assert set(runtime._resources) == registered
        with pytest.raises(ValueError, match="preparation failure"):
            a.prepare(7, Layout(5, 2.5, True), fail=True)
        assert a.values is previous and a.workspace is workspace
        assert a._forge_package_field_groups == groups
        assert set(runtime._resources) == registered
        a.step()
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        a.prepare(19, None)
        a.step()
        np.testing.assert_array_equal(a.values.to_numpy(), -5)
        assert not hasattr(a, "workspace")
        saved.run()
        np.testing.assert_array_equal(previous.to_numpy(), expected)
        saved.close()
        a.prepare(67, Layout(67, 3.0, False))
        assert a.workspace is not workspace
        a.step()
        np.testing.assert_array_equal(a.values.to_numpy(), np.arange(67) + 3)
        # Changing only presence must not retroactively allocate missing state.
        b.layout = Layout(31, 1.0)
        with pytest.raises((ValueError, AttributeError), match="workspace|layout|resource"):
            b.step()
    probe = tmp_path / "consume_record_workspace.py"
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
            Model, Layout = code.host.model.Model, code.host.model.Layout
            a, b = Model(), Model()
            a.prepare(13, Layout(13, 2.))
            b.prepare(31, None)
            old = a.values
            call = a.graph().bind({})
            a.prepare(67, None)
            assert not hasattr(a, 'workspace') and not hasattr(b, 'workspace')
            call.run(); a.step(); b.step()
            np.testing.assert_array_equal(old.to_numpy(), np.arange(13) + 2)
            np.testing.assert_array_equal(a.values.to_numpy(), -5)
            np.testing.assert_array_equal(b.values.to_numpy(), -5)
            call.close()
            a.prepare(129, Layout(129, 3., True))
            a.step()
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(129) + 6)
        print('RECORD_WORKSPACE_SOURCE_FREE_OK')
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
    assert "RECORD_WORKSPACE_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("query", (None, "workspace", "equality"))
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_dynamic_record_owns_optional_workspace(tmp_path, monkeypatch, query):
    source = """
from dataclasses import dataclass
import taichi_forge as ti
from resource_contexts import resource_group
@dataclass(frozen=True)
class Packet:
    count: int
    value: int
@ti.data_oriented
class Model:
    def __init__(self):
        self.packet = None
        s = ti.experimental.ResourceScope(self)
        s.counter = s.field(ti.i32, shape=())
    def prepare(self, packet, fail=False, skip=False):
        if skip:
            return
        s = ti.experimental.ResourceScope(self)
        record = s.record('packet', packet, optional=True)
        if packet is not None:
            record.dim('count')
            record.value('value', ti.i32)
            self.capacity = max(1, packet.count)
            with resource_group(self, 'work', initialization='zero') as fields:
                fields.workspace = fields.field(ti.i32, shape=fields.dim('capacity'))
                if fail:
                    raise ValueError('preparation failure')
            record.require_le('fits', record.dim('count'), record.parent_dim('capacity'), when='value')
    @ti.real_func
    def store(self, i: ti.i32):
        self.workspace[i] = self.packet.value + i
    @ti.kernel
    def step(self):
        self.counter[None] += 1
        if ti.static(self.packet is not None):
            for i in range(self.packet.count):
                self.store(i)
    @ti.kernel
    def required(self) -> ti.i32:
        return self.workspace[0]
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
"""
    if query:
        predicate = "self.workspace is not None" if query == "workspace" else "self.packet == None"
        source += f"\n    @ti.kernel\n    def present(self) -> ti.i32:\n        return ti.cast(ti.static({predicate}), ti.i32)\n"
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    if query == "equality":
        with pytest.raises(ti.aot.PackageExportError, match="require 'is None'"):
            ti.aot.export_package(package, tmp_path / "sdk")
        return
    original = sys.modules["definition_fixture.model"]
    reference = original.Model()
    reference.prepare(original.Packet(5, 3))
    reference.step()
    expected = reference.workspace.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 65 and not manifest["entry_families"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        Model, Packet = code.host.model.Model, code.host.model.Packet
        a, b = Model(), Model()
        a.prepare(Packet(5, 3))
        b.prepare(None)
        if query == "workspace":
            # Presence comes from the owning record, without reading missing storage.
            assert a.present() == 1 and b.present() == 0
        assert len(a._forge_package_field_groups) == 2
        assert len(b._forge_package_field_groups) == 1 and not hasattr(b, "workspace")
        a.step()
        b.step()
        np.testing.assert_array_equal(a.workspace.to_numpy(), expected)
        old = a.workspace
        with a.graph().bind({}) as call:
            a.prepare(None)
            if query == "workspace":
                assert a.present() == 0
            assert not hasattr(a, "workspace") and len(a._forge_package_field_groups) == 1
            a.step()
            call.run()
            np.testing.assert_array_equal(old.to_numpy(), expected)
        with pytest.raises(ValueError, match="presence"):
            a.required()
        a.prepare(Packet(7, 11))
        saved = a.workspace
        groups = dict(a._forge_package_field_groups)
        a.prepare(None, skip=True)
        assert a.workspace is saved and a._forge_package_field_groups == groups
        with pytest.raises(ValueError, match="preparation failure"):
            a.prepare(Packet(19, 11), fail=True)
        assert a.workspace is saved and a._forge_package_field_groups == groups
        with pytest.raises(ValueError, match="dimension|Dimension|shape"):
            a.step()
        a.prepare(Packet(19, 17))
        a.step()
        np.testing.assert_array_equal(a.workspace.to_numpy(), np.arange(19) + 17)
        b.prepare(Packet(19, 23))
        b.step()
        own = a.workspace
        a.workspace = b.workspace
        with pytest.raises(ValueError, match="owned Field"):
            a.step()
        a.workspace = own
        with b.graph().bind({}) as call:
            call.run()
        np.testing.assert_array_equal(b.workspace.to_numpy(), np.arange(19) + 23)
    probe = tmp_path / "consume_dynamic_workspace.py"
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
            a, b = code.host.model.Model(), code.host.model.Model()
            Packet = code.host.model.Packet
            a.prepare(Packet(13, 7)); b.prepare(None)
            old = a.workspace
            with a.graph().bind({}) as call:
                a.prepare(None)
                assert not hasattr(a, 'workspace') and not hasattr(b, 'workspace')
                call.run(); a.step(); b.step()
                np.testing.assert_array_equal(old.to_numpy(), np.arange(13) + 7)
            a.prepare(Packet(31, 9)); a.step()
            np.testing.assert_array_equal(a.workspace.to_numpy(), np.arange(31) + 9)
        print('DYNAMIC_WORKSPACE_SOURCE_FREE_OK')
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
    assert "DYNAMIC_WORKSPACE_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_required_conditional_workspace_selects_only_admissible_code(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, unused: bool):
        self.n = n
        self.enabled = enabled
        self.unused = unused
        s = ti.experimental.ResourceScope(self)
        s.static('enabled', choices=(False, True))
        s.static('unused', choices=(False, True))
        s.counter = s.field(ti.i32, shape=())
        s.extra = s.field(ti.i32, shape=s.dim('n')) if self.unused else None
        s.workspace = s.field(ti.i32, shape=s.dim('n')) if self.enabled else None
    @ti.kernel
    def step(self):
        for i in self.workspace:
            self.workspace[i] = i + 3
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    (family,) = manifest["entry_families"].values()
    assert len(family["variants"]) == 1 and set(family["domain"]) == {"enabled"}
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for unused in (False, True):
            model = code.host.Model(17, True, unused)
            model.step()
            np.testing.assert_array_equal(model.workspace.to_numpy(), np.arange(17) + 3)
            with model.graph().bind({}) as call:
                call.run()
            np.testing.assert_array_equal(model.workspace.to_numpy(), np.arange(17) + 3)
        missing = code.host.Model(5, False, True)
        assert missing.workspace is None
        with pytest.raises(ValueError, match="configuration|variant|selection"):
            missing.step()
        with pytest.raises(ValueError, match="configuration|variant|selection"):
            missing.graph().bind({})


@pytest.mark.parametrize("workspace", [False, True], ids=["block", "local_tensor"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_missing_resource_after_model_block_tracks_helper(tmp_path, monkeypatch, workspace):
    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, enabled: bool, passes: int, block: int):
        self.enabled, self.passes, self.block = enabled, passes, block
        scope = ti.experimental.ResourceScope(self)
        scope.dim('block')
        scope.static('enabled', choices=(False, True))
        scope.static('passes', choices=(0, 1))
        scope.out = scope.field(ti.i32, shape=())
        scope.extra = scope.field(ti.i32, shape=()) if self.enabled else None
    @ti.func
    def value(self):
        result = 11
        for _ in ti.static(range(self.passes)):
            result = self.extra[None] + 3
        return result
    @ti.kernel
    def step(self):
        ti.loop_config(block_dim=self.block)
        for i in range(1):
            self.out[None] = self.value()
"""
    if workspace:
        source = source.replace("self.out[None] = self.value()", """scratch = ti.Vector.zero(ti.i32, self.block)
            scratch[0] = self.value()
            self.out[None] = scratch[0]""")
    cache = tmp_path / "cache"
    module_path = tmp_path / "block_rejection.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    for label in ("seed", "warm", "damaged", "edited", "clean"):
        edited = label in ("edited", "clean")
        if label == "damaged":
            history = cache / "portable/declarations/latest.json"
            index = json.loads(history.read_bytes())
            index["rejections"].clear()
            history.write_text(json.dumps(index), encoding="utf8")
        if label == "clean":
            cache = tmp_path / "fresh-cache"
        module_path.write_text(source.replace("self.extra[None] + 3", "7") if edited else source, encoding="utf8")
        module = importlib.import_module(module_path.stem)
        output = tmp_path / label
        try:
            ti.aot.export_package(module, output, arch=ti.cpu, artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(module_path.stem)
        index = json.loads((cache / "portable/declarations/latest.json").read_bytes())
        assert bool(index["rejections"]) == (not edited)
        if not edited:
            assert any(symbol is None for family in index["entry_families"].values()
                       for _, symbol, _ in family["visits"])
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as sdk:
            present = sdk.host.Model(True, 1, 16)
            present.step()
            assert present.out[None] == (7 if edited else 3)
            model = sdk.host.Model(False, 1, 32)
            if edited:
                model.step()
                assert model.out[None] == 7
            else:
                with pytest.raises(ValueError, match="configuration|variant|selection"):
                    model.step()
    for name in ("code.tcm", "package.json"):
        assert (tmp_path / "seed" / name).read_bytes() == (tmp_path / "damaged" / name).read_bytes()
        assert (tmp_path / "edited" / name).read_bytes() == (tmp_path / "clean" / name).read_bytes()


def _optional_record_source():
    source = RECORD_RESOURCES_SOURCE.replace(
        "record = scope.record('layout', layout)",
        "record = scope.record('layout', layout, optional=True)\n        if layout is not None:",
    )
    start = source.index("        count = record.dim")
    end = source.index("        scope.values =", start)
    source = source[:start] + textwrap.indent(source[start:end], "    ") + source[end:]
    source = source.replace(
        "        scope.values =",
        "        unused = scope.record('unused', layout, optional=True)\n        scope.values =",
    )
    start = source.index("        for i in range(self.layout.n):")
    end = source.index("    @ti.kernel", start)
    source = (
        source[:start] + "        for i in self.values:\n            self.values[i] = -5\n"
        "        if ti.static(self.layout is not None):\n" + textwrap.indent(source[start:end], "    ") + source[end:]
    )
    return source


@pytest.mark.parametrize("late", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_records_project_only_used_presence(tmp_path, monkeypatch, late):
    source = _optional_record_source()
    if late:
        source = source.replace(
            "import taichi_forge as ti", "import taichi_forge as ti\nfrom resource_contexts import resource_group"
        )
        source = source.replace(
            "    def __init__(self, capacity: int, layout):",
            "    def __init__(self):\n        pass\n    def prepare(self, capacity: int, layout):",
        )
        source = source.replace(
            "        scope.values = scope.field(ti.f32, shape=parent)",
            "        with resource_group(self, 'state', initialization='zero') as fields:\n"
            "            fields.values = fields.field(ti.f32, shape=fields.dim('capacity'))",
        )
        package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    else:
        package = _source_package(tmp_path, monkeypatch, source)

    def make(cls, n, layout):
        if not late:
            return cls(n, layout)
        instance = cls()
        instance.prepare(n, layout)
        return instance

    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    _check_optional_layout_selection(manifest)
    assert sys.modules["definition_fixture.model"].constructors == 0
    Layout = sys.modules["definition_fixture.model"].Layout
    reference = make(package.Model, 7, Layout(5, 2.5, True))
    reference.step()
    expected = reference.values.to_numpy()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = make(code.host.Model, 7, Layout(5, 2.5, True)), make(code.host.Model, 31, None)
        a.step()
        b.step()
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        np.testing.assert_array_equal(b.values.to_numpy(), -5)
        prepared = a.graph().bind({})
        a.layout = None
        a.step()
        np.testing.assert_array_equal(a.values.to_numpy(), -5)
        prepared.run()
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        prepared.close()
        b.layout = Layout(31, 7.0, False, True)
        b.step()
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(31) + 7)
        b.layout = Layout(32, 7.0)
        with pytest.raises(ValueError, match="Dimension constraint"):
            b.step()
        b.clear()
        np.testing.assert_array_equal(b.values.to_numpy(), -1)
    probe = tmp_path / "consume_optional_record.py"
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
            Layout = sys.modules[Model.__module__].Layout
            def make(n, layout):
                if sys.argv[3] == '0':
                    return Model(n, layout)
                instance = Model()
                instance.prepare(n, layout)
                return instance
            a, b = make(17, None), make(67, Layout(67, 3., True))
            a.step(); b.step()
            np.testing.assert_array_equal(a.values.to_numpy(), -5)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(67) + 6)
            a.layout = Layout(17, 2.)
            a.step()
            b.layout = None
            b.step()
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(17) + 2)
            np.testing.assert_array_equal(b.values.to_numpy(), -5)
        print('OPTIONAL_RECORD_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        str(int(late)),
        cwd=tmp_path,
        env=_package_runtime_env(resolve=True, no_bytecode=True),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OPTIONAL_RECORD_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("other_scope", "only declare its present members"),
        ("absent", "only declare its present members"),
        ("truth", "Conditional resources require"),
        ("rebind", "unchanged source binding"),
        ("unmanaged", "explicit group contexts"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_optional_records_reject_unproven_guards(tmp_path, monkeypatch, change, diagnostic):
    source = _optional_record_source()
    if change == "other_scope":
        source = source.replace(
            "            count =", "            scope.value('capacity', ti.i32)\n            count ="
        )
    elif change == "absent":
        source = source.replace(
            "        unused =", "        else:\n            record.value('gain', ti.f32)\n        unused ="
        )
    elif change == "truth":
        source = source.replace("if layout is not None:", "if layout:")
    elif change == "rebind":
        source = source.replace(
            "        if layout is not None:", "        layout = None\n        if layout is not None:"
        )
    else:
        source = source.replace(
            "import taichi_forge as ti", "import taichi_forge as ti\nfrom resource_contexts import resource_group"
        )
        source = source.replace(
            "    def __init__(self, capacity: int, layout):",
            "    def __init__(self):\n        pass\n    def prepare(self, capacity: int, layout):",
        )
        source = source.replace(
            "        unused =",
            "        with resource_group(self, 'state') as fields:\n"
            "            fields.extra = fields.field(ti.i32, shape=())\n        unused =",
        )
    package = (
        _resource_context_fixture(tmp_path, monkeypatch, model=source)[0]
        if change == "unmanaged"
        else _source_package(tmp_path, monkeypatch, source)
    )
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
