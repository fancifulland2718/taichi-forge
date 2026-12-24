"""Package entry points, launch contracts and host consumption."""

import ast
import json
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package


def test_projected_field_group_extents_keep_the_allocation_scope():
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.resources.fields import HostFieldDimensions

    schema = {
        "a": {"kind": "dense_field", "dimension_sources": {"n": "self.n"}},
        "b": {"kind": "dense_field", "dimension_sources": {"m": "self.m"}, "conditions": {"enabled": True}},
        "enabled": {"kind": "constant"},
    }
    projection = HostFieldDimensions()
    a = projection.expression("Base", "a", schema)
    b = projection.expression("Derived", "b", schema.copy())
    [helper] = projection.helpers.values()
    assert isinstance(a, ast.Call) and a.func.id == b.func.id == helper.name
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module([helper], [])), "<projected-host>", "exec"), namespace)
    instance = SimpleNamespace(n=3, enabled=False)
    assert namespace[helper.name](instance) == {"n": 3, "m": None}
    instance.enabled, instance.m, instance.n = True, 5, 7
    assert namespace[helper.name](instance) == {"n": 7, "m": 5}

    for source in ("local_extent", "self.__private_extent"):
        scoped = {**schema, "b": {**schema["b"], "dimension_sources": {"m": source}}}
        projected = projection.expression("Base", "b", scoped)
        assert isinstance(projected, ast.Dict)
        assert source in ast.unparse(projected)


@pytest.mark.parametrize("projection", ["prepare_static", "dynamic_storage_condition"])
def test_outer_storage_guard_respects_projected_numerical_domain(projection):
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants

    entry = SimpleNamespace(_primal=SimpleNamespace())
    captures = []

    def compile_entry(*args, **kwargs):
        captures.append(SimpleNamespace(static={}))
        return captures[-1]

    schema = {"query": {"kind": "static", "choices": [("bool", False), ("bool", True)], projection: True}}
    environment = SimpleNamespace(compile=compile_entry)
    assert compile_static_variants(environment, entry, (), object(), schema, fixed={"query": False}) == captures
    assert len(captures) == 1
    with pytest.raises(ValueError, match="outside the declared static domain"):
        compile_static_variants(environment, entry, (), object(), schema, fixed={"query": 0})
    assert len(captures) == 1


def test_prepare_option_invalidates_only_captures_that_read_it():
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache

    kernel = SimpleNamespace(func=test_prepare_option_invalidates_only_captures_that_read_it,
                             _package_factory_entry=True, opt_level=0)
    cache = SimpleNamespace(objects_enabled=True, modules={__name__}, object_context="compiler")
    owner = SimpleNamespace(_lexical_bindings={}, _source_scope_paths={}, _paths={"enabled": ("enabled",)},
                            declarations={}, _symbolic_dimensions={})
    option = dict(kind="static", choices=[("bool", False), ("bool", True)])

    def scope(**attributes):
        return PackageBuildCache.capture_scope(cache, kernel, {"enabled": {**option, **attributes}}, owner)

    before = scope()
    prepared = scope(prepare_static=True, dynamic_storage_condition=True, nested_query_input=True,
                     input_presence_attribute="enabled")
    assert before.configuration_key != prepared.configuration_key
    assert before.key == prepared.key
    observation = SimpleNamespace(used={}, methods={}, resource_templates={})
    assert before.field_inputs(observation) == prepared.field_inputs(observation)
    observation.used["enabled"] = True
    assert before.field_inputs(observation) != prepared.field_inputs(observation)
    assert scope(prepare_static=True, input_presence_attribute="other").key != before.key
    assert scope(prepare_static=True, conditions={"other": True}).key != before.key


def test_free_kernel_validation_uses_entry_headers():
    from types import SimpleNamespace
    from taichi_forge_runtime.aot._package_closures import _FunctionEntry
    from taichi_forge_runtime.aot._package_manifest import decode_manifest

    header = dict(symbol="code", arguments=[{"name": "gain"}], template_resources={"target": ["values"]}, admission=0)
    case = dict(symbol="code", values={}, resources={"target": ["values"]})
    spec = dict(receiver="self", parameters=["self", "target", "gain"], templates=["self", "target"],
                owners={"Model": [case]})
    manifest = decode_manifest({
        "version": 99,
        "entry_contract_records": dict(version=98, fragments=['{"inputs":{}}'], recipes=[[0]]),
        "entries": {"code": header},
        "owners": {"Model": {"values": {"kind": "dense_field"}}},
        "function_entries": {"update": spec},
    })
    package = SimpleNamespace(_manifest=manifest)
    _FunctionEntry(package, "update")
    assert not manifest["entries"]._cache
    header["template_resources"] = {"target": ["other"]}
    with pytest.raises(ValueError, match="Template resource paths differ"):
        _FunctionEntry(package, "update")
    header["template_resources"] = {"target": ["values"]}
    header["arguments"] = [{"name": "wrong"}]
    with pytest.raises(ValueError, match="receiver binding differs"):
        _FunctionEntry(package, "update")
    assert not manifest["entries"]._cache
    assert manifest["entries"]["code"]["admission"] == {"inputs": {}}


def test_definition_package_shared_entry_contracts():
    from taichi_forge_runtime.aot._package_manifest import decode_manifest, encode_manifest, materialize_manifest

    # Different entries share many rules, but each has its own source selection.
    rules = {f"input_{i}": {"path": ["solver", f"field_{i}"], "rank": 1} for i in range(50)}
    entries = {str(i): dict(admission={"inputs": {**rules, "which": i}},
                            dependencies={"sources": [f"module_{i}", "common"]}) for i in range(120)}
    manifest = dict(version=98, entries=entries)
    wire = encode_manifest(manifest)
    assert wire["version"] > manifest["version"]
    assert encode_manifest(dict(version=98, entries={})) == dict(version=98, entries={})
    document = decode_manifest(json.loads(json.dumps(wire)))
    assert json.dumps(materialize_manifest(document)) == json.dumps(manifest)
    document["entries"]["0"]["admission"]["inputs"]["input_0"]["rank"] = 2
    assert document["entries"]["1"]["admission"]["inputs"]["input_0"]["rank"] == 1
    malformed = json.loads(json.dumps(wire))
    malformed["entries"]["0"]["admission"] = -1
    with pytest.raises(ValueError, match="entry contract reference"):
        decode_manifest(malformed)["entries"]["0"]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_reads_packed_entries_and_runs_original_kernels(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._indexed_library import IndexedLibrary
    from taichi_forge_runtime.aot._native_records import DEVICE_BLOCKS, block_name
    from taichi_forge.tools._component_archive import share_component_contracts

    source = """import taichi_forge as ti
@ti.real_func
def update(x: ti.i32) -> ti.i32:
    return x * 3

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
"""
    for number in range(8):
        source += f"""    @ti.kernel
    def step_{number}(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = update(i + value + {number})
"""
    package = _source_package(tmp_path, monkeypatch, source)
    destination = tmp_path / "sdk"
    cache = tmp_path / "cache"
    manifest = ti.aot.export_package(package.model, destination, build_cache=cache)
    assert "source_entry_catalog_v1" in manifest["runtime_requirements"]
    library = IndexedLibrary(destination)
    cls = "definition_fixture.model.Model"
    assert library.device and len(library.browse(cls)["methods"]) == 8
    assert not library._sections
    assert library.device_manifest() == json.loads(json.dumps(manifest))
    assert set(library.index_files()) <= manifest["files"].keys()
    with pytest.raises(ValueError, match="target differs"):
        library.runtime_manifest("cuda")
    with zipfile.ZipFile(destination / "code.tcm") as archive:
        groups = json.loads(archive.read(DEVICE_BLOCKS))
        assert groups and all(2 <= len(group) <= 4 for group in groups)
        assert len([n for n in archive.namelist() if n.startswith("code_units/")]) == 1
        packed_symbol = "definition_" + groups[0][0][2]
        block = block_name(groups[0])
        entry = manifest["entries"][packed_symbol]["definition"]
        layout = library.storage(entry)
        assert block in layout["records"] and len(layout["imports"][packed_symbol]) == 1
        assert layout["entry_locations"][packed_symbol]["record"].startswith("component_entry_blocks/v2/" + cls)
        assert library.trace(entry, "cpu", owner=cls)["contracts"][packed_symbol]["definition"] == entry
    assert share_component_contracts(destination / "code.tcm", tmp_path / "rewrite.tcm")["entries"] == 8
    with monkeypatch.context() as guard:
        from taichi_forge.aot import _package

        guard.setattr(_package, "_preflight_package", lambda *a, **k: pytest.fail("unexpected full Produce"))
        warm = tmp_path / "warm"
        files = ti.aot.export_package(package.model, warm, build_cache=cache, files_only=True)
        assert files["files"] == manifest["files"]
        assert IndexedLibrary(warm).device_manifest() == library.device_manifest()
    with Runtime("cpu") as runtime, load_package(runtime, warm) as code:
        owner = code.module("definition_fixture.model").Model(5)
        for symbol, entry in manifest["entries"].items():
            assert code._module.component_entry_contract(symbol)["entry"] == symbol
            method = entry["definition"].rsplit(".", 1)[-1]
            getattr(owner, method)(13)
            np.testing.assert_array_equal(owner.out.to_numpy(), (np.arange(5) + 13 + int(method.removeprefix("step_"))) * 3)

    for damage in ("missing", "corrupt", "duplicate"):
        path = tmp_path / (damage + ".tcm")
        with zipfile.ZipFile(destination / "code.tcm") as src, zipfile.ZipFile(path, "w") as dst:
            for name in src.namelist():
                if name == block and damage == "missing":
                    continue
                data = src.read(name)
                if name == block and damage == "corrupt":
                    data = bytes([data[0] ^ 1]) + data[1:]
                if name == DEVICE_BLOCKS and damage == "duplicate":
                    data = json.dumps(groups + [groups[0]]).encode()
                dst.writestr(name, data)
        with Runtime("cpu") as runtime, pytest.raises(RuntimeError, match="unit block"):
            runtime.load_module(path).kernel(packed_symbol)

    key = library.document["sections"]["interfaces"]
    (warm / "objects" / (key + ".json.z")).write_bytes(b"broken")
    with Runtime("cpu") as runtime, pytest.raises(ValueError, match="Changed library section"):
        load_package(runtime, warm)
