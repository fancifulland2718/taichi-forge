"""Migration and independent consumption of indexed unified definitions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from taichi_forge_build import publish_indexed_library
from taichi_forge_runtime.aot._indexed_library import IndexedLibrary


def _library(tmp_path):
    source = tmp_path / "source"
    (source / "host").mkdir(parents=True)
    (source / "host/__init__.py").write_bytes(b"")
    with zipfile.ZipFile(source / "code.tcm", "w") as z:
        z.writestr("unified_llvm.json", json.dumps({"entries": {"a": "one", "b": "two"}}))
        z.writestr("value_routes.json", json.dumps({"f": {"i32": {"seed": ["a"]}}}))
        z.writestr("value_implementations.json", json.dumps({"f": {"i32": "updated"}}))
    entries = {name: dict(symbol=name, definition=name, arguments=[{"dtype": "i32"}], captures=[],
                          definitions=[name, "common"], dependencies={"methods": []}) for name in "ab"}
    base = dict(kind="forge_definition_package_prototype", version=106, target="unified-llvm", module_roots=["app"],
                files={"host/__init__.py": hashlib.sha256(b"").hexdigest()}, entries=entries,
                entry_bindings={"alias": dict(code="a", admission={"conditions": {}})},
                entry_families={"choice": dict(variants=[dict(symbol="alias", selection={"active": True})])})
    doc = dict(version=2, kind="forge_unified_definition_library", targets=["x64"], target_capabilities={},
               tcm_sha256=hashlib.sha256((source / "code.tcm").read_bytes()).hexdigest(), base=base)
    (source / "package.json").write_text(json.dumps(doc))
    return source, doc


def test_indexed_sections_preserve_selection_and_implementation_identity(tmp_path):
    source, doc = _library(tmp_path)
    for key in "ab":
        doc["base"]["entries"][key]["dependencies"]["methods"] = [["call", ["m", "Class.method", key]]]
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "distribution"
    publish_indexed_library(source, out)
    reader = IndexedLibrary(out)
    assert reader.source_consumers("m.Class.method") == {
        "a": {"a": ["a"], "common": ["a"]}, "b": {"b": ["b"], "common": ["b"]}}
    assert "interfaces" not in reader._sections and "resources" not in reader._sections
    assert not reader.consumers("m.Class.method")
    assert len(reader.section("interfaces")["rows"]) == 1
    assert reader.consumers("f") == {"a": ["a"], "common": ["a"]}
    trace = reader.trace("a", "x64")
    assert trace["implementations"]["a"]["calls"][0]["selected"] == "updated"
    assert set(trace["contracts"]) == {"a", "alias"}
    assert trace["families"] == doc["base"]["entry_families"]
    assert "provenance" not in reader._sections
    assert reader.implementations("common")["b"]["unit"] == "two"
    with pytest.raises(ValueError, match="target"):
        reader.trace("a", "vulkan")
    restored = reader.unified_document()
    assert restored == doc
    restored["base"]["entries"]["a"]["arguments"].clear()
    assert restored["base"]["entries"]["b"]["arguments"] == [{"dtype": "i32"}]


def test_indexed_trace_uses_target_and_logical_layout_overrides(tmp_path):
    source, doc = _library(tmp_path)
    base = doc["base"]
    from taichi_forge_runtime.aot import open_indexed_library

    spec = dict(name="slot", kind="dense_field")
    base["entries"]["a"]["captures"] = [spec]
    base["entries"]["b"]["captures"] = [dict(kind="value", name="flag", path=["child", "enabled"])]
    base["entry_bindings"]["alias"]["captures"] = [dict(spec, layout_owner_path=["child"], layout_member="data")]
    base.update(owners={"top": {"child": dict(kind="owner", owner_type="child")},
                        "child": {"enabled": dict(kind="static", choices=[["bool", True]]),
                                  "storage": dict(kind="dense_field", field_group="fields", shape=[1],
                                                  member_ids={"mass": "data"})}},
                device_resources={"x64": [[["child", "storage", "shape"], [4]]]},
                field_groups={"fields": dict(device_field_declarations={"x64": {"data": [0]}})})
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "indexed"
    publish_indexed_library(source, out)
    reader = open_indexed_library(out)
    trace = reader.trace("a", "cpu", owner="top")
    assert trace["layouts"]["a"][0]["declaration"] is None
    nested = reader.trace("b", "cpu", owner="top")["layouts"]["b"][0]
    assert nested["source"]["choices"] == [["bool", True]] and nested["owner"] == "child"
    field = trace["layouts"]["alias"][0]
    assert (field["field"], field["attribute"]) == ("storage", "mass")
    assert field["providers"] == [{"kind": "owner", "owner_type": "child"}]
    assert (field["owner"], field["member"], field["declaration"]["shape"]) == ("child", "data", [4])
    assert trace["field_groups"]["fields"]["device_members"] == {"data": [0]}
    assert {"host", "provenance"}.isdisjoint(reader._sections)
    with pytest.raises(ValueError, match="Unknown layout owner"):
        reader.trace("a", "cpu", owner="missing")


def test_indexed_slots_survive_reordering_without_aliasing_or_wrong_links(tmp_path):
    from taichi_forge_runtime.aot._indexed_library import digest, encode
    import zlib

    source, doc = _library(tmp_path)
    rows = doc["base"]["entries"]
    rows["a"]["arguments"] *= 2
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "indexed"
    publish_indexed_library(source, out)
    reader = IndexedLibrary(out)
    key = reader.section("definitions")["a"]["a"][0]
    assert len(reader.section("interfaces")["slots"]) == 1
    manifest, _ = reader.runtime_manifest("cpu")
    args = manifest["entries"]["a"]["arguments"]
    args[0]["dtype"] = "f32"
    assert args[1] == manifest["entries"]["b"]["arguments"][0] == {"dtype": "i32"}
    rows["b"]["arguments"].insert(0, {"dtype": "f64"})
    doc["base"]["entries"] = dict(reversed(list(rows.items())))
    (source / "package.json").write_text(json.dumps(doc))
    new = tmp_path / "new"
    index = publish_indexed_library(source, new, previous=out)
    changed = IndexedLibrary(new)
    assert changed.section("definitions")["a"]["a"][0] == key
    assert changed.unified_document() == doc
    section = changed.section("interfaces")
    section["rows"][key]["arguments"][0] = -1
    data = zlib.compress(encode(section))
    index["sections"]["interfaces"] = digest(data)
    (new / "objects" / (digest(data) + ".json.z")).write_bytes(data)
    with pytest.raises(ValueError, match="Invalid interface slot"):
        IndexedLibrary(new, index).runtime_manifest("x64")


def test_indexed_runtime_retains_verified_provenance_and_private_entry_values(tmp_path):
    from taichi_forge_runtime.aot._package_manifest import materialize_manifest
    from taichi_forge_runtime.aot._unified_library import select_manifest

    source, doc = _library(tmp_path)
    doc["base"].update(target="unified-llvm", sources={"source": "checked"},
                       dependencies={"local_roots": ["app"], "visited": ["app.impl"]})
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "indexed"
    result = publish_indexed_library(source, out)
    reader = IndexedLibrary(out)
    manifest, restore = reader.runtime_manifest("x64")
    assert "provenance" not in reader._sections and "sources" not in manifest
    assert manifest["dependencies"] == {"local_roots": ["app"]}
    entries = manifest["entries"]
    assert entries.headers["a"]["arguments"] is entries.headers["b"]["arguments"]
    assert not entries._cache
    assert entries["a"]["arguments"] == [{"dtype": "i32"}]
    assert set(entries._cache) == {"a"}
    path = out / "objects" / (result["sections"]["provenance"] + ".json.z")
    path.write_bytes(b"replaced")
    restore(manifest)
    assert materialize_manifest(manifest) == select_manifest(doc, "x64")
    manifest["entries"]["a"]["arguments"].clear()
    assert manifest["entries"]["b"]["arguments"] == [{"dtype": "i32"}]
    with pytest.raises(ValueError, match="Changed library section"):
        IndexedLibrary(out).runtime_manifest("x64")


def test_indexed_updates_are_local_and_damage_cannot_propagate(tmp_path):
    source, doc = _library(tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"
    before = publish_indexed_library(source, old)["sections"]
    doc["base"]["entry_bindings"]["alias"]["admission"] = None
    (source / "package.json").write_text(json.dumps(doc))
    after = publish_indexed_library(source, new, previous=old)["sections"]
    assert {k for k in before if before[k] != after[k]} == {"selection"}
    damaged = old / "objects" / (before["interfaces"] + ".json.z")
    damaged.write_bytes(b"partial")
    with pytest.raises(ValueError, match="Changed library section"):
        IndexedLibrary(old).unified_document()
    assert IndexedLibrary(new).unified_document() == doc
    repaired = tmp_path / "repaired"
    publish_indexed_library(source, repaired, previous=old)
    assert IndexedLibrary(repaired).unified_document() == doc
    (source / "code.tcm").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="changed"):
        publish_indexed_library(source, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()


def test_indexed_runtime_without_frontend_or_producer(tmp_path, monkeypatch):
    import importlib
    import taichi_forge as ti
    import taichi_forge_runtime

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    module = src / "indexed_math.py"
    module.write_text("import taichi_forge as ti\n@ti.func\ndef shift(x):\n    return x + 3\n"
                      "@ti.kernel\ndef first(x: ti.i32) -> ti.i32:\n    return shift(x)\n"
                      "@ti.kernel\ndef second(x: ti.i32) -> ti.i32:\n    return 2 * shift(x)\n")
    old = tmp_path / "old"
    try:
        ti.aot.export_package(importlib.import_module(module.stem), old, source_root=src,
                              arch=["x64"], artifact_format="unified-bc-library", build_cache=tmp_path / "cache")
    finally:
        sys.modules.pop(module.stem, None)
    new = tmp_path / "new"
    publish_indexed_library(old, new)
    script = """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from taichi_forge_runtime.aot import Runtime, load_package
with Runtime("cpu") as rt, load_package(rt, Path(sys.argv[2])) as package:
    assert (package.host.first(4), package.host.second(4)) == (7, 14)
    assert package.manifest["entries"] and "sources" in package.manifest
    assert package.manifest is package.manifest
    try:
        package.host.first()
    except TypeError:
        pass
    else:
        raise AssertionError("missing argument accepted")
assert not {"taichi_forge", "taichi_forge_build"} & sys.modules.keys()
"""
    path = Path(taichi_forge_runtime.__file__).resolve().parent.parent
    for package in (old, new):
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script, str(path), str(package)], check=True)
