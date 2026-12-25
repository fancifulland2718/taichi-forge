"""Migration and independent consumption of indexed unified definitions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from taichi_forge_build import FrozenBuildCache, export_indexed_library, publish_indexed_library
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
    assert "_names" not in vars(reader)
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


def test_reverse_lookup_visits_only_selected_symbols_after_catalog_validation(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._entry_catalog import CATALOG, pack_entries

    source, doc = _library(tmp_path)
    entries = doc["base"]["entries"]
    roots = {"a": "one", "b": "two", "native": "accessor"}
    blocks = dict(pack_entries(entries, roots, lambda _: b"{}"))
    raw = blocks.pop(CATALOG)
    index = dict(entries=roots, members={k: hashlib.sha256(v).hexdigest() for k, v in blocks.items()},
                 entry_catalog_sha256=hashlib.sha256(raw).hexdigest())
    with zipfile.ZipFile(source / "code.tcm", "w") as z:
        z.writestr("unified_llvm.json", json.dumps(index))
        z.writestr(CATALOG, raw)
        z.writestr("value_routes.json", json.dumps({"f": {"i32": {"seed": ["b", "native", "a"]}}}))
    doc["tcm_sha256"] = hashlib.sha256((source / "code.tcm").read_bytes()).hexdigest()
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "distribution"
    publish_indexed_library(source, out)
    reader = IndexedLibrary(out)

    class Names(dict):
        pass

    catalog = reader._native.catalog
    catalog.names = Names(catalog.names)
    assert set(reader.implementations("common")) == {"a", "b"}
    monkeypatch.setattr(Names, "items", lambda _: pytest.fail("scanned all names after validation"))
    assert reader.consumers("f") == {"a": ["a"], "b": ["b"], "common": ["a", "b"]}
    assert reader.consumers("missing") == {}
    assert not {"definitions", "interfaces", "resources"}.intersection(reader._sections)
    assert reader.unified_document() == doc


def test_catalog_shared_methods_have_distinct_paths_and_verified_coverage(tmp_path):
    source, doc = _library(tmp_path)
    base = doc["base"]
    base["sources"] = {"app": "a", "app.math": "b", "app.host": "c"}
    base["owners"] = {"app.math.Left": {}, "app.math.Right": {}}
    left, right = "app.math.Left.step", "app.math.Right.step"
    base["entries"]["a"].update(definition=left, definitions=[right, left])
    base["entries"]["b"].update(definition=right, definitions=[right])
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "indexed"
    publish_indexed_library(source, out)
    lib = IndexedLibrary(out)
    assert lib.browse("app")["modules"] == ["host", "math"]
    assert lib.browse("app.math")["classes"] == ["Left", "Right"]
    assert lib.browse("app.math.Left")["methods"] == {"step": 1}
    lib.browse("app.math.Right")["methods"].clear()
    assert lib.browse("app.math.Right")["methods"] == {"step": 2}
    with pytest.raises(KeyError):
        lib.browse("app.missing")
    assert not lib._sections and "_native" not in vars(lib)
    assert set(lib.implementations(left)) == {"a"}
    assert set(lib.implementations(right)) == {"a", "b"}
    assert lib.unified_document() == doc
    path = out / "catalog.json"
    tree = json.loads(path.read_bytes())
    classes = tree["modules"]["app"]["modules"]["math"]["classes"]
    record = classes["Right"]["methods"]["step"]
    record["variants"] = 1
    path.write_text(json.dumps(tree))
    with pytest.raises(ValueError, match="Changed library catalog"):
        IndexedLibrary(out).browse()
    descriptor = dict(lib.document, catalog_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="coverage"):
        IndexedLibrary(out, descriptor).unified_document()
    record["id"] = classes["Left"]["methods"]["step"]["id"]
    path.write_text(json.dumps(tree))
    descriptor["catalog_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="catalog binding"):
        IndexedLibrary(out, descriptor).browse()


def test_catalog_input_family_groups_owners_without_losing_concrete_aliases(tmp_path):
    source, doc = _library(tmp_path)
    base = doc["base"]
    parent = "app.Writer"
    # Neither input uses the spelling of its source owner. Keep a similarly
    # named independent declaration outside this family.
    left, right, other = "app.First", "app.Last", "app.Writer__input_x"
    base["owners"] = {left: {}, right: {}, other: {}}
    base["input_families"] = {parent: [{"owner": right}, {"owner": left}]}
    base["entries"]["a"].update(definition=left + ".set", definitions=[right + ".set", left + ".set"])
    base["entries"]["b"].update(definition=other + ".write.0", definitions=[other + ".write.0"])
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "indexed"
    publish_indexed_library(source, out)
    lib = IndexedLibrary(out)
    assert lib.browse("app")["classes"] == ["Writer", "Writer__input_x"]
    assert lib.browse(parent) == {"inputs": 2, "methods": {"set": 1}}
    assert lib.browse(other)["methods"] == {"write.0": 1}
    assert not lib._sections
    assert lib.unified_document() == doc
    assert lib.implementations(parent + ".set") == lib.implementations(right + ".set")
    with pytest.raises(ValueError, match="concrete owner"):
        lib.trace(parent + ".set", "x64", owner=parent)
    assert lib.input_bindings(parent) == base["input_families"][parent]
    lib.input_bindings(parent).clear()
    assert len(lib.input_bindings(parent)) == 2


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
    assert reader.trace("common", "cpu", owner="top", symbol="a") == trace
    with pytest.raises(KeyError):
        reader.trace("b", "cpu", owner="top", symbol="a")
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


def test_trace_resolves_children_by_logical_call_path(tmp_path):
    source, doc = _library(tmp_path)
    base = doc["base"]
    alternatives = [dict(owner_type=name, conditions={"second": name == "second"}) for name in ("first", "second")]
    child = dict(kind="owner", owner_type="first", owner_alternatives=alternatives)
    owners = {"top": {"child": child}, "arg": {}}
    for n, name in enumerate(("first", "second"), 1):
        owners[name] = {"data": dict(kind="dense_field", field_group=name, shape=[n])}
    base.update(owners=owners, field_groups={"first": {}, "second": {}})
    slot = dict(name="slot", kind="dense_field", layout_owner_path=["child"], layout_member="data")
    nested = dict(slot, name="input", layout_owner_path=["arg", "child"])
    arg = dict(path=["arg"], owner_type="arg", optional=True)
    leaf = dict(path=["arg", "child"], owner_type="first", reference_path=["original"])
    first = dict(path=["child"], owner_type="first")
    second = dict(path=["child"], owner_type="second")
    base["entries"]["a"].update(
        captures=[slot, nested], admission=dict(owner_bindings={"left": first, "arg": arg, "leaf": leaf}))
    base["entry_bindings"]["alias"].update(
        captures=[slot, nested], admission=dict(owner_bindings={"arg": arg, "leaf": leaf, "right": second}))
    base["entries"]["b"].update(captures=[slot, nested], admission=dict(owner_bindings={"arg": arg}))
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "indexed"
    publish_indexed_library(source, out)
    reader = IndexedLibrary(out)
    trace = reader.trace("a", "cpu", owner="top")
    left, other = trace["layouts"]["a"]
    right, supplied = trace["layouts"]["alias"]
    assert (left["owner"], right["owner"]) == ("first", "second")
    assert (left["declaration"]["shape"], right["declaration"]["shape"]) == ([1], [2])
    assert right["providers"] == [{**child, **alternatives[1]}]
    assert other == supplied
    assert supplied["providers"] == [arg, leaf] and supplied["owner"] == "first"
    assert set(trace["field_groups"]) == {"first", "second"}
    unknown = reader.trace("b", "cpu", owner="top")
    assert all(slot["owner"] is None and slot["declaration"] is None for slot in unknown["layouts"]["b"])
    assert not unknown["field_groups"]


def test_trace_checks_selected_slots_and_preserves_dispatch_context(tmp_path):
    source, doc = _library(tmp_path)
    base = doc["base"]
    base["entries"]["b"]["arguments"][0]["dtype"] = "f32"
    base["entry_families"]["choice"]["variants"].append(dict(symbol="b", selection={"active": False}))
    (source / "package.json").write_text(json.dumps(doc))
    target = tmp_path / "indexed"
    publish_indexed_library(source, target)
    reader = IndexedLibrary(target)
    with pytest.raises(KeyError):
        reader.implementations("a", symbol="b")
    assert "interfaces" not in reader._sections
    trace = reader.trace("common", "cpu", symbol="a")
    assert set(trace["contracts"]) == {"a", "alias"}
    assert trace["families"] == base["entry_families"]
    assert len(reader._interfaces[2]) == 1
    trace["contracts"]["a"]["arguments"][0].clear()
    assert reader.trace("common", "cpu", symbol="a")["contracts"]["a"]["arguments"] == [{"dtype": "i32"}]
    assert reader.trace("common", "cpu", symbol="b")["contracts"]["b"]["arguments"] == [{"dtype": "f32"}]
    assert len(reader._interfaces[2]) == 2


def test_interleaved_variants_keep_interface_bytes_after_relink(tmp_path):
    from copy import deepcopy

    source, doc = _library(tmp_path)
    entries = doc["base"]["entries"]
    entries["b"]["arguments"][0]["dtype"] = "f32"
    entries["late"] = dict(deepcopy(entries["a"]), symbol="late", arguments=[{"dtype": "u32"}])
    (source / "package.json").write_text(json.dumps(doc))
    old = tmp_path / "first"
    publish_indexed_library(source, old)
    prior = IndexedLibrary(old)
    restored = prior.unified_document()
    assert list(restored["base"]["entries"]) == ["a", "late", "b"]
    assert restored == doc
    # Relink a new implementation with a different native symbol, keeping
    # the interface and logical variant positions.
    rows = restored["base"]["entries"]
    rows["new"] = dict(rows.pop("b"), symbol="new")
    (source / "package.json").write_text(json.dumps(restored))
    new = tmp_path / "next"
    publish_indexed_library(source, new, previous=old)
    reader = IndexedLibrary(new)
    assert reader.unified_document() == restored
    assert reader._read("interfaces") == prior._read("interfaces")
    assert reader._read("definitions") != prior._read("definitions")
    rows["new"]["arguments"][0]["dtype"] = "f64"
    (source / "package.json").write_text(json.dumps(restored))
    changed = tmp_path / "changed"
    publish_indexed_library(source, changed, previous=new)
    assert IndexedLibrary(changed)._read("interfaces") != reader._read("interfaces")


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


def test_indexed_validation_reuses_named_fragments_only_during_the_scan(monkeypatch):
    from taichi_forge_runtime.aot import _package_manifest as wire
    from taichi_forge_runtime.aot._indexed_library import _IndexedEntries

    shared = {"nested": [{"path": ["a", "b"]}]}
    rules = [dict(inputs=shared, methods=[["call", i]], empty={}, scalar=None,
                  static_assertions=[i] if i else []) for i in range(2)]
    groups = [list(wire._fragments(rule)) for rule in rules]
    # Alternate valid legacy splits, then malformed section, member, array
    # and separator boundaries. All must retain the ordinary decoder's result.
    groups.extend([['{"in', 'puts":{}}'], ["[]"], ["{", '"x":', "{", "", ",", '"b":2', "}", "}"],
                   ["{", '"x":', "[", "1", ",", "]", "}"], ["{", '"x":', "true", ",", "}"]])
    fragments, recipes = [], []
    for pieces in groups:
        recipes.append(list(range(len(fragments), len(fragments) + len(pieces))))
        fragments.extend(pieces)
    rows = _IndexedEntries(wire._EntryRecords({"a": dict(admission=0), "b": dict(admission=1)},
                                             dict(fragments=fragments, recipes=recipes)))
    original = json.loads
    visits = []

    def count(data):
        if "nested" in data:
            visits.append(data)
        return original(data)

    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", count)
        assert list(wire.checked_admissions(rows)) == rules
        assert len(visits) == 1 and not rows._cache
    read = rows.validation_reader()
    assert read(2, dict) == {"inputs": {}}
    for index in range(3, len(groups)):
        with pytest.raises(ValueError):
            read(index, dict)
    rows["a"]["admission"]["inputs"]["nested"].clear()
    assert rows["b"]["admission"] == rules[1]


def test_indexed_logical_capture_slots_detach_on_access():
    from taichi_forge_runtime.aot import _package_manifest as wire
    from taichi_forge_runtime.aot._indexed_library import _IndexedEntries

    first = dict(name="a", layout_owner_path=["child"], enabled=1)
    second = dict(first, enabled=True)
    entries = {"left": [first, second, first], "right": [second, first]}
    groups = [list(wire._array_fragments(slots)) for slots in entries.values()]
    groups.extend([['[{"name"', ':"old"}]'], ["[]"], ["[", "1", ",", "]"], ["{}"]])
    fragments, recipes = [], []
    for group in groups:
        recipes.append(list(range(len(fragments), len(fragments) + len(group))))
        fragments.extend(group)

    def project():
        rows = {k: dict(captures=i) for i, k in enumerate((*entries, "split", "empty", "bad", "wrong"))}
        records = wire._EntryRecords(rows, dict(fragments=fragments, recipes=recipes))
        records._sections = ("admission", "captures")
        return _IndexedEntries(records)

    bindings = project()
    left = bindings.binding_header("left")["captures"]
    right = bindings.binding_header("right")["captures"]
    assert left[0] is left[2] is right[1]
    assert left[1] is right[0] and left[1] is not left[0]
    assert type(left[0]["enabled"]) is int and left[1]["enabled"] is True
    assert project().binding_header("left")["captures"][0] is not left[0]
    assert bindings.binding_header("split")["captures"] == [{"name": "old"}]
    assert bindings.binding_header("empty")["captures"] == []
    for name in ("bad", "wrong"):
        with pytest.raises(ValueError):
            bindings.binding_header(name)
    current = bindings["left"]["captures"]
    current[0]["layout_owner_path"].clear()
    assert current[2] == left[0] == first
    assert bindings["right"]["captures"] == entries["right"]


def test_indexed_binding_validation_releases_parsed_leaves_and_checks_all_sections(monkeypatch):
    import weakref
    from taichi_forge_runtime.aot import _package_manifest as wire
    from taichi_forge_runtime.aot._indexed_library import _IndexedEntries

    class Leaf(dict):
        pass

    rule = dict(inputs={"large": {"terms": [1, 2]}}, tests=[{"item": True}], static_assertions=["guard"])
    pieces = list(wire._fragments(rule))
    groups = [pieces, ['{"in', 'puts":{}}'], ["[]"], ["{", '"x":', "[", "bad", "]", "}"],
              ["{", '"x":', "{", '"bad":', "}", "}"], ["{", '"x":', "[", "1", ",", "]", "}"]]
    fragments, recipes = [], []
    for group in groups:
        recipes.append(list(range(len(fragments), len(fragments) + len(group))))
        fragments.extend(group)
    headers = {"a": dict(admission=0, captures=2), "b": dict(admission=1, captures=2)}
    rows = _IndexedEntries(wire._EntryRecords(headers, dict(fragments=fragments, recipes=recipes)))
    rows._sections = ("admission", "captures")
    original = json.loads
    observed = []

    def track(payload):
        value = original(payload)
        if isinstance(value, dict) and "large" in value:
            value["large"] = Leaf(value["large"])
            observed.append(weakref.ref(value["large"]))
        if isinstance(value, dict) and "item" in value:
            value = Leaf(value)
            observed.append(weakref.ref(value))
        return value

    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", track)
        read = rows.validation_reader(check_only=True)
        assert read(0, dict) is None
        assert read(0, dict) is None
        assert len(observed) == 2 and all(ref() is None for ref in observed)
    assert list(wire.checked_admissions(rows, check_only=True)) == []
    assert not rows._cache
    assert list(wire.checked_admissions(rows)) == [rule, {"inputs": {}}]
    for field, invalid in (("admission", [2, 3, 4, 5, 10, True]), ("captures", [0, 1, -1, False])):
        for index in invalid:
            rows.headers["b"] = dict(admission=1, captures=2)
            rows.headers["b"][field] = index
            with pytest.raises(ValueError):
                list(wire.checked_admissions(rows, check_only=True))
    assert rows["a"]["admission"] == rule


def test_opening_an_indexed_projection_keeps_the_reader_reusable(tmp_path):
    source, doc = _library(tmp_path)
    base = doc["base"]
    base.update(version=99, dependencies={"local_roots": ["app"], "visited": ["app.impl"]},
                entry_contract_records=dict(version=106, fragments=['[{"name":"x"}]'], recipes=[[0]]))
    base["entries"]["a"]["captures"] = [{"name": "x"}]
    base["entry_bindings"]["alias"]["captures"] = 0
    (source / "package.json").write_text(json.dumps(doc))
    out = tmp_path / "indexed"
    publish_indexed_library(source, out)
    reader = IndexedLibrary(out)
    first, restore = reader.runtime_manifest("x64")
    assert first["entry_bindings"].binding_header("alias")["captures"] == [{"name": "x"}]
    restore(first)
    assert first["dependencies"]["visited"] == ["app.impl"]
    second, _ = reader.runtime_manifest("x64")
    assert second["dependencies"] == {"local_roots": ["app"]}
    assert second["entry_bindings"].headers["alias"]["captures"] == 0
    linked = reader.relink_manifest()
    linked["entry_bindings"].binding_header("alias")
    assert reader.unified_document() == doc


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


def test_producer_capture_slots_are_private_ordered_and_layout_sensitive():
    from taichi_forge_build._indexed import CaptureSlots

    pool = CaptureSlots()
    source = dict(kind="dense_field", name="field", layout_owner_path=["nested"], layout_member="x")
    first = {"captures": [source, dict(source, layout_member="y")]}
    second = {"captures": [dict(source, layout_member="y"), source]}
    pool.retain(first)
    pool.retain(second)
    assert pool.statistics() == dict(capture_references=4, distinct_capture_records=2)
    source["layout_owner_path"].clear()
    assert first["captures"][0]["layout_owner_path"] == ["nested"]
    assert first["captures"][0] is second["captures"][1]
    assert first["captures"][1] is second["captures"][0]
    assert first["captures"][0] is not first["captures"][1]
    assert first["captures"] is not second["captures"]


def test_indexed_relink_preserves_live_rules_and_detaches_only_used_slots(tmp_path, monkeypatch):
    from taichi_forge_build._indexed import write_production_index
    from taichi_forge_runtime.aot import _package_manifest as wire

    source, doc = _library(tmp_path)
    base = doc["base"]
    base["version"] = 99
    base["entry_contract_records"] = dict(version=106, fragments=['{"methods":[]}', '{"enabled":true}'],
                                          recipes=[[0], [1]])
    for row in base["entries"].values():
        row.update(dependencies=0, captures=[{"name": "value", "kind": "dimension"}])
    base["entries"]["a"]["admission"] = 1
    (source / "package.json").write_text(json.dumps(doc))
    old = tmp_path / "old"
    publish_indexed_library(source, old)
    prior = IndexedLibrary(old)
    linked = prior.relink_manifest()
    table = linked["entries"]
    assert table.headers["a"]["captures"][0] is table.headers["b"]["captures"][0]
    table["a"]["captures"][0]["name"] = "other"
    assert set(table._cache) == {"a"}

    def emit(label):
        path = tmp_path / label
        path.mkdir()
        (path / "code.tcm").write_bytes((old / "code.tcm").read_bytes())
        write_production_index(path, linked, ["x64"], {}, prior=prior)
        return IndexedLibrary(path)

    with monkeypatch.context() as patch:
        patch.setattr(wire, "encode_manifest", lambda *_: pytest.fail("renumbered unchanged rules"))
        fresh = emit("new")
    sections = fresh.document["sections"]
    assert {k for k, v in prior.document["sections"].items() if v != sections[k]} == {"definitions", "interfaces"}
    rows = fresh.relink_manifest()["entries"]
    assert rows["a"]["captures"][0]["name"] == "other"
    assert rows["b"]["captures"][0]["name"] == "value"
    assert rows["a"]["admission"] == {"enabled": True}

    # An edit to an opened rule must invalidate the old integer reference.
    table["a"]["admission"]["enabled"] = False
    with monkeypatch.context() as patch:
        patch.setattr(wire, "encode_manifest", lambda *_: pytest.fail("rewrote unrelated rules"))
        changed = emit("changed")
    assert changed.relink_manifest()["entries"]["a"]["admission"] == {"enabled": False}
    assert changed.document["sections"]["selection"] == sections["selection"]
    assert "true" not in json.dumps(changed.section("rules"))
    assert prior.relink_manifest()["entries"]["a"]["admission"] == {"enabled": True}

    # A shared rule that still has a consumer must stay at its original
    # ordinal, even when two new callers use the same revised declaration.
    table["a"]["dependencies"]["methods"].append("added")
    extra = dict(table["a"], symbol="c", definition="c")
    linked["entries"] = wire.with_entry_headers(table, dict(table.headers, c=extra))
    extended = emit("extended").relink_manifest()["entries"]
    assert extended.headers["b"]["dependencies"] == 0
    assert extended.headers["a"]["dependencies"] == extended.headers["c"]["dependencies"] != 0
    assert extended["a"]["dependencies"] == extended["c"]["dependencies"] == {"methods": ["added"]}
    assert extended["b"]["dependencies"] == {"methods": []}
    assert extra["dependencies"] == {"methods": ["added"]}
    linked["entries"] = wire.with_entry_headers(table, {"b": table.headers["b"]})
    linked.pop("entry_bindings")
    linked.pop("entry_families")
    retired = emit("retired")
    assert "enabled" not in json.dumps(retired.section("rules"))
    assert set(retired.relink_manifest()["entries"]) == {"b"}


def test_host_publication_checks_retired_files_and_writes_each_output_once(tmp_path, monkeypatch):
    from taichi_forge_build._frozen import _copy_verified, _output_files

    base = tmp_path / "base"
    (base / "objects").mkdir(parents=True)
    (base / "objects/old").write_bytes(b"obsolete")
    (base / "host").mkdir()
    (base / "host/source.py").write_bytes(b"before")
    (base / "code.tcm").write_bytes(b"retained")
    expected = _output_files(base)
    changes = {"objects/old": None, "objects/new": b"fresh", "host/source.py": b"after"}
    out = tmp_path / "updated"
    writes = []
    original = Path.open

    def observe(self, mode="r", *args, **kwargs):
        if self.is_relative_to(out) and mode != "rb":
            writes.append(self.relative_to(out).as_posix())
        return original(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    receipt = _copy_verified(base, out, expected, updates=changes)
    assert sorted(writes) == ["code.tcm", "host/source.py", "objects/new"]
    assert receipt == _output_files(out)
    assert (out / "host/source.py").read_bytes() == b"after"
    (base / "objects/old").write_bytes(b"tampered")
    assert not _copy_verified(base, tmp_path / "invalid", expected, updates=changes)


def test_direct_indexed_updates_do_not_rebuild_untouched_definitions(tmp_path, monkeypatch):
    import importlib
    from taichi_forge_runtime.aot import Runtime, load_package

    src, index = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "direct_indexed.py"
    previous = None

    def build(label, literal, offset, extra=False):
        nonlocal previous
        text = ("import taichi_forge as ti\n"
                f"@ti.func\ndef shift(x):\n    return x + {offset}\n"
                "@ti.kernel\ndef first(x: ti.i32) -> ti.i32:\n    return shift(x)\n"
                f"def frame():\n    return first({literal})\n")
        if extra:
            text += "@ti.kernel\ndef second(x: ti.i32) -> ti.i32:\n    return shift(x) * 2\n"
        path.write_text(text)
        cache = FrozenBuildCache(index / "frozen", inputs=[src], toolchain=[], settings="updates",
                                 unified_library=(src, index))
        out = tmp_path / label
        try:
            doc = export_indexed_library(importlib.import_module(path.stem), out, source_root=src,
                                         arch=["cpu"], build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        assert doc == IndexedLibrary(out).document
        sections = doc["sections"]
        assert {f.name for f in (out / "objects").iterdir()} == {key + ".json.z" for key in sections.values()}
        changed = {key for key in sections if previous and sections[key] != previous[key]}
        previous = sections
        with Runtime("cpu") as rt, load_package(rt, out) as package:
            assert package.host.frame() == literal + offset
            assert hasattr(package.host, "second") == extra
            if extra:
                assert package.host.second(5) == (5 + offset) * 2
        return changed, json.loads((index / "unified/latest.json").read_bytes())["produce"]

    build("seed", 2, 1)
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("Host edit launched producer"))
        import taichi_forge_build._frozen as frozen

        def no_rescan(*args, **kwargs):
            pytest.fail("Host-only publication reread the finished tree")

        patch.setattr(frozen, "_output_files", no_rescan)
        changes, _ = build("host", 4, 1)
    assert changes == {"host", "provenance"}
    changes, stats = build("joined", 4, 1, True)
    assert stats["rebuilt_kernel"] == "direct_indexed.second"
    assert changes == {"definitions", "host", "provenance"}
    changes, stats = build("helper", 4, 3, True)
    assert changes == {"provenance"}
    assert stats["value_function_emissions"] == 1 and not stats["unified_root_emissions"]
    changes, stats = build("withdraw", 4, 3)
    assert stats["rebuilt_public_root"] == "direct_indexed"
    assert changes == {"definitions", "host", "provenance"}
    # The remaining kernel is itself a caller in this rebuilt module.
    # Its new direct call must select the same body as the prior override.
    def selected(label):
        reader = IndexedLibrary(tmp_path / label)
        impl, = reader.implementations("direct_indexed.first").values()
        call, = impl["calls"]
        locations = reader.storage("direct_indexed.first")
        assert not locations["unindexed"]
        assert locations["contract_imports"].keys() == reader.implementations("direct_indexed.first").keys()
        assert set(locations["units"]) == {impl["unit"], call["selected"]}
        return call["selected"]

    assert selected("helper") == selected("withdraw") != selected("seed")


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
                      "@ti.kernel\ndef second(x: ti.i32) -> ti.i32:\n    return 2 * shift(x)\n"
                      "@ti.data_oriented\nclass Counter:\n"
                      "    def __init__(self):\n"
                      "        scope = ti.experimental.ResourceScope(self)\n"
                      "        scope.value = scope.field(ti.i32, shape=())\n"
                      "    @ti.kernel\n    def write(self, x: ti.i32):\n        self.value[None] = x\n"
                      "    @ti.kernel\n    def read(self) -> ti.i32:\n        return self.value[None]\n")
    old, direct = tmp_path / "old", tmp_path / "direct"
    cache = tmp_path / "cache"

    def recipe():
        return FrozenBuildCache(cache / "frozen", inputs=[src], toolchain=[], settings="formats",
                                unified_library=(src, cache))

    try:
        app = importlib.import_module(module.stem)
        logical = ti.aot.export_package(app, old, source_root=src, arch=["x64"],
                                        artifact_format="unified-bc-library", build_cache=recipe())
        assert logical["base"]["entries"]
        catalog = IndexedLibrary(old)
        assert catalog.browse()["exports"] == ["indexed_math"]
        assert catalog.browse("indexed_math")["functions"] == {"first": 1, "second": 1}
        assert catalog.browse("indexed_math.Counter")["methods"] == {"write": 1, "read": 1}
        assert not catalog._sections
        layout = catalog.storage("indexed_math.Counter.write")
        location, = layout["entry_locations"].values()
        assert location["member"].startswith("component_entry_blocks/v2/indexed_math.Counter/")
        assert location["record"] in layout["entry_records"]
        assert not {"interfaces", "definitions"}.intersection(catalog._sections)
        with zipfile.ZipFile(old / "code.tcm") as archive:
            block = archive.read(location["record"])
            start = location["offset"]
            assert json.loads(block[start:start + location["size"]])
            index = json.loads(archive.read("unified_llvm.json"))
            assert list(index["entries"]) == sorted(index["entries"])
            assert not any(k.startswith("component_entry_blocks/v1/") for k in index["members"])
        assert {p.relative_to(old).as_posix() for p in old.rglob("*") if p.is_file()} == (
            set(logical["base"]["files"]) | {"package.json", "code.tcm"})
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["capture_references"] == 2 and stats["distinct_capture_records"] == 1
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("shared recipe launched producer"))
            result = export_indexed_library(app, direct, source_root=src, arch=["x64"], build_cache=recipe())
            assert result == IndexedLibrary(direct).document == IndexedLibrary(old).document
            back = ti.aot.export_package(app, tmp_path / "back", source_root=src, arch=["x64"],
                                         artifact_format="unified-bitcode-library", build_cache=recipe())
            assert back == logical
            patch.setattr(IndexedLibrary, "_entries", lambda *a, **kw: pytest.fail("expanded device records"))
            inventory = ti.aot.export_package(app, tmp_path / "again", source_root=src, arch=["x64"],
                                              artifact_format="unified-bc-library", build_cache=recipe(),
                                              files_only=True)
            assert "entries" not in inventory["base"]
            assert inventory["base"]["files"] == logical["base"]["files"]
    finally:
        sys.modules.pop(module.stem, None)
    # A legacy distribution is an input fixture, not a second producer.
    import shutil
    legacy = tmp_path / "legacy"
    shutil.copytree(old, legacy, ignore=shutil.ignore_patterns("objects", "catalog.json"))
    (legacy / "package.json").write_text(json.dumps(IndexedLibrary(old).unified_document()))
    new = tmp_path / "new"
    publish_indexed_library(legacy, new)
    script = """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from taichi_forge_runtime.aot import Runtime, load_package
with Runtime("cpu") as rt, load_package(rt, Path(sys.argv[2])) as package:
    assert (package.host.first(4), package.host.second(4)) == (7, 14)
    left, right = package.host.Counter(), package.host.Counter()
    left.write(17)
    right.write(31)
    assert (left.read(), right.read()) == (17, 31)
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
    for package in (legacy, old, new, direct):
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script, str(path), str(package)], check=True)

    discover = """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from taichi_forge_runtime import ExecutionSession
from taichi_forge_runtime.aot._indexed_library import IndexedLibrary
reads = []
read = IndexedLibrary._read
def observe(self, name):
    reads.append(name)
    return read(self, name)
IndexedLibrary._read = observe
directory = Path(sys.argv[2])
try:
    with ExecutionSession(mode="aot", arch="cuda", package_paths=[directory]):
        raise AssertionError("discovered an unavailable backend")
except ModuleNotFoundError as error:
    assert "No definition packages" in str(error) and not reads
with ExecutionSession(mode="aot", arch="cpu", package_paths=[directory]) as session:
    assert session.runtime is None
    assert set(reads) <= {"context", "host", "provenance"}
    assert session._resolve("indexed_math") == directory
    import indexed_math
    assert indexed_math.first(5) == 8
    assert reads.count("context") == reads.count("host") == 1
    assert session._packages[directory].manifest["sources"]
assert not {"indexed_math", "taichi_forge", "taichi_forge_build"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", discover, str(path), str(direct)], check=True)


def _tree(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_indexed_update_moves_records_and_installs_an_independent_tree(tmp_path, monkeypatch):
    source, doc = _library(tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"
    data = bytes(range(256)) * 2048

    def publish(path, names, host):
        src = source / "host/__init__.py"
        src.write_bytes(host)
        doc["base"]["files"]["host/__init__.py"] = hashlib.sha256(host).hexdigest()
        archive = source / "code.tcm"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("unified_llvm.json", json.dumps(dict(entries={"a": "one", "b": "two"})))
            for key in names:
                z.writestr(key, data if key in ("left", "right") else key.encode())
        doc["tcm_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        (source / "package.json").write_text(json.dumps(doc))
        publish_indexed_library(source, path)

    publish(old, ("left", "remove", "right"), b"answer = 1")
    publish(new, ("right", "a-longer-name", "left"), b"answer = 2")
    expected = _tree(new)
    installed = tmp_path / "installed"
    packet = tmp_path / "update"
    monkeypatch.setattr(IndexedLibrary, "_entries", lambda *a, **kw: pytest.fail("decoded unrelated definitions"))
    stats = IndexedLibrary(new).write_update(old, packet)
    assert stats["native_bytes"] < 4096 and stats["size"] < 8192
    assert "host/__init__.py" in stats["changed"]
    assert stats["removed"]
    with pytest.raises(FileExistsError):
        IndexedLibrary(new).write_update(old, packet)
    with pytest.raises(ValueError, match="base"):
        IndexedLibrary(new).apply_update(packet, installed)
    assert not installed.exists()
    with pytest.raises(ValueError, match="outside"):
        IndexedLibrary(old).apply_update(packet, old / "nested")
    # The discarded middle record still belongs to the verified baseline.
    code = old / "code.tcm"
    raw = code.read_bytes()
    with zipfile.ZipFile(code) as archive:
        position = archive.getinfo("remove").header_offset + 30 + len("remove")
    code.write_bytes(raw[:position] + bytes([raw[position] ^ 1]) + raw[position + 1:])
    with pytest.raises(ValueError, match="code.tcm"):
        IndexedLibrary(old).apply_update(packet, installed)
    with pytest.raises(ValueError, match="code.tcm"):
        IndexedLibrary(new).write_update(old, tmp_path / "bad_packet")
    assert not installed.exists() and not (tmp_path / "bad_packet").exists()
    code.write_bytes(raw)
    # No reference to the producer output survives publication.
    new.rename(tmp_path / "offline")
    assert IndexedLibrary(old).apply_update(packet, installed) == json.loads(expected[Path("package.json")])
    assert _tree(installed) == expected
    with pytest.raises(FileExistsError):
        IndexedLibrary(old).apply_update(packet, installed)
    (old / "catalog.json").write_bytes(b"damaged")
    assert _tree(installed) == expected
    with pytest.raises(ValueError, match="catalog.json"):
        IndexedLibrary(old).apply_update(packet, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("middle", [b"# replacement", b""])
def test_indexed_update_reuses_only_verified_host_ranges(tmp_path, middle):
    source, doc = _library(tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"
    name = "host/__init__.py"
    prefix = b"".join(f"v{i} = {i}\n".encode() for i in range(600))
    suffix = prefix[::-1]
    previous = prefix + b"retired" + suffix

    def publish(path, data):
        (source / name).write_bytes(data)
        doc["base"]["files"][name] = hashlib.sha256(data).hexdigest()
        (source / "package.json").write_text(json.dumps(doc))
        publish_indexed_library(source, path)

    publish(old, previous)
    publish(new, prefix + middle + suffix)
    packet = tmp_path / "packet"
    IndexedLibrary(new).write_update(old, packet)
    with zipfile.ZipFile(packet) as z:
        files = {n: z.read(n) for n in z.namelist()}
    update = json.loads(files["update.json"])
    assert update["version"] == 3
    assert update["host"][name][0] == [0, len(prefix)]
    key = "payload/" + doc["base"]["files"][name]
    assert files[key] == middle
    dest = tmp_path / "out"
    (old / name).write_bytes(prefix + b"corrupt" + suffix)
    with pytest.raises(ValueError, match="Changed indexed payload"):
        IndexedLibrary(old).apply_update(packet, dest)
    assert not dest.exists()
    (old / name).write_bytes(previous)
    for bad in (dict(host={"host/../app.py": [[0, 1]]}), dict(host={name: [[len(previous), 1]]}),
                dict(host={}), dict(version=2), dict(host={"code.tcm": [[0, 1]]}), {}):
        changed = dict(files)
        if bad:
            changed["update.json"] = json.dumps(dict(update, **bad)).encode()
        else:
            changed[key] += b"!"
        with zipfile.ZipFile(tmp_path / "bad", "w") as z:
            for n, raw in changed.items():
                z.writestr(n, raw)
        with pytest.raises(ValueError):
            IndexedLibrary(old).apply_update(tmp_path / "bad", dest)
        assert not dest.exists()
    IndexedLibrary(old).apply_update(packet, dest)
    assert _tree(dest) == _tree(new)

    # Highly compressible whole files can be cheaper than a range descriptor.
    publish(tmp_path / "small_a", b"#" * 5000)
    publish(tmp_path / "small_b", b"#" * 5001)
    IndexedLibrary(tmp_path / "small_b").write_update(tmp_path / "small_a", tmp_path / "small")
    with zipfile.ZipFile(tmp_path / "small") as z:
        assert "host" not in json.loads(z.read("update.json"))


def test_update_verifies_retired_gaps_and_overlapping_references_once():
    import io
    from taichi_forge_runtime.aot._library_delivery import _VerifiedBase

    class Observed(io.BytesIO):
        total = 0

        def read(self, n):
            data = super().read(n)
            self.total += len(data)
            return data

    raw = bytes(range(256)) * 8193
    stream = Observed(raw)
    stream.seek(33)
    reader = _VerifiedBase(stream)
    reader.seek(10)
    assert reader.read(40) == raw[10:50]
    reader.seek(30)
    assert reader.read(40) == raw[30:70]
    reader.seek(1400000)
    assert reader.read(30) == raw[1400000:1400030]
    reader.seek(5)
    assert reader.read(8) == raw[5:13]
    reader.finish(hashlib.sha256(raw).hexdigest())
    assert stream.total == len(raw) + 28


def test_indexed_update_reuses_sorted_tables_and_moved_directory(tmp_path):
    from taichi_forge.aot._unified_package import _write_table

    source, doc = _library(tmp_path)
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(3000)]

    def release(name, suffix, rows):
        code = source / "code.tcm"
        with zipfile.ZipFile(code, "w") as z:
            z.writestr("prefix", suffix)
            for key in keys[:500]:
                z.writestr("code_units/" + key + ".bc", key)
            raw = json.dumps(sorted(rows)).encode()
            _write_table(z, "records/" + hashlib.sha256(raw).hexdigest(), raw)
        with zipfile.ZipFile(code) as z:
            assert z.read(z.namelist()[-1]) == raw
        doc["tcm_sha256"] = hashlib.sha256(code.read_bytes()).hexdigest()
        (source / "package.json").write_text(json.dumps(doc))
        publish_indexed_library(source, tmp_path / name)
        return IndexedLibrary(tmp_path / name)

    old = release("old", b"old", keys)
    new = release("new", b"longer", keys[1:] + ["1" * 64])
    packet = tmp_path / "update"
    stats = new.write_update(old.directory, packet)
    assert stats["native_bytes"] < 60000
    old.apply_update(packet, tmp_path / "installed")
    assert (tmp_path / "installed/code.tcm").read_bytes() == (new.directory / "code.tcm").read_bytes()
    with zipfile.ZipFile(packet) as z:
        files = {name: z.read(name) for name in z.namelist()}
    meta = json.loads(files["update.json"])
    assert meta["version"] == 2
    run = next(span for span in meta["code"] if len(span) == 3)
    assert len(run[2]) >= 490
    for bad in ([], [True], [0], [run[1]], "bad"):
        run[2] = bad
        with zipfile.ZipFile(tmp_path / "bad", "w") as z:
            for name, data in files.items():
                z.writestr(name, json.dumps(meta) if name == "update.json" else data)
        with pytest.raises(ValueError, match="directory update run"):
            old.apply_update(tmp_path / "bad", tmp_path / "rejected")
        assert not (tmp_path / "rejected").exists()


def test_indexed_update_reuses_sections_without_recompressing(tmp_path, monkeypatch):
    import zlib

    source, doc = _library(tmp_path)
    sources = {f"pkg.m{i}": hashlib.sha256(str(i).encode()).hexdigest() for i in range(1700)}
    doc["base"]["sources"] = sources
    (source / "package.json").write_text(json.dumps(doc))
    old = IndexedLibrary(tmp_path / "old", publish_indexed_library(source, tmp_path / "old"))
    sources["pkg.m99"] = "c" * 64
    (source / "package.json").write_text(json.dumps(doc))
    new = IndexedLibrary(tmp_path / "new", publish_indexed_library(source, tmp_path / "new"))
    packet = tmp_path / "update"
    stats = new.write_update(old.directory, packet)
    assert stats["size"] < len(new._read("provenance")) // 2
    with zipfile.ZipFile(packet) as z:
        payloads = {name: z.read(name) for name in z.namelist()}
    meta = json.loads(payloads["update.json"])
    assert meta["sections"].keys() == {"provenance"} and not meta["code"]
    with monkeypatch.context() as patch:
        patch.setattr(zlib, "compressobj", lambda *a, **k: pytest.fail("installer recompressed a section"))
        patch.setattr(zlib, "compress", lambda *a, **k: pytest.fail("installer recompressed a section"))
        old.apply_update(packet, tmp_path / "installed")
    assert IndexedLibrary(tmp_path / "installed")._read("provenance") == new._read("provenance")
    for plans in ({"other": [[0, 1]]}, {"provenance": [[-1, 1]]}, {"provenance": [[0, 1, [1]]]}):
        with zipfile.ZipFile(tmp_path / "bad", "w") as z:
            for name, data in payloads.items():
                z.writestr(name, json.dumps(dict(meta, sections=plans)) if name == "update.json" else data)
        with pytest.raises(ValueError):
            old.apply_update(tmp_path / "bad", tmp_path / "out")
        assert not (tmp_path / "out").exists()


def test_source_edits_retain_compressed_import_audit_and_host_inventory(tmp_path):
    import zlib
    from taichi_forge_build._indexed import _section_bytes
    from taichi_forge_runtime.aot._indexed_library import digest, encode
    from taichi_forge_runtime.aot._library_delivery import _section_delta

    audit = [dict(module=f"pkg.part{i % 128}", requested=f"pkg.part{i % 37}", line=i) for i in range(600)]
    for role in ("host", "provenance"):
        hashes = {f"pkg.part{i}": digest(str(i).encode()) for i in range(128)}
        section = dict(files=hashes) if role == "host" else dict(sources=hashes, import_edges=audit)

        def publish(path):
            raw = encode(section)
            blob = _section_bytes(role, raw)
            assert zlib.decompress(blob) == raw
            path.write_bytes(blob)
            return blob

        before, after = tmp_path / "before", tmp_path / "after"
        original = publish(before)
        hashes["pkg.part30"] = digest(role.encode())
        changed = publish(after)
        spans, literals = _section_delta(before, after, digest(changed))
        assert len(literals) < len(changed) // 2
        if role == "provenance":
            # The same audit suffix can be copied despite the new checksum.
            assert original[-4:] != changed[-4:]
            assert any(offset is not None and offset + length >= len(original) - 16 for offset, length in spans)


def test_indexed_update_rejects_damage_and_unsafe_inventories(tmp_path):
    source, doc = _library(tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"
    publish_indexed_library(source, old)
    with zipfile.ZipFile(source / "code.tcm", "a") as z:
        z.writestr("value_functions/body.bc", b"body")
    doc["tcm_sha256"] = hashlib.sha256((source / "code.tcm").read_bytes()).hexdigest()
    (source / "package.json").write_text(json.dumps(doc))
    publish_indexed_library(source, new)
    packet = tmp_path / "update"
    IndexedLibrary(new).write_update(old, packet)
    with zipfile.ZipFile(packet) as z:
        contents = {key: z.read(key) for key in z.namelist()}
    meta = json.loads(contents["update.json"])

    def reject(**changes):
        altered = tmp_path / "altered"
        with zipfile.ZipFile(altered, "w") as z:
            for name, raw in {**contents, **changes}.items():
                z.writestr(name, raw)
        with pytest.raises(ValueError):
            IndexedLibrary(old).apply_update(altered, tmp_path / "out")
        assert not (tmp_path / "out").exists()

    reject(native=contents["native"][:-1])
    reject(**{"update.json": json.dumps(dict(meta, code=[[-1, 1]]))})
    reject(**{"package.json": b"{}"})
    reject(**{"../outside": b"ignored"})
    assert not (tmp_path / "outside").exists()
    # Still a valid directory. Neither a retained record nor the directory
    # itself may bypass the publication digest when planning the transfer.
    code = new / "code.tcm"
    raw = code.read_bytes()
    for marker in (b"unified_llvm.json", b"body", b"PK" + bytes([5, 6])):
        damaged = bytearray(raw)
        damaged[raw.index(marker) + (4 if marker.startswith(b"PK") else 0)] ^= 1
        code.write_bytes(damaged)
        with pytest.raises(ValueError, match="code.tcm"):
            IndexedLibrary(new).write_update(old, tmp_path / "invalid")
        assert not (tmp_path / "invalid").exists()
    (new / "code.tcm").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="code.tcm"):
        IndexedLibrary(new).write_update(old, tmp_path / "partial")
    assert not (tmp_path / "partial").exists()


def test_single_formula_edit_keeps_the_live_binding_page(tmp_path, monkeypatch):
    import taichi_forge as ti
    from taichi_forge.aot import _unified_package
    from taichi_forge_runtime.aot import Runtime, load_package
    from taichi_forge_runtime.aot._native_records import read_entry_imports

    src = tmp_path / "app"
    src.mkdir()
    fields = range(22)
    source = """import taichi_forge as ti
@ti.data_oriented
class State:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
"""
    for i in fields:
        source += f"        scope.channel_{i} = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')\n"
    for k in range(6):
        source += f"""
    @ti.kernel
    def step{k}(self, x: ti.i32):
        for j in range(self.n):
"""
        for i in fields:
            source += f"            self.channel_{i}[j] = j * {i} + x + {k}\n"

    def export(label, code, cache):
        (src / "bank.py").write_text(code)
        out = tmp_path / label
        ti.aot.export_package(["bank"], out, source_root=src, arch=["x64"], files_only=True,
                              artifact_format="unified-bc-library", build_cache=cache,
                              distribution=dict(name="set", exports={"banks": "bank"}, default="banks"))
        with zipfile.ZipFile(out / "code.tcm") as archive:
            index = json.loads(archive.read("unified_llvm.json"))
            refs = read_entry_imports(archive, index)
            assert len(refs) == 6 and len(set.intersection(*refs.values())) == 2
        return out

    cache = tmp_path / "cache"
    export("initial", source, cache)
    changed = source.replace(" + x + 3\n", " + x + 33\n")
    with monkeypatch.context() as patch:
        patch.setattr(_unified_package, "_spawn_worker", lambda *args: pytest.fail("unexpected full producer"))
        updated = export("edit", changed, cache)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["unified_root_emissions"] == 1 and stats["rebuilt_kernel"] == "bank.State.step3"
    clean = export("clean", changed, tmp_path / "fresh")
    assert (updated / "code.tcm").read_bytes() == (clean / "code.tcm").read_bytes()
    with Runtime("cpu") as rt, load_package(rt, updated) as package:
        model = package.host.State(4)
        model.step3(2)
        assert model.channel_21[2] == 77
        model.step2(2)
        assert model.channel_21[2] == 46


def test_relink_reuses_only_whole_entry_blocks_in_original_order():
    from taichi_forge_runtime.aot._entry_blocks import BLOCK_LIMIT, entry_location, pack_entry_blocks

    docs = {f"component_entries/{n}.json": bytes([n]) * (BLOCK_LIMIT // 2) for n in range(6)}
    original = dict(pack_entry_blocks(docs, docs.__getitem__, level=6))
    spans = {}
    objects = {}
    for name in docs:
        key, start, size = entry_location(name, original.__getitem__, original.__contains__)
        raw = original[key]
        fingerprint = hashlib.sha256(raw).hexdigest()
        objects[fingerprint] = raw
        spans[name] = fingerprint, start, size, len(raw)

    def relink(names, keep):
        reads = []
        packed = dict(pack_entry_blocks(names, lambda n: reads.append(n) or docs[n], level=6, retained=keep))
        actual = {k: objects[v] if isinstance(v, str) else v for k, v in packed.items()}
        assert actual == dict(pack_entry_blocks(names, docs.__getitem__, level=6))
        return reads

    a, b, c, d, e, f = docs
    assert relink(list(docs), spans) == []
    assert relink([e, f, c, d], spans) == []
    assert relink([b, a, c, d], spans) == [b, a]
    assert relink([a, b, c], spans) == [c]
    docs[b] = b"new"
    del spans[b]
    assert sorted(relink(list(docs), spans)) == [a, b]


def test_indexed_block_target_preserves_the_standalone_threshold():
    from taichi_forge_runtime.aot._entry_blocks import BLOCK_LIMIT
    from taichi_forge_runtime.aot._entry_catalog import CATALOG, entry_name, load_catalog, pack_entries

    sizes = (BLOCK_LIMIT // 3, BLOCK_LIMIT // 3, BLOCK_LIMIT, BLOCK_LIMIT + 1)
    headers = {s: dict(definition="sim.State." + s) for s in "abcd"}
    docs = {entry_name(s): s.encode() * n for s, n in zip(headers, sizes)}
    roots = dict.fromkeys(headers)
    blocks = dict(pack_entries(headers, roots, docs.__getitem__))
    raw = blocks.pop(CATALOG)
    index = dict(entries=roots, members={k: hashlib.sha256(v).hexdigest() for k, v in blocks.items()},
                 entry_catalog_sha256=hashlib.sha256(raw).hexdigest())
    catalog = load_catalog(index, {CATALOG: raw}.__getitem__)
    assert len(blocks) == 4
    for name, data in docs.items():
        member, start, length = catalog.location(name)
        assert (member == name) == (len(data) > BLOCK_LIMIT)
        assert start == 0 and length == len(data)
        assert catalog.read(name, blocks.__getitem__) == data


def test_source_catalog_isolates_receiver_blocks_and_checks_references():
    from taichi_forge_runtime.aot._entry_blocks import BLOCK_LIMIT
    from taichi_forge_runtime.aot._entry_catalog import CATALOG, entry_name, load_catalog, pack_entries

    headers = {"b": dict(definition="sim.Body.move", definitions=["sim.Body.move", "sim.Other.move"]),
               "c": dict(definition="sim.Body.step"), "d": dict(definition="sim.clear"),
               "e": dict(definition="sim.clear")}
    roots = dict.fromkeys([*headers, "native"])
    docs = {entry_name(s): s.encode() * 4 for s in "abcde"}
    docs[entry_name("e")] = b"x" * (BLOCK_LIMIT + 1)
    blocks = dict(pack_entries(headers, roots, docs.__getitem__))
    raw = blocks.pop(CATALOG)
    index = dict(entries=roots, members={k: hashlib.sha256(v).hexdigest() for k, v in blocks.items()},
                 entry_catalog_sha256=hashlib.sha256(raw).hexdigest())
    catalog = load_catalog(index, {CATALOG: raw}.__getitem__)
    assert catalog.names["sim.Other.move"] == catalog.names["sim.Body.move"] == {"b"}
    assert catalog.names["sim.clear"] == {"d", "e"}
    rows = {s: (row["definition"], None, row) for s, row in headers.items()}
    catalog.check_definitions(rows)
    with pytest.raises(ValueError, match="aliases"):
        catalog.check_definitions(dict(rows, b=("sim.Body.move", None, {})))
    with pytest.raises(ValueError, match="primary"):
        catalog.check_definitions(dict(rows, b=("sim.Other.move", None, headers["b"])))
    assert catalog.location(entry_name("e"))[0] == entry_name("e")
    spans = {}
    for name in map(entry_name, headers):
        assert catalog.read(name, blocks.__getitem__) == docs[name]
        key, start, size = catalog.location(name)
        spans[name] = index["members"][key], start, size, len(blocks[key])

    # Insertion renumbers all native slots, but no other scope needs decoding.
    reads = []
    updated = dict(headers, a=dict(definition="sim.Body.accelerate"))
    result = dict(pack_entries(updated, dict(roots, a=None), lambda n: reads.append(n) or docs[n], retained=spans))
    assert set(reads) == set(map(entry_name, "abc"))
    for key in ("component_entry_blocks/v2/sim/0.bin", entry_name("e")):
        assert result[key] == index["members"][key]

    with pytest.raises(ValueError, match="Missing"):
        load_catalog(index, {}.__getitem__)
    with pytest.raises(ValueError, match="Changed"):
        load_catalog(index, lambda _: raw + b" ")
    with pytest.raises(ValueError, match="catalog"):
        load_catalog(dict(index, entries=dict(roots, a=None)), lambda _: raw)
    with pytest.raises(ValueError, match="size"):
        catalog.read(entry_name("b"), lambda _: b"bad")
    for field, invalid in (("alias", [4]), ("alias", [0, 0]), ("location", [0, 0, 1, 4]),
                           ("location", [0, 5, 0, 4]), ("location", [True, 0, 0, 4])):
        doc = json.loads(raw)
        if field == "alias":
            doc["aliases"]["sim.Other.move"] = invalid
        else:
            doc["scopes"]["sim.Body"]["move"][0] = invalid
        data = json.dumps(doc).encode()
        with pytest.raises(ValueError, match="entry"):
            load_catalog(dict(index, entry_catalog_sha256=hashlib.sha256(data).hexdigest()), lambda _: data)


def test_entry_imports_track_shared_contracts_and_missing_evidence(tmp_path):
    from taichi_forge_runtime.aot._component_storage import encode_entry_documents
    from taichi_forge_runtime.aot._native_records import pack_entry_imports, read_entry_imports

    names = ["component_entries/" + s + ".json" for s in "abc"]
    shared = {"dimensions": {"size": "x" * 2048}}
    imports = {}
    docs = encode_entry_documents({n: {"contract": shared if i < 2 else {}} for i, n in enumerate(names)},
                                  imports=imports)
    roots = dict.fromkeys("dcba")
    index = dict(entries=roots, members=dict.fromkeys(docs))
    rows = pack_entry_imports(roots, docs, imports)
    assert rows == [[0], [0], [], None]

    def read(value):
        with zipfile.ZipFile(tmp_path / "archive", "w") as z:
            if value is not None:
                z.writestr("entry_imports.json", json.dumps(value))
        with zipfile.ZipFile(tmp_path / "archive") as z:
            return read_entry_imports(z, index)

    assert read(None) == {}
    assert read(rows) == imports
    for bad in ([False], [0, 0], [-1], [1], 0):
        with pytest.raises(ValueError, match="entry import"):
            read([bad, *rows[1:]])
    with pytest.raises(ValueError, match="entry import"):
        read(rows[1:])


def test_indexed_storage_and_relink_share_record_ranges(tmp_path, monkeypatch):
    from taichi_forge.aot._unified_package import _CompressedMembers
    from taichi_forge_runtime.aot._native_records import block_name

    source, doc = _library(tmp_path)
    a, b, body = (digit * 64 for digit in "abc")
    group = [[a, 3], [b, 5]]
    code = source / "code.tcm"
    with zipfile.ZipFile(code, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("unified_llvm.json", json.dumps(dict(entries={"a": a, "b": b}, unit_blocks=[group])))
        z.writestr(block_name(group), b"abcdefgh")
        z.writestr("value_routes.json", json.dumps({"f": {"i32": {"seed": ["a", "b"]}}}))
        z.writestr("value_functions/" + body + ".bc", b"implementation")
        z.writestr("value_implementations.json", json.dumps({"f": {"i32": body}}))
    doc["tcm_sha256"] = hashlib.sha256(code.read_bytes()).hexdigest()
    (source / "package.json").write_text(json.dumps(doc))
    target = tmp_path / "indexed"
    publish_indexed_library(source, target)
    reader = IndexedLibrary(target)
    layout = reader.storage("common")
    chosen = reader.storage("common", symbol="b")
    assert chosen["unindexed"] == ["b"]
    reader.implementations("a")["a"]["calls"][0]["selected"] = "modified"
    assert reader.implementations("a")["a"]["calls"][0]["selected"] == body
    assert reader.implementations("b")["b"]["calls"][0]["selected"] == body
    assert set(chosen["units"]) == {b, body}
    assert chosen["records"] == layout["records"]
    assert layout["units"][a] == layout["units"][b] == block_name(group)
    assert layout["units"][body] == "value_functions/" + body + ".bc"
    assert len(layout["records"]) == 2
    assert not reader._sections.keys() & {"interfaces", "rules", "resources"}
    original = code.read_bytes()
    with zipfile.ZipFile(code) as src, zipfile.ZipFile(tmp_path / "new.tcm", "w") as dst:
        linker = _CompressedMembers(src)
        for name, record in layout["records"].items():
            info, size = linker.spans[name]
            assert record == {"offset": info.header_offset, "size": size}
        positions = []
        read = src.fp.read

        def observe(size):
            positions.append(src.fp.tell())
            return read(size)

        monkeypatch.setattr(src.fp, "read", observe)
        linker.copy_retained(dst, src.namelist())
        assert positions == [0]
    assert (tmp_path / "new.tcm").read_bytes() == original



@pytest.mark.parametrize("issue", [
    "unknown", "duplicate", "wrong_root", "conflict", "abi", "missing", "body",
    "malformed_root", "malformed_slot", "malformed_body",
])
def test_typed_routes_reject_inconsistent_links_even_with_updated_archive_digest(tmp_path, issue):
    from taichi_forge_runtime.aot._native_records import pack_imports

    source, doc = _library(tmp_path)
    a, b, slot, body = (digit * 64 for digit in "abcd")
    # Matching ZIP paths alone do not make invalid native identifiers usable.
    if issue == "malformed_root":
        a = "a" * 63
    if issue == "malformed_slot":
        slot = "C" * 64
    if issue == "malformed_body":
        body = "g" * 64
    roots = {"a": a, "b": b}
    users = {"unknown": ["a", "absent"], "duplicate": ["a", "a"], "wrong_root": ["b"]}.get(issue, ["a"])
    routes = {"f": {"i32": {slot: users}}}
    if issue == "conflict":
        routes["other"] = {"f32": {slot: ["a"]}}
    implementations = {"f": {"f32" if issue == "abi" else "i32": body}}
    code = source / "code.tcm"
    with zipfile.ZipFile(code, "w") as z:
        z.writestr("unified_llvm.json", json.dumps(dict(version=5, entries=roots, unit_blocks=[])))
        if issue != "malformed_slot":  # The optional import index cannot validate this slot.
            z.writestr("unit_imports.json", json.dumps(pack_imports(roots, {a: [slot], b: []})))
        z.writestr("value_routes.json", json.dumps(routes))
        if issue != "missing":
            z.writestr("value_implementations.json", json.dumps(implementations))
        if issue != "body":
            z.writestr("value_functions/" + body + ".bc", b"selected")
        for digest in (a, b, slot):
            z.writestr("code_units/" + digest + ".bc", b"code")
    doc["tcm_sha256"] = hashlib.sha256(code.read_bytes()).hexdigest()
    (source / "package.json").write_text(json.dumps(doc))
    target = tmp_path / "indexed"
    publish_indexed_library(source, target)
    reader = IndexedLibrary(target)
    with pytest.raises(ValueError, match="typed|implementation"):
        reader.consumers("f")
    with pytest.raises(ValueError, match="typed|implementation"):
        reader.implementations("a")


def test_native_imports_include_untyped_units_and_distinguish_unknown_roots(tmp_path):
    from taichi_forge_runtime.aot._native_records import pack_imports

    source, doc = _library(tmp_path)
    a, b, original, other, replacement = (digit * 64 for digit in "abcde")
    entries = {"a": a, "b": b}
    imports = pack_imports(entries, {a: [other, original], b: []})
    code = source / "code.tcm"

    def publish(label):
        with zipfile.ZipFile(code, "w") as z:
            z.writestr("unified_llvm.json", json.dumps(dict(entries=entries)))
            z.writestr("unit_imports.json", json.dumps(imports))
            z.writestr("value_routes.json", json.dumps({"f": {"i32": {original: ["a"]}}}))
            z.writestr("value_implementations.json", json.dumps({"f": {"i32": replacement}}))
            z.writestr("value_functions/" + replacement + ".bc", b"replacement")
            for key in (a, b, other, original):
                z.writestr("code_units/" + key + ".bc", key.encode())
        doc["tcm_sha256"] = hashlib.sha256(code.read_bytes()).hexdigest()
        (source / "package.json").write_text(json.dumps(doc))
        publish_indexed_library(source, tmp_path / label)
        return IndexedLibrary(tmp_path / label)

    layout = publish("valid").storage("common")
    assert layout["imports"] == {"a": [other, replacement], "b": []}
    assert set(layout["units"]) == {a, b, other, replacement}
    assert not layout["unindexed"]
    imports["roots"][0] = [-1]
    with pytest.raises(ValueError, match="native import"):
        publish("bad").storage("common")



@pytest.mark.parametrize("external", [False, True])
def test_unified_host_imports_use_the_verified_snapshot(tmp_path, monkeypatch, external):
    import importlib.util
    import os
    from taichi_forge_runtime.aot._package import _payload_digest
    from taichi_forge_runtime.aot._unified_library import HostProjection, verified_host

    monkeypatch.setattr(sys, "pycache_prefix", str(tmp_path / "bytecode") if external else None)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    package = (tmp_path / "dist").resolve()
    (package / "host").mkdir(parents=True)
    path = package / "host/__init__.py"
    path.write_bytes(b"value = 12\n")
    first = path.stat()
    unused = package / "host/unused.py"
    unused.write_bytes(b"raise AssertionError()\n")
    manifest = dict(files={"host/__init__.py": _payload_digest(path), "host/unused.py": _payload_digest(unused)})

    def open_host():
        saved = verified_host(package, manifest, _payload_digest)
        return HostProjection("_test_snapshot", package, manifest, sources=saved)

    def load(projection):
        spec = projection.find_spec("_test_snapshot")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.value

    initial = open_host()
    assert load(initial) == 12
    path.write_bytes(b"value = 21\n")
    os.utime(path, ns=(first.st_atime_ns, first.st_mtime_ns))
    assert load(initial) == 12
    with pytest.raises(ValueError, match="__init__"):
        open_host()
    manifest["files"]["host/__init__.py"] = _payload_digest(path)
    updated = open_host()
    assert load(updated) == 21
    assert not list(package.rglob("*.pyc"))
    if external:
        assert len(list((tmp_path / "bytecode").rglob("*.pyc"))) == 2
    unused.write_bytes(b"pass\n")
    with pytest.raises(ValueError, match="unused"):
        open_host()
    manifest["host_paths"] = {"host/unused.py": "../outside.py"}
    (tmp_path / "outside.py").write_bytes(b"raise AssertionError()\n")
    with pytest.raises(ValueError, match="unused"):
        open_host()


def test_verified_host_reuses_code_across_publications(tmp_path, monkeypatch):
    import importlib.util
    import os
    from taichi_forge_runtime.aot._package import _payload_digest
    from taichi_forge_runtime.aot._unified_library import HostProjection, _HostSourceLoader, verified_host

    prefix = tmp_path / "external"
    monkeypatch.setattr(sys, "pycache_prefix", str(prefix))
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    compiled = []
    build = _HostSourceLoader.source_to_code

    def observe(loader, data, path, *args, **kwargs):
        compiled.append(Path(path))
        return build(loader, data, path, *args, **kwargs)

    monkeypatch.setattr(_HostSourceLoader, "source_to_code", observe)

    def publish(name, value, stamp):
        directory = (tmp_path / name).resolve()
        host = directory / "host"
        host.mkdir(parents=True, exist_ok=True)
        path = host / "__init__.py"
        path.write_text(f"items = [{value}]\ndef read(): return __name__, items\n", encoding="utf-8")
        os.utime(path, (stamp, stamp))
        manifest = {"files": {"host/__init__.py": _payload_digest(path)}}
        saved = verified_host(directory, manifest, _payload_digest)
        return HostProjection(name, directory, manifest, sources=saved), path

    def load(projection):
        spec = projection.find_spec(projection.namespace)
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        assert result.read.__code__.co_filename == result.__file__ == spec.origin
        return result

    first, source = publish("first", 11, 100)
    a = load(first)
    old, = prefix.rglob("*.pyc")
    a.items.append(3)
    other, moved = publish("other", 11, 200)
    b = load(other)
    assert compiled == [source]
    assert b.read() == ("other", [11])
    assert b.__file__ == str(moved)
    assert a.read() == ("first", [11, 3])

    updated, _ = publish("other", 22, 200)
    assert load(updated).read() == ("other", [22])
    assert load(other).read() == ("other", [11])
    assert compiled == [source, moved]
    files = list(prefix.rglob("*.pyc"))
    assert len(files) == 2

    # Neither a misplaced record nor a truncated header is a valid hit.
    new, = (p for p in files if p != old)
    new.write_bytes(old.read_bytes())
    assert load(updated).read() == ("other", [22])
    old.write_bytes(b"")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    assert load(first).read() == ("first", [11])
    assert compiled == [source, moved, moved, source]
    assert old.read_bytes() == b""
    assert not list(first.directory.rglob("*.pyc"))
    assert not list(other.directory.rglob("*.pyc"))
