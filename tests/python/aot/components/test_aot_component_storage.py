"""Shared artifact records preserve full contracts and instance admission."""
from copy import deepcopy
from contextlib import ExitStack, closing
import json
from pathlib import Path
import random
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.aot import Component, RootOption, StaticValue
from taichi_forge.aot._component import Record
from taichi_forge_runtime.aot import Runtime, inspect_component, ExecutionPlan
from taichi_forge_runtime.aot._component_info import _document_reader
from taichi_forge_runtime.aot._component_storage import (
    decode_contract_document, encode_contract_documents, decode_plan_document, encode_plan_documents,
    decode_entry_document, encode_entry_documents,
)
from tests import test_utils
from tests.python.aot.components.test_aot_component_configuration import _NestedConfiguration
from tests.python.aot.components.test_aot_component_dense import _environment


def test_device_entry_templates_validate_source_and_slot_without_sharing_mutations():
    rng = random.Random(411)
    layout = rng.randbytes(420).hex()
    entries = {}
    for i in range(40):
        name = "definition_" + rng.randbytes(32).hex()
        entries[name] = dict(version=1, entry=name, target="vulkan", semantic_key=rng.randbytes(32).hex(),
                             contract=dict(entry=["owner", "step_" + str(i), rng.randbytes(32).hex()],
                                           groups={"x": layout}, captures=[["x", ["array"]]]))
    distinct = deepcopy(next(iter(entries.values())))
    distinct["entry"] = "other"
    distinct["contract"]["resource_conditions"] = ["has_x"]
    entries["other"] = distinct

    imports = {}
    docs = encode_entry_documents(entries, imports=imports, device=True)
    member, = set(docs) - entries.keys()
    assert not imports["other"] and json.loads(docs["other"]) == distinct
    cache, reads = {}, []

    def read(name):
        reads.append(name)
        return docs[name]

    for name, expected in entries.items():
        if name != "other":
            assert imports[name] == {member}
        decoded = decode_entry_document(json.loads(docs[name]), read, row_cache=cache, symbol=name)
        assert decoded == expected
        decoded["contract"]["captures"][0][1].clear()
    assert reads == [member]
    name = next(iter(entries))
    doc = json.loads(docs[name])
    with pytest.raises(ValueError, match="catalog slot"):
        decode_entry_document(doc, read, symbol="other")
    with pytest.raises(ValueError, match="catalog slot"):
        decode_entry_document(dict(doc, source=[]), read, symbol=name)
    with pytest.raises(ValueError, match="Changed device entry template"):
        decode_entry_document(doc, lambda _: b"{}", symbol=name)
    with pytest.raises(KeyError):
        decode_entry_document(doc, {}.__getitem__, symbol=name)
    assert encode_entry_documents(entries, imports={}).keys() == entries.keys()
    pair = dict(list(entries.items())[:2])
    assert encode_entry_documents(pair, imports={}, device=True).keys() == pair.keys()


def _documents():
    # A long compiler record separates repeated occurrences beyond deflate's
    # window. Keep the same strings at every occurrence, with nested metadata
    # that must be restored byte-exactly and independently mutable.
    rng = random.Random(123)
    record = {"tasks": [{"capture": rng.randbytes(25000).hex()}], "effects": {"write": ["x"]}}
    contract = {"entries": [deepcopy(record), deepcopy(record)], "name": "first"}
    original = {"components/first.json": contract,
                "components/second.json": {**deepcopy(contract), "name": "second"}}
    return original, encode_contract_documents(original)


def test_shared_records_are_exact_and_do_not_alias():
    original, encoded = _documents()
    assert len(encoded) == 3  # Two public roots reference one complete record.
    for name, expected in original.items():
        restored = decode_contract_document(json.loads(encoded[name]), encoded.__getitem__)
        assert restored == expected
        restored["entries"][0]["effects"]["write"].append("changed")
        assert restored["entries"][1]["effects"] == {"write": ["x"]}
        assert decode_contract_document(json.loads(encoded[name]), encoded.__getitem__) == expected
    # Header/file overhead exceeds sharing savings for tiny contracts.
    tiny = {"components/a.json": {"entries": [{"x": 1}] * 2}}
    assert json.loads(encode_contract_documents(tiny)["components/a.json"]) == tiny["components/a.json"]


def test_entry_blocks_restore_exact_bytes_and_check_ranges(tmp_path):
    from taichi_forge_runtime.aot._entry_blocks import (
        BLOCK_LIMIT, INDEX_PREFIX, indexed_entry_names, pack_entry_blocks, read_entry,
    )
    from taichi_forge.tools._component_archive import share_component_contracts

    common = random.Random(783).randbytes(4096).hex()
    documents = {f"component_entries/{i}.json": json.dumps({"entry": str(i), "text": common}).encode()
                 for i in range(75)}
    documents["component_entries/large.json"] = json.dumps({"text": "x" * BLOCK_LIMIT}).encode()
    packed = dict(pack_entry_blocks(documents, documents.__getitem__, level=1))
    assert packed["component_entries/large.json"] == documents["component_entries/large.json"]
    path = tmp_path / "packed.tcm"
    with ZipFile(path, "w") as archive:
        for name, payload in packed.items():
            archive.writestr(name, payload)
    with ZipFile(path) as archive:
        assert set(indexed_entry_names(archive)) == documents.keys() - packed.keys()
        archive.extractall(tmp_path / "directory")
    for source in (path, tmp_path / "directory"):
        with _document_reader(source) as read:
            assert all(read(name) == data for name, data in documents.items())
    rewritten = tmp_path / "rewritten.tcm"
    assert share_component_contracts(path, rewritten)["entries"] == len(documents)
    with _document_reader(rewritten) as read:
        assert all(json.loads(read(name)) == json.loads(data) for name, data in documents.items())
    # A lookup reads only its own bucket and payload block.
    reads = []

    def read(name):
        reads.append(name)
        return packed[name]

    first = next(iter(documents))
    assert read_entry(first, read, packed.__contains__) == documents[first]
    index, block = reads
    assert index.startswith(INDEX_PREFIX) and len(packed[block]) <= BLOCK_LIMIT
    records = json.loads(packed[index])
    for bad in ([True, 0, 1], [0, -1, 1], [0, 0, BLOCK_LIMIT + 1], [0, len(packed[block]), 1]):
        records[first] = bad
        with pytest.raises(ValueError, match="Invalid packed component entry"):
            read_entry(first, {**packed, index: json.dumps(records).encode()}.__getitem__, packed.__contains__)
    ambiguous = {**packed, first: documents[first]}
    with pytest.raises(ValueError, match="Duplicate logical component entry"):
        read_entry(first, ambiguous.__getitem__, ambiguous.__contains__)


def test_package_contract_snapshots_share_only_immutable_layouts(monkeypatch):
    from taichi_forge.aot._component import _ComponentCode
    from taichi_forge_runtime.aot import _component_storage as storage

    recipe = json.dumps({"layout": "x" * 4096})
    original = dict(groups={"a": recipe}, members={"field": ("a", [0])}, model_shared_arrays={3: ("f32",)})
    left = _ComponentCode._package_contract(original)
    right = _ComponentCode._package_contract(original)
    assert left == right == json.loads(json.dumps(original))
    assert left["groups"]["a"] is right["groups"]["a"] is recipe
    original["members"]["field"][1][0] = 1
    left["members"]["field"][1][0] = 2
    left["groups"]["alias"] = recipe
    assert right["members"]["field"] == ["a", [0]] and "alias" not in right["groups"]
    code = _ComponentCode.__new__(_ComponentCode)
    code._contract = right
    code.contract["groups"].clear()
    assert code.contract == right and right["groups"]["a"] == recipe

    encoded = []
    serialize = storage._json_bytes

    def count(value):
        if isinstance(value, str):
            encoded.append(value)
        return serialize(value)

    monkeypatch.setattr(storage, "_json_bytes", count)
    entries = {"first": dict(contract=left), "second": dict(contract=right)}
    imports = {}
    documents = encode_entry_documents(entries, imports=imports)
    assert encoded == [recipe]
    assert imports["first"] == imports["second"]
    for name, expected in entries.items():
        assert decode_entry_document(json.loads(documents[name]), documents.__getitem__) == expected


def test_input_path_storage_preserves_order_multiplicity_and_private_inspection():
    from hashlib import sha256
    from taichi_forge_runtime.aot import _component_storage as storage

    parent = [["dim", "parent" * 20], True]
    child = [["dim", "child" * 20], False]
    tests = [[["dim", f"flag_{i}"], True] for i in range(16)]
    paths = [[parent, child, tests[i], parent] for i in range(16)]
    reads = {f"field_{i}": paths for i in range(40)}
    reads.update(empty=[], always=[[]], reversed=[[child, parent]], numeric=[[parent, [child[0], 0]]])
    nested = [["const", {"terms": [1, True, None]}], False]
    reads["nested"] = [[nested, nested]]
    entry = dict(version=1, entry="a", contract=dict(input_requirements=reads))
    name = "component_entries/a.json"
    data = encode_entry_documents({name: entry, "component_entries/b.json": dict(entry, entry="b")})
    doc = json.loads(data[name])
    path, digest = doc["references"][0]
    assert path == ["contract", "input_requirements"]
    assert json.loads(data["component_entries/b.json"])["references"] == doc["references"]
    payload = data[storage._record_file(digest)]
    assert len(payload) < len(storage._json_bytes(reads)) // 4
    assert storage._zip_cost("", payload, 6) < storage._zip_cost("", storage._json_bytes(reads), 6)
    record = json.loads(payload)
    assert record[0] == "input_paths_v1"
    result = decode_entry_document(doc, data.__getitem__)
    assert storage._json_bytes(result) == storage._json_bytes(entry)
    observed = result["contract"]["input_requirements"]
    observed["nested"][0][0][0][1]["terms"].clear()
    assert observed["nested"][0][1][0][1]["terms"] == [1, True, None]
    observed["field_0"][0][0][0].clear()
    assert observed["field_0"][0][-1] == observed["field_1"][0][0] == parent
    assert decode_entry_document(doc, data.__getitem__) == entry

    def reject(changed):
        damaged = storage._json_bytes(changed)
        tampered = deepcopy(doc)
        tampered["references"][0][1] = sha256(damaged).hexdigest()
        with pytest.raises(ValueError, match="input path|digest mismatch"):
            decode_entry_document(tampered, lambda _: damaged)

    for index in (-1, False, len(record[2])):
        bad = deepcopy(record)
        bad[1]["field_0"] = index
        reject(bad)
    bad = deepcopy(record)
    bad[-1].append(parent)
    reject(bad)
    bad = deepcopy(record)
    bad[-1][0][1] = False
    reject(bad)


def test_portable_sealing_reuses_row_storage_without_aliasing_binding_maps():
    from taichi_forge.aot._package import _project_reads
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    compilation = PackageCompilation(portable=True)
    a, b = [["dim", "a"], True], [["dim", "b"], False]
    first = dict(captures=[["x", ["value", "i32", []]]], access_paths={"x": ["child", "field"]},
                 input_requirements={"x": [[a, b], [a]], "y": [[a, b]]})
    other = deepcopy(first)
    before = json.dumps(first)
    compilation.retain_contract(first)
    compilation.retain_contract(other)
    assert first["captures"] is not other["captures"]
    assert first["captures"][0] is other["captures"][0]
    assert first["access_paths"] is not other["access_paths"]
    assert first["access_paths"]["x"] is other["access_paths"]["x"]
    reads = first["input_requirements"]
    assert reads["x"][0] is reads["y"][0]
    memo = {}
    left, dependencies = _project_reads(reads, memo)
    right, _ = _project_reads(other["input_requirements"], memo)
    assert len(memo) == 2 and left["x"] is right["x"]
    assert dependencies == {"a", "b"} and _project_reads({"x": reads["x"]}, memo)[1] == {"a"}
    other["access_paths"].clear()
    compilation.release_candidates()
    assert not compilation._contract_rows and not compilation._input_paths
    assert json.dumps(first) == before


def test_sealed_package_paths_share_storage_before_projection():
    from taichi_forge.aot._component import _ComponentCode
    from taichi_forge.aot._package import _input_requirement_paths, _same_entry_contract
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    compilation = PackageCompilation(portable=True)
    outer = [["dim", "enabled"], True]
    member = [["dim", "member"], False]
    paths = [[outer, member], [outer, member, outer]]
    original = {"input_requirements": {"x": paths, "y": paths, "z": [[member, outer]], "always": [[]]}}
    left, right = deepcopy(original), deepcopy(original)
    compilation.retain_input_paths(left)
    compilation.retain_input_paths(right)
    reads = left["input_requirements"]
    assert reads is not right["input_requirements"]
    assert reads["x"] is reads["y"] is right["input_requirements"]["x"]
    assert reads["x"] != reads["z"]
    assert _same_entry_contract(reads["always"], [[]])
    assert _input_requirement_paths(reads["x"]) == _input_requirement_paths(paths)
    assert json.dumps(left) == json.dumps(right) == json.dumps(original)
    with pytest.raises(TypeError):
        reads["x"][0][0][1] = False
    code = _ComponentCode.__new__(_ComponentCode)
    code._contract = left
    code.contract["input_requirements"]["x"].clear()
    assert code.contract == original
    numeric = json.loads(json.dumps(original).replace("false", "0"))
    compilation.retain_input_paths(numeric)
    assert numeric["input_requirements"]["x"] is not reads["x"]
    assert json.dumps(numeric) == json.dumps(original).replace("false", "0")


def test_shared_entry_groups_preserve_binding_names_and_exact_schema_strings(tmp_path):
    rng = random.Random(52)
    # Schema JSON is itself a string in entry contracts. Preserve its exact
    # spelling instead of interpreting or normalizing this inner ABI document.
    group = json.dumps({"nodes": [{"name": rng.randbytes(400).hex()} for _ in range(100)]}, indent=2)
    first = dict(version=1, entry="first", target="cpu", semantic_key="first",
                 contract=dict(groups={"first.binding": group}, members={"x": ["first.binding", [0]]}))
    second = deepcopy(first)
    second.update(entry="second", semantic_key="second")
    second["contract"].update(groups={"other.binding": group}, members={"x": ["other.binding", [0]]})
    originals = {"component_entries/first.json": first, "component_entries/second.json": second}
    encoded = encode_entry_documents(originals)
    assert len(encoded) == 3
    doc = json.loads(encoded["component_entries/first.json"])
    assert doc["storage_format"] == "component_entry_records_v2"
    assert doc["references"][0][0] == ["contract", "groups", "first.binding"]
    for name, expected in originals.items():
        restored = decode_entry_document(json.loads(encoded[name]), encoded.__getitem__)
        assert restored == expected
        restored["contract"]["groups"].clear()
        assert decode_entry_document(json.loads(encoded[name]), encoded.__getitem__) == expected
    for path in (["target"], ["contract", "members", "x"], ["contract", "groups", 0]):
        bad = deepcopy(doc)
        bad["references"][0][0] = path
        with pytest.raises(ValueError, match="record path"):
            decode_entry_document(bad, encoded.__getitem__)
    with pytest.raises(ValueError, match="record digest"):
        decode_entry_document(doc, lambda _: b'"corrupt"')
    bad = deepcopy(doc)
    bad["entry_contract"]["semantic_key"] = "changed"
    with pytest.raises(ValueError, match="entry_contract digest"):
        decode_entry_document(bad, encoded.__getitem__)
    tiny = {"component_entries/tiny.json": {"contract": {"groups": {"a": "{}", "b": "{}"}}}}
    assert json.loads(encode_entry_documents(tiny)["component_entries/tiny.json"]) == tiny["component_entries/tiny.json"]

    # Exercise the existing frozen-archive tool, including a second conversion:
    # it must retain records still referenced by entry documents.
    from taichi_forge.tools._component_archive import share_component_contracts

    original, shared, repeated = (tmp_path / name for name in ("original.tcm", "shared.tcm", "repeated.tcm"))
    with ZipFile(original, "w") as archive:
        for name, value in originals.items():
            archive.writestr(name, json.dumps(value))
        archive.writestr("code.bc", b"unchanged compiled bytes")
    assert share_component_contracts(original, shared)["entries"] == 2
    share_component_contracts(shared, repeated)
    for path in (shared, repeated):
        with ZipFile(path) as archive:
            for name, expected in originals.items():
                assert decode_entry_document(json.loads(archive.read(name)), archive.read) == expected
            assert archive.read("code.bc") == b"unchanged compiled bytes"


def test_entry_rows_share_only_exact_facts_and_keep_slot_order():
    originals = {}
    for i in range(8):
        fields = [f"state_{j}" for j in range(90)]
        captures = [[name, ["dense_field", ["value", "i32", []], [], "group"]] for name in fields]
        captures.append(deepcopy(captures[0]))
        if i % 2:
            captures.reverse()
        captures[i][1][-1] = "other"
        originals[str(i)] = dict(entry=str(i), contract=dict(
            captures=captures, access_paths={name: ["body", j] for j, name in enumerate(fields)},
            members={name: ["group", [[j, 0]]] for j, name in enumerate(fields)},
            resource_conditions=[[fields[0], [["enabled", bool(i % 2)]]]],
            dense_access=[[fields[0], "read" if i % 2 else "write"]]))
    imports = {}
    docs = encode_entry_documents(originals, imports=imports)
    (page,) = imports["0"]
    assert all(keys == {page} for keys in imports.values())
    cache = {}
    for name, expected in originals.items():
        doc = json.loads(docs[name])
        assert doc["storage_format"] == "component_entry_records_v4"
        actual = decode_entry_document(doc, docs.__getitem__, row_cache=cache)
        assert actual == expected
        actual["contract"]["captures"][0][1].clear()
        actual["contract"]["members"].clear()
        assert decode_entry_document(doc, docs.__getitem__, row_cache=cache) == expected
    assert len(cache) == 1
    for bad in (True, -1, 100000, "0"):
        invalid = json.loads(docs["0"])
        invalid["entry_contract"]["contract"]["captures"][0] = bad
        with pytest.raises(ValueError, match="row index"):
            decode_entry_document(invalid, docs.__getitem__)
    invalid = json.loads(docs["0"])
    invalid["entry_contract"]["contract"]["captures"].reverse()
    with pytest.raises(ValueError, match="digest mismatch"):
        decode_entry_document(invalid, docs.__getitem__)
    with pytest.raises(ValueError, match="dictionary payload"):
        decode_entry_document(doc, lambda name: b"[]", row_cache=cache)
    with pytest.raises(KeyError):
        decode_entry_document(doc, {}.__getitem__, row_cache=cache)


def test_source_lists_share_exact_rows_and_relink_whole_sections():
    from taichi_forge_runtime.aot._component_storage import reuse_entry_rows

    sources = [[f"name{i}", ["module", f"fn{i}", "d" * 64]] for i in range(50)]
    captures = [[f"slot{i}", ["field", "i32", "owner" * 10]] for i in range(60)]
    entries = {
        name: dict(entry=name, contract=dict(captures=captures, methods=sources + [sources[i]],
                                            functions=list(reversed(sources)) + [sources[i]]))
        for i, name in enumerate("abcd")
    }
    imports = {}
    docs = encode_entry_documents(entries, imports=imports)
    page, = imports["a"]
    assert all(v == {page} for v in imports.values())
    assert set(docs) == set(entries) | {page}
    for i, (name, entry) in enumerate(entries.items()):
        doc = json.loads(docs[name])
        result = decode_entry_document(doc, docs.__getitem__)
        assert result == entry
        result["contract"]["methods"][-1][1].clear()
        assert result["contract"]["methods"][i] == sources[i]
        assert result["contract"]["functions"] == entry["contract"]["functions"]

    current = encode_entry_documents({"a": entries["a"]}, imports={})
    raw = current["a"]
    assert len(json.loads(raw)["references"]) == 2
    live = imports["b"]
    assert reuse_entry_rows(raw, docs["a"], docs.__getitem__, live, {}, current.__getitem__) == docs["a"]
    assert reuse_entry_rows(raw, docs["a"], docs.__getitem__, live, {}, lambda _: b"[]") == raw
    changed = deepcopy(entries["a"])
    changed["contract"]["functions"][0][1][0] = "different_module"
    rebuilt = encode_entry_documents({"a": changed}, imports={})
    updated = rebuilt["a"]
    assert reuse_entry_rows(updated, docs["a"], docs.__getitem__, live, {}, rebuilt.__getitem__) == updated


def test_binding_only_page_preserves_inline_source_values():
    from hashlib import sha256
    from taichi_forge_runtime.aot import _component_storage as storage

    common = [["slot", [str(i) * 80]] for i in range(60)]
    entries = {name: dict(entry=name, contract=dict(captures=common)) for name in "abc"}
    docs = encode_entry_documents(entries, imports={})
    doc = json.loads(docs["a"])
    doc["storage_format"] = "component_entry_records_v3"
    methods = [["reset", ["module", "reset", "d" * 64]]]
    doc["entry_contract"]["contract"]["methods"] = entries["a"]["contract"]["methods"] = methods
    doc["sha256"] = sha256(storage._json_bytes(entries["a"])).hexdigest()
    assert decode_entry_document(doc, docs.__getitem__) == entries["a"]


def test_incremental_dictionary_requires_live_exact_rows():
    from taichi_forge_runtime.aot._component_storage import reuse_entry_rows

    common = [["field", [str(i) * 60, 1, True]] for i in range(100)]
    entries = {name: dict(entry=name, contract=dict(captures=common, dense_access=[["field", "read"]]))
               for name in ("a", "b", "c")}
    imports = {}
    docs = encode_entry_documents(entries, imports=imports)
    live = imports["b"]
    assert len(live) == 1
    fresh = dict(entries["a"], entry="new", semantic_key="changed")

    def project(entry, pages):
        raw = encode_entry_documents({"new": entry}, imports={})["new"]
        packed = reuse_entry_rows(raw, docs["a"], docs.__getitem__, pages, {}, docs.__getitem__)
        assert decode_entry_document(json.loads(packed), docs.__getitem__) == entry
        return packed != raw

    assert project(fresh, live)
    assert not project(fresh, set())
    for field, value in (("captures", list(reversed(common))), ("dense_access", [["field", "write"]]),
                         ("resource_conditions", [["field", [["enabled", True]]]])):
        assert not project(dict(fresh, contract={**fresh["contract"], field: value}), live)
    typed = deepcopy(fresh)
    typed["contract"]["captures"][0][1][1] = True
    assert not project(typed, live)


def test_wide_entries_share_bounded_rows_without_growing_small_lookups():
    from hashlib import sha256
    from taichi_forge_runtime.aot import _component_storage as storage

    # Interleave the same capture names at four sizes. An entry larger
    # than the last budget must still be independently representable.
    rng = random.Random(816)
    facts = [rng.randbytes(n * 512).hex() for n in (6, 210, 470, 620, 800)]
    entries = {}
    for replica in range(4):
        for lane, fact in enumerate(facts):
            name = f"{replica}-{lane}"
            row = ["position", [fact, [True, 1, 1.0]]]
            entries[name] = dict(entry=name, contract=dict(
                captures=[row, row, ["index", replica]], dense_access=[["x", "read"]]))
    imports = {}
    docs = encode_entry_documents(entries, imports=imports)
    assert encode_entry_documents(dict(reversed(entries.items())), imports={}) == docs
    cache = {}
    for lane, limit in enumerate((192, 384, 576, 768)):
        page, = imports[f"0-{lane}"]
        assert len(docs[page]) <= 1024 * limit + 1
        assert all(imports[f"{i}-{lane}"] == {page} for i in range(4))
        name = f"2-{lane}"
        reads = []

        def read(key):
            reads.append(key)
            return docs[key]

        actual = decode_entry_document(json.loads(docs[name]), read, row_cache=cache)
        assert reads == [page]
        assert storage._json_bytes(actual) == storage._json_bytes(entries[name])
        actual["contract"]["captures"][0][1].clear()
        assert actual["contract"]["captures"][1][1][0] == facts[lane]
        assert decode_entry_document(json.loads(docs[name]), read, row_cache=cache) == entries[name]
    assert not imports["0-4"]
    assert json.loads(docs["0-4"]) == entries["0-4"]
    assert len(cache) == 4
    doc = json.loads(docs["0-2"])
    oversized = b" " * (storage._PAGE_LIMITS[-1] + 2)
    doc["references"][0][1] = sha256(oversized).hexdigest()
    with pytest.raises(ValueError, match="dictionary payload"):
        decode_entry_document(doc, lambda key: oversized)


def test_shared_entry_preparation_sections_preserve_types_guards_and_independence():
    from hashlib import sha256

    rng = random.Random(61)
    contract = dict(
        groups={"state": json.dumps({"layout": rng.randbytes(20000).hex()})},
        dimensions={"n": ["dimension", "i32", 1, None, rng.randbytes(20000).hex()]},
        input_requirements={"optional": {"when": ["enabled", True], "source": rng.randbytes(20000).hex()}},
        functions=[{"name": "helper", "definition": rng.randbytes(20000).hex()}],
        methods=[{"name": "prepare", "definition": rng.randbytes(20000).hex()}],
    )
    originals = {"component_entries/" + name + ".json": dict(entry=name, contract=deepcopy(contract))
                 for name in ("first", "second")}
    encoded = encode_entry_documents(originals)
    doc = json.loads(encoded["component_entries/first.json"])
    assert doc["storage_format"] == "component_entry_records_v2"
    assert {tuple(path) for path, _ in doc["references"]} == {
        ("contract", "groups", "state"), ("contract", "dimensions"), ("contract", "input_requirements"),
        ("contract", "functions"), ("contract", "methods"),
    }
    for name, expected in originals.items():
        restored = decode_entry_document(json.loads(encoded[name]), encoded.__getitem__)
        assert restored == expected
        restored["contract"]["input_requirements"]["optional"]["when"].clear()
        restored["contract"]["methods"].clear()
        assert decode_entry_document(json.loads(encoded[name]), encoded.__getitem__) == expected

    # Valid content hashes cannot make the wrong type or an identity field a
    # legal shared record. Check every allowed record position.
    for index, (path, _) in enumerate(doc["references"]):
        wrong = b'{}' if path[-1] in ("functions", "methods", "state") else b'[]'
        digest = sha256(wrong).hexdigest()
        bad = deepcopy(doc)
        bad["references"][index][1] = digest
        with pytest.raises(ValueError, match="record type for path"):
            decode_entry_document(bad, {**encoded, "component_contracts/" + digest + ".json": wrong}.__getitem__)
    bad = deepcopy(doc)
    bad["references"][0][0] = ["entry"]
    with pytest.raises(ValueError, match="record path"):
        decode_entry_document(bad, encoded.__getitem__)
    with pytest.raises(KeyError):
        decode_entry_document(doc, {}.__getitem__)
    with pytest.raises(ValueError, match="record digest"):
        decode_entry_document(doc, lambda _: b'{}')


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_shared_entry_groups_load_and_run_original_field_code(tmp_path, monkeypatch):
    from taichi_forge.aot._component import DenseField, Dimension
    from taichi_forge_runtime.aot import _component_storage as storage

    # Exercise the new reader on real compiler output independently of the
    # size heuristic: this small fixture may prefer the group-only encoding.
    monkeypatch.setattr(storage, "encode_entry_documents", lambda entries: storage._encode_documents(
        entries, storage._entry_records, storage._ENTRY_SECTIONS_FORMAT, "entry_contract", "component_contracts",
        record_type=(str, dict, list)))

    @ti.data_oriented
    class Model:
        def __init__(self, n):
            self.n = n
            # A wide, real SNode layout makes sharing worthwhile after deflate.
            self.x = ti.Matrix.field(12, 12, ti.f32, shape=n)

        @ti.func
        def increment(self, index):
            return index + 1

        @ti.func
        def twice(self, index):
            return index * 2

        @ti.kernel
        def step(self):
            for i in range(self.n):
                self.x[i][0, 0] += self.increment(i)
                self.x[i][11, 11] = self.twice(i)

    env = Component(n=Dimension(), x=DenseField(ti.types.matrix(12, 12, ti.f32), ("n",), "state"))
    producer = Model(7)
    code = env.compile(producer.step)
    module = ti.aot.Module()
    for index in range(12):
        code.export(module, "entry" + str(index))
    artifact = tmp_path / "entries.tcm"
    module.archive(str(artifact), shared_component_contracts=True)
    with ZipFile(artifact) as archive:
        assert json.loads(archive.read("component_entries/entry0.json"))["storage_format"] == "component_entry_records_v2"
        archive.extractall(tmp_path / "directory")
    with Runtime(ti.cfg.arch.name) as runtime, ExitStack() as stack:
        loaded = stack.enter_context(runtime.load_module(artifact))
        directory = stack.enter_context(runtime.load_module(tmp_path / "directory"))
        metadata = loaded.component_entry_contract("entry0")
        assert directory.component_entry_contract("entry0") == metadata
        assert metadata["contract"] == code.contract
        instances = []
        for n in (3, 11):
            contract = loaded.component_entry_contract("entry0")["contract"]
            group = stack.enter_context(runtime.dense_snode_group(contract["groups"]["state"], {"n": n}))
            view = stack.enter_context(closing(group.member(contract["members"]["x"][1], "f32", element_shape=(12, 12))))
            view.write(np.zeros((n, 12, 12), np.float32).tobytes())
            arguments = []
            for name, declaration in contract["captures"]:
                arguments.append(n if declaration[0] == "dimension" else view)
            reference = Model(n)
            instances.append((arguments, view, reference))
        for index in (0, 1, 0):
            arguments, view, reference = instances[index]
            loaded.kernel("entry0")(*arguments)
            reference.step()
            np.testing.assert_array_equal(view.to_numpy(), reference.x.to_numpy())


def test_local_specializations_share_layout_contracts_without_sharing_state():
    rng = random.Random(71)
    # Two local algorithm choices keep distinct code/guards but exactly the
    # same large resource layout, as normal temporal-filter variants do.
    resources = {f"r{index}": dict(dtype="f32", shape=["n"],
                                  provenance=rng.randbytes(400).hex()) for index in range(100)}
    first = dict(name="linear", target="cpu", semantic_key="first",
                 configuration={"filter": "linear"}, resources=resources,
                 groups={"state": dict(members=list(resources))},
                 compilation={"input_sources": {"resources": {
                     name: {"member": {"kind": "attribute", "path": [value["provenance"]]}}
                     for name, value in resources.items()}}},
                 entries=[{"code": "resolve_linear"}])
    second = deepcopy(first)
    second.update(name="cubic", semantic_key="second", configuration={"filter": "cubic"},
                  entries=[{"code": "resolve_cubic"}])
    originals = {"components/linear.json": first, "components/cubic.json": second}
    encoded = encode_contract_documents(originals)
    document = json.loads(encoded["components/linear.json"])
    assert document["storage_format"] == "component_contract_records_v2"
    assert ["resources"] in [path for path, _ in document["references"]]
    assert ["compilation", "input_sources"] in [path for path, _ in document["references"]]
    assert document["contract"]["configuration"] == {"filter": "linear"}
    restored = {name: decode_contract_document(json.loads(encoded[name]), encoded.__getitem__)
                for name in originals}
    assert restored == originals
    restored["components/linear.json"]["resources"]["r0"]["shape"][0] = "mutated"
    assert restored["components/cubic.json"] == second
    assert decode_contract_document(document, encoded.__getitem__) == first
    for path in (["target"], ["semantic_key"], ["configuration"], ["resources", "r0"]):
        bad = deepcopy(document)
        bad["references"][0][0] = path
        with pytest.raises(ValueError, match="record path"):
            decode_contract_document(bad, encoded.__getitem__)
    # An old-format reader must not silently interpret new layout references.
    bad = deepcopy(document)
    bad["storage_format"] = "component_contract_records_v1"
    with pytest.raises(ValueError, match="record path"):
        decode_contract_document(bad, encoded.__getitem__)
    bad = deepcopy(document)
    bad["contract"]["configuration"]["filter"] = "cubic"
    with pytest.raises(ValueError, match="contract digest"):
        decode_contract_document(bad, encoded.__getitem__)
    # Existing v1 records remain supported without upgrading unrelated output.
    legacy_originals, legacy = _documents()
    assert json.loads(legacy["components/first.json"])["storage_format"] == "component_contract_records_v1"
    assert decode_contract_document(json.loads(legacy["components/first.json"]), legacy.__getitem__) == legacy_originals["components/first.json"]


@pytest.mark.parametrize("mutation, message", [
    (lambda doc: doc.update(storage_format="future"), "Unsupported.*storage"),
    (lambda doc: doc["references"][0].__setitem__(1, "../../outside"), "record reference"),
    (lambda doc: doc["references"][0].__setitem__(0, ["entries", -1]), "record path"),
    (lambda doc: doc["references"][0].__setitem__(0, ["entries", True]), "record reference"),
    (lambda doc: doc["references"].append(doc["references"][0]), "exactly once"),
    (lambda doc: doc["contract"].update(name="tampered"), "contract digest"),
    (lambda doc: doc["references"].pop(), "contract digest"),
])
def test_invalid_shared_contracts_rejected(mutation, message):
    _, encoded = _documents()
    doc = json.loads(encoded["components/first.json"])
    mutation(doc)
    with pytest.raises(ValueError, match=message):
        decode_contract_document(doc, encoded.__getitem__)


def test_record_integrity_and_archive_membership(tmp_path):
    _, encoded = _documents()
    doc = json.loads(encoded["components/first.json"])
    record = next(name for name in encoded if name.startswith("component_contracts/"))
    with pytest.raises(ValueError, match="record digest"):
        decode_contract_document(doc, lambda name: b"{}")
    # Both missing and duplicate fragments fail before component admission.
    for copies in (0, 2):
        archive_path = tmp_path / (str(copies) + ".tcm")
        with ZipFile(archive_path, "w") as archive:
            archive.writestr("components/first.json", encoded["components/first.json"])
            if copies:
                archive.writestr(record, encoded[record])
                with pytest.warns(UserWarning, match="Duplicate name"):
                    archive.writestr(record, encoded[record])
        with _document_reader(archive_path) as read, pytest.raises(ValueError, match="exactly once"):
            decode_contract_document(doc, read)


def test_shared_plan_calls_preserve_order_initialization_and_validation():
    rng = random.Random(23)
    # Long legal binding names represent wide captured ABIs whose call records
    # repeat across roots and beyond deflate's dictionary window.
    call = dict(kind="kernel", entry="compute", arguments=[rng.randbytes(256).hex() for _ in range(100)])
    plan = dict(version=2, operations=[deepcopy(call)] * 3, initialization=[deepcopy(call)])
    plans = {"executions/first.json": plan, "executions/second.json": deepcopy(plan)}
    encoded = encode_plan_documents(plans)
    assert len([n for n in encoded if n.startswith("execution_records/")]) == 1
    for name, expected in plans.items():
        document = json.loads(encoded[name])
        restored = decode_plan_document(document, encoded.__getitem__)
        assert restored == expected
        assert json.loads(ExecutionPlan.from_json(json.dumps(restored)).to_json()) == json.loads(
            ExecutionPlan.from_json(json.dumps(expected)).to_json())
        restored["operations"][0]["arguments"].append("changed")
        assert restored["initialization"][0] == call
        assert restored["operations"][1] == call
        for bad_path in (["version"], ["operations", -1], ["operations", True]):
            bad = deepcopy(document)
            bad["references"][0][0] = bad_path
            with pytest.raises(ValueError, match="record (path|reference)"):
                decode_plan_document(bad, encoded.__getitem__)
        bad = deepcopy(document)
        bad["plan"]["version"] = 1000
        with pytest.raises(ValueError, match="plan digest"):
            decode_plan_document(bad, encoded.__getitem__)
    invalid = {"executions/invalid.json": {**deepcopy(plan), "version": 1000}}
    stored = encode_plan_documents(invalid)
    restored = decode_plan_document(json.loads(stored["executions/invalid.json"]), stored.__getitem__)
    with pytest.raises(ValueError, match="Unsupported execution plan version"):
        ExecutionPlan.from_json(json.dumps(restored))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_shared_contract_export_and_loaded_instances(tmp_path):
    env = Component(**_environment().declarations,
                    options=Record(scale=StaticValue(choices=(False, True)),
                                   capacity_stage=StaticValue(choices=(False, True))),
                    repeat=RootOption(choices=(1, 128)))
    model = _NestedConfiguration(7)
    root = env.compile_graph(model.record, repeat=128)
    module = ti.aot.Module()
    # Multiple public roots share a numerical implementation without sharing
    # component contracts or instance state.
    for index in range(4):
        root.export(module, "step" + str(index))
    legacy, shared = tmp_path / "legacy.tcm", tmp_path / "shared.tcm"
    module.archive(str(legacy))
    module.archive(str(shared), shared_component_contracts=True, shared_execution_plans=True)
    from taichi_forge.tools._component_archive import share_component_contracts

    rewritten = tmp_path / "rewritten.tcm"
    report = share_component_contracts(legacy, rewritten, shared_execution_plans=True)
    assert report["changed"] and report["after_bytes"] < report["before_bytes"]
    assert report["noncontract_compressed_byte_delta"] == 0
    with pytest.raises(ValueError, match="new destination"):
        share_component_contracts(legacy, legacy)
    with pytest.raises(ValueError, match="new destination"):
        share_component_contracts(legacy, rewritten)
    with ZipFile(legacy) as old, ZipFile(shared) as new:
        assert any(name.startswith("component_contracts/") for name in new.namelist())
        assert shared.stat().st_size < legacy.stat().st_size
        for name in old.namelist():
            if not name.startswith(("components/", "executions/", "component_entries/")):
                assert new.read(name) == old.read(name)
            elif name.startswith("executions/"):
                assert decode_plan_document(json.loads(new.read(name)), new.read) == json.loads(old.read(name))
            elif name.startswith("component_entries/"):
                assert decode_entry_document(json.loads(new.read(name)), new.read) == json.loads(old.read(name))
        directory = tmp_path / "directory"
        new.extractall(directory)
    for index in range(4):
        name = "step" + str(index)
        assert inspect_component(shared, name).contract == inspect_component(legacy, name).contract
        assert inspect_component(directory, name).contract == inspect_component(legacy, name).contract
        assert inspect_component(rewritten, name).contract == inspect_component(legacy, name).contract
    with Runtime("cpu") as runtime, runtime.load_module(shared) as loaded:
        with ZipFile(legacy) as original:
            for name in original.namelist():
                if name.startswith("component_entries/"):
                    expected = json.loads(original.read(name))
                    assert loaded.component_entry_contract(expected["entry"]) == expected
        component = loaded.component("step0")
        configuration = {name: (128 if source["path"] == ["repeat"] else
                                source["path"][-1] == "scale")
                         for name, source in component.configuration_sources().items()}
        with component.instantiate(dict(capacity=13, active=11), configuration=configuration) as first, \
                component.instantiate(dict(capacity=17, active=9), configuration=configuration) as second:
            for instance, gravity in ((first, 3), (second, 5)):
                instance.initialize(zero=component.contract["resources"])
                with instance.prepare(values=dict(gravity=[gravity, 0, 0])) as call:
                    call.run()
            np.testing.assert_array_equal(np.frombuffer(first.resource("x").read(), np.float32), [6]*11+[0]*2)
            np.testing.assert_array_equal(np.frombuffer(second.resource("x").read(), np.float32), [10]*9+[0]*8)
        with pytest.raises(ValueError, match="different compiled variant"):
            component.instantiate(dict(capacity=13, active=11), configuration={**configuration, "repeat": 1})
    # A fresh consumer uses only the Runtime and the artifact. The producer's
    # classes and numerical frontend cannot satisfy a missing storage dependency.
    probe = r'''
import importlib.abc, json, sys
sys.path.insert(0, sys.argv[1])
class NoFrontend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('taichi_forge', 'tests'):
            raise AssertionError('producer source imported')
sys.meta_path.insert(0, NoFrontend())
import numpy as np
from taichi_forge_runtime.aot import Runtime, inspect_component
info = inspect_component(sys.argv[2], 'step0')
config = json.loads(sys.argv[3])
info.check_configuration(config)
with Runtime('cpu') as runtime, runtime.load_module(sys.argv[2]) as module:
    component = module.component('step0')
    with component.instantiate(dict(capacity=13, active=11), configuration=config) as instance:
        instance.initialize(zero=component.contract['resources'])
        with instance.prepare(values=dict(gravity=[7, 0, 0])) as call:
            call.run()
        np.testing.assert_array_equal(np.frombuffer(instance.resource('x').read(), np.float32), [14]*11+[0]*2)
'''
    subprocess.run([sys.executable, "-c", probe, str(Path(taichi_forge_runtime.__file__).parent.parent),
                    str(rewritten), json.dumps(configuration)], check=True, capture_output=True, text=True)


@ti.kernel
def _stored_plan_increment(value: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(value.shape[0]):
        value[i] += 1


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_shared_execution_records_load_directory_archive_and_frozen_rewrite(tmp_path):
    # A long diagnostic label is legal and deliberately exercises storage beyond
    # deflate's window without increasing kernel ABI or executing more kernels.
    label = random.Random(17).randbytes(20000).hex()
    call = dict(kind="kernel", entry="increment", arguments=["value"], label=label)
    plan = ExecutionPlan([call, deepcopy(call)])
    module = ti.aot.Module()
    module.add_kernel(_stored_plan_increment, template_args={"value": ti.ndarray(ti.i32, shape=(3,))}, name="increment")
    module.add_execution_plan("increment", plan)
    legacy, shared, rewritten = (tmp_path / name for name in ("legacy.tcm", "shared.tcm", "rewritten.tcm"))
    module.archive(str(legacy))
    module.archive(str(shared), shared_execution_plans=True)
    module.save(tmp_path / "directory", shared_execution_plans=True)
    from taichi_forge.tools._component_archive import share_component_contracts

    report = share_component_contracts(legacy, rewritten, shared_execution_plans=True)
    assert report["changed"] and report["execution_plan_count"] == 1
    assert report["noncontract_compressed_byte_delta"] == 0
    with ZipFile(shared) as archive:
        assert any(name.startswith("execution_records/") for name in archive.namelist())
    probe = r'''
import importlib.abc, json, struct, sys
from contextlib import closing
sys.path.insert(0, sys.argv[1])
class NoFrontend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('taichi_forge', 'tests'):
            raise AssertionError('producer source imported')
sys.meta_path.insert(0, NoFrontend())
from taichi_forge_runtime.aot import Runtime
for path in sys.argv[2:]:
    with Runtime('cpu') as runtime, runtime.load_module(path) as module:
        document = json.loads(module.execution_plan('increment').to_json())
        assert len(document['operations']) == 2
        with closing(runtime.ndarray('i32', (3,))) as first, closing(runtime.ndarray('i32', (5,))) as second:
            first.write(struct.pack('3i', 1, 2, 3))
            second.write(struct.pack('5i', 5, 6, 7, 8, 9))
            with module.prepare_execution('increment', {'value': first}) as a, module.prepare_execution('increment', {'value': second}) as b:
                a.run()
                b.run()
            assert struct.unpack('3i', first.read()) == (3, 4, 5)
            assert struct.unpack('5i', second.read()) == (7, 8, 9, 10, 11)
'''
    subprocess.run([sys.executable, "-c", probe, str(Path(taichi_forge_runtime.__file__).parent.parent),
                    str(shared), str(tmp_path / "directory"), str(rewritten)],
                   check=True, capture_output=True, text=True)
