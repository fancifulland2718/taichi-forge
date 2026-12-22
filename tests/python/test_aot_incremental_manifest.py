"""Incremental linking should only expand the contracts it actually uses."""

from taichi_forge_runtime.aot._package_manifest import (
    decode_manifest,
    encode_manifest,
    entry_dependencies,
    entry_headers,
    with_entry_headers,
)


def test_relink_compact_manifest_keeps_unedited_rules_lazy():
    # Use repeated nontrivial rules so compact encoding is profitable.
    def entry(index):
        return dict(definition=str(index), admission={"paths": {str(i): [i, i + 1] for i in range(900)}},
                    dependencies={"calls": [[index % 2, ["module", "helper"]]]})

    original = dict(version=98, entries={str(i): entry(i) for i in range(32)})
    wire = encode_manifest(original)
    assert "entry_contract_records" in wire
    manifest = decode_manifest(wire.copy())
    entries = manifest["entries"]
    assert encode_manifest(manifest) == wire
    excluded = {str(i) for i in range(0, 32, 2)}
    assert list(entry_dependencies(manifest, excluded)) == [entry(1)["dependencies"]]
    assert not entries._cache

    # Replace one row after reading it, edit one in place and drop a third.
    entries["1"]["admission"]["paths"].clear()
    entries["2"]["dependencies"] = {"changed": []}
    headers = entry_headers(manifest).copy()
    headers["1"] = entry(4)
    del headers["3"]
    manifest["entries"] = with_entry_headers(entries, headers)
    expected = original["entries"].copy()
    expected["1"] = entry(4)
    expected["2"]["dependencies"] = {"changed": []}
    del expected["3"]
    assert {"changed": []} in list(entry_dependencies(manifest))
    assert encode_manifest(manifest) == encode_manifest(dict(version=98, entries=expected))
    assert set(manifest["entries"]._cache) == {"2"}


def test_relink_single_entry_can_drop_the_contract_pool():
    record = dict(definition="simple", dependencies={"f": []})
    manifest = decode_manifest(dict(
        version=99,
        entries={"one": {"definition": "simple", "dependencies": 0}},
        entry_contract_records=dict(version=98, recipes=[[0]], fragments=['{"f":[]}']),
    ))
    assert encode_manifest(manifest) == {"version": 98, "entries": {"one": record}}


def test_binding_recipes_share_rules_without_sharing_mutable_state():
    import pytest

    from taichi_forge_build._helper_relink import _dispatch_rows
    from taichi_forge_build._root_update import _symbols
    from taichi_forge_runtime.aot._package import _entry_contract
    from taichi_forge_runtime.aot._package_manifest import materialize_manifest

    rules = {"paths": {str(i): [i, i + 1] for i in range(500)}}
    capture = dict(kind="model_tensor_field", dtype="f32", layout_owner_path=["body"], layout_member="matrix")
    entries = {"kernel": dict(symbol="kernel", definitions=["example.fn"], captures=[capture], admission=rules)}
    bindings = {
        str(i): dict(code="kernel", admission=rules, captures=[dict(capture, layout_member="matrix_" + str(i))])
        for i in range(32)
    }
    logical = dict(version=98, entries=entries, entry_bindings=bindings)
    wire = encode_manifest(logical)
    for field in ("captures", "admission"):
        assert type(wire["entry_bindings"]["0"][field]) is int
    assert wire["entry_bindings"]["0"]["admission"] == wire["entries"]["kernel"]["admission"]
    manifest = decode_manifest(wire.copy())
    assert encode_manifest(manifest) == wire
    symbols, targets = _symbols(manifest, lambda name: name.startswith("example."))
    assert symbols == {"kernel"}
    assert targets == {"kernel", *bindings}
    assert not list(_dispatch_rows(manifest, "entry_bindings", {"unrelated": "new"}))
    assert not manifest["entry_bindings"]._cache
    header = _entry_contract(manifest, "0", header_only=True)
    assert header["captures"][0]["layout_member"] == "matrix_0"
    assert not manifest["entry_bindings"]._cache
    assert materialize_manifest(decode_manifest(encode_manifest(manifest))) == logical
    row = _entry_contract(manifest, "0")
    row["admission"]["paths"].clear()
    assert _entry_contract(manifest, "1")["admission"] == rules
    assert _entry_contract(manifest, "kernel")["admission"] == rules
    row["captures"][0]["dtype"] = "i32"
    with pytest.raises(ValueError, match="numerical parameter contract"):
        _entry_contract(manifest, "0")


def test_package_version_checks_do_not_populate_unused_entry_caches(tmp_path):
    import hashlib
    from types import SimpleNamespace

    import pytest
    from taichi_forge_runtime.aot._package import LoadedPackage, _entry_contract

    files = {}
    for name in ("host/__init__.py", "code.tcm"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"")
        files[name] = hashlib.sha256(b"").hexdigest()
    runtime = SimpleNamespace(arch="x64", load_module=lambda path: SimpleNamespace(close=lambda: None))

    def records(version=97):
        return decode_manifest(dict(
            version=99, kind="forge_definition_package_prototype", target="x64", owners={}, files=files,
            entry_contract_records=dict(version=version, recipes=[[i] for i in range(5)], fragments=[
                '{"inputs":{}}', '{"static_assertions":{"bad":[]}}', '[]', '{"calls":[]}', '{"broken":',
            ]),
            entries={name: dict(arguments=[], captures=[], admission=0, dependencies=3) for name in ("a", "b")},
            entry_bindings={"alias": dict(code="a", admission=0, captures=2)},
        ))

    def load(manifest):
        return LoadedPackage(runtime, tmp_path, _projection=manifest)

    for version in (94, 97, 105, 106):
        manifest = records(version)
        package = load(manifest)
        assert not manifest["entries"]._cache and not manifest["entry_bindings"]._cache
        _entry_contract(manifest, "alias")["admission"]["inputs"]["edited"] = True
        assert set(manifest["entries"]._cache) == {"a"}
        assert package.manifest["entries"]["b"]["admission"] == {"inputs": {}}
        assert package.manifest["entries"]["a"]["admission"] == {"inputs": {}}
        package.close()

    for table, symbol in (("entries", "b"), ("entry_bindings", "alias")):
        manifest = records()
        manifest[table].headers[symbol]["admission"] = 1
        with pytest.raises(ValueError, match="static assertions"):
            load(manifest)
    manifest = records()
    manifest["entries"]["b"]["admission"] = 2
    with pytest.raises(ValueError, match="contract object"):
        load(manifest)
    manifest = records()
    manifest["entries"]["b"]["dependencies"] = 4
    with pytest.raises(ValueError):
        load(manifest)
    manifest = records()
    manifest["entries"]["a"]["admission"]["static_assertions"] = {"bad": []}
    with pytest.raises(ValueError, match="static assertions"):
        load(manifest)
    # A dependency check on a shared recipe does not establish
    # whether an admission in another row is supported.
    manifest = records()
    manifest["entries"].headers["a"]["dependencies"] = 1
    manifest["entries"].headers["b"]["admission"] = 1
    with pytest.raises(ValueError, match="static assertions"):
        load(manifest)
    manifest = records(106)
    manifest["entry_bindings"].headers["alias"]["admission"] = 4
    with pytest.raises(ValueError):
        load(manifest)
    manifest = records(106)
    manifest["entry_bindings"].headers["alias"]["admission"] = 1
    package = load(manifest)
    assert _entry_contract(manifest, "alias")["admission"]["static_assertions"]
    package.close()


def test_admission_validation_uses_shared_members_only_for_compatible_groups(monkeypatch):
    import json
    import pytest
    from taichi_forge_runtime.aot._package import _AdmissionValidation
    from taichi_forge_runtime.aot._package_manifest import _fragments

    shared = {'key"': {'guard': [1, None, True]}}
    left = {"inputs": shared, "uses": [shared, 0, []], "empty": {}}
    right = {"uses": [shared], "different": shared, "empty": []}
    groups = [list(_fragments(x)) for x in (left, right)]
    groups.extend([[json.dumps(left)], ['{"in', 'puts":{}}'], ['{', '"a":', '[', '1', ',', ']', '}']])
    fragments, recipes = [], []
    for group in groups:
        recipes.append(list(range(len(fragments), len(fragments) + len(group))))
        fragments.extend(group)
    manifest = decode_manifest(dict(
        version=99, entry_contract_records=dict(version=97, fragments=fragments, recipes=recipes),
        entries={str(i): dict(admission=i) for i in range(len(groups))},
    ))
    rows = manifest["entries"]
    visited = []
    original = rows.section

    def section(index, *args):
        visited.append(index)
        return original(index, *args)

    monkeypatch.setattr(rows, "section", section)
    scan = _AdmissionValidation(rows)
    assert scan._object(0) == left
    assert scan._object(1) == right
    assert len(scan.members) == 4
    assert not visited and not rows._cache
    assert scan._object(2) == left
    assert scan._object(3) == {"inputs": {}}
    with pytest.raises(ValueError):
        scan._object(4)
    assert visited == [2, 3, 4]
    rows["0"]["admission"]["inputs"].clear()
    assert rows["1"]["admission"] == right
    assert scan._object(0) == left
