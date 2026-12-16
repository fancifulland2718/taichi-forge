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
