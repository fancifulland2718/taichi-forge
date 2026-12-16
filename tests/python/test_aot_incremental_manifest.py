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
