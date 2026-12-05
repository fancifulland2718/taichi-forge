"""Source-only regressions for incremental AOT build inputs."""

import pytest


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r", b"\r\r\n"])
def test_frozen_source_spans_follow_python_newlines(tmp_path, newline):
    import hashlib
    from taichi_forge_build._kernel_edits import module_bodies

    path = tmp_path / "source.py"
    raw = newline.join([b"import taichi_forge as ti", b"@ti.kernel", b"def twice(x: ti.i32):", b"    return x * 2",
                        b"def run():", b"    twice(123)"])
    path.write_bytes(raw)
    arguments = []
    _, entries = module_bodies(path, hashlib.sha256(raw).hexdigest(), host_arguments=arguments)
    start, end = raw.index(b"def twice"), raw.index(b" * 2") + 4
    assert entries["twice"] == ["kernel", hashlib.sha256(raw[start:end]).hexdigest()]
    assert arguments == [["run", "twice", 0, 0, 0, "123"]]


def test_structural_slice_preserves_shared_receiver_domain(tmp_path):
    from taichi_forge_build._numerical_slice import NumericalSlice

    # The changed Host root can request a specialization of an imported
    # receiver even though that receiver never imports the changed module.
    contract = {"receiver": "state", "owners": {"shared.State": [{"values": {"axis": 0}}]}}
    selection = NumericalSlice(tmp_path, ["edited"], None, retained_functions={"shared.solve": contract})
    sources = [("edited",), ("shared",)]
    call = dict(definition="shared.solve", receiver="state", templates={"axis": 0}, resources={},
                owner_inputs={}, field_inputs={})
    calls = {"shared.State": [call]}
    assert selection.select_sources(sources, calls, {}, None) == [("edited",)]
    # Seeing a package initializer does not bring its unvisited children
    # into this root. A class declared by the initializer itself still counts.
    selection.retained_functions["shared.peer.solve"] = {
        "receiver": "state", "owners": {"shared.peer.State": [{"values": {"axis": 7}}]}}
    assert selection.select_sources(sources, calls, {"shared.peer.State": [object()]}, None) == [("edited",)]
    call["templates"] = {"axis": 1}
    with pytest.raises(ValueError, match="template calls outside"):
        selection.select_sources(sources, calls, {}, None)
    with pytest.raises(ValueError, match="template calls outside"):
        selection.select_sources(sources, {}, {}, None)
