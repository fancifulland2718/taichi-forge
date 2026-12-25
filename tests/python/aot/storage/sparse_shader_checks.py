"""Validate the physical shader references emitted by Vulkan sparse AOT tests."""


def check_sparse_shaders(archive, metadata):
    # Repeated sparse tasks (e.g. list generation) may share a shader.
    aliases = metadata.get("shader_aliases", [])
    functions = metadata.get("shader_functions", [])
    # Ballot list generation can also share a whole function (v21).
    expected = 19 if aliases else 17
    assert metadata["metadata_version"] == (21 if functions else expected)
    members = set(archive.namelist())
    split = {entry["key"] for entry in functions}
    for entry in functions:
        assert entry["key"] + ".spvroot" in members
        assert entry["value"]
        for ref in entry["value"]:
            assert f"data/{ref['sha256']}.bin" in members
    for alias in aliases:
        assert alias["key"] + ".spv" not in members
        assert alias["key"] + ".spvroot" not in members
        suffix = ".spvroot" if alias["value"] in split else ".spv"
        assert alias["value"] + suffix in members
