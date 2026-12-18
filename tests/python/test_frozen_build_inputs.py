"""Source-only regressions for incremental AOT build inputs."""

import pytest


def test_frozen_recipe_ignores_scratch_and_stream_settings(tmp_path, monkeypatch):
    import os
    from taichi_forge_build import FrozenBuildCache

    src = tmp_path / "src"
    src.mkdir()
    (src / "model.py").write_text("value = 1")
    out = tmp_path / "out"

    def attempt(settings=None):
        return FrozenBuildCache(tmp_path / "cache", inputs=[src], toolchain=[], settings=settings)

    monkeypatch.setenv("TEMP", str(tmp_path / "initial"))
    first = attempt()
    assert not first.reuse(out)
    out.mkdir()
    (out / "code.tcm").write_bytes(b"retained")
    first.record(out)
    for name in ("TMP", "TEMP", "TMPDIR", "PYTHONIOENCODING", "TI_AOT_BUILD_LOG", "CODEX_TOOL_CALL_ID"):
        value = "utf-8" if name == "PYTHONIOENCODING" else str(tmp_path / name)
        monkeypatch.setenv(name, value)
        cached = attempt()
        assert cached.reuse(out), name
        assert cached.toolchain_identity() == first.toolchain_identity()
        assert os.environ[name] == value
    assert not attempt(settings={"scratch_input": os.environ["TEMP"]}).reuse(out)
    for name in ("TI_FAST_MATH", "APP_SOLVER_MODE", "PYTHONPATH", "SOURCE_DATE_EPOCH"):
        with monkeypatch.context() as patch:
            patch.setenv(name, "changed")
            assert not attempt().reuse(out), name


def test_unified_cache_distinguishes_import_order_from_source_setup(tmp_path, monkeypatch):
    import sys
    from taichi_forge_build import FrozenBuildCache

    src = tmp_path / "src"
    src.mkdir()
    module = src / "model.py"
    source = "import taichi_forge as ti\n@ti.func\ndef scale(x):\n    return x * 2\n"
    module.write_text(source)
    request = ([("model", str(module))], ["x64"], {}, {})
    out = tmp_path / "out"
    initial = list(sys.path)

    def attempt():
        return FrozenBuildCache(tmp_path / "cache", inputs=[src], toolchain=[], settings="model",
                                unified_library=(src, tmp_path / "producer"))

    # The exporter usually constructs its cache after importing the model.
    monkeypatch.setattr(sys, "path", [str(src), *initial])
    first = attempt()
    assert first.restore_unified_export(out, *request) is None
    out.mkdir()
    (out / "package.json").write_text('{"targets":["x64"]}')
    first.record(out)
    monkeypatch.setattr(sys, "path", initial)
    monkeypatch.setenv("TEMP", str(tmp_path / "another"))
    early = attempt()
    assert not early.reuse(out)  # no bound request at this point
    monkeypatch.setattr(sys, "path", [str(src), *initial])
    monkeypatch.setenv("TMP", str(tmp_path / "worker"))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(early, "rebuild_kernel", lambda *a, **kw: pytest.fail("unnecessary numerical rebuild"))
        assert early.restore_unified_export(tmp_path / "copy", *request) == {"targets": ["x64"]}
    assert attempt().restore_unified_export(tmp_path / "late", *request) == {"targets": ["x64"]}

    changed = attempt()
    with monkeypatch.context() as patch:
        patch.setenv("TI_FAST_MATH", "changed")
        assert changed.restore_unified_export(tmp_path / "options", *request) is None
    with monkeypatch.context() as patch:
        patch.setattr(sys, "path", [str(tmp_path / "overlay"), *initial])
        overlay = attempt()
    assert overlay.restore_unified_export(tmp_path / "scope", *request) is None
    with monkeypatch.context() as patch:
        reordered = attempt()
        patch.setattr(sys, "path", [*initial, str(src)])
        assert reordered.restore_unified_export(tmp_path / "reordered", *request) is None

    # An actual formula edit must still select the helper against that receipt.
    module.write_text(source.replace("x * 2", "x * 3"))
    monkeypatch.setattr(sys, "path", initial)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "next"))
    edited = attempt()
    monkeypatch.setattr(sys, "path", [str(src), *initial])
    assert edited.restore_unified_export(tmp_path / "edited", *request) is None
    assert edited._local_edits(tmp_path / "late")[:3] == ([], ["model.scale"], {})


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
