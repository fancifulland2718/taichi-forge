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


def test_retained_history_uses_verified_outputs_and_bounded_receipts(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache, _frozen

    src = tmp_path / "src"
    src.mkdir()
    code = src / "code.py"
    tools = tmp_path / "compiler"
    tools.write_text("v1")
    index = tmp_path / "cache"

    def attempt(settings="release"):
        return FrozenBuildCache(index, inputs=[src], toolchain=[tools], settings=settings)

    def build(label):
        code.write_text(label)
        cache = attempt()
        out = tmp_path / label
        hit = cache.reuse(out)
        if not hit:
            out.mkdir()
            (out / "code.tcm").write_text(label)
            cache.record(out)
        return hit

    assert [build(label) for label in "AABBA"] == [False, True, False, True, True]
    assert attempt().reuse(tmp_path / "copy")
    assert (tmp_path / "copy/code.tcm").read_text() == "A"
    assert not attempt("debug").reuse(tmp_path / "A")
    tools.write_text("v2")
    assert not attempt().reuse(tmp_path / "A")
    tools.write_text("v1")
    extra = src / "extra.py"
    extra.touch()
    assert not attempt().reuse(tmp_path / "A")
    extra.unlink()

    with monkeypatch.context() as patch:
        copy = _frozen._copy_verified

        def mutate(*args):
            ok = copy(*args)
            code.write_text("changed")
            return ok

        patch.setattr(_frozen, "_copy_verified", mutate)
        assert not attempt().reuse(tmp_path / "unstable")
        assert not (tmp_path / "unstable").exists()
    code.write_text("A")
    (tmp_path / "A/code.tcm").write_text("tampered")
    assert not attempt().reuse(tmp_path / "A")
    assert not attempt().reuse(tmp_path / "damaged")
    (tmp_path / "A/code.tcm").write_text("A")
    next(index.glob("history-*")).write_bytes(b"partial")
    assert not attempt().reuse(tmp_path / "A")
    with monkeypatch.context() as patch:
        patch.setattr(FrozenBuildCache, "_read_history", lambda *_: pytest.fail("hot hit read history"))
        assert build("B")
    for label in "CDEFG":
        assert not build(label)
    assert len(list(index.glob("history-*"))) == _frozen._HISTORY_LIMIT
    code.write_text("B")
    assert not attempt().reuse(tmp_path / "B")
    assert (tmp_path / "B/code.tcm").read_text() == "B"


def test_unified_switch_restores_matching_pins_and_survives_interrupted_publish(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache, _frozen

    src = tmp_path / "src"
    src.mkdir()
    module = src / "model.py"
    module.write_text("value = 1")
    index = tmp_path / "cache"
    roots = [("model", str(module))]

    def attempt():
        return FrozenBuildCache(index / "frozen", inputs=[src], toolchain=[], settings="model",
                                unified_library=(src, index))

    def build(target):
        cache = attempt()
        out = tmp_path / target
        assert cache.restore_unified_export(out, roots, [target], {}, {}) is None
        out.mkdir()
        (out / "package.json").write_text('{"target":"' + target + '"}')
        for rel in _frozen._PRODUCER_RECORDS:
            live = index / rel
            live.parent.mkdir(parents=True, exist_ok=True)
            live.unlink(missing_ok=True)
            live.write_text(target)
        cache.record(out)

    build("x64")
    build("cuda")
    with monkeypatch.context() as patch:
        write = FrozenBuildCache._write_receipt

        def interrupt(cache, name, data):
            if name == "last-build":
                raise OSError("simulated interrupted publication")
            write(cache, name, data)

        patch.setattr(FrozenBuildCache, "_write_receipt", interrupt)
        build("vulkan")
    assert all(path.read_text() == "cuda" for path in attempt()._producer_inputs())
    assert attempt().restore_unified_export(tmp_path / "wrong", roots, ["x64"], {}, {"debug": True}) is None
    restored = attempt().restore_unified_export(tmp_path / "copy", roots, ["x64"], {}, {})
    assert restored == {"target": "x64"}
    assert all(path.read_text() == "x64" for path in attempt()._producer_inputs())
    assert attempt().restore_unified_export(tmp_path / "other", roots, ["cuda"], {}, {}) == {"target": "cuda"}
    assert all(path.read_text() == "cuda" for path in attempt()._producer_inputs())


def test_frozen_declaration_history_survives_reordering_and_eviction(tmp_path, monkeypatch):
    import hashlib
    import json

    from taichi_forge_build import FrozenBuildCache, _declaration_history as pins, _frozen

    src, index = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    module = src / "model.py"
    module.write_text("value = 1")
    roots = [("model", str(module))]
    frozen = index / "frozen"
    expected = {}

    def attempt():
        return FrozenBuildCache(frozen, inputs=[src], toolchain=[], settings="model", unified_library=(src, index))

    def build(label):
        cache = attempt()
        out = tmp_path / label
        assert cache.restore_unified_export(out, roots, [label], {}, {}) is None
        out.mkdir()
        (out / "package.json").write_text(json.dumps({"target": label}))
        captures = {str(i): {"object": str(i).zfill(4) * 4096} for i in range(80)}
        if label in ("b", "d"):
            captures = dict(reversed(list(captures.items())))
        raw = json.dumps(dict(captures=captures, changed=label), separators=(",", ":")).encode()
        expected[label] = raw
        for rel, data in zip(_frozen._PRODUCER_RECORDS, [label.encode(), raw]):
            live = index / rel
            live.parent.mkdir(parents=True, exist_ok=True)
            live.unlink(missing_ok=True)
            live.write_bytes(data)
        cache.record(out)

    def switch(label, target):
        cache = attempt()
        assert cache.restore_unified_export(tmp_path / target, roots, [label], {}, {}) == {"target": label}
        return attempt()

    build("a")
    build("b")
    # A hot rollback followed by an edit leaves both the restored pin
    # and its former base complete until the new result is published.
    assert switch("a", "rollback")._producer_inputs()[1].read_bytes() == expected["a"]
    build("c")
    for slot in (0, 1):
        assert (frozen / f"producer-{slot}-1").stat().st_size < len(expected["a"]) // 10
    build("d")
    first = frozen / "producer-0-1"
    assert first.stat().st_size < len(expected["a"]) // 10
    with monkeypatch.context() as patch:
        patch.setattr(pins, "_read", lambda *_: pytest.fail("whole hit expanded archived declarations"))
        switch("a", "a-return")
    # Promote the oldest pin, then evict its parent. The surviving chain
    # must be independent of that slot before the next publication.
    for label in "ef":
        build(label)
    restored = switch("a", "a-again")
    native, declarations = restored._producer_inputs()
    assert native.read_bytes() == b"a"
    assert declarations.read_bytes() == expected["a"]
    assert hashlib.sha256(expected["a"]).hexdigest() == restored.last["producer_records"][1]
    assert (index / _frozen._PRODUCER_RECORDS[1]).read_bytes() == expected["f"]
    assert len(list(frozen.glob("producer-*-1"))) <= _frozen._HISTORY_LIMIT + 1


def test_declaration_history_copies_runs_of_short_records():
    from taichi_forge_build import _declaration_history as pins

    # No individual string is large enough for capture-level matching.
    original = b"".join(b'{"slot":%06d},' % i for i in range(80000))
    edited = original.replace(b"003456", b"1234567").replace(b"072345", b"42")
    for raw, source in ((original, edited), (edited, original), (original, original)):
        packed = pins._pack(raw, source, 1)
        assert len(packed) < (256 if raw == source else len(raw) // 20)
        assert pins._unpack(packed, source) == raw


def test_declaration_pin_does_not_trust_damaged_or_recycled_slots(tmp_path):
    from hashlib import sha256

    import pytest
    from taichi_forge_build import _declaration_history as pins

    def put(name, value):
        (tmp_path / name).write_bytes(value)

    common = b'{"object":"' + b'x' * 2048 + b'","digest":"'
    before, after = common + b'old"}', common + b'new"}'
    packed = pins._pack(before, after, 1)
    target, source = 'producer-0-1', 'producer-1-1'

    def restore():
        pins.restore(tmp_path, 0, range(5), sha256(before).hexdigest(), put)

    put(target, packed)
    put(source, before)
    with pytest.raises(ValueError, match="Changed declaration history base"):
        restore()
    put(source, pins._pack(after, before, 0))
    with pytest.raises(ValueError, match="cyclic"):
        restore()
    put(source, after)
    for damaged in (packed[:8], packed[:-1], packed + b"extra"):
        put(target, damaged)
        with pytest.raises(ValueError):
            restore()
    put(target, packed)
    with pytest.raises(ValueError, match="Wrong"):
        pins.restore(tmp_path, 0, range(5), sha256(after).hexdigest(), put)
    restore()
    assert (tmp_path / target).read_bytes() == before


def test_frozen_proofs_follow_discovery_but_inputs_cover_the_tree(tmp_path, monkeypatch):
    from hashlib import sha256
    from taichi_forge_build import FrozenBuildCache, _indexed, _kernel_edits

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (out / "host").mkdir(parents=True)
    (out / "package.json").write_text("{}")
    (out / "host/model.py").write_text("# projected")
    code = "import taichi_forge as ti\n@ti.func\ndef scale(x):\n    return x * 2\n"
    for name in ("model", "device", "unvisited"):
        (src / (name + ".py")).write_text(code)
    visited = {name: {"path": name + ".py", "sha256": sha256((src / (name + ".py")).read_bytes()).hexdigest()} for name in ("model", "device")}
    manifest = dict(sources=dict.fromkeys(visited), dependencies=dict(missing_modules=visited))
    monkeypatch.setattr(_indexed, "build_metadata", lambda output: manifest)
    parsed = set()
    original = _kernel_edits.module_bodies

    def observe(path, *args, **kwargs):
        parsed.add(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(_kernel_edits, "module_bodies", observe)

    def recipe():
        return FrozenBuildCache(tmp_path / "cache", inputs=[src], toolchain=[], settings="scope",
                                unified_library=(src, tmp_path / "producer"))

    request = ([("model", str(src / "model.py"))], ["x64"], {}, {})
    initial = recipe()
    assert initial.restore_unified_export(out, *request, indexed=True) is None
    initial.record(out)
    assert parsed == {"device.py", "model.py"}
    assert set(recipe().last["kernel_modules"]) == parsed
    assert "unvisited.py" in recipe().last["python_sources"]
    assert recipe().restore_unified_export(out, *request, indexed=True) == {}
    (src / "model.py").write_text(code.replace("* 2", "* 3"))
    edit = recipe()
    assert edit.restore_unified_export(out, *request, indexed=True) is None
    assert edit._local_edits(out)[1] == ["model.scale"]
    (src / "unvisited.py").write_text(code.replace("* 2", "* 4"))
    mixed = recipe()
    assert mixed.restore_unified_export(out, *request, indexed=True) is None
    assert mixed._local_edits(out) is None
    assert mixed._structural_edit(out) is None
