"""Exercise the selective producer trial with direct, transitive and unrelated roots."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
from zipfile import ZIP_DEFLATED, ZipFile


def test_standalone_ndarray_edit_keeps_signatures_used_by_other_roots():
    import pytest
    from benchmarks.qualification._helper_relink import _linked_signatures, _same_array_slots

    arg = dict(name="points", kind="ndarray", ndim=1, element=dict(kind="scalar", dtype="u32", element_shape=[]))
    wider = dict(arg, element=dict(arg["element"], dtype="u64"))
    assert _same_array_slots([arg], [wider])
    assert not _same_array_slots([arg], [dict(wider, ndim=2)])
    assert not _same_array_slots([arg], [dict(wider, kind="value")])

    edit = {"old": "new"}
    current = {"new": "wide"}
    old = {"key": "old", "value": "narrow"}
    peer = {"key": "unrelated", "value": "narrow"}
    new = {"key": "new", "value": "wide"}
    assert _linked_signatures([old, peer], current, edit, changed_arguments={"new"}) == (
        [new, peer], {"narrow", "wide"}, set())
    assert _linked_signatures([old], current, edit, changed_arguments={"new"}) == ([new], {"wide"}, {"narrow"})
    with pytest.raises(ValueError, match="ABI changed"):
        _linked_signatures([old], current, edit, changed_arguments=set())


def test_typed_capture_selection_follows_logical_callee_and_abi():
    from benchmarks.qualification._helper_relink import _capture_signature

    def signature(name, version, abi, *, relocatable=True):
        callee = ["geometry", name, version]
        facts = dict(signature=abi, maps={"functions": [["caller", "step", "f", callee]], "methods": []})
        if relocatable:
            facts["typed_leaves"] = [[callee, "syntax-" + version, [[abi, "unit-" + version]]]]
        return _capture_signature(facts)

    original = signature("rotate", "old", "vec4")
    assert signature("rotate", "new", "vec4") == original
    assert signature("rotate", "new", "vec4", relocatable=False) == original
    assert signature("rotate", "new", "vec3") != original
    assert signature("translate", "new", "vec4") != original


def test_partial_entry_preserves_whole_package_record_sharing():
    import hashlib
    from taichi_forge_runtime.aot._component_storage import encode_entry_documents

    layout = "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(100))
    def contracts(symbol, schema):
        return {f"component_entries/{name}.json": {"entry": name, "contract": {"groups": {"cells": value}}}
                for name, value in ((symbol, schema), ("other", layout))}

    before = encode_entry_documents(contracts("previous", layout))["component_entries/previous.json"]
    assert json.loads(before)["references"]
    name = "component_entries/updated.json"
    for value in (layout, "a different layout"):
        current = contracts("updated", value)
        partial = encode_entry_documents({name: current[name]})[name]
        assert partial == encode_entry_documents(current)[name]


def test_partial_projection_reuses_only_matching_host_slots(tmp_path):
    from types import SimpleNamespace
    import pytest
    from taichi_forge.aot._package_export.sources.host_source import ProjectedHost
    from taichi_forge.aot._package_numerical_slice import NumericalSlice

    projected = SimpleNamespace(source="x(@, #)\n", names=("changed", "untouched"),
                                offsets=[(2, 3, 0), (5, 6, 1)])
    projected.bind = lambda entries: ProjectedHost.bind(projected, entries)
    previous = tmp_path / "host" / "example.py"
    previous.parent.mkdir()
    previous.write_text("x('old', 'retained')\n", newline="")
    selection = NumericalSlice(tmp_path, [], [])
    assert selection.bind_host(projected, {"changed": {"symbol": "new"}}, previous.name) == "x('new', 'retained')\n"
    previous.write_text("y('old', 'retained')\n", newline="")
    with pytest.raises(ValueError, match="Projected Host changed"):
        selection.bind_host(projected, {}, previous.name)


def test_owner_variants_follow_public_selections():
    from types import SimpleNamespace
    import pytest
    from benchmarks.qualification._helper_relink import _family_symbol, replacement_symbols

    names = ["engine.Base.step", "engine.Child.step"]
    def view(pairs):
        entries = {symbol: dict(symbol=symbol, definition=names[0], definitions=names, captures=["field"])
                   for _, symbol in pairs}
        variants = [dict(selection={"active": choice}, symbol=symbol) for choice, symbol in pairs]
        families = {_family_symbol(name, variants): dict(variants=variants) for name in names}
        return SimpleNamespace(manifest=dict(entries=entries, entry_families=families))

    before = view([(True, "a"), (False, "b")])
    after = view([(True, "d"), (False, "c")])
    # Dictionary insertion order and symbol sort order are both immaterial.
    after.manifest["entries"] = dict(reversed(after.manifest["entries"].items()))
    old = dict(captures={"a": ["same"], "b": ["same"]}, rejected={})
    users = dict(users={"engine.helper": ["c", "d"]}, captures={"c": ["same"], "d": ["same"]}, rejected={})
    mapping, targets = replacement_symbols(before, after, {"a", "b"}, old, users, ["engine.helper"])
    assert mapping == {"a": "d", "b": "c"}
    assert {targets[s] for s in before.manifest["entry_families"]} == after.manifest["entry_families"].keys()
    after.manifest["entries"]["d"]["captures"] = ["other_field"]
    with pytest.raises(ValueError, match="Changed entry binding"):
        replacement_symbols(before, after, {"a", "b"}, old, users, ["engine.helper"])


def test_helper_actions_keep_rejected_origins_and_all_published_callers():
    from taichi_forge_build._helper_relink import numerical_actions

    manifest = dict(sources={"engine": {}, "scene": {}}, entries={
        "edited": {"definitions": ["engine.step"]},
        "sibling": {"definitions": ["scene.Other.step"]},
    })
    deps = dict(rejected={"engine.helper": ["a", "b"]},
                missing={"a": "engine.step", "b": "scene.inactive"},
                rejection_callers={"engine.step": ["edited", "sibling"], "scene.inactive": []})
    modules, actions, rejected = numerical_actions(manifest, {"edited"}, deps, ["engine.helper"])
    assert modules == ["engine", "scene"]
    assert actions == ["engine.step", "scene.Other.step", "scene.inactive"]
    assert rejected == {"engine.step", "scene.inactive"}


def test_nested_dispatch_preserves_admission_and_rejected_choices():
    from types import SimpleNamespace
    import pytest
    from benchmarks.qualification._helper_relink import replacement_symbols

    def view(code, binding, family, inputs):
        entry = dict(symbol=code, definition="pkg.Owner.step", definitions=["pkg.Owner.step"])
        return SimpleNamespace(manifest=dict(
            entries={code: entry}, entry_bindings={binding: dict(code=code, admission={"field": "f32"})},
            entry_families={family: dict(variants=[dict(selection={"active": True}, symbol=binding)]),
                            inputs: dict(owner_inputs={"pkg.Owner": family})}))

    before, after = view("a", "b", "c", "d"), view("e", "f", "g", "h")
    old = dict(captures={"a": ["case"]}, rejected={"helper": ["missing-field"]})
    new = dict(captures={"e": ["case"]}, rejected={"helper": ["missing-field"]}, users={"helper": ["e"]})
    def match():
        return replacement_symbols(before, after, {"a"}, old, new, ["helper"])[1]
    assert match() == dict(a="e", b="f", c="g", d="h")
    new["rejected"]["helper"] = []
    with pytest.raises(ValueError, match="Changed rejected configurations"):
        match()
    new["rejected"] = old["rejected"]
    after.manifest["entry_bindings"]["f"]["admission"] = {"field": "i32"}
    with pytest.raises(ValueError, match="dispatch contract"):
        match()


def test_equal_captures_under_distinct_input_owners():
    from types import SimpleNamespace
    from benchmarks.qualification._helper_relink import replacement_symbols

    def view(prefix):
        entries, bindings, families, owners = {}, {}, {}, {}
        for owner in ("Left", "Right"):
            code, binding, family = (prefix + owner + suffix for suffix in ("code", "bind", "family"))
            entries[code] = dict(symbol=code, definition="m.step", definitions=["m.step"])
            bindings[binding] = dict(code=code, admission={"field": "f32"})
            families[family] = dict(variants=[dict(selection={"ready": True}, symbol=binding)])
            owners[owner] = family
        families[prefix + "inputs"] = dict(owner_inputs=owners)
        return SimpleNamespace(manifest=dict(entries=entries, entry_bindings=bindings, entry_families=families))

    before, after = view("old"), view("new")
    def observations(v):
        codes = list(v.manifest["entries"])
        return dict(captures={s: ["equal"] for s in codes}, users={"m.helper": codes}, rejected={})
    _, targets = replacement_symbols(before, after, before.manifest["entries"], observations(before),
                                     observations(after), ["m.helper"])
    assert len(targets) == 7
    assert all(new == old.replace("old", "new") for old, new in targets.items())


def test_shared_helper_update_matches_independent_export(tmp_path):
    before = tmp_path / "before"
    before.mkdir()
    common = """
        import taichi_forge as ti

        @ti.func
        def adjust(x):
            return x * 2 + 3

        @ti.func
        def twice(x):
            return adjust(x) * 2
    """
    (before / "utility.py").write_text(textwrap.dedent(common))
    for name, function in (("left", "adjust"), ("right", "twice"), ("unrelated", None)):
        imports = f"from utility import {function}\n" if function else ""
        expr = f"{function}(x[0])" if function else "x[0] - 1"
        (before / (name + ".py")).write_text(
            f"import taichi_forge as ti\n{imports}\n@ti.kernel\n"
            f"def {name}_k(x: ti.types.ndarray(dtype=ti.i32, ndim=1)):\n    x[0] = {expr}\n")
    after = tmp_path / "after"
    shutil.copytree(before, after)
    (after / "utility.py").write_text(textwrap.dedent(common).replace("+ 3", "+ 5"))
    export = textwrap.dedent("""
        import importlib, sys
        import taichi_forge as ti
        source, output, cache = sys.argv[1:]
        roots = [importlib.import_module(m) for m in ("left", "right", "unrelated")]
        ti.aot.export_package(roots, output, arch=["x64", "cuda", "vulkan"],
                              artifact_format="unified-bc-library", source_root=source, build_cache=cache)
    """)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    for src, dest in ((before, "original"), (after, "reference")):
        env["PYTHONPATH"] = os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])
        subprocess.run([sys.executable, "-B", "-c", export, str(src), str(tmp_path / dest),
                        str(tmp_path / (dest + "-cache"))], env=env, check=True)
    trial = Path(__file__).with_name("unified_helper_update.py")
    cmd = [sys.executable, "-B", str(trial), "--baseline", str(tmp_path / "original"),
           "--baseline-source", str(before), "--source", str(after), "--cache", str(tmp_path / "original-cache"),
           "--work-dir", str(tmp_path / "reverse")]
    def check(reference, output, success):
        completed = subprocess.run(cmd + ["--reference", str(tmp_path / reference), "--output", str(tmp_path / output)],
                                   env=env, capture_output=True, text=True)
        assert (completed.returncode == 0) == success, completed.stdout + completed.stderr
        assert (tmp_path / output).exists() == success
        return completed

    result = check("reference", "candidate", True)
    report = json.loads(result.stdout[result.stdout.index("\n{"):])
    assert set(report["affected_definitions"]) == {"left.left_k", "right.right_k"}
    assert report["producer"]["unified_root_emissions"] == 2
    assert report["entries"] == 3
    assert "differs from ordinary export" in check("original", "mismatch", False).stderr
    for reference in ("reference", "original"):
        root = tmp_path / reference
        with ZipFile(tmp_path / (reference + ".whl"), "w", ZIP_DEFLATED) as archive:
            for path in root.rglob("*"):
                if path.is_file():
                    archive.write(path, "engine/definitions/" + path.relative_to(root).as_posix())
            archive.writestr("engine/example.py", "")
    check("reference.whl", "wheel-candidate", True)
    assert "differs from reference wheel" in check("original.whl", "wheel-mismatch", False).stderr
    with (after / "unrelated.py").open("a") as f:
        f.write("\nlabel = 'new Host code'\n")
    assert "Module declarations changed" in check("reference", "mixed", False).stderr

    shutil.copyfile(before / "utility.py", after / "utility.py")
    kernel = after / "unrelated.py"
    kernel.write_text((before / kernel.name).read_text().replace("x[0] - 1", "x[0] - 2"))
    subprocess.run([sys.executable, "-B", "-c", export, str(after), str(tmp_path / "kernel-reference"),
                    str(tmp_path / "kernel-cache")], env=env, check=True)
    result = check("kernel-reference", "kernel-candidate", True)
    report = json.loads(result.stdout[result.stdout.index("\n{"):])
    assert report["kernel"] == "unrelated.unrelated_k"
    assert report["affected_definitions"] == [report["kernel"]]
    assert report["files_verified"] > 0
    (after / "utility.py").write_text(textwrap.dedent(common).replace("+ 3", "+ 5"))
    assert "standalone kernel edit must be isolated" in check("kernel-reference", "mixed-device", False).stderr
