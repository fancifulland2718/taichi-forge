"""Cross-process dependency proofs for unified incremental builds."""

import importlib.util
import json
import sys
from types import ModuleType

import pytest
import taichi_forge as ti


def test_dimension_projection_preserves_guards_paths_and_slots():
    from taichi_forge_build._unified_relink import _capture_signature

    def signature(order, *, path="cols", dtype="i32", dynamic=("rows", "cols")):
        fields = {"rows": ["dimension", "i32"], "cols": ["dimension", dtype],
                  "present": ["value", "bool"], "array": ["dense_field", "f32"]}
        maps = dict(functions=[], methods=[], used=[[n, fields[n]] for n in order],
                    capture_paths=[[n, [path if n == "cols" else n]] for n in order])
        return _capture_signature(dict(maps=maps, signature=dynamic))

    original = ["present", "rows", "cols", "array"]
    expected = signature(original)
    assert signature(["present", "cols", "rows", "array"]) == expected
    assert signature(["rows", "present", "cols", "array"]) != expected
    assert signature(["present", "array", "rows", "cols"]) != expected
    assert signature(original, path="other") != expected
    assert signature(original, dtype="i64") != expected
    assert signature(original, dynamic=("cols", "rows")) != expected


def test_legacy_projection_refreshes_only_edited_dependencies(monkeypatch):
    from taichi_forge_build import _unified_relink as linker

    records = dict(captures={"scope": {"peer": {"digest": "p"}, "caller": {"digest": "c"}}},
                   rejections={"scope": {"proof": {"variant": []}}})
    old = {"p": ["first", "peer", ["later"], []], "c": ["second", "caller", ["edited"], []],
           "proof:[]": ["third", "caller", ["edited"], None]}
    reads = []

    def project(scope, symbol, record, capture):
        reads.append(symbol)
        return [symbol, "peer" if symbol == "peer" else "caller",
                ["later" if symbol == "peer" else "edited"], [] if capture else None]

    monkeypatch.setattr(linker, "_dependency_row", project)
    rows = {}
    index = linker.dependency_index(records, previous=old, projected=rows, edited_helpers=["edited"])
    assert reads == ["caller", "proof"]
    assert index["rejected"]["edited"] == ["proof"]
    assert rows["p"] == old["p"]
    reads.clear()
    linker.dependency_index(records, previous=rows, edited_helpers=["later"])
    assert reads == ["peer"]


def test_qualified_capture_rechecks_slots_without_dynamic_lookup(tmp_path, monkeypatch):
    from taichi_forge.aot import _package_capture_cache as cache
    from taichi_forge.lang._definition import CallableDefinition

    path = tmp_path / "device_operands.py"
    path.write_text("""import taichi_forge as ti
@ti.func
def scale(x):
    return x * 2
@ti.func
def other(x):
    return x * 3
def caller(x):
    return ops.nested.scale(x)
def mixed(x):
    return ops.nested.scale(x) + ops.limit
""")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    device = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, device)
    spec.loader.exec_module(device)
    ops = ModuleType("device_ops")
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    ops.nested = device
    memo = {}
    definition = CallableDefinition(device.caller, is_class=False)
    calls = cache._module_calls(definition, "ops", memo)
    initial = cache._module_binding(ops, calls)
    monkeypatch.setattr(device, "scale", device.other)
    assert cache._module_binding(ops, calls) != initial
    monkeypatch.delattr(device, "scale")
    monkeypatch.setattr(device, "__getattr__", lambda name: pytest.fail(name), raising=False)
    with pytest.raises(cache.Unavailable, match="external module"):
        cache._module_binding(ops, calls)
    with pytest.raises(cache.Unavailable, match="external module"):
        cache._module_calls(CallableDefinition(device.mixed, is_class=False), "ops", memo)


def test_qualified_device_helper_edit_selects_only_its_caller(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    device = src / "device_math.py"
    caller = src / "device_caller.py"
    caller.write_text("""import taichi_forge as ti
import device_math as ops

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.value = scope.field(ti.i32, shape=())

    @ti.kernel
    def store(self, x: ti.i32):
        self.value[None] = x

    @ti.kernel
    def read(self) -> ti.i32:
        return ops.translate(self.value[None])
""")
    for name in (caller.stem, device.stem):
        monkeypatch.delitem(sys.modules, name, raising=False)

    def build(label, bias):
        device.write_text(f"""import taichi_forge as ti
@ti.func
def scale(x):
    return x * 2
@ti.func
def translate(x):
    return scale(x) + {bias}
""")
        index = tmp_path / ("fresh-cache" if label == "fresh" else "cache")
        recipe = FrozenBuildCache(index / "frozen", inputs=[src], toolchain=[], settings="qualified",
                                  unified_library=(src, index))
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(caller.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=recipe)
        finally:
            sys.modules.pop(caller.stem, None)
            sys.modules.pop(device.stem, None)
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.module(caller.stem).Model()
            model.store(7)
            assert model.read() == 14 + bias
        if label == "edited":
            stats = json.loads((index / "unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_helpers"] == ["device_math.translate"]
            assert stats["rebuilt_kernels"] == ["device_caller.Model.read"]
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    build("initial", 1)
    assert build("edited", 15) == build("fresh", 15)


def test_device_helper_extraction_and_rename_update_only_bound_callers(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    head = "import taichi_forge as ti\n"
    library = src / "helper_math.py"
    mixin = src / "helper_mixin.py"
    model = src / "helper_owner.py"
    root = src / "helper_root.py"
    root.write_text("import helper_owner\n")
    model.write_text(head + """from helper_mixin import Impl
@ti.data_oriented
class Model(Impl):
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.value = scope.field(ti.i32, shape=())

    @ti.kernel
    def store(self, x: ti.i32):
        self.value[None] = x

    @ti.kernel
    def read(self) -> ti.i32:
        return self.calculate(self.value[None])
""")

    def export(tag, extract):
        extra = "@ti.func\ndef triple(x):\n    y = x\n    for i in ti.static(range(2)):\n        y += x\n    return y\n" if extract else ""
        library.write_text(head + extra + "@ti.func\ndef bias(x):\n    y = x\n    if x < 0:\n        y = -x\n    return y + " + ("4" if extract else "1") + "\n")
        name = "triple_offset" if extract else "offset"
        imports = "bias, triple" if extract else "bias"
        value = "triple(x)" if extract else "x"
        mixin.write_text(head + f"""from helper_math import {imports}
class Impl:
    @ti.func
    def {name}(self, x):
        return bias({value})

    @ti.func
    def calculate(self, x):
        return self.{name}(x)
""")
        cache = tmp_path / ("reference" if tag == "fresh" else "cache")
        dest = tmp_path / tag
        ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=False)
        try:
            ti.aot.export_package(importlib.import_module(root.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache, files_only=True)
        finally:
            for path in src.glob("*.py"):
                sys.modules.pop(path.stem, None)
        if tag in ("edited", "reverted"):
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_kernels"] == ["helper_owner.Model.read"]
            assert stats["added_helpers"] == (["helper_math.triple", "helper_mixin.Impl.triple_offset"] if extract
                                               else ["helper_mixin.Impl.offset"])
        ti.reset()
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            instance = package.module(model.stem).Model()
            instance.store(7)
            assert instance.read() == (25 if extract else 8)
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    try:
        baseline = export("initial", False)
        assert export("edited", True) == export("fresh", True)
        # Exercise the inverse incremental edit even when a retained tree
        # could otherwise avoid running the producer altogether.
        (tmp_path / "initial").rename(tmp_path / "retired")
        assert export("reverted", False) == baseline
    finally:
        ti.reset()


def test_helper_declaration_proof_rejects_other_changes(tmp_path):
    from hashlib import sha256
    from taichi_forge_build._kernel_edits import helper_changes, private_helpers, source_bodies

    path = "library.py"
    initial = b"import taichi_forge as ti\nSTEP = 1\n@ti.func\ndef compute(x):\n    return x + STEP\n"
    scope, syntax = [], []
    before = source_bodies(initial, helper_scope=scope, syntax=syntax)
    last = dict(helper_scopes={path: scope}, projected_syntax={path: syntax},
                kernel_modules={path: [sha256(initial).hexdigest(), before]})

    def classify(raw):
        (tmp_path / path).write_bytes(raw)
        return helper_changes(tmp_path, [path], {path: sha256(raw).hexdigest()}, last)

    update = initial.replace(b"x + STEP", b"twice(x)") + b"\n@ti.func\ndef twice(x):\n    return 2 * x\n"
    assert classify(update.replace(b"STEP = 1", b"STEP = 9")) is None
    assert classify(update.replace(b"twice(x):", b"twice(x=setup()):")) is None
    assert classify(update + b"from plugin import other\n") is None
    names = classify(update)
    assert names == dict(helpers=["library.compute"], added=["library.twice"], removed=[])
    paths = {"library": {"path": path}, "reader": {"path": "reader.py"}}
    report = dict(visited=list(paths), missing_modules=paths, wildcard_import_sites=[])
    manifest = dict(sources=paths, dependencies=report)
    reader = tmp_path / "reader.py"
    reader.write_text("def other(x): return x.twice()\n")
    assert not private_helpers(tmp_path, manifest, names)
    reader.write_text("def other(x): return x + 2\n")
    assert private_helpers(tmp_path, manifest, names)
    scope.pop()  # Legacy receipts have no proof for helper additions.
    assert classify(update) is None


def test_retained_export_restores_the_incremental_baseline(tmp_path, monkeypatch):
    import subprocess

    from taichi_forge_build import FrozenBuildCache, publish_indexed_library
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    helper = src / "switch_ops.py"
    for name, expr in (("switch_first", "adjust(x)"), ("switch_second", "adjust(x) * 2"),
                       ("switch_peer", "x - 1")):
        (src / (name + ".py")).write_text(
            "import taichi_forge as ti\nfrom switch_ops import adjust\n"
            "@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n    return " + expr + "\n"
        )

    def export(label, offset, directory=cache):
        helper.write_text("import taichi_forge as ti\n@ti.func\ndef adjust(x):\n    return x + " + str(offset) + "\n")
        modules = [importlib.import_module(name) for name in ("switch_first", "switch_second", "switch_peer")]
        recipe = FrozenBuildCache(directory / "frozen", inputs=[src], toolchain=[], settings="switch",
                                  unified_library=(src, directory))
        dest = tmp_path / label
        try:
            ti.aot.export_package(modules, dest, arch=["x64"], source_root=src, files_only=True,
                                  artifact_format="unified-bc-library", build_cache=recipe)
        finally:
            for path in src.glob("*.py"):
                sys.modules.pop(path.stem, None)
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    original = export("original", 1)
    peer = src / "switch_peer.py"
    standalone = peer.read_text()
    peer.write_text(standalone + "@ti.kernel\ndef via(x: ti.i32) -> ti.i32:\n    return adjust(x) + 10\n")
    export("joined", 1)
    report = cache / "unified/latest.json"
    assert json.loads(report.read_bytes())["produce"]["rebuilt_kernel"] == "switch_peer.via"
    export("shared", 3)
    stats = json.loads(report.read_bytes())["produce"]
    assert stats["value_function_emissions"] == 1 and not stats["unified_root_emissions"]
    peer.write_text(standalone)
    assert export("changed", 3) != original
    stats = json.loads(report.read_bytes())["produce"]
    assert stats["rebuilt_public_root"] == "switch_peer" and not stats["unified_root_emissions"]
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("rollback launched a worker"))
        assert export("rollback", 1) == original
    edited = export("edited", 7)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["rebuilt_helpers"] == ["switch_ops.adjust"]
    # The unchanged scalar ABI permits an implementation-only replacement.
    assert stats["standalone_value_functions"] == ["switch_ops.adjust"]
    assert stats["value_function_emissions"] == 1
    assert not stats["rebuilt_kernels"] and not stats["unified_root_emissions"]
    clean = export("clean", 7, tmp_path / "fresh")
    # A clean build embeds the new helper directly. Incremental delivery
    # routes the original symbols to that same typed implementation.
    import hashlib
    import zipfile
    from pathlib import Path

    def entries(files):
        rows = json.loads(files[Path("package.json")])["base"]["entries"]
        return {row["definition"]: symbol for symbol, row in rows.items()}

    callers = {"switch_first.run", "switch_second.run"}
    assert entries(edited) == entries(original)
    assert entries(clean).keys() == entries(edited).keys() == callers | {"switch_peer.run"}
    assert entries(clean)["switch_peer.run"] == entries(edited)["switch_peer.run"]
    with zipfile.ZipFile(tmp_path / "edited/code.tcm") as incremental, zipfile.ZipFile(
            tmp_path / "clean/code.tcm") as fresh:
        name = "switch_ops.adjust"
        (abi, digest), = json.loads(incremental.read("value_implementations.json"))[name].items()
        body = incremental.read("value_functions/" + digest + ".bc")
        assert hashlib.sha256(body).hexdigest() == digest
        routes = json.loads(incremental.read("value_routes.json"))[name][abi]
        assert list(routes.values()) == [sorted(entries(edited)[k] for k in callers)]
        direct = json.loads(fresh.read("value_routes.json"))[name][abi]
        assert direct == {digest: sorted(entries(clean)[k] for k in callers)}
    # Reconstruct the same evolving relation from the distribution alone.
    previous = None
    selected, peer_units = {}, set()
    for name, expected in (("original", 6), ("joined", 6), ("shared", 8), ("changed", 8),
                           ("rollback", 6), ("edited", 12), ("clean", 12)):
        target = tmp_path / ("indexed-" + name)
        publish_indexed_library(tmp_path / name, target, previous=previous)
        library = open_indexed_library(target)
        joined = name in ("joined", "shared")
        users = callers | ({"switch_peer.via"} if joined else set())
        assert set(library.consumers("switch_ops.adjust")) == users
        assert set().union(*library.source_consumers("switch_ops.adjust").values()) == users
        (peer_impl,) = library.implementations("switch_peer.run").values()
        peer_units.add(peer_impl["unit"])
        selected[name] = {call["selected"] for user in users for row in library.implementations(user).values()
                          for call in row["calls"] if call["helper"] == "switch_ops.adjust"}
        with Runtime("cpu") as runtime, load_package(runtime, target) as package:
            assert package.module("switch_first").run(5) == expected
            assert package.module("switch_second").run(5) == 2 * expected
            other = package.module("switch_peer")
            assert other.run(5) == 4 and hasattr(other, "via") == joined
            if joined:
                assert other.via(5) == 10 + expected
        previous = target
    assert len(peer_units) == 1
    assert selected["original"] == selected["joined"] == selected["rollback"]
    assert selected["changed"] == selected["shared"] != selected["original"]
    assert selected["edited"] == selected["clean"] == {digest}

    for name, expected in (("rollback", 6), ("edited", 12), ("clean", 12)):
        with Runtime("cpu") as runtime, load_package(runtime, tmp_path / name) as package:
            assert package.module("switch_first").run(5) == expected
            assert package.module("switch_second").run(5) == 2 * expected
            assert package.module("switch_peer").run(5) == 4
