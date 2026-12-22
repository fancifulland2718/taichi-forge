"""Cross-process dependency proofs for unified incremental builds."""

import importlib.util
import json
import sys
from types import ModuleType

import pytest
import taichi_forge as ti


def test_borrowed_producer_records_survive_aliases_and_projection_upgrade():
    from types import SimpleNamespace
    from taichi_forge.aot._package_build_cache import PackageBuildCache
    from taichi_forge.lang._build_cache import value_digest

    cache = PackageBuildCache.__new__(PackageBuildCache)
    cache.objects, cache.entry_projections, cache.entry_projection_hits = {}, {}, 0
    entry = dict(symbol="k", definition="f", definitions=["f"])
    payload = ("native", entry, {"contract": {"groups": {"g": "layout"}}})
    obj = dict(payload=payload, digest=value_digest(("object", payload)))
    cache.remember_projection("p", entry, {}, 1)
    projection = cache.entry_projections.pop("p")
    del projection["symbol"]
    cache.previous = dict(objects={"object": obj}, entry_projections={"p": projection})
    baseline = json.dumps(cache.previous)
    module = SimpleNamespace(_aot_builder=SimpleNamespace(_restore_build_object=lambda *_: True),
                             _component_entries={}, _exported_kernels={}, _content=[])
    cache.restore_object("object", module)["definitions"].append("alias")
    module._component_entries["k"]["contract"]["groups"].clear()
    cache.previous_projection("p")[0]["definitions"].append("alias")
    assert cache.entry_projections["p"]["symbol"] == "k"
    assert json.dumps(cache.previous) == baseline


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


def test_selected_producer_requires_known_origins_and_unloaded_application(tmp_path, monkeypatch):
    from taichi_forge_build._kernel_update import _producer_roots

    root = tmp_path / "app"
    root.mkdir()
    path = root / "mathlib.py"
    path.write_text("raise RuntimeError('unexpected import')")
    origins = {"mathlib": {"path": "mathlib.py"}}
    names = ["mathlib"]
    local = ["mathlib", "caller"]
    for name in local:
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert _producer_roots(root, names, origins, local) == [("mathlib", str(path))]
    assert _producer_roots(root, names, {}, local) is None
    outside = tmp_path / "other.py"
    outside.touch()
    assert _producer_roots(root, names, {"mathlib": {"path": "../other.py"}}, local) is None
    monkeypatch.setitem(sys.modules, "caller", ModuleType("caller"))
    assert _producer_roots(root, names, origins, local) is None


def test_qualified_device_helper_edit_selects_only_its_caller(tmp_path, monkeypatch, capfd):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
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
            assert "discover selected declarations in isolated linker" in capfd.readouterr().err
            assert stats["rebuilt_helpers"] == ["device_math.translate"]
            assert stats["rebuilt_kernels"] == ["device_caller.Model.read"]
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    build("initial", 1)
    assert build("edited", 15) == build("fresh", 15)


def test_caller_proof_rejects_changes_outside_the_edited_helper():
    from types import SimpleNamespace
    from taichi_forge_build._kernel_update import _check_independent_callers

    name = "peer.apply"
    deps = dict(users={}, missing={}, imports={"before": [], "after": []})

    def view(symbol, *, offset="unchanged", captures=()):
        uses = [["scale", ["mathlib", "scale", symbol]], ["offset", ["mathlib", "offset", offset]]]
        entry = dict(symbol=symbol, definition=name, definitions=[name],
                     captures=captures, dependencies=dict(functions=uses))
        return SimpleNamespace(manifest=dict(entries={symbol: entry}, entry_families={}), index=dict(members={}))

    def check(current):
        _check_independent_callers(view("before"), current, deps, deps, {name}, ["mathlib.scale"])

    check(view("after"))
    with pytest.raises(ValueError, match="Changed independent caller binding"):
        check(view("after", offset="changed"))
    with pytest.raises(ValueError, match="captured resources"):
        check(view("after", captures=["bias"]))
    with pytest.raises(ValueError, match="rejected configurations"):
        deps["missing"]["proof"] = name
        check(view("after"))


@pytest.mark.parametrize("edit_helper", [False, True])
def test_imported_method_adds_a_field_without_recompiling_its_module(tmp_path, monkeypatch, capfd, edit_helper):
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    source = tmp_path / "src"
    source.mkdir()
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    device = source / "shared_meter.py"
    roots = ("meter_left", "meter_right")
    (source / "meter_left.py").write_text("from shared_meter import Meter\n")
    for name in (*roots, device.stem, "meter_math"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    step = int(edit_helper)

    def build(label, read_bias, cache):
        (source / "meter_math.py").write_text(f"""import taichi_forge as ti
@ti.func
def adjust(x):
    return x + {step if read_bias else 0}, x
""")
        (source / "meter_right.py").write_text("""import taichi_forge as ti
from shared_meter import Meter
from meter_math import adjust

@ti.kernel
def scaled(x: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    x[0], x[1] = adjust(x[0])
""")
        device.write_text(f"""import taichi_forge as ti
from meter_math import adjust

@ti.data_oriented
class Meter:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.i32, shape=())
        scope.out = scope.field(ti.i32, shape=())

    @ti.kernel
    def apply(self):
        x, _ = adjust(3)
        self.out[None] = x{" + self.bias[None]" if read_bias else ""}

    @ti.kernel
    def read(self) -> ti.i32:
        return self.out[None]
""")
        out = tmp_path / label
        try:
            modules = [importlib.import_module(name) for name in roots]
            ti.aot.export_package(modules, out, arch=["x64"], source_root=source,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            for name in (*roots, device.stem, "meter_math"):
                sys.modules.pop(name, None)
        return {f.relative_to(out): f.read_bytes() for f in out.rglob("*") if f.is_file()}

    cache = tmp_path / "cache"
    build("base", False, cache)
    capfd.readouterr()
    edited = build("edited", True, cache)
    log = capfd.readouterr().err
    assert log.count("[AOT incremental] build selected definitions") == 1
    assert "entry scope insufficient" not in log
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    if edit_helper:
        assert "discover selected declarations in isolated linker" in log
        assert stats["rebuilt_helpers"] == ["meter_math.adjust"]
        assert set(stats["rebuilt_kernels"]) == {"shared_meter.Meter.apply", "meter_right.scaled"}
    else:
        assert stats["rebuilt_kernel"] == "shared_meter.Meter.apply"
    assert stats["unified_root_emissions"] == stats["entry_projection_records"] == 1 + step
    assert edited == build("clean", True, tmp_path / "independent")
    after = open_indexed_library(tmp_path / "edited")
    before = open_indexed_library(tmp_path / "base")
    assert before.implementations("shared_meter.Meter.read") == after.implementations("shared_meter.Meter.read")
    with Runtime("cpu") as rt, load_package(rt, tmp_path / "edited") as package:
        import numpy as np

        data = np.array([6, 0], np.int32)
        package.module("meter_right").scaled(data)
        rt.wait()
        assert data.tolist() == [6 + step, 6]
        first, second = (package.module(name).Meter() for name in roots)
        first.bias[None], second.bias[None] = 4, 8
        first.apply()
        second.apply()
        assert (first.read(), second.read()) == (7 + step, 11 + step)
        bias = first.bias
        del first.bias
        with pytest.raises(AttributeError, match="bias"):
            first.apply()
        first.bias = bias
        first.apply()
        assert (first.read(), second.read()) == (7 + step, 11 + step)


def test_partial_module_roots_keep_the_original_helper_role(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime, load_package

    source = tmp_path / "src"
    source.mkdir()
    monkeypatch.syspath_prepend(str(source))
    helper = source / "shared_math.py"
    roots = ("client_a", "client_b")
    for name in (*roots, helper.stem):
        monkeypatch.delitem(sys.modules, name, raising=False)

    def build(label, step, cache):
        helper.write_text(f"""import taichi_forge as ti
@ti.func
def adjust(x):
    return x + {step}, x
""")
        for root in roots:
            (source / (root + ".py")).write_text(f"""import taichi_forge as ti
from shared_math import adjust

@ti.data_oriented
class Counter:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.i32, shape=())

    @ti.kernel
    def value(self) -> ti.i32:
        x, _ = adjust(7)
        return x{" + self.bias[None]" if step else ""}
""")
        path = tmp_path / label
        try:
            modules = [importlib.import_module(name) for name in roots]
            ti.aot.export_package(modules, path, arch=["x64"], source_root=source,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            for name in (*roots, helper.stem):
                sys.modules.pop(name, None)
        return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}

    cache = tmp_path / "cache"
    build("base", 0, cache)
    updated = build("updated", 1, cache)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert set(stats["rebuilt_modules"]) == {*roots, helper.stem}
    assert updated == build("clean", 1, tmp_path / "independent")
    with Runtime("cpu") as rt, load_package(rt, tmp_path / "updated") as package:
        for index, name in enumerate(roots):
            counter = package.module(name).Counter()
            counter.bias[None] = index
            assert counter.value() == 8 + index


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

    from taichi_forge_build import FrozenBuildCache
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
    export("edited", 7)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["rebuilt_helpers"] == ["switch_ops.adjust"]
    # The unchanged scalar ABI permits an implementation-only replacement.
    assert stats["standalone_value_functions"] == ["switch_ops.adjust"]
    assert stats["value_function_emissions"] == 1
    assert not stats["rebuilt_kernels"] and not stats["unified_root_emissions"]
    export("clean", 7, tmp_path / "fresh")
    # A clean build embeds the new helper directly. Incremental delivery
    # routes the original symbols to that same typed implementation.
    import hashlib
    import zipfile

    def entries(name):
        rows = open_indexed_library(tmp_path / name).unified_document()["base"]["entries"]
        return {row["definition"]: symbol for symbol, row in rows.items()}

    callers = {"switch_first.run", "switch_second.run"}
    assert entries("edited") == entries("original")
    assert entries("clean").keys() == entries("edited").keys() == callers | {"switch_peer.run"}
    assert entries("clean")["switch_peer.run"] == entries("edited")["switch_peer.run"]
    with zipfile.ZipFile(tmp_path / "edited/code.tcm") as incremental, zipfile.ZipFile(
            tmp_path / "clean/code.tcm") as fresh:
        name = "switch_ops.adjust"
        (abi, digest), = json.loads(incremental.read("value_implementations.json"))[name].items()
        body = incremental.read("value_functions/" + digest + ".bc")
        assert hashlib.sha256(body).hexdigest() == digest
        routes = json.loads(incremental.read("value_routes.json"))[name][abi]
        assert list(routes.values()) == [sorted(entries("edited")[k] for k in callers)]
        direct = json.loads(fresh.read("value_routes.json"))[name][abi]
        assert direct == {digest: sorted(entries("clean")[k] for k in callers)}
    # Reconstruct the same evolving relation from the distribution alone.
    selected, peer_units = {}, set()
    for name, expected in (("original", 6), ("joined", 6), ("shared", 8), ("changed", 8),
                           ("rollback", 6), ("edited", 12), ("clean", 12)):
        target = tmp_path / name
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
    assert len(peer_units) == 1
    assert selected["original"] == selected["joined"] == selected["rollback"]
    assert selected["changed"] == selected["shared"] != selected["original"]
    assert selected["edited"] == selected["clean"] == {digest}


@pytest.mark.parametrize("edit_caller", [False, True])
def test_rebuild_array_method_after_standalone_edit_once(tmp_path, monkeypatch, capfd, edit_caller):
    import numpy as np
    from taichi_forge_build import export_indexed_library
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    (src / "fixed.py").write_text("import taichi_forge as ti\n@ti.kernel\ndef fixed(x: ti.f32) -> ti.f32:\n    return x\n")
    modules = ["forecast", "fixed"]

    def build(label, delta, extra="", directory=cache, *, spare=False):
        field = "        scope.spare = scope.field(ti.f32, shape=self.n)" if spare else ""
        (src / "forecast.py").write_text(f"""import taichi_forge as ti
@ti.func
def gain(x):
    return x + {delta}.0

@ti.data_oriented
class Batch:
    def __init__(self, n=5):
        scope = ti.experimental.ResourceScope(self)
        self.n = n
        scope.dim("n")
        scope.values = scope.field(ti.f32, shape=self.n)
{field}

    @ti.kernel
    def step(self, x: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in self.values:
            self.values[i] += gain(x[i]){extra}

@ti.kernel
def peer(x: ti.f32) -> ti.f32:
    return gain(x)
""")
        out = tmp_path / label
        export_indexed_library(modules, out, source_root=src, arch=["x64"], build_cache=directory,
                               distribution=dict(name="prediction.engine", default=modules[0], exports=modules))
        return open_indexed_library(out)

    build("initial", 1)
    prior = build("relinked", 3)
    assert json.loads((cache / "unified/latest.json").read_bytes())["produce"]["value_function_emissions"] == 1
    capfd.readouterr()
    extra = " + 2.0" if edit_caller else ""
    if edit_caller:
        updated = build("edited", 3, extra)
        # The final cache statistics omit failed attempts in a narrower scope.
        log = capfd.readouterr().err
        assert log.count("emitted=1") == 1 and "entry scope insufficient" not in log
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["rebuilt_kernel"] == "forecast.Batch.step"
        assert prior.implementations("forecast.peer") == updated.implementations("forecast.peer")
        cold = build("clean", 3, extra, tmp_path / "fresh")
        assert updated.implementations("forecast.Batch.step") == cold.implementations("forecast.Batch.step")
    # A layout-only edit must restore both callers, even if neither
    # has been rebuilt since the independent function was published.
    capfd.readouterr()
    build("extended", 3, extra, spare=True)
    log = capfd.readouterr().err
    assert "emitted=1" not in log and "entry scope insufficient" not in log
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["unified_capture_restores"] == 2 and stats["unified_root_emissions"] == 0
    build("reference", 3, extra, tmp_path / "independent", spare=True)

    def files(name):
        root = tmp_path / name
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    assert files("extended") == files("reference")
    bonus = 2 if edit_caller else 0
    for name in (("edited", "clean") if edit_caller else ()) + ("extended", "reference"):
        with Runtime("cpu") as rt, load_package(rt, tmp_path / name) as pkg:
            engine = pkg.module("forecast")
            first, second = engine.Batch(), engine.Batch(2)
            if name in ("extended", "reference"):
                first.spare[4] = 23
                assert second.spare[1] == 0
            first.step(np.full(5, 7, np.float32))
            second.step(np.full(2, 4, np.float32))
            rt.wait()
            if name in ("extended", "reference"):
                assert first.spare[4] == 23
            assert (first.values[4], second.values[1], engine.peer(2.0)) == (10 + bonus, 7 + bonus, 5)


def test_published_function_checks_source_and_all_selected_variants(tmp_path):
    from contextlib import ExitStack
    import zipfile
    from taichi_forge.aot._package_helper_relink import HelperRelinker, value_proof

    ref = ("ops", "gain", "revision")
    variants = {"f32": "a" * 64, "i32": "b" * 64}
    proof = value_proof(ref, "syntax", variants)
    with zipfile.ZipFile(tmp_path / "baseline.tcm", "w") as archive:
        archive.writestr("value_implementations.json", json.dumps({"ops.gain": variants}))

    def lookup(saved, syntax="syntax", current=ref):
        with ExitStack() as files:
            linker = HelperRelinker(tmp_path, {}, files, value_proofs={"ops.gain": saved})
            linker._reuse_published(current, syntax)
            return linker.compiled

    assert not lookup(None)
    assert not lookup(proof, "new syntax")
    assert not lookup(proof, current=("ops", "gain", "new revision"))
    assert not lookup(value_proof(ref, "syntax", dict(variants, i32="c" * 64)))
    assert not lookup(value_proof(ref, "syntax", {"f32": variants["f32"]}))
    assert lookup(proof) == {(ref, "syntax", abi): unit for abi, unit in variants.items()}


def test_relinked_dependency_proof_requires_the_same_typed_calls():
    from types import SimpleNamespace
    from taichi_forge_build._helper_relink import _same_call_dependencies

    def view(**kwargs):
        row = dict(helper="ops.gain", signature="f32", original="new", selected="new")
        row.update(kwargs)
        library = SimpleNamespace(implementations=lambda name, symbol: {symbol: {"calls": [row]}})
        return SimpleNamespace(library=library, index={"version": 5})

    def entry(version, alias="gain", methods=()):
        return dict(definition="m.run", symbol="key", dependencies=dict(
            functions=[[alias, ["ops", "gain", version]]], methods=methods))

    old = view(original="old")
    left, right = entry("before"), entry("after")
    assert _same_call_dependencies(old, view(), left, right, set())
    assert not _same_call_dependencies(view(), view(), left, right, set())
    for other in (view(signature="i32"), view(helper="other.gain"), view(selected="changed", original="changed")):
        assert not _same_call_dependencies(old, other, left, right, set())
    for other in (entry("after", "different"), entry("after", methods=[["f", ["ops", "gain", "after"]]])):
        assert not _same_call_dependencies(old, view(), left, other, set())


def test_rejoining_callers_store_only_the_selected_body(tmp_path):
    import zipfile

    from taichi_forge_build import export_indexed_library
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    src = tmp_path / "src"
    src.mkdir()
    modules = ["gain_first", "gain_second"]
    helper = "gain_ops.gain"
    cache = tmp_path / "cache"

    def build(label, offset, left, right):
        (src / "gain_ops.py").write_text(
            f"import taichi_forge as ti\n@ti.func\ndef gain(x):\n    return x + {offset}\n")
        for module, use in zip(modules, [left, right]):
            expr = "gain(x)" if use else "x - 1"
            (src / (module + ".py")).write_text(
                "import taichi_forge as ti\nfrom gain_ops import gain\n"
                f"@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n    return {expr}\n")
        out = tmp_path / label
        export_indexed_library(modules, out, source_root=src, arch=["x64"], build_cache=cache,
                               distribution=dict(name="gain", default=modules[0], exports=modules))
        lib = open_indexed_library(out)
        users = {m + ".run" for m, active in zip(modules, [left, right]) if active}
        assert set(lib.consumers(helper)) == users
        calls = [call for name in users for row in lib.implementations(name).values() for call in row["calls"]]
        selected, = {call["selected"] for call in calls}
        slots = {call["original"] for call in calls}
        with zipfile.ZipFile(out / "code.tcm") as archive:
            copies = [p for p in archive.namelist() if p.endswith("/" + selected + ".bc")]
            assert len(copies) == 1
            assert all(lib.storage(name)["units"][selected] == copies[0] for name in users)
            assert not any("code_units/" + slot + ".bc" in archive.namelist() for slot in slots - {selected})
            assert bool(json.loads(archive.read("value_implementations.json"))) == (slots != {selected})
        with Runtime("cpu") as rt, load_package(rt, out) as package:
            for module, active in zip(modules, [left, right]):
                assert package.module(module).run(5) == (5 + offset if active else 4)
        return slots, selected

    first, _ = build("original", 1, True, False)
    _, new = build("edit", 2, True, False)
    assert build("join", 2, True, True) == (first | {new}, new)
    assert build("leave", 2, False, True) == ({new}, new)
    build("next", 3, False, True)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["value_function_emissions"] == 1 and not stats["unified_root_emissions"]


def test_slice_cache_reuses_only_the_selected_digest(tmp_path):
    import hashlib
    import zipfile
    from taichi_forge.aot._unified_package import _CompressedMembers, _pin_baseline, _write_units

    bodies = tmp_path / "bodies"
    bodies.mkdir()
    (bodies / "units.bin").write_bytes(b"")
    source = tmp_path / "prior.tcm"
    data = b"BC\xc0\xdebody"
    key = hashlib.sha256(data).hexdigest()
    missing, unrelated = "a" * 64, "b" * 64
    (bodies / "units.index").write_text(key + " baseline\n")
    for payload in (data, data + b"!"):
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("value_functions/" + key + ".bc", payload)
            archive.writestr("value_functions/" + unrelated + ".bc", b"ignored")
            archive.writestr("value_implementations.json", json.dumps({"f": {"x": key, "y": missing}}))
        assert _pin_baseline(source, hashlib.sha256(source.read_bytes()).hexdigest(), tmp_path)
        name = "code_units/" + key + ".bc"
        assert (bodies / "baseline-members.index").read_text().splitlines() == [name]
        with zipfile.ZipFile(tmp_path / "baseline.tcm") as prior, zipfile.ZipFile(tmp_path / "out", "w") as out:
            baseline = _CompressedMembers(prior)
            if payload == data:
                _write_units(out, bodies, baseline, {}, {"entries": {}})
                assert out.read(name) == data
            else:
                with pytest.raises(ValueError, match="Invalid unified LLVM unit"):
                    _write_units(out, bodies, baseline, {}, {"entries": {}})


def test_retiring_a_typed_body_requires_every_importing_symbol():
    from taichi_forge_build._value_functions import superseded_units

    roots = {"a": "shared", "b": "shared", "c": "other"}
    imports = {"shared": ["old"], "other": []}
    routes = {"left": {"abi": {"old": ["a"]}}, "right": {"abi": {"old": ["b"]}}}
    overrides = {"left": {"abi": "new"}}
    assert not superseded_units(roots, imports, routes, overrides)
    overrides["right"] = {"abi": "second"}
    assert superseded_units(roots, imports, routes, overrides) == {"old"}
    assert not superseded_units(roots, {"shared": ["old"]}, routes, overrides)
    assert not superseded_units(roots, dict(imports, other=["old"]), routes, overrides)
    assert not superseded_units(roots, dict(imports, shared=[]), routes, overrides)
    assert not superseded_units(dict(roots, d="old"), dict(imports, old=[]), routes, overrides)


@pytest.mark.parametrize("edit_peer", [True, False])
def test_mixed_edit_restores_the_library_after_history_eviction(tmp_path, monkeypatch, edit_peer):
    import zipfile

    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    helper = src / "blend_math.py"
    peer = src / "blend_peer.py"
    names = ("blend_first", "blend_second", peer.stem)
    for factor, module in enumerate(names[:2], 1):
        (src / (module + ".py")).write_text(
            "import taichi_forge as ti\nfrom blend_math import adjust\n"
            "@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n"
            f"    return adjust(x) * {factor}\n"
        )

    def inventory(directory):
        return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}

    # Return to the original via a real kernel + helper rebuild. A retained
    # output hit would hide any dependence on intermediate archive order.
    previous = None
    for i, (offset, delta) in enumerate(((1, 1), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (1, 1))):
        if not edit_peer:
            delta = 1
        helper.write_text("import taichi_forge as ti\n@ti.func\ndef adjust(x):\n"
                          f"    return x + {offset}\n")
        peer.write_text("import taichi_forge as ti\n@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n"
                        f"    return x - {delta}\n")
        recipe = FrozenBuildCache(cache / "frozen", inputs=[src], toolchain=[], settings="blend",
                                  unified_library=(src, cache))
        output = tmp_path / str(i)
        try:
            modules = [importlib.import_module(name) for name in names]
            ti.aot.export_package(modules, output, arch=["x64"], source_root=src, files_only=True,
                                  artifact_format="unified-bc-library", build_cache=recipe)
        finally:
            for name in (*names, helper.stem):
                sys.modules.pop(name, None)
        library = open_indexed_library(output)
        with zipfile.ZipFile(output / "code.tcm") as archive:
            assert archive.namelist()[-2:] == ["value_implementations.json", "entry_imports.json"]
            (row,) = library.implementations("blend_first.run").values()
            (call,) = row["calls"]
            original_member = "code_units/" + call["original"] + ".bc"
            assert (original_member in archive.namelist()) == (offset == 1)
            assert len([n for n in archive.namelist() if n.startswith("value_functions/")]) == int(offset != 1)
            assert call["selected"] in library.storage("blend_second.run")["units"]
        users = library.consumers("blend_math.adjust")
        if previous is None:
            original, callers = inventory(output), users
            previous = output
            continue
        assert users == callers
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["standalone_value_functions"] == ["blend_math.adjust"]
        assert stats["value_function_emissions"] == 1
        assert stats["unified_root_emissions"] == int(edit_peer and i in (1, 6))
        packet = tmp_path / f"{i}.upd"
        installed = tmp_path / f"installed-{i}"
        library.write_update(previous, packet)
        open_indexed_library(previous).apply_update(packet, installed)
        assert inventory(installed) == inventory(output)
        with Runtime("cpu") as runtime, load_package(runtime, installed) as package:
            assert [package.module(name).run(8) for name in names] == [
                8 + offset, 2 * (8 + offset), 8 - delta]
        previous = installed
    assert inventory(previous) == original


def test_signature_types_follow_the_last_use_without_reopening_unchanged_slots():
    from types import SimpleNamespace
    from taichi_forge_build._unified_relink import _signature_records

    def sig(name):
        return f"signatures/{name}.json"

    def types(*keys):
        return {sig("parameters/" + key) for key in keys}

    def read(name):
        opened.append(name)
        return json.dumps({"parameter_types": table[name]})

    table = {sig("a"): ["x", "y"], sig("b"): ["y"], sig("c"): ["z"]}
    members = {sig("a"), sig("b")} | types("x", "y")
    old = SimpleNamespace(index={"members": members}, read=read)
    part = SimpleNamespace(read=read)
    for target, expected, reads in (("bab", "xy", ""), ("bac", "xyz", "c"),
                                    ("bc", "yz", "bc"), ("b", "y", "b"), ("", "", "")):
        opened = []
        before, after = _signature_records(old, part, [{"value": key} for key in target])
        assert before == members
        assert after == {sig(key) for key in target} | types(*expected)
        assert opened == [sig(key) for key in reads]


def test_unified_signature_dictionary_resolves_only_selected_types(tmp_path, monkeypatch):
    from copy import deepcopy
    import hashlib
    import zipfile

    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "slot_order.py"
    path.write_text(
        "import taichi_forge as ti\n"
        "@ti.kernel\ndef diff(a: ti.i32, b: ti.i32) -> ti.i32:\n    return a - b\n"
        "@ti.kernel\ndef scale(a: ti.i32, b: ti.f32) -> ti.f32:\n    return a * b\n"
    )
    out = tmp_path / "out"
    try:
        ti.aot.export_package(importlib.import_module(path.stem), out, arch=["x64"], source_root=src,
                              artifact_format="unified-bc-library", build_cache=tmp_path / "cache")
    finally:
        sys.modules.pop(path.stem, None)
    with Runtime("cpu") as rt, load_package(rt, out) as package:
        assert package.host.diff(9, 4) == 5
        assert package.host.scale(3, 2.5) == 7.5
        assert package.host.diff(4, 9) == -5
    with zipfile.ZipFile(out / "code.tcm") as archive:
        content = {key: archive.read(key) for key in archive.namelist()}
    index = json.loads(content["unified_llvm.json"])
    members = index["members"]
    abi = json.loads(content[members["unified_abi.json"]])
    by_slots = {}
    for row in abi:
        signature = "signatures/" + row["value"] + ".json"
        data = json.loads(content[members[signature]])
        by_slots[tuple(data["arguments"])] = row["key"], signature, data
    diff, _, same = by_slots[0, 0]
    scale, _, mixed = by_slots[0, 1]
    assert same["parameter_types"] == mixed["parameter_types"][:1]
    assert len([k for k in members if k.startswith("signatures/parameters/")]) == 2
    parameter = "signatures/parameters/" + mixed["parameter_types"][1] + ".json"
    for damage in ("missing", "changed", "redirect", "slot"):
        damaged = tmp_path / (damage + ".tcm")
        files = dict(content)
        table = deepcopy(index)
        if damage == "missing":
            del files[members[parameter]]
        elif damage == "changed":
            files[members[parameter]] = b"{}"
        elif damage == "redirect":
            table["members"][parameter] = members["signatures/parameters/" + same["parameter_types"][0] + ".json"]
        else:
            raw = json.dumps(dict(mixed, arguments=[0, -1])).encode()
            digest = hashlib.sha256(raw).hexdigest()
            table["members"]["signatures/" + digest + ".json"] = "records/" + digest
            files["records/" + digest] = raw
            rows = [dict(row, value=digest) if row["key"] == scale else row for row in abi]
            raw = json.dumps(rows).encode()
            key = "records/" + hashlib.sha256(raw).hexdigest()
            files[key] = raw
            table["members"]["unified_abi.json"] = key
        files["unified_llvm.json"] = json.dumps(table).encode()
        with zipfile.ZipFile(damaged, "w") as archive:
            for member, raw in files.items():
                archive.writestr(member, raw)
        with Runtime("cpu") as rt, rt.load_module(damaged) as module:
            module.kernel(diff)
            with pytest.raises(RuntimeError, match="unified|Unified"):
                module.kernel(scale)


def test_mixed_edit_requires_complete_post_link_coverage(tmp_path):
    from taichi_forge_build._numerical_slice import NeedsCallerBuild
    from taichi_forge_build._value_functions import ValueEdits

    compiled = {"ops.add": {"i32": b"body"}}
    for table, excluded in (({}, ()), ({"ops.add": {"i64": []}}, ()), (compiled, ["ops.add"])):
        with pytest.raises(NeedsCallerBuild):
            ValueEdits(tmp_path, compiled, excluded).bind({}, table, {})


def test_cross_module_import_relinks_only_the_changed_caller(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    source, cache = tmp_path / "src", tmp_path / "cache"
    source.mkdir()
    monkeypatch.syspath_prepend(str(source))
    header = "import taichi_forge as ti\n"
    kernel = "@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n    return "
    (source / "primary.py").write_text(header + "from offsets import adjust\n" + kernel + "adjust(x)\n")
    sibling = "@ti.kernel\ndef unchanged(x: ti.i32) -> ti.i32:\n    return x * 7\n"
    shared = "offsets.adjust"

    def export(label, offset, joined, directory=cache):
        (source / "offsets.py").write_text(header + f"@ti.func\ndef adjust(x):\n    return x + {offset}\n")
        use = "from offsets import adjust as delta\n" if joined else ""
        expr = "delta(x)" if joined else "x"
        (source / "secondary.py").write_text(header + use + sibling + kernel + expr + " * 3\n")
        recipe = FrozenBuildCache(directory / "frozen", inputs=[source], toolchain=[], settings="calls",
                                  unified_library=(source, directory))
        out = tmp_path / label
        try:
            modules = [importlib.import_module(name) for name in ("primary", "secondary")]
            doc = ti.aot.export_package(modules, out, arch=["x64"], source_root=source, files_only=not joined,
                                        artifact_format="unified-bitcode-library", build_cache=recipe)
        finally:
            for file in source.glob("*.py"):
                sys.modules.pop(file.stem, None)
        assert set(doc["base"]["files"]) | {"package.json", "code.tcm"} == {
            p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        lib = open_indexed_library(out)
        users = {"primary.run", "secondary.run"} if joined else {"primary.run"}
        assert set(lib.consumers(shared)) == users
        assert set().union(*lib.source_consumers(shared).values()) == users
        base = lib.unified_document()["base"]
        assert any(e["module"] == "offsets" and e["importer"] == "secondary"
                   for e in base["dependencies"]["import_edges"]) == joined
        with Runtime("cpu") as runtime, load_package(runtime, out) as package:
            assert package.module("primary").run(2) == 2 + offset
            assert package.module("secondary").run(2) == (2 + offset if joined else 2) * 3
            assert package.module("secondary").unchanged(2) == 14
        return lib.implementations("secondary.unchanged"), base["dependencies"]

    def stats():
        return json.loads((cache / "unified/latest.json").read_bytes())["produce"]

    baseline, _ = export("one", 1, False)
    export("redirect", 2, False)
    assert stats()["value_function_emissions"] == 1
    unit, graph = export("join", 2, True)
    assert stats()["rebuilt_kernel"] == "secondary.run" and stats()["entry_projection_records"] == 1
    assert unit == baseline
    assert export("clean", 2, True, tmp_path / "fresh") == (unit, graph)
    assert export("both", 5, True)[0] == baseline
    assert stats()["value_function_emissions"] == 1 and not stats()["unified_root_emissions"]
    assert export("drop", 5, False)[0] == baseline
    assert stats()["rebuilt_kernel"] == "secondary.run" and stats()["unified_root_emissions"] == 1
    assert export("alone", 7, False)[0] == baseline
    assert stats()["value_function_emissions"] == 1
    assert export("again", 5, True)[0] == baseline
    assert export("edited", 9, True)[0] == baseline
    assert stats()["value_function_emissions"] == 1 and not stats()["unified_root_emissions"]


def test_call_import_proof_excludes_other_readers_and_changed_interfaces(tmp_path):
    from taichi_forge_build._host_arguments import changed_imports, private_call_imports
    from taichi_forge_build._kernel_edits import source_bodies

    header = "import taichi_forge as ti\n"
    run = "@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n    return "
    direct = header + run + "x\n"
    joined = header + "from ops import adjust as delta\n" + run + "delta(x)\n"

    def plan(left, right):
        a, b = [], []
        old = source_bodies(left.encode(), syntax=a)
        new = source_bodies(right.encode(), syntax=b)
        return changed_imports(a[1], b[1], old[1], new[1])

    assert not plan(direct, joined.replace("x: ti.i32", "x: ti.f32"))
    assert not plan(direct, joined + "flag = 1\n")
    assert not plan(direct, joined.replace("delta(x)", "x"))
    report = dict(missing_modules={m: dict(path=m + ".py") for m in ("caller", "reader")},
                  import_edges=[dict(module="caller", importer="reader")], wildcard_import_sites=[])
    calls = plan(direct, joined)

    def valid(text, reader="", table=("ops.adjust",)):
        (tmp_path / "caller.py").write_text(text)
        (tmp_path / "reader.py").write_text(reader)
        return private_call_imports(tmp_path, dict(dependencies=report), "caller", calls, table)

    assert valid(joined)
    assert not valid(joined, table=())
    assert not valid(joined, "from caller import delta\n")
    assert not valid(joined, "import caller\nvalue = caller.delta\n")
    assert not valid(joined + run.replace("run", "other") + "delta(x)\n")
    assert not valid(joined + "def host(): return delta\n")
    report["wildcard_import_sites"].append({})
    assert not valid(joined)
