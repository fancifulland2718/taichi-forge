"""Cross-process dependency proofs for unified incremental builds."""

import importlib.util
import json
import sys
from types import ModuleType

import pytest
import taichi_forge as ti


def test_publication_projects_live_calls_and_missing_resource_proofs(tmp_path, monkeypatch):
    import zipfile
    from taichi_forge_build import _value_functions as values
    from taichi_forge_build._unified_relink import View, load_dependency_rows

    source = tmp_path / "src"
    source.mkdir()
    name = "projected_calls"
    (source / (name + ".py")).write_text("""import taichi_forge as ti
@ti.real_func
def twice(x: ti.i32) -> ti.i32:
    return x * 2
@ti.data_oriented
class Model:
    def __init__(self, enabled: bool, passes: int):
        self.enabled = enabled
        self.passes = passes
        s = ti.experimental.ResourceScope(self)
        s.static("enabled", choices=(False, True))
        s.static("passes", choices=(0, 1))
        s.output = s.field(ti.i32, shape=())
        s.workspace = s.field(ti.i32, shape=()) if self.enabled else None
    @ti.kernel
    def step(self):
        result = 11
        for _ in ti.static(range(self.passes)):
            result = self.workspace[None] + 3
        self.output[None] = twice(result)
""", encoding="utf8")
    cache, out = tmp_path / "cache", tmp_path / "package"
    ti.aot.export_package([name], out, source_root=source, files_only=True, arch=[ti.cpu],
                          distribution={"name": name, "default": name, "exports": {name: name}},
                          artifact_format="unified-bc-library", build_cache=cache)
    state = json.loads((cache / "unified/latest.json").read_bytes())
    records = json.loads((cache / "portable/declarations/latest.json").read_bytes())
    assert records["captures"] and records["rejections"]
    with zipfile.ZipFile(out / "code.tcm") as archive:
        manifest = View(out, archive).manifest
        rows, excluded, imports = {}, set(), {}
        routes = values.value_function_index(records, manifest, excluded, dependency_rows=rows, root_imports=imports)
        assert load_dependency_rows(cache / "unified", state) == rows
        assert values.value_types(routes) == state["value_types"]

        projections = {}
        for section in ("captures", "rejections"):
            for scope, group in records[section].items():
                for symbol, record in group.items():
                    values.project_capture(projections, scope, symbol, record, values._payload(record))

        def unexpected(record):
            pytest.fail("A fresh projection reopened a compressed capture")

        monkeypatch.setattr(values, "_payload", unexpected)
        live, blocked, units = {}, set(), {}
        assert values.value_function_index(records, manifest, blocked, dependency_rows=live,
                                           root_imports=units, projections=projections) == routes
        assert (live, blocked, units) == (rows, excluded, imports)


def test_borrowed_producer_records_survive_aliases_and_projection_upgrade():
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache
    from taichi_forge.lang._build_cache import value_digest

    cache = PackageBuildCache.__new__(PackageBuildCache)
    cache.recover_root = None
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

    def project(scope, symbol, record, capture, *, typed_calls=None):
        assert typed_calls is None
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
    from taichi_forge.aot._package_export.compilation import capture_cache as cache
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
    from taichi_forge.aot._package_export.compilation.helper_relink import HelperRelinker, value_proof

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


def test_shared_slots_are_evidence_for_the_caller_only():
    from types import SimpleNamespace
    from taichi_forge_build._helper_relink import matches_active_imports

    calls = [dict(helper="ops.f", signature="f32", original="a", selected="b"),
             dict(helper="ops.g", signature="f32", original="b", selected="b")]
    library = SimpleNamespace(implementations=lambda *args, **kwargs: {"old": {"calls": calls}})
    old = SimpleNamespace(index={"version": 5}, library=library)

    def entry(symbol, version):
        refs = [["f", ["ops", "f", version]], ["g", ["ops", "g", "stable"]]]
        return dict(symbol=symbol, definition="ops.both", dependencies=dict(functions=refs))

    left, right = entry("old", "before"), entry("new", "after")
    f, g = [ref for _, ref in right["dependencies"]["functions"]]
    first, second = [f, [["f32", "b"]]], [g, [["f32", "b"]]]

    def matches(*visits, prior=("a", "b"), incoming=("b",)):
        previous = dict(imports={"old": prior})
        current = dict(imports={"new": incoming}, typed_calls={"new": visits})
        return matches_active_imports(old, left, right, previous, current)

    pair = [first, second]
    assert matches(pair, pair)
    assert not matches()
    assert not matches(pair, [first])
    assert not matches(pair, prior=("a",))
    assert not matches(pair, incoming=("a", "b"))
    for wrong in ([f, [["i32", "b"]]], [f, [["f32", "a"]]], [["ops", "f", "stale"], first[1]], second):
        assert not matches([wrong, second])
    assert not matches(pair, prior=("a", "b", "extra"))
    assert matches(pair, prior=("a", "b", "extra"), incoming=("b", "extra"))
    for row in (left, right):
        row["dependencies"]["functions"].append(["h", ["ops", "h", "inline"]])
    assert matches(pair)
    left["dependencies"]["functions"][-1][1][-1] = "stale"
    assert not matches(pair)
    left["dependencies"]["functions"].pop()
    right["dependencies"]["functions"].pop()
    left["dependencies"]["functions"][0][0] = "renamed"
    assert not matches(pair)


def test_edit_standalone_caller_after_helpers_converge(tmp_path, monkeypatch, capfd):
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    path = src / "pair_ops.py"
    monkeypatch.delitem(sys.modules, path.stem, raising=False)

    def build(label, left, right, bias):
        path.write_text(f"""import taichi_forge as ti
@ti.func
def f(x):
    return x + {left}
@ti.func
def g(x):
    return x + {right}
@ti.kernel
def first(x: ti.i32) -> ti.i32:
    return f(x)
@ti.kernel
def second(x: ti.i32) -> ti.i32:
    return g(x)
@ti.kernel
def both(x: ti.i32) -> ti.i32:
    return f(x) - g(x) + {bias}
""")
        out = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), out, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        log = capfd.readouterr().err
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        if label != "seed":
            assert "continuing with the package producer" not in log
        if label in ("distinct", "joined"):
            assert stats["rebuilt_kernel"] == "pair_ops.both" and stats["unified_root_emissions"] == 1
        if label in ("change", "equal"):
            assert stats["standalone_value_functions"] == ["pair_ops.f"]
            assert stats["unified_root_emissions"] == 0
        lib = open_indexed_library(out)
        row, = lib.implementations("pair_ops.both").values()
        if label == "equal":
            assert len({call["original"] for call in row["calls"]}) == 2
            assert len({call["selected"] for call in row["calls"]}) == 1
        if label == "joined":
            assert not row["calls"]  # Two logical callees now share one physical slot.
            assert not {"pair_ops.f", "pair_ops.g"}.intersection(
                json.loads((cache / "unified/latest.json").read_bytes())["value_types"])
        with Runtime("cpu") as rt, load_package(rt, out) as package:
            host = package.host
            assert (host.first(5), host.second(5), host.both(5)) == (5 + left, 5 + right, left - right + bias)
            rt.wait()
        return lib.implementations("pair_ops.first"), lib.implementations("pair_ops.second")

    build("seed", 1, 3, 0)
    changed = build("change", 2, 3, 0)
    assert build("distinct", 2, 3, 1) == changed
    equal = build("equal", 3, 3, 1)
    assert build("joined", 3, 3, 2) == equal
    build("split", 3, 4, 2)
    build("edit_again", 5, 4, 2)


def test_relink_coalesced_calls_preserves_owner_and_other_callers(tmp_path, monkeypatch, capfd):
    from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library

    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    path = src / "bound_pair.py"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    monkeypatch.delitem(sys.modules, path.stem, raising=False)

    def build(label, a, b, offset):
        path.write_text(f"""import taichi_forge as ti
@ti.func
def f(x):
    return ti.max(x, {a})
@ti.func
def g(x):
    return ti.max(x, {b})

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.x = scope.field(ti.f32, shape=())

    @ti.kernel
    def left(self) -> ti.f32:
        return f(self.x[None])

    @ti.kernel
    def right(self) -> ti.f32:
        return g(self.x[None])

    @ti.kernel
    def both(self) -> ti.f32:
        return f(self.x[None]) - g(self.x[None]) + {offset}
""")
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        log = capfd.readouterr().err
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert "continuing with the package producer" not in log
        if label == "caller":
            assert log.count("[AOT incremental] build selected definitions") == 1
            assert stats["reused_declaration_modules"] == [path.stem]
            assert stats["rebuilt_kernel"] == "bound_pair.Model.both"
            assert stats["unified_root_emissions"] == 1
        if label == "equal":
            assert stats["standalone_value_functions"] == ["bound_pair.f"]
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            one, two = package.host.Model(), package.host.Model()
            one.x[None], two.x[None] = 0.0, 4.0
            assert (one.left(), one.right(), one.both()) == (a, b, a - b + offset)
            assert (two.left(), two.right(), two.both()) == (4.0, 4.0, offset)
            assert one.both() == a - b + offset
        lib = open_indexed_library(dest)
        return [lib.implementations("bound_pair.Model." + key) for key in ("left", "right")]

    build("seed", 1.0, 2.0, 0.0)
    shared = build("equal", 2.0, 2.0, 0.0)
    assert build("caller", 2.0, 2.0, 1.0) == shared
    build("split", 2.0, 3.0, 1.0)
    build("next", 1.0, 3.0, 1.0)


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


def test_bound_scalar_edit_rebuilds_only_the_affected_family(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    model = src / "scalar_abi.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    source = """import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, negate: bool):
        self.negate = negate
        scope = ti.experimental.ResourceScope(self)
        scope.static("negate", choices=(False, True))
        scope.value = scope.field(ti.i64, shape=())

    @ti.kernel
    def store(self, x: ti.i32):
        if ti.static(self.negate):
            self.value[None] = -x
        else:
            self.value[None] = x

    @ti.kernel
    def read(self) -> ti.i64:
        return self.value[None]
"""

    def build(label, dtype, value):
        model.write_text(source.replace("x: ti.i32", "x: ti." + dtype))
        dest = tmp_path / label
        cache = tmp_path / ("fresh-cache" if label == "fresh" else "cache")
        try:
            ti.aot.export_package(importlib.import_module(model.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            for negate in (True, False):
                instance = package.module(model.stem).Model(negate)
                instance.store(value)
                assert instance.read() == (-value if negate else value)
        if label in ("wide", "narrow"):
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_kernel"] == "scalar_abi.Model.store"
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    first = build("initial", "i32", 17)
    assert build("wide", "i64", 2**35 + 7) == build("fresh", "i64", 2**35 + 7)
    assert build("narrow", "i32", -12) == first


def test_shared_helper_tracks_caller_types_after_local_signature_change(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    model = src / "typed_callers.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    source = """import taichi_forge as ti

@ti.func
def scale(x):
    return 2 * x + BIAS

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.offset = scope.field(ti.i32, shape=(), initialization="zero")

    @ti.kernel
    def first(self, x: ti.TYPE) -> ti.i64:
        return scale(x) + self.offset[None]

    @ti.kernel
    def second(self, x: ti.i32) -> ti.i32:
        return scale(x + 1) - self.offset[None]

    @ti.kernel
    def other(self, x: ti.i32) -> ti.i32:
        return x + self.offset[None]
"""
    cache = tmp_path / "cache"

    def build(label, dtype, bias):
        model.write_text(source.replace("TYPE", dtype).replace("BIAS", str(bias)))
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(model.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            instance = package.module(model.stem).Model()
            x = 7 if dtype == "i32" else 2**35 + 7
            assert instance.first(x) == 2 * x + bias
            assert instance.second(7) == 16 + bias
            assert instance.other(7) == 7
        return json.loads((cache / "unified/latest.json").read_bytes())["produce"]

    def check_helper(stats, types):
        assert stats["rebuilt_helpers"] == ["typed_callers.scale"]
        assert stats["value_function_emissions"] == types
        assert stats["unified_root_emissions"] == 0
        assert not stats["rebuilt_kernels"]

    build("initial", "i32", 1)
    check_helper(build("shared", "i32", 6), 1)
    assert build("wide", "i64", 6)["rebuilt_kernel"] == "typed_callers.Model.first"
    check_helper(build("split", "i64", 9), 2)


def test_incremental_worker_requires_a_fresh_program_and_source_tree(tmp_path, monkeypatch):
    from taichi_forge_build._kernel_update import _producer_roots

    def fresh(roots):
        return _producer_roots(tmp_path, roots, {"unloaded_model": {"path": "unloaded_model.py"}},
                               ["unloaded_model", "sibling_model"])

    root = tmp_path / "unloaded_model.py"
    root.write_text("raise AssertionError('inventory must not import application code')")
    (tmp_path / "sibling_model.py").write_text("value = 1")
    names = ["unloaded_model"]
    assert fresh(names) == [("unloaded_model", str(root.resolve()))]
    assert fresh(["absent"]) is None
    with monkeypatch.context() as context:
        context.setitem(sys.modules, "sibling_model", ModuleType("sibling_model"))
        assert fresh(names) is None

    ti.init(arch=ti.cpu, enable_fallback=False)
    try:
        assert fresh(names) is None
    finally:
        ti.reset()


def test_host_reroute_moves_a_later_slot_and_retries_only_the_selected_kernel(tmp_path, monkeypatch, capfd):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    model = src / "reroute.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    source = """import taichi_forge as ti
@ti.kernel
def forward(x: ti.i32) -> ti.i32:
    return x + 1
@ti.kernel
def backward_selected(x: ti.i32) -> ti.i32:
    return x - 4
def step(x):
    return TARGET(x)
@ti.kernel
def size(x: ti.i32) -> ti.i32:
    return x * FACTOR
"""
    for label, target, factor in (("seed", "forward", 2), ("switch", "backward_selected", 2),
                                  ("edit", "backward_selected", 3), ("clean", "backward_selected", 3)):
        model.write_text(source.replace("TARGET", target).replace("FACTOR", str(factor)))
        index = tmp_path / ("fresh" if label == "clean" else "cache")
        cache = FrozenBuildCache(index / "frozen", inputs=[src], toolchain=[], settings="routing",
                                 unified_library=(src, index))
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(model.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        log = capfd.readouterr().err
        if label == "switch":
            assert (dest / "code.tcm").read_bytes() == (tmp_path / "seed/code.tcm").read_bytes()
        elif label == "edit":
            # The longer Host call shifted the symbol of size. The first
            # Program has imported the model, so retry in a fresh producer.
            assert "replay declarations in isolated linker" in log
            assert "refreshing selected declarations" in log and "run producer worker" in log
            counts = json.loads((index / "unified/latest.json").read_bytes())["produce"]
            assert counts["rebuilt_kernel"] == "reroute.size"
            assert counts["unified_root_emissions"] == 1
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            host = package.module(model.stem)
            assert host.step(10) == (11 if target == "forward" else 6)
            assert host.size(10) == 10 * factor

    def files(path):
        return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}

    assert files(tmp_path / "edit") == files(tmp_path / "clean")


def test_declaration_formula_keeps_operand_kinds_and_requires_real_intrinsics():
    import ast
    from taichi_forge.aot._package_export.compilation.declaration_replay import _formula_binding

    def body_key(body, module=ti):
        node = ast.parse("def bound(x): " + body).body[0]
        return _formula_binding(node, {"ti": module})

    def key(expression, module=ti):
        return body_key("return " + expression, module)

    assert key("x * x") and key("x * x") != key("x + x")
    initial = key("ti.min(x, 1.0)")
    assert initial and key("ti.min(x, 0.25)") == initial
    assert key("ti.min(x, 1)") != initial
    assert key("ti.max(x, 1.0)") != initial
    fake = ModuleType("fake")
    fake.min = min
    assert key("ti.min(x, 1.0)", fake) is None
    local = "t = 0.5 * x; return ti.max(t, 0.0)"
    assert body_key(local) and body_key(local) == body_key(local.replace("0.5", "0.25"))
    assert body_key(local) != body_key(local.replace("0.5", "1"))
    assert body_key(local) != body_key(local.replace("max", "min"))
    fake.max = max
    assert body_key(local, fake) is None
    assert body_key("t = x; t = 2.0; return t") is None
    assert body_key("t = x * gain; return t") is None
    assert body_key("t = x[0]; return t") is None
    for other in ("x[0] * 2.0", "ti.static(x + 1.0)", "x * 2.0 + bias", "ti.cast(x + 1, ti.i32)"):
        assert key(other) is None


def test_local_arithmetic_uses_the_same_typed_slots_for_literals_and_fields(tmp_path, monkeypatch, capfd):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    path = src / "damping.py"
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    source = """import taichi_forge as ti
@ti.func
def damp(x):
    scaled = x * COEFFICIENT
    return ti.min(1.0, ti.max(scaled, 0.0))

@ti.data_oriented
class Body:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.velocity = scope.field(ti.f64, shape=())
        scope.previous = scope.field(ti.f32, shape=())

    @ti.kernel
    def step(self, x: ti.f64):
        self.velocity[None] = damp(self.velocity[None]) + x

    @ti.kernel
    def observe(self) -> ti.f64:
        return damp(self.velocity[None]) + damp(self.previous[None]) + damp(0.5)
"""
    for label, scale in (("seed", 0.5), ("edit", 0.25), ("cold", 0.25), ("restore", 0.5)):
        path.write_text(source.replace("COEFFICIENT", str(scale)))
        cache = tmp_path / ("fresh" if label == "cold" else "cache")
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        log = capfd.readouterr().err
        if label in ("edit", "restore"):
            assert "run producer worker" not in log
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["value_function_emissions"] == 2
            assert stats["unified_root_emissions"] == 0
            assert (dest / "host/damping.py").read_bytes() == (tmp_path / "seed/host/damping.py").read_bytes()
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            body = package.host.Body()
            x = 1.0 + 2.0 ** -40
            body.velocity[None], body.previous[None] = x, 2.0
            body.step(0.125)
            assert body.observe() == scale * (scale * x + 0.125) + 2.5 * scale
            body.velocity[None], body.previous[None] = -1.0, 8.0
            assert body.observe() == 1.0 + 0.5 * scale
    for name in ("package.json", "code.tcm"):
        assert (tmp_path / "seed" / name).read_bytes() == (tmp_path / "restore" / name).read_bytes()


@pytest.mark.parametrize("literal", [0.5, 1])
def test_mixed_inline_caller_supplies_only_its_observed_value_abi(tmp_path, monkeypatch, capfd, literal):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    model = src / "mixed_calls.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    source = """import taichi_forge as ti

@ti.func
def bound(x):
    return ti.min(ti.max(x, 0.0), LIMIT)

@ti.kernel
def mixed(x: ti.f32) -> ti.f32:
    return bound(x) + bound(LITERAL)

@ti.kernel
def other(x: ti.f32) -> ti.f32:
    return bound(x)

@ti.kernel
def wide(x: ti.f64) -> ti.f64:
    return bound(x)
"""
    cache = tmp_path / "cache"
    for label, limit in (("seed", 1.0), ("lower", 0.25), ("back", 1.0)):
        if label == "back":
            # Exercise the inverse edit rather than a frozen publication hit.
            (tmp_path / "seed").rename(tmp_path / "retired")
        model.write_text(source.replace("LIMIT", str(limit)).replace("LITERAL", str(literal)))
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(model.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        log = capfd.readouterr().err
        if label == "seed":
            assert "run producer worker" in log
            initial = {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
        else:
            assert "run producer worker" not in log
            if type(literal) is int:
                assert "replay declarations in isolated linker" in log
                assert "compile 2 of 3 definitions; relink 1 sealed caller records" in log
            else:
                assert "reused all caller entries" in log
                if label == "back":
                    assert initial == {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            host = package.module(model.stem)
            assert host.mixed(2.0) == limit + min(literal, limit)
            assert host.other(2.0) == host.wide(2.0) == limit
            exact = 0.125 + 2.0 ** -40
            assert host.wide(exact) == exact
        if label != "seed":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            if type(literal) is float:
                # Both the literal and dynamic f32 calls see the new implementation.
                assert stats["value_function_emissions"] == 2  # f32 and f64
                assert stats["unified_root_emissions"] == stats["helper_caller_relinks"] == 0
            else:
                # The integer stays inline. Its caller only supplies an f32 device call.
                assert stats["compiled_definitions"] == ["mixed_calls.mixed", "mixed_calls.wide"]
                assert stats["sealed_caller_relinks"] == 1
                assert stats["reused_declaration_modules"] == ["mixed_calls"]
                assert stats["unified_root_emissions"] == 2
        if label == "lower":
            # A failed lowering can retain the builder through its traceback.
            # Keep the diagnostic and the last usable build for the next edit.
            from taichi_forge.aot._package import PackageExportError

            bad = source.replace("ti.min(ti.max(x, 0.0), LIMIT)", "ti.cast(x, ti.i32, ti.i32)")
            model.write_text(bad.replace("LITERAL", str(literal)))
            failed = tmp_path / "invalid"
            try:
                with pytest.raises(PackageExportError, match="cast"):
                    ti.aot.export_package(importlib.import_module(model.stem), failed, arch=[ti.cpu], source_root=src,
                                          artifact_format="unified-bc-library", build_cache=cache)
            finally:
                sys.modules.pop(model.stem, None)
            assert not failed.exists()
            log = capfd.readouterr().err
            assert "discover selected declarations in isolated linker" in log
            assert "run producer worker" not in log
            assert "full declaration scope" not in log


def test_active_route_proof_requires_the_same_caller_abi_and_unit():
    from types import SimpleNamespace
    from taichi_forge_build._helper_relink import _applied_calls

    def view(implementations, routes):
        files = {"value_implementations.json": json.dumps(implementations),
                 "value_routes.json": json.dumps({"lib.cap": routes})}
        archive = SimpleNamespace(source=SimpleNamespace(read=files.__getitem__))
        return SimpleNamespace(index={"version": 5}, archive=archive)

    original = view({"lib.cap": {"f32": "updated"}}, {"f32": {"base": ["one", "two"]}, "f64": {"wide": ["one"]}})
    mapping = {"one": "a", "two": "b"}
    routes = {"f32": {"updated": ["a", "b"]}, "f64": {"wide": ["a"]}}
    assert _applied_calls(original, view({}, routes), mapping) == {"one": {"lib.cap"}, "two": {"lib.cap"}}
    del routes["f64"]
    assert _applied_calls(original, view({}, routes), mapping) == {"two": {"lib.cap"}}
    for fresh in ({"f32": {"base": ["b"]}}, {"f64": {"updated": ["b"]}}, {"f32": {"updated": ["a"]}}, {}):
        assert not _applied_calls(original, view({}, fresh), mapping)


def test_element_formula_requires_the_same_typed_access():
    import ast
    from taichi_forge.aot._package_export.compilation.declaration_replay import _recording_body
    from taichi_forge_build._kernel_edits import dsl_modules, formula_kernel_module, local_formulas

    def binding(value, *, rank="1", dst="dst[i]", limit="n", arg="ti.i32", extra=""):
        tree = ast.parse(f"""import taichi_forge as ti
@ti.real_func
def adjust(x: {arg}) -> ti.i32:
    return x + 1
{extra}
@ti.kernel
def copy(n: ti.i32, src: ti.types.ndarray(dtype=ti.i32, ndim={rank}), dst: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range({limit}):
        {dst} = {value}
""")
        _, stable = dsl_modules(tree.body)
        kernel = tree.body[-1]
        if formula_kernel_module(kernel, stable):
            return _recording_body(kernel, stable, local_formulas(tree.body, stable))
        return None

    direct = binding("src[i]")
    assert direct and binding("adjust(src[i])") == direct
    for value in ("adjust(src[0])", "adjust(src[i+1])", "adjust(dst[i])", "adjust(other[i])",
                  "adjust(adjust(src[i]))", "adjust(x=src[i])", "opaque(src[i])"):
        assert binding(value) != direct
    for options in (dict(rank="2"), dict(dst="src[i]"), dict(limit="n+1"), dict(arg="ti.template()"),
                    dict(extra="adjust = other")):
        assert binding("adjust(src[i])", **options) != direct


def test_real_function_rejoins_a_single_array_caller(tmp_path, monkeypatch, capfd):
    import zipfile
    import numpy as np
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    cache = tmp_path / "cache"
    path = src / "array_call.py"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    helper = path.stem + ".adjust"

    def build(label, bias, connected):
        path.write_text(f"""import taichi_forge as ti
@ti.real_func
def adjust(x: ti.i32) -> ti.i32:
    return x + {bias}

@ti.kernel
def stable(n: ti.i32, src: ti.types.ndarray(dtype=ti.i32, ndim=1), dst: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(n):
        dst[i] = adjust(src[i])

@ti.kernel
def edited(n: ti.i32, src: ti.types.ndarray(dtype=ti.i32, ndim=1), dst: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(n):
        dst[i] = {"adjust(src[i])" if connected else "src[i]"}
""")
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        log = capfd.readouterr().err
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        if label != "seed":
            assert "continuing with the package producer" not in log
            if label in ("remove", "restore", "detach"):
                assert stats.get("rebuilt_kernel") == path.stem + ".edited", log
                assert stats["reused_declaration_modules"] == [path.stem]
                assert stats["unified_root_emissions"] == 1
            else:
                assert stats["standalone_value_functions"] == [helper]
                assert stats["value_function_emissions"] == 1 and stats["unified_root_emissions"] == 0
        with zipfile.ZipFile(dest / "code.tcm") as archive:
            routes, = json.loads(archive.read("value_routes.json"))[helper].values()
            assert sum(map(len, routes.values())) == 1 + connected
            entries = json.loads(archive.read("unified_llvm.json"))["entries"]
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            data = np.arange(5, dtype=np.int32)
            out = np.full_like(data, -1)
            package.host.stable(4, data, out)
            package.host.edited(2, data, out)
            rt.wait()
            delta = bias if connected else 0
            assert out.tolist() == [delta, 1 + delta, 2 + bias, 3 + bias, -1]
        return set(entries.items())

    def offsets():
        records = json.loads((cache / "portable/declarations/latest.json").read_bytes())
        return set(records["call_offsets"])

    seed = build("seed", 7, True)
    shared = offsets()
    assert shared and build("both", 11, True) == seed
    one = build("remove", 11, False)
    assert len(seed & one) == 1
    assert offsets() == shared  # The surviving caller still imports the original slot.
    assert build("single", 13, False) == one
    both = build("restore", 13, True)
    assert len(seed & one & both) == 1
    assert offsets() > shared
    assert build("again", 9, True) == both
    assert build("detach", 9, False) == one
    assert offsets() == shared  # Drop only the rejoined caller and its private slot.


def test_local_formula_calls_require_value_inputs():
    import ast
    from taichi_forge.aot._package_export.compilation.declaration_replay import _bindings
    from taichi_forge_build._kernel_edits import dsl_modules, local_formulas, source_bodies

    def summary(value, *, arg="x", extra="", signature="x"):
        text = f"""import taichi_forge as ti
@ti.func
def cap({signature}):
    return ti.min(x, 1.0)
{extra}
class Model:
    @ti.kernel
    def update(self, x: ti.f32):
        y = cap({arg})
        return y + {value}
"""
        scope = []
        strict, bodies = source_bodies(text.encode(), syntax=[], helper_scope=scope)
        tree = ast.parse(text)
        _, stable = dsl_modules(tree.body)
        binding = _bindings(tree.body[-1].body[0], stable, local_formulas(tree.body, stable))
        return (scope[3][0] if len(scope) > 3 else strict, binding), strict, bodies["Model.update"]

    before, strict, body = summary("0.5")
    after, exact, edited = summary("cap(0.5)")
    assert before == after and strict != exact and body[1] != edited[1]
    assert summary("cap(x)")[0] == before
    for expr in ("cap(self.a[None])", "cap(global_value)", "cap(self)", "cap(True)", "cap(x=0.5)", "cap(0.5, 1.0)",
                 "ti.static(cap(0.5))", "asset(cap(0.5))", "self.a[cap(0.5)]", "cap(cap(0.5))"):
        assert all(a != b for a, b in zip(before, summary(expr)[0]))
    for options in (dict(signature="x: ti.template()"), dict(extra="cap = other"),
                    dict(extra="from mod import *"), dict(extra="def f(cap): pass")):
        assert summary("cap(0.5)", **options)[0] != summary("0.5", **options)[0]


@pytest.mark.parametrize("argument", ["0.5", "x", "bounded"])
def test_first_formula_call_keeps_later_updates_local(tmp_path, monkeypatch, capfd, argument):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    path = src / "first_call.py"
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    source = """import taichi_forge as ti
@ti.func
def cap(x):
    return ti.min(x, LIMIT)

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.f32, shape=())

    @ti.kernel
    def changed(self, x: ti.f32) -> ti.f32:
        bounded = ti.max(x, 0.0)
        return self.bias[None] + TERM

    @ti.kernel
    def retained(self) -> ti.f32:
        return self.bias[None] + 1.0
"""

    def build(label, limit, enabled, fresh=False):
        cache = tmp_path / (label + "-cache" if fresh else "cache")
        dest = tmp_path / label
        term = f"cap({argument})" if enabled else argument
        path.write_text(source.replace("LIMIT", str(limit)).replace("TERM", term))
        try:
            ti.aot.export_package(importlib.import_module(path.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        log = capfd.readouterr().err
        if not fresh and label != "seed":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert "continuing with the package producer" not in log
            if label == "formula":
                assert stats["value_function_emissions"] == 1 and stats["unified_root_emissions"] == 0
            else:
                assert stats.get("rebuilt_kernel") == "first_call.Model.changed", log
                assert stats["reused_declaration_modules"] == [path.stem]
                assert stats["unified_root_emissions"] == 1
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model()
            model.bias[None] = 2.0
            for x in (-2.0, 0.125, 1.0):
                value = {"0.5": 0.5, "x": x, "bounded": max(x, 0.0)}[argument]
                assert model.changed(x) == 2.0 + (min(value, limit) if enabled else value)
            assert model.retained() == 3.0
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    build("seed", 1.0, False)
    assert build("first", 1.0, True) == build("cold", 1.0, True, fresh=True)
    build("formula", 0.25, True)
    assert build("removed", 0.25, False) == build("absent", 0.25, False, fresh=True)


@pytest.mark.parametrize("literal", [False, True])
def test_caller_edit_uses_the_active_bound_implementation(tmp_path, monkeypatch, capfd, literal):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    path = src / "active_bound.py"
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    source = """import taichi_forge as ti
@ti.func
def cap(x):
    return ti.min(x, LIMIT)

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.x = scope.field(ti.f32, shape=())

    @ti.kernel
    def changed(self) -> ti.f32:
        return cap(self.x[None]) + OFFSET

    @ti.kernel
    def retained(self) -> ti.f32:
        return cap(self.x[None]) + cap(0.5)
"""
    cache = tmp_path / "cache"
    for label, limit, offset in (("seed", 1.0, 0.0), ("edit", 0.25, 0.0), ("caller", 0.25, 1.0),
                                 ("next", 0.75, 1.0), ("back", 0.75, 0.0), ("restore", 1.0, 0.0)):
        expression = "cap(0.5)" if literal and offset else str(offset)
        path.write_text(source.replace("LIMIT", str(limit)).replace("OFFSET", expression))
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        log = capfd.readouterr().err
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model()
            model.x[None] = 2.0
            assert model.changed() == limit + (min(0.5, limit) if literal and offset else offset)
            assert model.retained() == limit + min(limit, 0.5)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        if label in ("caller", "back"):
            assert "rebuilding public root" not in log
            assert stats["rebuilt_kernel"] == "active_bound.Model.changed"
            assert stats["reused_declaration_modules"] == ["active_bound"]
            assert stats["unified_root_emissions"] == 1
        elif label != "seed":
            assert stats["value_function_emissions"] == 1
            assert stats["unified_root_emissions"] == 0


def test_value_routes_require_complete_caller_replacement():
    from taichi_forge_build._helper_relink import unreferenced_helpers

    name = "lib.scale"
    entry = dict(definitions=["lib.use"], dependencies={"functions": [("scale", ["lib", "scale", "body"])]})
    manifest = dict(entries={"a": entry, "b": entry}, closure_entries={})
    deps = dict(users={name: ["a", "b"]}, rejected={}, uncaptured_imports=[], unreplayable_callables=[])

    def recover():
        return unreferenced_helpers(manifest, deps, {name}, replaced={"a"})

    assert not recover()
    deps["users"][name] = ["a"]
    assert not recover()  # Still published through b, even without a capture row.
    del manifest["entries"]["b"]
    assert recover() == {name}
    deps["rejected"][name] = ["missing"]
    assert not recover()
    assert unreferenced_helpers(manifest, deps, {name}, replaced={"a"}, rechecked={"missing"}) == {name}
    deps["rejected"][name].append("uncertain")
    assert not unreferenced_helpers(manifest, deps, {name}, replaced={"a"}, rechecked={"missing"})


def test_leaf_update_recovers_only_exact_producer_records(tmp_path, monkeypatch, capfd):
    import hashlib
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    model = src / "retained_leaf.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    cache = tmp_path / "cache"
    frozen = cache / "source-export"

    def receipt():
        return json.loads((frozen / "last-build").read_bytes().split(b"\n", 1)[1])

    def build(label, bound):
        model.write_text(f"""import taichi_forge as ti
@ti.func
def clamp(x):
    return ti.min(x, {bound})
@ti.kernel
def read(x: ti.f64) -> ti.f64:
    return clamp(x)
""")
        try:
            ti.aot.export_package(importlib.import_module(model.stem), tmp_path / label, arch=ti.cpu,
                                  artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        log = capfd.readouterr().err
        with Runtime("cpu") as rt, load_package(rt, tmp_path / label) as pkg:
            assert pkg.host.read(1.25) == bound
        if label in ("unverified", "shared"):
            assert "continuing with the package producer" in log and "run producer worker" in log
            if label == "unverified":
                assert "load baseline and select affected definitions" not in log
        elif label != "seed":
            assert "continuing with the package producer" not in log
            assert "compiled 1 typed implementations" in log

    def detach(index, data):
        # The retained copy may originally be a hard link. Replace just its name.
        path = tmp_path / "detached"
        path.write_bytes(data)
        path.replace(frozen / f"producer-{receipt()['producer_slot']}-{index}")

    build("seed", 1.0)
    detach(0, b"{}")
    build("recovered", 0.75)
    live = cache / "portable/declarations/latest.json"
    original = live.read_bytes()
    detach(1, b"{}")
    build("retained", 0.5)
    assert receipt()["producer_records"][1] == hashlib.sha256(original).hexdigest()
    # Even valid JSON cannot replace the retained record without its digest.
    detach(1, b"{}")
    live.write_bytes(original + b" ")
    build("unverified", 0.375)
    build("follow", 0.25)
    # Both names now refer to the same altered bytes, even on a filesystem
    # where the cache used a copy instead of a hard link.
    altered = live.read_bytes() + b" "
    live.write_bytes(altered)
    (frozen / f"producer-{receipt()['producer_slot']}-1").write_bytes(altered)
    build("shared", 0.125)


def test_scalar_result_scheduling_keeps_uncertain_or_compatible_abis():
    import ast
    from taichi_forge_build._kernel_edits import scalar_result_changed

    def changed(expr, result, *, arg="f64", prefix="", init=""):
        tree = ast.parse(f"""import taichi_forge as d
{prefix}
@d.func
def adjust(x):
    {init}
    return {expr}
""")
        return scalar_result_changed(tree.body, "adjust", [(None, [arg], result)])

    assert changed("d.cast(x, d.i32)", "f64")
    assert changed("d.max(tmp, 0.0)", "u32", init="tmp = 2 * x")
    assert not changed("d.cast(x, d.i32)", "i32")
    assert not changed("d.max(x, 0.0)", "f64")
    assert not changed("d.cast(x, d.i32)", "f64", prefix="d = foreign")
    assert not changed("d.cast(x, d.i32, d.i32)", "f64")
    assert not changed("opaque(x)", "i32")
    assert not changed("x + 1", "i32", arg="i32")
    assert not changed("x + 1", "i32", arg=["tensor", "f32"])
    assert not changed("x + 1", "i32", init="x = d.cast(x, d.i32)")


def test_inferred_bound_recovers_after_mixed_return_edit(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "return_edit.py"
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    source = """import taichi_forge as ti
@ti.func
def clamp(x):
    return FORMULA
@ti.kernel
def mixed(x: ti.f32) -> ti.f32:
    return clamp(x) + clamp(0.5)
@ti.kernel
def other(x: ti.f32) -> ti.f32:
    return clamp(x)
@ti.kernel
def independent(x: ti.f32) -> ti.f32:
    return x + 1
"""
    cache = tmp_path / "cache"
    base = "ti.min(x, 1.0)"
    for label, expr, result in (("seed", base, 1.5), ("integer", f"ti.cast({base}, ti.i32)", 1.0),
                                ("restore", base, 1.5), ("next", "ti.min(x, 0.25)", 0.5)):
        if label == "restore":
            (tmp_path / "seed").rename(tmp_path / "retired")
        path.write_text(source.replace("FORMULA", expr))
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            assert package.host.mixed(2.0) == result
            assert package.host.other(0.125) == (0.0 if label == "integer" else 0.125)
            assert package.host.independent(2.0) == 3.0
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        log = capfd.readouterr().err
        if label in ("integer", "restore"):
            assert "run producer worker" not in log
            assert "discover selected declarations in isolated linker" in log
            assert "continuing with the package producer" not in log
            assert stats["unified_root_emissions"] == 2
        if label == "restore":
            assert (dest / "code.tcm").read_bytes() == (tmp_path / "retired/code.tcm").read_bytes()
        if label == "next":
            assert stats["value_function_emissions"] == 1
            assert stats["unified_root_emissions"] == 0


def test_shared_formula_does_not_rebuild_peer_template_contexts(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.compilation.declaration_replay import select
    from taichi_forge_runtime.aot import Runtime, load_package
    from taichi_forge_runtime.aot._package_manifest import decode_manifest

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    model = src / "neighbors.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    source = """import taichi_forge as ti
@ti.func
def cap(x):
    return ti.min(x, LIMIT)

@ti.data_oriented
class State:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.x = scope.field(ti.f32, shape=())

    @ti.kernel
    def predict(self) -> ti.f32:
        return cap(self.x[None])

    @ti.kernel
    def mixed(self) -> ti.f32:
        return cap(self.x[None]) + cap(0.5) + cap(1)

    @ti.kernel
    def add(self, peer: ti.template()):
        self.x[None] += peer.x[None]

    def update(self, peer: 'State'):
        self.add(peer)

@ti.data_oriented
class Derived(State):
    pass
"""

    def build(label, limit, *, change_peer=False):
        text = source.replace("LIMIT", str(limit))
        if change_peer:
            text = text.replace("+= peer.x", "-= peer.x")
        model.write_text(text)
        dest = tmp_path / label
        cache = tmp_path / ("fresh-" + label if label.startswith("clean") else "cache")
        try:
            ti.aot.export_package(importlib.import_module(model.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            host = package.module(model.stem)
            for cls in (host.State, host.Derived):
                a, b = cls(), host.State()
                a.x[None], b.x[None] = 2.0, 0.5
                assert a.predict() == limit
                assert a.mixed() == limit + min(0.5, limit) + limit
                a.update(b)
                assert a.x[None] == (1.5 if change_peer else 2.5)
                assert b.x[None] == 0.5
                b.update(b)
                assert b.x[None] == (0.0 if change_peer else 1.0)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        if label == "seed":
            records = json.loads((cache / "portable/declarations/latest.json").read_bytes())["resolved_sources"]
            from taichi_forge_runtime.aot import open_indexed_library

            manifest = decode_manifest(open_indexed_library(dest).unified_document()["base"])
            assert select(records, [model.stem], [], src, manifest, helper="neighbors.cap")
            # Even when the edited function has the same scalar ABI, an
            # unproven peer tuple must force normal declaration resolution.
            owners = manifest["function_entries"]["neighbors.State.add"]["owners"]
            owners["neighbors.State"][0]["inputs"]["peer"] = "neighbors.Derived"
            assert select(records, [model.stem], [], src, manifest, helper="neighbors.cap") is None
        if label == "edit":
            assert stats["reused_declaration_modules"] == [model.stem]
            assert stats["unified_root_emissions"] == stats["sealed_caller_relinks"] == 1
        if label == "peer":
            assert "reused_declaration_modules" not in stats
            assert stats["rebuilt_kernel"] == "neighbors.State.add"
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    build("seed", 1.0)
    assert build("edit", 0.25) == build("clean", 0.25)
    assert build("peer", 0.25, change_peer=True) == build("clean-peer", 0.25, change_peer=True)


def test_method_scalar_projection_keeps_calling_convention_and_other_inputs():
    from taichi_forge_build._kernel_edits import source_bodies

    source = """import taichi_forge as ti
class Model:
    @ti.kernel
    def run(self, x: ti.i32) -> ti.i64:
        return x
"""

    def project(text):
        outline, rows = source_bodies(text.encode(), syntax=[])
        return outline, rows["Model.run"]

    outline, row = project(source)
    wide, edited = project(source.replace("ti.i32", "ti.i64"))
    assert wide == outline and edited[1] != row[1] and edited[2:] != row[2:]
    for annotation in ("other.i32", "ti.template()", "make_type()", "ti.types.vector(2, ti.i32)"):
        assert project(source.replace("ti.i32", annotation))[0] != outline
    for before, after in (("x:", "other:"), ("ti.i32", "ti.i32 = 1"), ("-> ti.i64", "-> ti.f32")):
        assert project(source.replace(before, after))[0] != outline


def test_method_bound_outline_keeps_structural_calls_and_shadowed_names():
    import ast
    from taichi_forge.aot._package_export.compilation.declaration_replay import _bindings
    from taichi_forge_build._kernel_edits import dsl_modules, source_bodies

    def summary(expr, extra=""):
        body = f"""import taichi_forge as tf
{extra}
class Model:
    @tf.kernel
    def update(self):
        self.y[None] = {expr}
"""
        outline, entries = source_bodies(body.encode(), syntax=[])
        tree = ast.parse(body)
        _, stable = dsl_modules(tree.body)
        binding = _bindings(tree.body[-1].body[0], stable)
        return (outline, binding), entries["Model.update"]

    clamp = "tf.min(tf.max(self.x[None], 0.125), 1.0)"
    before, old = summary(clamp)
    for expr in (clamp.replace("0.125", "0.25"), clamp.replace("1.0", "0.75")):
        after, new = summary(expr)
        assert before == after and old[1] != new[1] and old[2:] == new[2:]
    for expr in (clamp.replace("0.125", "0"), clamp.replace("max", "min"), clamp.replace("self.x", "self.z"),
                 clamp.replace("0.125", "True")):
        assert all(x != y for x, y in zip(summary(expr)[0], before))
    for wrapper in ("tf.static({})", "range({})", "load_asset({})", "tf.loop_config(block_dim={})"):
        old = summary(wrapper.format(clamp))[0]
        new = summary(wrapper.format(clamp.replace("1.0", "0.75")))[0]
        assert all(x != y for x, y in zip(old, new))
    for extra in ("tf = plugin", "tf.max = callback", "from plugin import taichi as tf", "from plugin import *",
                  "def f(tf): pass", "import plugin as tf"):
        old = summary(clamp, extra)[0]
        new = summary(clamp.replace("1.0", "0.75"), extra)[0]
        assert all(x != y for x, y in zip(old, new))


@pytest.mark.parametrize("bound", ["threshold", "bound", "call", "first", "scale"])
@pytest.mark.parametrize("loop", [False, True])
def test_static_arm_edits_recheck_only_reachable_thresholds(tmp_path, monkeypatch, loop, bound):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    model = src / "filter_threshold.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    source = """import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, active: bool, ready: bool):
        self.active, self.ready = active, ready
        scope = ti.experimental.ResourceScope(self)
        scope.static("active", choices=(False, True))
        scope.static("ready", choices=(False, True))
        scope.base = scope.field(ti.i32, shape=(), initialization="zero")
        if self.ready:
            scope.extra = scope.field(ti.i32, shape=(), initialization="zero")
        if self.active:
            scope.bias = scope.field(ti.i32, shape=(), initialization="zero")

    @ti.kernel
    def read(self, x: ti.i32) -> ti.i32:
        result = x + self.base[None]
        if ti.static(self.active):
            if x > LIMIT:
                result += 10 + self.bias[None]
        else:
            result -= 1
        return result + self.extra[None]
"""
    if loop:
        source = source.replace("        if ti.static(self.active):", """        for j in ti.static(range(2)):
            if ti.static(j == 0):
                if x > LIMIT:
                    result += 3
        if ti.static(self.active):""")

    if bound in ("call", "first"):
        source = source.replace("@ti.data_oriented", """@ti.func
def limited(x):
    return ti.min(x, 10)

@ti.data_oriented""").replace("10 + self.bias[None]", "limited(x) + self.bias[None] + EXTRA")
        if bound == "first":
            source = source.replace("limited(x) + self.bias", "x + self.bias")
    elif bound == "bound":
        import re

        # One edit is hidden for the inactive receiver. The unrolled loop
        # also visits the true arm, so its capture must never be restored.
        source = re.sub(r"^( +)if x > LIMIT:", r"\1clamped = ti.min(ti.max(x, 0), LIMIT)\n\1if x > clamped:",
                        source, flags=re.MULTILINE)

    def build(tag, limit, fresh=False):
        edited = source.replace("LIMIT", str(limit)).replace("EXTRA", "limited(2)" if limit == 6 else "0")
        if bound == "scale":
            edited = source.replace("LIMIT", "4")
            if limit == 6:
                edited = edited.replace("10 + self.bias[None]", "(10 + self.bias[None]) * 2")
                edited = edited.replace("result += 3", "result += 3 * 2")
        if tag == "repaired":
            edited = edited.replace("return result + self.extra[None]", "return result")
        model.write_text(edited)
        dest = tmp_path / (tag + "-reference" if fresh else tag)
        cache = tmp_path / (tag + "-fresh" if fresh else "cache")
        try:
            ti.aot.export_package(importlib.import_module(model.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            for active in (False, True):
                cls = package.module(model.stem).Model
                expected = 5 + (3 if loop and 5 > limit else 0)
                increment = (5 + 2 * (limit == 6)) if bound in ("call", "first") else 10
                if bound == "scale":
                    factor = 2 if limit == 6 else 1
                    expected = 5 + 3 * loop * factor + (10 * factor if active else -1)
                else:
                    expected += increment * (5 > limit) if active else -1
                assert cls(active, True).read(5) == expected
                if bound in ("call", "first") and active:
                    assert cls(True, True).read(9) == 18 + 2 * (limit == 6) + 3 * loop
                missing = cls(active, False)
                if tag == "repaired":
                    assert missing.read(5) == expected
                else:
                    with pytest.raises(ValueError, match="configuration|variant|selection"):
                        missing.read(5)
        if not fresh and tag != "initial":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            if tag != "repaired":
                assert stats["rebuilt_kernel"] == "filter_threshold.Model.read"
                assert stats["reused_declaration_modules"] == [model.stem]
            else:
                history = json.loads((cache / "portable/declarations/latest.json").read_bytes())
                assert not any(history["rejections"].values())
            reusable = int(not loop and tag != "repaired")
            assert stats["unified_root_emissions"] == 2 - reusable
            assert stats["unified_capture_restores"] == reusable
            assert stats["inactive_rejection_reuses"] == reusable
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    original = build("initial", 4)
    assert build("edited", 6) == build("reference", 6, fresh=True)
    assert build("back", 4) == original
    # Removal of the missing access and a threshold edit in the same
    # update must admit both formerly rejected configurations.
    if not loop:
        assert build("repaired", 6) == build("repaired", 6, fresh=True)


def test_template_call_edits_keep_only_inactive_operands(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    model = src / "call_coefficients.py"
    monkeypatch.delitem(sys.modules, model.stem, raising=False)
    original = """import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.i32, shape=())

    @ti.kernel
    def read(self, x: ti.i32, policy: ti.template(), diagnostics: ti.template()) -> ti.i32:
        value = x + self.bias[None]
        if ti.static(diagnostics):
            value = value * 2
        else:
            value = value * 3
        return value + policy

    def report(self, x):
        return self.read(x, 1, True)

    def step(self, x):
        return self.read(x, 3, False)
"""
    diagnostic = original.replace("value * 2", "value * 5")
    step = diagnostic.replace("value * 3", "value * 7")
    bare = step.replace("value * 7", "value")
    nested = bare.replace("value = value\n", "value = (value + 2) * 3\n")
    active = nested.replace("value + 2", "value - 1").replace("value * 5", "value * 6")
    flipped = step.replace("ti.static(diagnostics)", "ti.static(not diagnostics)")
    cache = tmp_path / "cache"
    for label, source, expected, hits in (
        ("initial", original, (9, 15), 0),
        ("report", diagnostic, (21, 15), 1),
        ("step", step, (21, 31), 1),
        ("remove", bare, (21, 7), 1),
        ("insert", nested, (21, 21), 1),
        ("both", active, (25, 12), 0),
        ("restore", step, (21, 31), 0),
        ("guard", flipped, (29, 23), 0),
        ("clean", step, (21, 31), 0),
    ):
        model.write_text(source, encoding="utf8")
        dest = tmp_path / label
        if label == "clean":
            cache = tmp_path / "fresh"
        try:
            ti.aot.export_package(importlib.import_module(model.stem), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(model.stem, None)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["unified_capture_restores"] == hits
        assert stats["unified_root_emissions"] == 2 - hits
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            instance = package.host.Model()
            instance.bias[None] = 1
            assert (instance.report(3), instance.step(3)) == expected
            with pytest.raises(ValueError, match="definition-proven domain"):
                instance.read(3, 3, True)
    for name in ("code.tcm", "package.json"):
        for label in ("step", "restore"):
            assert (tmp_path / label / name).read_bytes() == (tmp_path / "clean" / name).read_bytes()


def test_vector_store_keeps_nested_calls_lanes_and_guards():
    from taichi_forge_build._kernel_edits import source_bodies

    def inputs(expr, extra=""):
        text = f"""import taichi_forge as ti
{extra}
class Output:
    @ti.kernel
    def store(self, value: ti.i32):
        self.data[None] = {expr}
"""
        outline, bodies = source_bodies(text.encode(), syntax=[])
        return outline, bodies["Output.store"]

    pack = "ti.math.vec2(ti.cast(value, ti.f32), self.bias[None])"
    scaled = pack.replace("ti.f32)", "ti.f32) * 2.0")
    outline, body = inputs(pack)
    assert inputs(scaled)[0] == outline
    assert inputs(scaled)[1] != body
    for other in (pack.replace("value,", "value * 2,"),
                  pack.replace("self.bias", "self.offset"),
                  pack.replace("ti.f32", "ti.f64"),
                  "ti.math.vec2(self.bias[None], ti.cast(value, ti.f32))"):
        assert inputs(other)[0] != outline
    for extra in ("ti = plugin", "ti.math = plugin", "ti.math.vec2 = plugin", "def shadow(ti): pass", "from plugin import *"):
        assert inputs(pack, extra)[0] != inputs(scaled, extra)[0]
    for wrapper in ("ti.static({})", "plugin({})"):
        assert inputs(wrapper.format(pack))[0] != inputs(wrapper.format(scaled))[0]


def test_vector_store_changes_only_one_template_body(tmp_path, monkeypatch):
    import numpy as np
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "vector_output.py"
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    original = """import taichi_forge as ti
@ti.data_oriented
class Output:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.i32, shape=(), initialization="zero")

    @ti.kernel
    def clear(self):
        self.bias[None] = 0

    @ti.kernel
    def store(self, x: ti.i32, out: ti.types.ndarray(ti.math.vec2, 1), extra: ti.template()):
        if ti.static(extra):
            out[0] = ti.math.vec2(self.bias[None], ti.cast(x, ti.f32))
        else:
            out[0] = ti.math.vec2(x, self.bias[None])

    def write(self, x, main, details):
        self.store(x, main, False)
        self.store(x, details, True)
"""
    scaled = original.replace("ti.f32))", "ti.f32) * 2.0)")
    cache = tmp_path / "cache"
    for tag, text, factor in (("first", original, 1), ("change", scaled, 2),
                              ("back", original, 1), ("clean", scaled, 2)):
        if tag == "clean":
            cache = tmp_path / "clean-cache"
        path.write_text(text, encoding="utf8")
        output = tmp_path / tag
        try:
            ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", build_cache=cache, source_root=src)
        finally:
            sys.modules.pop(path.stem, None)
        if tag in ("change", "back"):
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_kernel"] == "vector_output.Output.store"
            assert stats["unified_capture_restores"] == stats["unified_root_emissions"] == 1
        with Runtime("cpu") as rt, load_package(rt, output) as pkg:
            main, details = (np.empty((1, 2), dtype="f") for _ in range(2))
            pkg.host.Output().write(3, main, details)
            np.testing.assert_array_equal(main, [[3, 0]])
            np.testing.assert_array_equal(details, [[0, 3 * factor]])
    for member in ("code.tcm", "package.json"):
        for left, right in (("first", "back"), ("change", "clean")):
            assert (tmp_path / left / member).read_bytes() == (tmp_path / right / member).read_bytes()
