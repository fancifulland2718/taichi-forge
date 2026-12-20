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
