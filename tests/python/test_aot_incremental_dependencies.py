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
    from taichi_forge_build._kernel_update import _fresh_roots

    root = tmp_path / "unloaded_model.py"
    root.write_text("raise AssertionError('inventory must not import application code')")
    (tmp_path / "sibling_model.py").write_text("value = 1")
    names = ["unloaded_model"]
    assert _fresh_roots(tmp_path, names) == [("unloaded_model", str(root.resolve()))]
    assert _fresh_roots(tmp_path, ["absent"]) is None
    with monkeypatch.context() as context:
        context.setitem(sys.modules, "sibling_model", ModuleType("sibling_model"))
        assert _fresh_roots(tmp_path, names) is None

    ti.init(arch=ti.cpu, enable_fallback=False)
    try:
        assert _fresh_roots(tmp_path, names) is None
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
            assert "produce selected definitions in incremental worker" in log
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
    from taichi_forge.aot._package_declaration_replay import _formula_binding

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
                assert "produce selected definitions in incremental worker" in log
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
            assert "produce selected definitions in incremental worker" in log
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


def test_local_formula_calls_require_value_inputs():
    import ast
    from taichi_forge.aot._package_declaration_replay import _bindings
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
            assert "produce selected definitions in incremental worker" in log
            assert "continuing with the package producer" not in log
            assert stats["unified_root_emissions"] == 2
        if label == "restore":
            assert (dest / "code.tcm").read_bytes() == (tmp_path / "seed/code.tcm").read_bytes()
        if label == "next":
            assert stats["value_function_emissions"] == 1
            assert stats["unified_root_emissions"] == 0


def test_shared_formula_does_not_rebuild_peer_template_contexts(tmp_path, monkeypatch):
    from taichi_forge.aot._package_declaration_replay import select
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
            manifest = decode_manifest(json.loads((dest / "package.json").read_bytes())["base"])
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


def test_method_bound_outline_keeps_structural_calls_and_shadowed_names():
    import ast
    from taichi_forge.aot._package_declaration_replay import _bindings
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
