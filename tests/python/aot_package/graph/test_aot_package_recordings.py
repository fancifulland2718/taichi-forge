"""Recorded value expansion, helper writes, relinking and caller removal."""

import importlib
import json
from pathlib import Path
import sys

import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package
from tests.python.aot_package.support.inventory import CYCLIC_WRITE_INVENTORY_SOURCE


def _recorded_value_source(write_input, vector):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def cap(x):
    return ti.min(x, 1.0)
""").replace("ti.i32", "ti.f32")
    body = "self.values[i] += self.unused[i] + cap(3.0)"
    if vector:
        source = source.replace("def cap(x):\n    return ti.min(x, 1.0)", """def project(v) -> (ti.f32, ti.types.vector(2, ti.f32)):
    length = v.norm()
    unit = ti.Vector.zero(ti.f32, 2)
    if length > 0:
        if ti.static(ti.lang.misc.is_extension_supported(ti.lang.impl.current_cfg().arch, ti.extension.data64)):
            wide = v.cast(ti.f64)
            unit = (wide / wide.norm()).cast(ti.f32)
        else:
            unit = v / length
    return length, unit""")
        body = """length, unit = project(ti.Vector([self.unused[i], 0.0]))
            self.values[i] += length + unit[0]"""
    if write_input:
        body += "\n            self.mutate(i)"
        source = source.replace("def update(self, i):", "def mutate(self, i):").replace(
            "self.values[i] += 1", "self.unused[i] += 1")
    return source.replace("self.update(i)", body)


@pytest.mark.parametrize("write_input", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_unified_recording_preserves_value_call_write_set(tmp_path, monkeypatch, write_input, vector):
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    name = "recorded_values"
    monkeypatch.delitem(sys.modules, name, raising=False)
    (src / (name + ".py")).write_text(_recorded_value_source(write_input, vector))
    dest = tmp_path / "out"

    def check(model):
        copies = model.checkpoint.copies
        expected = [model.values, model.unused] if write_input else [model.values]
        assert len(copies) == len(expected)
        assert {id(c.source) for c in copies} == set(map(id, expected))
        model.unused[0] = 0.5
        for copy in copies:
            copy.save()
        model.step()
        assert model.values[0] == 1.5
        assert model.unused[0] == 0.5 + write_input
        for copy in copies:
            copy.restore()
        assert model.values[0] == 0 and model.unused[0] == 0.5

    ti.init(arch=ti.cpu, offline_cache=False)
    try:
        module = importlib.import_module(name)
        ti.aot.export_package(module, dest, arch=[ti.cpu], source_root=src, artifact_format="unified-bc-library",
                              build_cache=tmp_path / "cache")
        check(module.Model(5))
    finally:
        ti.reset()
        sys.modules.pop(name, None)
    with Runtime("cpu") as rt, load_package(rt, dest) as package:
        check(package.host.Model(5))


def test_indexed_recording_invalidates_value_call_proof(tmp_path):
    from taichi_forge_build import export_indexed_library
    from taichi_forge_runtime.aot import open_indexed_library

    name = "recorded_projection"
    src = tmp_path / "src"
    src.mkdir()
    cache = tmp_path / "cache"
    pure = _recorded_value_source(write_input=False, vector=True)
    # Leave the caller, ABI and observed positive input unchanged. Another
    # input may now draw a random number, so the old proof must not survive.
    opaque = pure.replace("    length = v.norm()", """    length = v.norm()
    if v[0] < 0.0:
        length += ti.random(ti.f32)""")

    def build(label, source, index):
        (src / (name + ".py")).write_text(source)
        out = tmp_path / label
        export_indexed_library([name], out, source_root=src, arch=["x64"], build_cache=index,
                               distribution=dict(name=name, default=name, exports=[name]))
        with Runtime("cpu") as rt, load_package(rt, out) as package:
            model = package.host.Model(5)
            expected = [model.values, model.unused] if source == opaque else [model.values]
            copies = model.checkpoint.copies
            assert len(copies) == len(expected)
            assert {id(c.source) for c in copies} == set(map(id, expected))
            model.unused[0] = 0.5
            model.step()
            assert model.values[0] == 1.5 and model.unused[0] == 0.5
        return open_indexed_library(out).document

    original = build("original", pure, cache)
    changed = build("changed", opaque, cache)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["rebuilt_kernels"] == [name + ".Model.step"]
    assert changed == build("cold", opaque, tmp_path / "fresh")
    assert original == build("restored", pure, cache)


def test_rebuilt_recording_recovers_shared_value_routes(tmp_path):
    from taichi_forge_build import export_indexed_library
    from taichi_forge_runtime.aot import open_indexed_library

    src = tmp_path / "src"
    src.mkdir()
    name = "shared_recording"
    cache = tmp_path / "cache"
    helper = name + ".gain"
    callers = {name + ".Model.step", name + ".Model.unrelated"}
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("ti.i32", "ti.f32").replace(
        "self.update(i)", "self.values[i] += gain(self.unused[i])").replace(
        "self.unused[i] += 3", "self.unused[i] += gain(self.unused[i])")

    def build(label, delta, *, opaque=False, index=cache):
        body = "    if x < 0.0:\n        x += ti.random(ti.f32)\n" if opaque else ""
        function = f"@ti.func\ndef gain(x):\n{body}    return x + {delta}.0\n"
        (src / (name + ".py")).write_text(source.replace("constructors = 0", "constructors = 0\n" + function))
        out = tmp_path / label
        export_indexed_library([name], out, source_root=src, arch=["x64"], build_cache=index,
                               distribution=dict(name=name, default=name, exports=[name]))
        library = open_indexed_library(out)
        assert set(library.consumers(helper)) == (set() if opaque else callers)
        assert set().union(*library.source_consumers(helper).values()) == callers
        with Runtime("cpu") as rt, load_package(rt, out) as package:
            m = package.host.Model(4)
            assert len(m.checkpoint.copies) == (2 if opaque else 1)
            m.unused[0] = 0.5
            m.step()
            m.unrelated()
            assert m.values[0] == delta + 0.5 and m.unused[0] == delta + 1.0
        return library

    build("opaque", 1, opaque=True)
    restored = build("pure", 2)
    assert restored.document == build("cold", 2, index=tmp_path / "fresh").document
    edited = build("edited", 3)
    assert edited.consumers(helper) == restored.consumers(helper)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["value_function_emissions"] == 1 and not stats["unified_root_emissions"]


@pytest.mark.parametrize("dtype,emissions", [("ti.f32", 1), ("ti.i32", 3)])
def test_recorded_write_expansion_rebuilds_only_the_owning_root(tmp_path, monkeypatch, capfd, dtype, emissions):
    from taichi_forge_build import export_indexed_library
    from taichi_forge_runtime.aot import open_indexed_library

    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    src = tmp_path / "src"
    src.mkdir()
    name = "write_scope"
    roots = [name, "independent"]
    (src / "independent.py").write_text(
        "import taichi_forge as ti\n@ti.kernel\ndef twice(x: ti.i32) -> ti.i32:\n    return 2*x\n")
    cache = tmp_path / "cache"

    def build(label, source, index):
        (src / (name + ".py")).write_text(source)
        out = tmp_path / label
        export_indexed_library(roots, out, source_root=src, arch=["x64"], build_cache=index,
                               distribution=dict(name="inventory", default=name, exports=roots))
        return open_indexed_library(out)

    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("self.update(i)", "self.values[i] += 1.0")
    source = source.replace("ti.i32", dtype)
    original = build("original", source, cache)
    capfd.readouterr()
    changed = source.replace("self.values[i] += 1.0", "self.values[i] += 1.0\n            self.unused[i] += 2")
    linked = build("linked", changed, cache)
    log = capfd.readouterr().err
    initial, reason, _ = log.partition("Projected Host changed in write_scope.py")
    assert reason and "emitted=" not in initial
    # Different element types also require a new save and restore implementation.
    assert log.count("emitted=1") == emissions
    assert "local rebuild declined" not in log and "WinError" not in log
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["rebuilt_public_root"] == name
    assert stats["unified_root_emissions"] == emissions
    assert original.implementations("independent.twice") == linked.implementations("independent.twice")
    assert linked.document == build("cold", changed, tmp_path / "fresh").document
    with Runtime("cpu") as rt, load_package(rt, tmp_path / "linked") as package:
        model = package.host.Model(3)
        copies = model.checkpoint.copies
        assert len(copies) == 2 and {id(c.source) for c in copies} == {id(model.values), id(model.unused)}
        for copy in copies:
            copy.save()
        model.step()
        assert (model.values[0], model.unused[0]) == (1.0, 2)
        for copy in copies:
            copy.restore()
        assert (model.values[0], model.unused[0]) == (0.0, 0)


def test_replacing_recording_recomputes_package_version(tmp_path):
    from taichi_forge_build import export_indexed_library
    from taichi_forge_runtime.aot import open_indexed_library

    src = tmp_path / "src"
    src.mkdir()
    roots = ["record_left", "record_right"]
    cache = tmp_path / "cache"
    contract = dict(name="recording", default=roots[0], exports=roots)
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("ti.i32", "ti.f32").replace(
        "self.update(i)", "self.values[i] += self.unused[i] + 1.0")
    changed = source.replace("builder.dispatch(solver.step)", "builder.dispatch(solver.unrelated)")

    def build(label, index):
        out = tmp_path / label
        export_indexed_library(roots, out, source_root=src, arch=["x64"], build_cache=index, distribution=contract)
        return open_indexed_library(out)

    for name in roots:
        (src / (name + ".py")).write_text(source)
    original = build("original", cache)
    assert original.build_metadata()["version"] == 84
    for i, name in enumerate(roots):
        (src / (name + ".py")).write_text(changed)
        linked = build("linked" + str(i), cache)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["rebuilt_public_root"] == name
        clean = build("clean" + str(i), tmp_path / ("fresh" + str(i)))
        assert linked.document == clean.document
        # The second source still needs logical capture bindings after the first replacement.
        assert linked.build_metadata()["version"] == (84 if i == 0 else 48)
        with Runtime("cpu") as rt, load_package(rt, tmp_path / ("linked" + str(i))) as package:
            model = package.host.Model(3)
            backup, = model.checkpoint.copies
            assert backup.source is model.unused

    for name in roots:
        (src / (name + ".py")).write_text(source)
    assert build("restored", cache).document == original.document


@pytest.mark.parametrize("requirements", [None, {}, {"left": 48}, {"left": 84, "right": True},
                                         {"left": 48, "right": 48}, {"left": 84, "right": 0}])
def test_source_version_proof_requires_complete_coverage(requirements):
    from taichi_forge_build._root_update import _source_versions

    with pytest.raises(ValueError, match="version requirements"):
        _source_versions(dict(sources={"left": "a", "right": "b"}, version=84, source_versions=requirements))


@pytest.mark.parametrize("selected", [None, "model", "side"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_write_inventory_scope_preserves_selected_and_full_declarations(tmp_path, monkeypatch, selected):
    from taichi_forge.aot._package import _preflight_package

    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        """def __init__(self, solver):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('solver', solver)
        sources = ti.aot.written_resources(solver, solver.record)""",
        """def __init__(self, sources):
        scope = ti.experimental.ResourceScope(self)""",
    ).replace("Checkpoint(self)", "Checkpoint(ti.aot.written_resources(self, self.record))")
    package = _source_package(tmp_path, monkeypatch, source, extra_modules={"side": """
import taichi_forge as ti
@ti.data_oriented
class Side:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.x = scope.field(ti.i32, shape=1)
    @ti.kernel
    def advance(self):
        self.x[0] += 1
"""})
    modules = {"definition_fixture." + selected} if selected else None
    sources = _preflight_package(package, portable=True, selected_modules=modules)[0]
    schemas = {name: owners for name, _, _, _, _, _, owners, _ in sources}
    model = schemas["definition_fixture.model"]
    assert "Side" in schemas["definition_fixture.side"]
    assert "Model" in model and "Checkpoint" in model
    assert bool(model["Checkpoint"]["copies"]["constructors"]) == (selected != "side")
    assert any(name.startswith("Copy") for name in model) == (selected != "side")
    assert package.model.constructors == 0


@pytest.mark.parametrize("write_input", [False, True])
@pytest.mark.parametrize("helper", ["scalar", "vector", "captured", "procedure"])
def test_unified_recording_preserves_helper_write_set(tmp_path, monkeypatch, write_input, helper):
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    name = "recorded_values"
    monkeypatch.delitem(sys.modules, name, raising=False)
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def cap(x):
    return ti.min(x, 1.0)
""").replace("ti.i32", "ti.f32")
    body = "self.values[i] += self.unused[i] + cap(3.0)"
    if helper == "vector":
        source = source.replace("def cap(x):\n    return ti.min(x, 1.0)", """def project(v) -> (ti.f32, ti.types.vector(2, ti.f32)):
    length = v.norm()
    unit = ti.Vector.zero(ti.f32, 2)
    if length > 0:
        if ti.static(ti.lang.misc.is_extension_supported(ti.lang.impl.current_cfg().arch, ti.extension.data64)):
            wide = v.cast(ti.f64)
            unit = (wide / wide.norm()).cast(ti.f32)
        else:
            unit = v / length
    return length, unit""")
        body = """length, unit = project(ti.Vector([self.unused[i], 0.0]))
            self.values[i] += length + unit[0]"""
    if helper == "procedure":
        # Two void calls forward array descriptors. Only the inner one
        # writes, and the read-only input must stay out of the snapshot.
        source = source.replace("    def update(self, i):\n        self.values[i] += 1", """    def publish(self, i):
        self.values[i] += self.unused[i] + 1.0
    @ti.func
    def update(self, i):
        self.publish(i)""")
        if write_input:
            source = source.replace("        self.publish(i)", "        self.publish(i)\n        self.unused[i] += 1")
        body = "self.update(i)"
    elif helper == "captured":
        # The array descriptor follows a flattened vector. A read-only
        # capture must not appear in the checkpoint even on a write path.
        source = source.replace("        scope.checkpoint = Checkpoint(self)",
                                "        scope.bias = scope.field(ti.f32, shape=self.n)\n"
                                "        scope.checkpoint = Checkpoint(self)")
        update = "        self.unused[i] += 1\n" if write_input else ""
        source = source.replace(
            "    def update(self, i):\n        self.values[i] += 1",
            "    def offset(self, ids, slot) -> ti.f32:\n"
            "        i = ids[slot]\n"
            "        value = self.unused[i] + self.bias[i]\n"
            + update + "        return value",
        )
        body = "self.values[i] += self.offset(ti.Vector([i, i]), i % 2)"
    elif write_input:
        body += "\n            self.mutate(i)"
        source = source.replace("def update(self, i):", "def mutate(self, i):").replace(
            "self.values[i] += 1", "self.unused[i] += 1")
    (src / (name + ".py")).write_text(source.replace("self.update(i)", body))
    dest = tmp_path / "out"

    def check(model):
        copies = model.checkpoint.copies
        expected = [model.values, model.unused] if write_input else [model.values]
        assert len(copies) == len(expected)
        assert {id(c.source) for c in copies} == set(map(id, expected))
        model.unused[0] = 0.5
        if helper == "captured":
            model.bias[0] = 1.0
        for copy in copies:
            copy.save()
        model.step()
        assert model.values[0] == 1.5
        assert model.unused[0] == 0.5 + write_input
        for copy in copies:
            copy.restore()
        assert model.values[0] == 0 and model.unused[0] == 0.5

    ti.init(arch=ti.cpu, offline_cache=False)
    try:
        module = importlib.import_module(name)
        ti.aot.export_package(module, dest, arch=[ti.cpu], source_root=src, artifact_format="unified-bc-library",
                              build_cache=tmp_path / "cache")
        check(module.Model(5))
    finally:
        ti.reset()
        sys.modules.pop(name, None)
    with Runtime("cpu") as rt, load_package(rt, dest) as package:
        check(package.host.Model(5))


@pytest.mark.parametrize("control", ["write", "record", "typed"])
def test_recorded_formula_preserves_writes_and_rechecks_routing(tmp_path, monkeypatch, capfd, control):
    src = tmp_path / "src"
    src.mkdir()
    name = "observed_arithmetic"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def cap(x):
    return ti.min(x, 1.0)
""").replace("ti.i32", "ti.f32").replace("self.update(i)", "self.values[i] += TERM")
    if control == "typed":
        source = source.replace("self.values[i] += TERM", "self.values[i] += self.unused[i] + TERM")
    cache = tmp_path / "cache"

    def build(label, enabled, fresh=False, changed=False):
        text = source.replace("TERM", "cap(3.0)" if enabled else "3.0")
        if changed:
            if control == "write":
                text = text.replace("self.values[i] += cap(3.0)", "self.unused[i] += cap(3.0)")
            else:
                text = text.replace("builder.dispatch(solver.step)", "builder.dispatch(solver.unrelated)")
        (src / (name + ".py")).write_text(text)
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(name), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=tmp_path / "fresh" if fresh else cache)
        finally:
            sys.modules.pop(name, None)
        log = capfd.readouterr().err
        if not fresh and label != "seed":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert "continuing with the package producer" not in log
            if changed:
                assert stats.get("rebuilt_public_root") == name, log
                assert "run producer worker" not in log
                assert log.count("[AOT incremental] load baseline and select affected definitions") == 1
                assert "discover selected declarations in isolated linker" in log
            else:
                assert stats.get("rebuilt_kernel") == name + ".Model.step", log
                assert stats["reused_declaration_modules"] == [name]
                assert stats["unified_root_emissions"] + stats["unified_root_reuses"] == 1
                if enabled or control != "typed":
                    assert stats["unified_root_emissions"] == int(enabled)
                record = json.loads((cache / "portable/declarations/latest.json").read_bytes())["resolved_sources"][name]
                assert "cap" in record["observed_formulas"] and "cap" not in record["formulas"]
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model(5)
            backup, = model.checkpoint.copies
            assert backup.source is (model.unused if changed else model.values)
            backup.save()
            if changed and control != "write":
                model.unrelated()
            else:
                model.step()
            assert backup.source[0] == (3.0 if not enabled or changed and control != "write" else 1.0)
            backup.restore()
            assert backup.source[0] == 0
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    seed = build("seed", False)
    assert build("added", True) == build("cold", True, fresh=True)
    # Force the reverse incremental edit even with retained publications.
    (tmp_path / "seed").rename(tmp_path / "retired")
    assert build("removed", False) == seed
    build("changed", True, changed=True)


def test_standalone_formula_edges_keep_other_callers(tmp_path, monkeypatch, capfd):
    src = tmp_path / "src"
    src.mkdir()
    modules = ("flux_inputs", "flux_outputs")
    for name in modules:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    (src / "flux_outputs.py").write_text("""import taichi_forge as ti
from flux_inputs import clamp

@ti.kernel
def scaled(x: ti.f64) -> ti.f64:
    return clamp(x) * 2

@ti.kernel
def unrelated(x: ti.i32) -> ti.i32:
    return x + 1
""")
    source = """import taichi_forge as ti
@ti.func
def clamp(x):
    return ti.min(x, LIMIT)

@ti.kernel
def sample(x: ti.f64) -> ti.f64:
    return TERM
"""
    # Removing the last call can turn a capture into a standalone object.
    # Reconnecting must restore the dependency before the next formula edit.
    stages = (("seed", True, 1.0), ("edit", True, 0.75), ("detach", False, 0.75),
              ("attach", True, 0.75), ("post", True, 0.5))
    cache = tmp_path / "cache"
    for label, connected, limit in stages:
        if label == "attach":
            (tmp_path / "edit").rename(tmp_path / "retired")
        text = source.replace("LIMIT", str(limit)).replace("TERM", "clamp(x)" if connected else "x")
        (src / "flux_inputs.py").write_text(text)
        dest = tmp_path / label
        try:
            ti.aot.export_package([importlib.import_module(name) for name in modules], dest, arch=[ti.cpu],
                                  source_root=src, artifact_format="unified-bc-library", build_cache=cache)
        finally:
            for name in modules:
                sys.modules.pop(name, None)
        log = capfd.readouterr().err
        assert "continuing with the package producer" not in log
        state = json.loads((cache / "unified/latest.json").read_bytes())
        assert Path(state["output"]).samefile(dest)
        stats = state["produce"]
        if label in ("detach", "attach"):
            assert stats["rebuilt_kernel"] == "flux_inputs.sample"
            assert stats["reused_declaration_modules"] == ["flux_inputs"]
            assert stats["unified_root_emissions"] == 1 and not stats["helper_caller_relinks"]
            assert log.count("emitted=") == 1
        elif label != "seed":
            assert stats["value_function_emissions"] == 1 and not stats["unified_root_emissions"]
        with Runtime("x64") as runtime, load_package(runtime, dest) as package:
            a, b = (package.module(name) for name in modules)
            assert a.sample(2.0) == (limit if connected else 2.0)
            assert b.scaled(2.0) == limit * 2 and b.unrelated(3) == 4
            x = 0.125 + 2**-40
            assert a.sample(x) == x and b.scaled(x) == 2 * x


@pytest.mark.parametrize("local", [False, True])
def test_recorded_caller_removal_uses_published_coefficient(tmp_path, monkeypatch, capfd, local):
    from taichi_forge_build._frozen import _output_files

    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    src = tmp_path / "src"
    src.mkdir()
    name = "observed_coefficients"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.delitem(sys.modules, name, raising=False)
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def cap(x):
    return ti.min(x, LIMIT)
""").replace("ti.i32", "ti.f32").replace("self.update(i)", "self.values[i] += TERM").replace(
        "self.unused[i] += 3", "self.unused[i] += cap(3.0)")
    if local:
        source = source.replace("return ti.min(x, LIMIT)", "scaled = x * LIMIT\n    return ti.min(scaled, LIMIT)")
    cache = tmp_path / "cache"
    stages = [("seed", False, 1.0), ("add", True, 1.0), ("edit", True, 0.25), ("remove", False, 0.25)]
    if local:
        # The retained caller was built at 1.0. Reintroduce the recorded
        # caller at a different coefficient, then restore the original value.
        # Both must follow further edits even when only one needs redirection.
        stages += [("rejoin", True, 0.25), ("restore", True, 1.0), ("copy", True, 1.0),
                   ("again", True, 0.75), ("integer", True, 0.75), ("float", True, 0.5),
                   ("post", True, 0.375)]
    published = {}
    for label, use, limit in stages:
        text = source.replace("TERM", "cap(3.0)" if use else "3.0")
        if label == "integer":
            text = text.replace("return ti.min(scaled, LIMIT)", "return ti.cast(ti.min(scaled, LIMIT), ti.i32)")
        text = text.replace("LIMIT", str(limit))
        (src / (name + ".py")).write_text(text)
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(name), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(name, None)
        log = capfd.readouterr().err
        assert "continuing with the package producer" not in log
        hit = "up to date (whole package reused)" in log
        if label == "copy":
            assert hit, log
        if hit:
            # A verified copy has no new emissions. The last producer
            # record may belong to a different request altogether.
            assert "run producer worker" not in log and "emitted=" not in log
            assert _output_files(dest) == published[text]
        else:
            state = json.loads((cache / "unified/latest.json").read_bytes())
            assert Path(state["output"]).samefile(dest)
            stats = state["produce"]
            if label in ("integer", "float"):
                assert set(stats["rebuilt_kernels"]) == {name + ".Model.step", name + ".Model.unrelated"}
                # The loops differ only in field binding. Recapture both
                # callers, sharing the emitted root in either direction.
                assert stats["unified_root_emissions"] == stats["unified_root_reuses"] == 1
            elif label in ("edit", "restore", "again", "post"):
                assert stats["value_function_emissions"] == 1 and stats["unified_root_emissions"] == 0
            elif label != "seed":
                assert stats["rebuilt_kernel"] == name + ".Model.step"
                assert stats["reused_declaration_modules"] == [name]
        published[text] = _output_files(dest)
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model(4)
            copy, = model.checkpoint.copies
            assert copy.source is model.values
            copy.save()
            model.step()
            model.unrelated()
            expected = int(limit) if label == "integer" else limit
            assert model.values[0] == (expected if use else 3.0) and model.unused[0] == expected
            copy.restore()
            assert model.values[0] == 0.0 and model.unused[0] == expected


def test_unrecorded_caller_can_use_unchanged_recorded_formula(tmp_path, monkeypatch, capfd):
    src = tmp_path / "src"
    src.mkdir()
    name = "shared_recorded_call"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def cap(x):
    return ti.min(x, 1.0)
""").replace("self.update(i)", "self.values[i] += cap(2.0)").replace("ti.i32", "ti.f32")
    source = source.replace("self.unused[i] += 3", "self.unused[i] += OFFSET")
    cache = tmp_path / "cache"

    def build(label, term, target="step", fresh=False):
        text = source.replace("OFFSET", term).replace("builder.dispatch(solver.step)",
                                                      f"builder.dispatch(solver.{target})")
        (src / (name + ".py")).write_text(text)
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(name), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=tmp_path / "fresh" if fresh else cache)
        finally:
            sys.modules.pop(name, None)
        log = capfd.readouterr().err
        if not fresh and label != "seed":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            if target == "step":
                assert stats.get("rebuilt_kernel") == name + ".Model.unrelated", log
                assert stats["reused_declaration_modules"] == [name]
                assert stats["unified_root_emissions"] == 1
            else:
                assert stats["rebuilt_public_root"] == name
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model(5)
            backup, = model.checkpoint.copies
            assert backup.source is (model.values if target == "step" else model.unused)
            model.step()
            model.unrelated()
            backup.save()
            getattr(model, target)()
            backup.restore()
            assert model.values[0] == 1.0 and model.unused[0] == (3.0 if term == "3.0" else 1.0)
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    seed = build("seed", "3.0")
    assert build("added", "cap(3.0)") == build("cold", "cap(3.0)", fresh=True)
    assert build("removed", "3.0") == seed
    build("rerouted", "cap(3.0)", "unrelated")


@pytest.mark.parametrize("first", [True, False])
def test_graph_inventory_rechecks_observed_calls_and_host_routing(tmp_path, monkeypatch, capfd, first):
    src = tmp_path / "src"
    src.mkdir()
    name = "observed_device_call"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def cap(x):
    return ti.min(x, 1.0)
""").replace("self.update(i)", "self.values[i] += cap(self.values[i]) + OFFSET")
    if first:
        source = source.replace("cap(self.values[i]) + OFFSET", "OFFSET")
    cache = tmp_path / "cache"
    for label, target, extra in (("seed", "step", "0.5"), ("observed", "step", "cap(0.25)"),
                                 ("reroute", "unrelated", "cap(0.25)"), ("restore", "step", "0.5")):
        text = source.replace("OFFSET", extra).replace("builder.dispatch(solver.step)",
                                                      f"builder.dispatch(solver.{target})")
        (src / (name + ".py")).write_text(text)
        dest = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(name), dest, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(name, None)
        log = capfd.readouterr().err
        if label == "seed" and first:
            records = json.loads((cache / "portable/declarations/latest.json").read_bytes())["resolved_sources"]
            assert "cap" in records[name]["formulas"]
            assert "Model.step" not in records[name]["unobserved_kernels"]
        if label != "seed":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_public_root"] == name
            assert stats["unified_root_emissions"] == {"observed": 1, "reroute": 2, "restore": 3}[label]
        if label == "observed":
            assert "Missing declaration evidence for changed calls" in log
            assert "entry scope insufficient" not in log
            assert "run producer worker" not in log
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model(5)
            backup, = model.checkpoint.copies
            assert backup.source is (model.values if target == "step" else model.unused)
            model.step()
            backup.save()
            getattr(model, target)()
            backup.restore()
            assert model.unused[0] == 0 and model.values[0] == (0.5 if extra == "0.5" else 0.25)


@test_utils.test(arch=[ti.cpu], offline_cache=False)
def test_graph_inventory_excludes_observed_coefficients_from_declaration_replay(tmp_path, monkeypatch):
    from taichi_forge.aot._package import _package_source_inputs, _preflight_package
    from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache
    from taichi_forge.aot._package_export.compilation.declaration_replay import record_sources

    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def recorded(x):
    return ti.max(x, 0.0)
@ti.func
def independent(x):
    return x * 2.0
""").replace("self.values[i] += 1", "self.values[i] += recorded(self.values[i])")
    package = _source_package(tmp_path, monkeypatch, source)
    inputs = _package_source_inputs(package, ti.cpu, None)
    cache = PackageBuildCache(tmp_path / "cache", inputs[0], inputs[3], inputs[6], (), "unified-bc-library")
    sources, _, _, _, imported, _, calls, factories, _, _ = _preflight_package(
        package, inputs=inputs, portable=True, build_cache=cache)
    records = record_sources(sources, {}, calls, factories, imported, cache.inventory_functions)
    record = records[package.model.__name__]
    assert set(record["formulas"]) == {"independent"}
    assert set(record["observed_formulas"]) == {"recorded"}
    assert "Model.step" not in record["unobserved_kernels"]
    assert "Model.unrelated" in record["unobserved_kernels"]
