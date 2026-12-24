"""Frozen edits, affected roots, method families and relinking."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package
from tests.python.aot_package.support.inventory import TEMPLATE_FACTORY_SOURCE


def test_relinked_leaf_preserves_cpu_forwarding_specialization(tmp_path, monkeypatch, capfd):
    from contextlib import closing
    from taichi_forge_runtime.aot import Scalar
    from taichi_forge_runtime.aot._package_manifest import decode_manifest

    src = tmp_path / "src"
    src.mkdir()
    name = "forwarded_gain"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    monkeypatch.delitem(sys.modules, name, raising=False)
    source = """import taichi_forge as ti
@ti.real_func
def leaf(pair: ti.types.vector(2, ti.i32), active: ti.i32, mode: ti.i32) -> ti.i32:
    result = pair[0] - pair[1]
    if active:
        result += GAIN * mode
    return result

@ti.real_func
def forward(x: ti.i32, active: ti.i32, mode: ti.i32) -> ti.i32:
    return leaf(ti.Vector([x, -x]), active, mode)

@ti.kernel
def choose(out: ti.types.ndarray(ti.i32, 1), active: ti.i32, mode: ti.i32, live: ti.i32):
    out[0] = forward(live, active, mode)
"""
    for label, gain in (("seed", 3), ("edit", 5), ("cold", 5)):
        (src / (name + ".py")).write_text(source.replace("GAIN", str(gain)))
        out = tmp_path / label
        cache = tmp_path / ("fresh" if label == "cold" else "cache")
        try:
            ti.aot.export_package(importlib.import_module(name), out, arch=ti.cpu, source_root=src,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(name, None)
        log = capfd.readouterr().err
        if label == "edit":
            assert "continuing with the package producer" not in log
            counts = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert counts["value_function_emissions"] == 1 and counts["unified_root_emissions"] == 0

        from taichi_forge_runtime.aot import open_indexed_library

        manifest = decode_manifest(open_indexed_library(out).unified_document()["base"])
        symbol, = manifest["entries"]
        with Runtime("x64") as runtime, runtime.load_module(out / "code.tcm") as module, closing(
                runtime.ndarray("i32", (1,))) as data:
            kernel = module.kernel(symbol)
            # A replacement can read mode before the branch. The read is
            # dead only when the fixed guard removes its last actual user.
            cases = (
                # active, mode, live, fixed arguments, compiled, probed
                (0, 2, 7, (1, 2), True, False),
                (0, 3, -5, (1, 2), False, True),
                (0, 4, 6, (1, 2), False, False),
                (1, 6, 8, (1, 2), True, False),
                (1, 7, 6, (1, 2), True, True),
                (1, 4, 6, (2,), True, False),
                (0, 9, 9, (1, 2), False, False),
            )
            for active, mode, x, fixed, miss, probe in cases:
                bound = kernel.bind(data, Scalar("i32", active), Scalar("i32", mode), Scalar("i32", x))
                with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=fixed) as call:
                    call.submit().wait()
                assert data.to_numpy().tolist() == [2 * x + gain * mode * active]
                paths = [row["path"] for row in profile.records(include_python=False)]
                assert any(path.endswith("cpp.unified.prepare.compile") for path in paths) == miss, (label, active, mode)
                assert any(path.endswith("check_forwarded_scalar") for path in paths) == probe, (label, active, mode)


@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=True)
def test_package_incremental_reuses_only_current_missing_resource(tmp_path, monkeypatch):
    import gc
    import weakref
    from taichi_forge.aot._component import _DefinitionMissingResource
    from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    ti.lang.impl.current_cfg().offline_cache_file_path = str(tmp_path / "native")
    arch = ti.lang.impl.current_cfg().arch
    artifact_format = "bc" if arch == ti.cpu else None
    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, enabled: bool, passes: int):
        self.enabled = enabled
        self.passes = passes
        s = ti.experimental.ResourceScope(self)
        s.static('enabled', choices=(False, True))
        s.static('passes', choices=(0, 1))
        s.output = s.field(ti.i32, shape=())
        s.workspace = s.field(ti.i32, shape=()) if self.enabled else None
    @ti.func
    def value(self):
        result = 11
        for _ in ti.static(range(self.passes)):
            result = self.workspace[None] + 3
        return result
    @ti.kernel
    def step(self):
        self.output[None] = self.value()
"""
    cache = tmp_path / "cache"
    discarded = []
    retire = PackageCompilation.discard_capture

    def record(compilation, kernel):
        discarded.append(kernel.func.__qualname__)
        return retire(compilation, kernel)

    monkeypatch.setattr(PackageCompilation, "discard_capture", record)

    def build(label, text):
        root = tmp_path / label
        root.mkdir()
        package = _source_package(root, monkeypatch, text)
        discarded.clear()
        output = root / "sdk"
        ti.aot.export_package(package.model, output, artifact_format=artifact_format, build_cache=cache)
        if label == "seed":
            baseline = json.loads((cache / "latest.json").read_bytes())
            assert any(symbol is None for family in baseline["entry_families"].values()
                       for _, symbol, _ in family["visits"])
            # A full hit must carry the complete dependency index to the next edit.
            with monkeypatch.context() as whole_hit:
                whole_hit.setattr("taichi_forge.aot._package._preflight_package",
                                  lambda *a, **kw: pytest.fail("identical package missed whole-result reuse"))
                ti.aot.export_package(package.model, tmp_path / "untouched", artifact_format=artifact_format,
                                      build_cache=cache)
            untouched = json.loads((cache / "latest.json").read_bytes())
            assert untouched["output"] == str(tmp_path / "untouched")
            for key in ("captures", "layouts", "rejections", "entry_families"):
                assert untouched[key] == baseline[key]
        return output

    build("seed", source)
    assert discarded
    index = cache / "latest.json"
    saved = index.read_bytes()
    restored = []
    expected_rejections = []
    reject = PackageBuildCache.reject_if_missing

    def reject_candidate(cache, *args, expected=None):
        if expected is not None:
            expected_rejections.append(expected)
        return reject(cache, *args, expected=expected)

    initialize = _DefinitionMissingResource.__init__
    collect = gc.collect

    def track(error, *args, **kwargs):
        initialize(error, *args, **kwargs)
        if not error.materialized:
            restored.append(weakref.ref(error))

    def check_before_collection(*args):
        # A cached rejection must release its traceback and owner as soon as
        # the explorer handles it, even with producer cyclic GC suspended.
        assert all(ref() is None for ref in restored)
        return collect(*args)

    with monkeypatch.context() as capture:
        capture.setattr(_DefinitionMissingResource, "__init__", track)
        capture.setattr(PackageBuildCache, "reject_if_missing", reject_candidate)
        capture.setattr(gc, "collect", check_before_collection)
        warm = build("warm", source)
    assert expected_rejections and restored and not discarded
    with Runtime(arch.name) as runtime, load_package(runtime, warm) as sdk:
        model = sdk.host.Model(True, 1)
        model.step()
        assert model.output[None] == 3
        bypassed = sdk.host.Model(False, 0)
        bypassed.step()
        assert bypassed.output[None] == 11
        with pytest.raises(ValueError, match="configuration|variant|selection"):
            sdk.host.Model(False, 1).step()

    damaged = json.loads(saved)
    for bucket in damaged["rejections"].values():
        for receipt in bucket.values():
            receipt["object"] = ""
    index.write_text(json.dumps(damaged), encoding="utf8")
    build("damaged", source)
    assert discarded

    for label, original, replacement, expected in (
        ("helper_edit", "self.workspace[None] + 3", "7", 7),
        ("storage_edit", " if self.enabled else None", "", 3),
    ):
        index.write_bytes(saved)
        out = build(label, source.replace(original, replacement))
        with Runtime(arch.name) as runtime, load_package(runtime, out) as sdk:
            model = sdk.host.Model(False, 1)
            model.step()
            assert model.output[None] == expected


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("fixed_tree", (False, True))
def test_unified_incremental_rebinds_moved_dense_members(tmp_path, monkeypatch, fixed_tree):
    path = tmp_path / "moved_members.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self):
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.left = scope.field(ti.i32, shape=())
        scope.right = scope.field(ti.i32, shape=())
        self.tree = fields.finalize()
    @ti.kernel
    def write(self, x: ti.i32):
        self.left[None] = x
        self.right[None] = x + 10
"""
    left = "        scope.left = scope.field(ti.i32, shape=())"
    if fixed_tree:
        source = source.replace("self.tree = fields.finalize()", """self.tree = fields.finalize()
        fixed = ti.experimental.ResourceScope(self)
        self.cells = ti.root.pointer(ti.i, 4)
        fixed.active = fixed.field(ti.i32, shape=(4,), placement=self.cells)""")
        source += "        self.active[2] = x + 20\n"
    right = left.replace("scope.left", "scope.right")
    unused = left.replace("scope.left", "scope.spare")
    moved = source.replace(left + "\n" + right, "\n".join((right, unused, left)))
    for label, body in (("seed", source), ("moved", moved), ("original", source), ("reference", moved)):
        path.write_text(body, encoding="utf8")
        module = importlib.import_module(path.stem)
        cache = tmp_path / ("fresh" if label == "reference" else "cache")
        try:
            ti.aot.export_package(
                module, tmp_path / label, arch=ti.cpu, artifact_format="unified-bc-library", build_cache=cache
            )
        finally:
            sys.modules.pop(path.stem)
        if label in ("moved", "original"):
            counts = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert counts["unified_capture_restores"] >= 1
            assert counts["unified_root_emissions"] == 0
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / label) as package:
            model = package.host.Model()
            model.write(7)
            assert model.left[None] == 7 and model.right[None] == 17
            if fixed_tree:
                assert model.active.to_numpy()[2] == 27
    for name in ("code.tcm", "package.json"):
        for pair in (("moved", "reference"), ("original", "seed")):
            assert (tmp_path / pair[0] / name).read_bytes() == (tmp_path / pair[1] / name).read_bytes()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_incremental_owner_option_revisits_configuration_domain(tmp_path, monkeypatch):
    path = tmp_path / "owner_options.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, order):
        self.order = order
        scope = ti.experimental.ResourceScope(self)
        scope.value = scope.field(ti.i32, shape=())
    @ti.kernel
    def independent(self, x: ti.i32):
        self.value[None] = x
    @ti.kernel
    def evaluated(self) -> ti.i32:
        result = self.value[None]
        return result
"""
    option = source.replace("scope.value =", "scope.static('order', choices=(1, 2))\n        scope.value =")
    option = option.replace("return result", "for _ in ti.static(range(self.order)):\n            result += 2\n        return result")
    expanded = option.replace("(1, 2)", "(1, 2, 3)")
    cache = tmp_path / "cache"
    for label, text, order, expected in (("seed", source, 1, 5), ("added", option, 2, 9),
                                         ("expanded", expanded, 3, 11), ("reference", expanded, 3, 11)):
        path.write_text(text, encoding="utf8")
        module = importlib.import_module(path.stem)
        output = tmp_path / label
        if label == "reference":
            cache = tmp_path / "fresh-cache"
        try:
            ti.aot.export_package(module, output, arch=ti.cpu, artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem)
        if label in ("added", "expanded"):
            counts = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert counts["unified_capture_restores"] >= 1
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            model = package.host.Model(order)
            model.independent(5)
            assert model.evaluated() == expected
    for name in ("code.tcm", "package.json"):
        assert (tmp_path / "expanded" / name).read_bytes() == (tmp_path / "reference" / name).read_bytes()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_incremental_factory_rebuilds_only_edited_branch(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    path = tmp_path / "factory_edits.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    cache = tmp_path / "cache"
    edited = TEMPLATE_FACTORY_SOURCE.replace("self._write(-gain)", "self._write(-2 * gain)")
    for label, source, hits, result in (("seed", TEMPLATE_FACTORY_SOURCE, 0, -3),
                                         ("repeat", TEMPLATE_FACTORY_SOURCE, 3, -3),
                                         ("changed", edited, 2, -6), ("clean", edited, 0, -6)):
        path.write_text(source, encoding="utf8")
        module = importlib.import_module(path.stem)
        output = tmp_path / label
        if label == "clean":
            cache = tmp_path / "fresh-cache"
        try:
            ti.aot.export_package(module, output, arch=ti.cpu, artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem)
        counts = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert counts["unified_capture_restores"] == hits
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            model = package.host.Model(3, 0.)
            model.negative(self=model, gain=3.)
            np.testing.assert_array_equal(model.values.to_numpy(), np.arange(3) + result)
    for name in ("code.tcm", "package.json"):
        assert (tmp_path / "changed" / name).read_bytes() == (tmp_path / "clean" / name).read_bytes()


def test_frozen_edit_distinguishes_shared_functions_from_kernel_implementations(tmp_path):
    import hashlib
    from taichi_forge_build._kernel_edits import module_bodies

    path = tmp_path / "example.py"
    source = """@ti.func
def update(x, y, z):
    for i in range(x.shape[0] - 1):
        if y[i] + 1 > 0:
            z[i] = (sample(x[i + 1]) + y[i]) * 2
"""

    def shape(text):
        raw = text.encode()
        path.write_bytes(raw)
        return module_bodies(path, hashlib.sha256(raw).hexdigest())[0]

    before = shape(source)
    formula = "(sample(x[i + 1]) + y[i]) * 2"
    assert before == shape(source.replace(formula, "-sample(x[i + 1]) + 3 * y[i]"))
    for old, new in (
        (formula, "y[i] + sample(x[i + 1])"),
        (formula, "sample(x[i + 1]) + sample(x[i + 1]) + y[i]"),
        ("sample(x", "other(x"),
        ("x[i + 1]", "x[i - 1]"),
        ("z[i] =", "x[i] ="),
        ("if y[i] +", "if y[i] -"),
        ("range(x.shape[0] -", "range(x.shape[0] +"),
        (formula, "(sample(x[i + 1]), y[i])"),
    ):
        assert before != shape(source.replace(old, new)), new

    bound = """class Owner:
    @ti.func
    def scale(self, x):
        if ti.static(self.mode == 1):
            x = self.adjust(x) * 2
        return x
"""
    assert shape(bound) == shape(bound.replace("* 2", "* 3"))
    for old, new in (("mode == 1", "mode == 2"), ("self.adjust", "self.other"), ("x = self", "self.x = self")):
        assert shape(bound) != shape(bound.replace(old, new))

    tensor = "@ti.func\ndef vec(x):\n    return ti.Vector([x[0] + 1, x[1]])\n"
    outline = shape(tensor)
    assert outline == shape(tensor.replace("return ti.Vector([x[0] + 1", "a = 1 + x[0]\n    return ti.Vector([a"))
    for changed in (tensor.replace(", x[1]", ""), tensor.replace("Vector", "Matrix"),
                    tensor.replace("x[0] + 1", "coefficients[0]"), tensor.replace("ti.Vector", "foreign.Vector"),
                    tensor.replace("return ti.Vector", "x[0] = 7\n    return ti.Vector")):
        assert outline != shape(changed)

    kernel = source.replace("@ti.func", "@ti.kernel")
    rewritten = kernel.replace("if y[i] + 1 > 0:", "positive = y[i] > 0\n        if positive:")
    assert shape(kernel) == shape(rewritten)
    assert shape(kernel) != shape(rewritten.replace("sample(x", "other(x"))
    assert shape(kernel) != shape(kernel.replace("    for i", "    def nested():\n        return 1\n    for i"))


def test_frozen_kernel_formula_reuses_owner_declarations(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    src = tmp_path / "app"
    src.mkdir()
    base = src / "base.py"
    original = """import taichi_forge as ti
@ti.data_oriented
class Base:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.left = scope.field(ti.f32, shape=())
        scope.right = scope.field(ti.f32, shape=())
    @ti.kernel
    def write(self, x: ti.f32):
        self.left[None] = x * 2.0
    @ti.kernel
    def other(self, x: ti.f32):
        self.right[None] = x - 1.0
    def run(self, x: float):
        self.other(x)
        self.write(x)
        return self.left[None], self.right[None]
"""
    (src / "derived.py").write_text("""import taichi_forge as ti
from base import Base
@ti.data_oriented
class Derived(Base):
    pass
""")
    (src / "peer.py").write_text("""import taichi_forge as ti
@ti.kernel
def independent(x: ti.f32) -> ti.f32:
    return x + 1.0
""")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]))
    script = """from pathlib import Path
import sys, base, derived, peer, taichi_forge as ti
from taichi_forge_build import FrozenBuildCache
src, cache, out = map(Path, sys.argv[1:])
build = FrozenBuildCache(cache / "receipt", inputs=[src], toolchain=[], settings="owner",
                         unified_library=(src, cache))
ti.aot.export_package([derived, base, peer], out, arch=[ti.cpu], build_cache=build,
                      source_root=src, artifact_format="unified-bc-library")
"""
    cache = tmp_path / "cache"
    for tag, scale in (("initial", 2), ("comment", 2), ("formula", 3), ("repeat", 4), ("clean", 4)):
        program = original.replace("x * 2.0", f"x * {scale}.0")
        if tag != "initial":
            program += "# New comment\n"
        base.write_text(program, encoding="utf8")
        output = tmp_path / tag
        directory = tmp_path / "reference" if tag == "clean" else cache
        subprocess.run([sys.executable, "-B", "-c", script, str(src), str(directory), str(output)], check=True)
        counts = json.loads((directory / "unified/latest.json").read_bytes())["produce"]
        if tag == "comment":
            assert not counts["rebuilt_kernels"] and not counts["unified_root_emissions"]
        log = capfd.readouterr().err
        if tag in ("formula", "repeat"):
            assert "replay declarations in isolated linker" in log
            assert "run producer worker" not in log
            assert counts["reused_declaration_modules"] == ["base", "derived"]
            assert counts["rebuilt_kernel"] == "base.Base.write"
            assert counts["unified_root_emissions"] == 1
        with Runtime("x64") as runtime, load_package(runtime, output) as package:
            for model in (package.module("base").Base, package.module("derived").Derived):
                assert model().run(3.0) == (3.0 * scale, 2.0)
            assert package.module("peer").independent(4.0) == 5.0
    for f in (tmp_path / "clean").rglob("*"):
        if f.is_file():
            assert f.read_bytes() == (tmp_path / "repeat" / f.relative_to(tmp_path / "clean")).read_bytes()


def test_frozen_kernel_guard_edits_are_distinct_from_formula_edits():
    from taichi_forge_build._kernel_edits import source_bodies

    source = """import taichi_forge as tf
class Solver:
    @tf.kernel
    def step(state):
        if tf.static(state.active and not state.empty):
            state.x[None] = read_asset('left') + 1
        else:
            state.x[None] = read_asset('right')
"""
    def projection(text):
        outline, entries = source_bodies(text.encode(), syntax=[])
        return outline, entries["Solver.step"]

    outline, original = projection(source)
    edited, guard = projection(source.replace("state.active and not state.empty", "state.enabled"))
    assert edited == outline and guard[1] != original[1]
    assert guard[2] != original[2]
    edited, arithmetic = projection(source.replace("+ 1", "+ 2"))
    assert edited == outline and arithmetic[1] != original[1] and arithmetic[2] == original[2]
    for old, new in (("'left'", "'other'"), ("'right'", "'other'"), ("state.active", "external"),
                     ("state.active", "state.nested.active"), ("state.active", "state.select()")):
        assert projection(source.replace(old, new))[0] != outline


def test_frozen_method_entries_preserve_receiver_order_when_roots_split():
    from taichi_forge_build._root_update import _replace_method_entries

    def rows(**owners):
        return {k: {"definition": owner} for k, owner in owners.items()}

    before = rows(first="A", peer="Unrelated", last="B")
    after = rows(split1="A", split2="A", merged="B")
    linked = _replace_method_entries(before, after, {"first", "last"}, set(after))
    assert list(linked) == ["split1", "split2", "peer", "merged"]
    restored = _replace_method_entries(linked, before, set(after), {"first", "last"})
    assert list(restored.items()) == list(before.items())


def test_frozen_projected_syntax_distinguishes_comments_from_data():
    from taichi_forge_build._kernel_edits import source_bodies

    def syntax(source):
        record = []
        source_bodies(source.encode("utf8"), syntax=record)
        return record

    source = 'def label():\n    """API text"""\n    return "# label"\n'
    assert syntax(source) == syntax("# comment\n" + source + "# another comment\n")
    assert syntax(source) != syntax(source.replace("# label", "# name"))
    assert syntax(source) != syntax(source.replace("API text", "new API text"))
    assert syntax("# coding: latin-1\n" + source) == []


def test_frozen_kernel_edit_tracks_ndarray_dtype_per_definition(tmp_path):
    import hashlib
    from taichi_forge_build._kernel_edits import module_bodies

    path = tmp_path / "data.py"
    source = """@ti.kernel
def copy(x: ti.types.ndarray(dtype=ti.i32, ndim=1), y: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    y[0] = x[0]
@ti.kernel
def clear(x: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    x[0] = 0
"""

    def snapshot(text):
        raw = text.encode()
        path.write_bytes(raw)
        return module_bodies(path, hashlib.sha256(raw).hexdigest())

    outside, entries = snapshot(source)
    after, changed = snapshot(source.replace("dtype=ti.i32", "dtype=ti.u64", 1))
    assert outside == after
    assert entries["copy"] != changed["copy"] and entries["clear"] == changed["clear"]
    for old, new in (("ndim=1", "ndim=2"), ("dtype=ti.i32", "dtype=app.i32"),
                     ("dtype=ti.i32", "dtype=ti.types.vector(2, ti.i32)")):
        assert snapshot(source.replace(old, new, 1))[0] != outside


def test_frozen_shared_helper_rebuilds_direct_and_transitive_callers(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    import sys

    src = tmp_path / "src"
    src.mkdir()
    helper = src / "utility.py"
    helper.write_text("import taichi_forge as ti\n@ti.func\ndef adjust(x):\n    return x + 1\n"
                      "@ti.func\ndef twice(x):\n    return adjust(x) * 2\n")
    for name, expression in (("left", "adjust(x[0])"), ("right", "twice(x[0])"), ("peer", "x[0] - 1")):
        (src / (name + ".py")).write_text(
            "import taichi_forge as ti\nfrom utility import adjust, twice\n@ti.kernel\n"
            f"def run(x: ti.types.ndarray(dtype=ti.i32, ndim=1)):\n    x[0] = {expression}\n")
    with (src / "peer.py").open("a") as peer:
        peer.write("@ti.kernel\ndef double(x: ti.i32) -> ti.i32:\n    return x * 2\n")
    left = src / "left.py"
    with left.open("a") as stream:
        stream.write("@ti.kernel\ndef add_one(x: ti.i32) -> ti.i32:\n    return x + 1\n"
                     "def frame():\n    return add_one(4)\n")
    (src / "meter.py").write_text(
        "import taichi_forge as ti\nfrom utility import adjust\n@ti.data_oriented\nclass Meter:\n"
        "    def __init__(self):\n        scope = ti.experimental.ResourceScope(self)\n"
        "        scope.value = scope.field(ti.i32, shape=())\n"
        "    @ti.func\n    def scale(self, value):\n        return value * 1\n"
        "    @ti.kernel\n    def read(self, bias: ti.template()) -> ti.i32:\n"
        "        return self.scale(adjust(self.value[None])) + bias\n"
        "    def sample(self):\n        return self.read(3), self.read(7)\n")
    # The call with bias=11 is outside the numerical module's import closure.
    (src / "scene.py").write_text(
        "import taichi_forge as ti\nfrom meter import Meter\n@ti.data_oriented\nclass Scene:\n"
        "    def __init__(self):\n        scope = ti.experimental.ResourceScope(self)\n"
        "        scope.meter = Meter()\n"
        "    def sample(self):\n        return self.meter.read(11)\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(src), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "bytecode"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    producer = tmp_path / "producer"
    def export(output, cache, *, frozen=True, targets=None):
        script = ("import left, right, peer, scene, json, sys, taichi_forge as ti; "
                  "from taichi_forge_build import FrozenBuildCache; "
                  "ti.init(arch=ti.cpu, fast_math=False, cpu_max_num_threads=2); "
                  "index = FrozenBuildCache(sys.argv[4], inputs=[sys.argv[2]], toolchain=[], settings='shared', "
                  "unified_library=(sys.argv[2], sys.argv[3])) if sys.argv[5]=='1' else sys.argv[3]; "
                  "ti.aot.export_package([left,right,peer,scene], sys.argv[1], source_root=sys.argv[2], "
                  "build_cache=index, arch=json.loads(sys.argv[6]), artifact_format='unified-bc-library')")
        subprocess.run([sys.executable, "-B", "-c", script, str(output), str(src), str(cache),
                        str(tmp_path / "frozen"), str(int(frozen)), json.dumps(targets)], check=True)

    previous = tmp_path / "original"
    export(previous, producer)
    declarations = json.loads((producer / "portable/declarations/latest.json").read_bytes())
    assert "uncaptured_imports" in declarations
    from taichi_forge_build._unified_relink import dependency_index, load_dependency_rows

    # The initial producer must leave a usable index before any edits.
    index = producer / "unified"
    receipt = json.loads((index / "latest.json").read_bytes())
    projected = {}
    dependency_index(declarations, projected=projected)
    assert projected and load_dependency_rows(index, receipt) == projected
    export(tmp_path / "unchanged", producer)
    shutil.rmtree(previous)
    for old, new in ((1, 3), (3, 5)):
        helper.write_text(helper.read_text().replace(f"x + {old}", f"x + {new}"))
        # One caller changes both directly and through the helper. Another
        # edited kernel has no dependency on that helper.
        meter = src / "meter.py"
        peer = src / "peer.py"
        if old == 1:
            meter.write_text(meter.read_text().replace(" + bias", " - bias"))
            peer.write_text(peer.read_text().replace("x[0] - 1", "x[0] - 2"))
            left.write_text(left.read_text().replace("return add_one(4)", "return add_one(9)"))
        else:
            meter.write_text(meter.read_text().replace(" - bias", " + bias"))
            peer.write_text(peer.read_text().replace("x[0] - 2", "x[0] - 1"))
            left.write_text(left.read_text().replace("return add_one(9)", "return add_one(4)"))
        output = tmp_path / f"plus-{new}"
        if old == 3:
            # Dependency projections are optional. The authoritative captures
            # still cover transitive users when a saved projection is damaged.
            (producer / "unified/dependency-rows.json").write_bytes(b"interrupted write")
        export(output, producer)
        counts = json.loads((producer / "unified/latest.json").read_bytes())["produce"]
        assert counts["rebuilt_kernels"] == ["left.run", "meter.Meter.read", "peer.run", "right.run"]
        assert counts["rebuilt_helpers"] == ["utility.adjust"]
        if old == 1:
            with Runtime("cpu") as runtime, load_package(runtime, output) as package:
                value = runtime.ndarray("i32", (1,))
                value.from_numpy(np.array([3], dtype=np.int32))
                package.module("peer").run(value)
                assert value.to_numpy().tolist() == [1]
                assert package.module("left").frame() == 10
                assert package.module("meter").Meter().sample() == (0, -4)
                assert package.module("scene").Scene().sample() == -8
        previous = output

    reference = tmp_path / "reference"
    export(reference, tmp_path / "independent", frozen=False)
    def files(root):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert files(previous) == files(reference)
    with Runtime("cpu") as runtime, load_package(runtime, previous) as package:
        value = runtime.ndarray("i32", (1,))
        for name, expected in (("left", 8), ("right", 16), ("peer", 2)):
            value.from_numpy(np.array([3], dtype=np.int32))
            package.module(name).run(value)
            assert value.to_numpy().tolist() == [expected]
        assert package.module("peer").double(7) == 14
        assert package.module("left").frame() == 5
        assert package.module("meter").Meter().sample() == (8, 12)
        assert package.module("scene").Scene().sample() == 16
    caller = src / "scene.py"
    only_cpu = tmp_path / "cpu-target"
    export(only_cpu, producer, targets=["cpu"])
    assert json.loads((only_cpu / "package.json").read_bytes())["targets"] == ["x64"]
    caller.write_text(caller.read_text().replace("meter.read(11)", "meter.read(9)"))
    helper.write_text(helper.read_text().replace("x + 5", "x + 6"))
    output = tmp_path / "changed-host-domain"
    export(output, producer, targets=["cpu"])
    assert "rebuilt_helpers" not in json.loads((producer / "unified/latest.json").read_bytes())["produce"]
    with Runtime("cpu") as runtime, load_package(runtime, output) as package:
        assert package.module("scene").Scene().sample() == 15

    meter = src / "meter.py"
    meter.write_text(meter.read_text().replace("return value * 1", "return value * 2"))
    output = tmp_path / "changed-device-method"
    export(output, producer, targets=["cpu"])
    counts = json.loads((producer / "unified/latest.json").read_bytes())["produce"]
    assert counts["rebuilt_helpers"] == ["meter.Meter.scale"]
    assert counts["rebuilt_kernels"] == ["meter.Meter.read"]
    with Runtime("cpu") as runtime, load_package(runtime, output) as package:
        assert package.module("meter").Meter().sample() == (15, 19)
        assert package.module("scene").Scene().sample() == 21


@pytest.mark.parametrize("decorator", ("func", "real_func"))
def test_frozen_bound_helper_relinks_coefficients_with_the_same_resource_and_result_abi(
        tmp_path, monkeypatch, decorator):
    from taichi_forge_build import FrozenBuildCache

    source = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.data_oriented
        class Model:
            def __init__(self, enabled: bool):
                self.enabled = enabled
                scope = ti.experimental.ResourceScope(self)
                scope.static("enabled", choices=(False, True))
                scope.extra = scope.field(ti.f32, shape=()) if self.enabled else None
                scope.left = scope.field(ti.f32, shape=())
                scope.right = scope.field(ti.f32, shape=())
                scope.out = scope.field(ti.f32, shape=(2,))
            @ti.HELPER_DECORATOR
            def sample(self, i: ti.i32) -> (ti.f32, ti.i32):
                value = ti.cast(self.left[None], ti.f32)
                scaled = ti.max(value, 0.0)
                return scaled, i
            @ti.func
            def extra_value(self) -> ti.f32:
                return self.extra[None]
            @ti.kernel
            def first(self):
                for i in range(2):
                    value, index = self.sample(i)
                    self.out[i] = value + index
            @ti.kernel
            def second(self):
                for i in range(2):
                    value, index = self.sample(i)
                    self.out[i] = value - index
            @ti.kernel
            def third(self):
                for i in range(2):
                    value, index = self.sample(i)
                    self.out[i] = value + self.extra_value()
        """).replace("HELPER_DECORATOR", decorator)
    src = tmp_path / "src"
    src.mkdir()
    module = _source_package(src, monkeypatch, source)
    producer = tmp_path / "producer"
    scaled = source.replace("ti.max(value,", "ti.max(2.0 * value,")
    rescaled = scaled.replace("2.0 * value", "3.0 * value")
    rebound = scaled.replace("self.left[None]", "self.right[None]")
    fractional = rebound.replace("-> (ti.f32, ti.i32)", "-> (ti.f32, ti.f32)").replace(
        "return scaled, i", "return scaled, ti.cast(i, ti.f32) + 0.5")
    for stage, body, expected, offset in (
        ("baseline", source, 3, 0), ("scale", scaled, 6, 0),
        ("rescale", rescaled, 9, 0),
        ("caller", rescaled.replace("value + index", "value + index + 2"), 9, 0),
        ("restore_caller", rescaled, 9, 0),
        ("binding", rebound, 14, 0), ("result", fractional, 14, 0.5),
        ("optional_removed", fractional.replace("return self.extra[None]", "return 10.0"), 14, 0.5),
    ):
        (src / "definition_fixture/model.py").write_text(body, encoding="utf8")
        cache = FrozenBuildCache(tmp_path / "receipt", inputs=[src], toolchain=[], settings="bound-helper",
                                 unified_library=(src, producer))
        out = tmp_path / stage
        ti.aot.export_package(module, out, arch=[ti.cpu], artifact_format="unified-bc-library",
                              source_root=src, build_cache=cache)
        receipt = json.loads((producer / "unified/latest.json").read_bytes())
        counts = receipt["produce"]
        if stage in ("scale", "rescale"):
            assert "definition_fixture.model" in receipt["bound_function"]["resolved_sources"]
            assert counts["unified_root_emissions"] == 0
            assert counts["helper_caller_relinks"] == 0
            assert counts["value_function_emissions"] >= 1
            with zipfile.ZipFile(tmp_path / "baseline/code.tcm") as base, zipfile.ZipFile(out / "code.tcm") as hot:
                entries = json.loads(base.read("unified_llvm.json"))["entries"]
                assert json.loads(hot.read("unified_llvm.json"))["entries"] == entries
        elif stage in ("binding", "result"):
            assert counts["helper_caller_relinks"] == 0
            assert counts["helper_rejection_reuses"] == 0
        ti.reset()
        with Runtime("x64") as runtime, load_package(runtime, out) as package:
            model = package.host.Model(False)
            model.left[None], model.right[None] = 3, 7
            model.first()
            first = expected + offset + (2 if stage == "caller" else 0)
            np.testing.assert_array_equal(model.out.to_numpy(), [first, first + 1])
            model.second()
            np.testing.assert_array_equal(model.out.to_numpy(), [expected - offset, expected - offset - 1])
            if stage == "optional_removed":
                model.third()
                np.testing.assert_array_equal(model.out.to_numpy(), [expected + 10, expected + 10])
            else:
                with pytest.raises(ValueError, match="configuration|variant|selection"):
                    model.third()
            present = package.host.Model(True)
            present.left[None], present.right[None], present.extra[None] = 3, 7, 10
            present.third()
            np.testing.assert_array_equal(present.out.to_numpy(), [expected + 10, expected + 10])


def test_frozen_method_body_updates_all_template_bindings(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    import textwrap

    src = tmp_path / "src"
    src.mkdir()
    model = src / "meter.py"
    body = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.kernel
        def free_read(meter: ti.template(), bias: ti.template()) -> ti.i32:
            return bias + meter.value[None]
        @ti.data_oriented
        class Meter:
            def __init__(self):
                scope = ti.experimental.ResourceScope(self)
                scope.value = scope.field(ti.i32, shape=())
                scope.other = scope.field(ti.i32, shape=())
            @ti.kernel
            def read(self, bias: ti.template()) -> ti.i32:
                return self.value[None] + bias
            def sample(self):
                return self.read(3), self.read(7)
            def sample_free(self):
                return free_read(self, 3), free_read(self, 7)
        @ti.data_oriented
        class Derived(Meter):
            pass
    """)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(src), os.environ.get("PYTHONPATH", ""))))
    program = textwrap.dedent("""
        import sys
        from pathlib import Path
        import taichi_forge as ti
        from taichi_forge_build import FrozenBuildCache
        import meter
        src, output, cache = map(Path, sys.argv[1:4])
        index = (FrozenBuildCache(src.parent / 'frozen', inputs=[src], toolchain=[], settings='meter',
                                  unified_library=(src, cache)) if sys.argv[4]=='local' else cache)
        ti.aot.export_package(meter, output, source_root=src, arch=['cpu'],
                              build_cache=index, artifact_format='unified-bc-library')
    """)
    def export(name, mode="local"):
        cache = tmp_path / ("producer" if mode == "local" else "independent")
        output = tmp_path / name
        subprocess.run([sys.executable, "-B", "-X", f"pycache_prefix={tmp_path / 'bytecode'}",
                        "-c", program, str(src), str(output), str(cache), mode], check=True)
        return output

    model.write_text(body)
    export("baseline")
    model.write_text(body.replace("+ bias", "- bias"))
    edited = export("changed")
    produce = json.loads((tmp_path / "producer/unified/latest.json").read_bytes())["produce"]
    assert produce["rebuilt_kernel"] == "meter.Meter.read"
    reference = export("reference", "ordinary")
    def files(path):
        return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    assert files(edited) == files(reference)
    with Runtime("cpu") as runtime, load_package(runtime, edited) as package:
        assert package.module("meter").Meter().sample() == (-3, -7)
        assert package.module("meter").Derived().sample() == (-3, -7)
    free_edit = body.replace("bias + meter.value", "2 * bias + meter.value")
    model.write_text(free_edit.replace("+ bias", "- bias"))
    free = export("changed-free")
    produce = json.loads((tmp_path / "producer/unified/latest.json").read_bytes())["produce"]
    assert produce["rebuilt_kernel"] == "meter.free_read"
    with Runtime("cpu") as runtime, load_package(runtime, free) as package:
        for cls in (package.module("meter").Meter, package.module("meter").Derived):
            instance = cls()
            assert instance.sample_free() == (6, 14)
            assert instance.sample() == (-3, -7)
    model.write_text(free_edit.replace("self.value[None] + bias", "self.other[None] + bias"))
    export("new-binding")
    counts = json.loads((tmp_path / "producer/unified/latest.json").read_bytes())["produce"]
    assert "rebuilt_kernel" not in counts


def test_frozen_upstream_body_reuses_downstream_kernel(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._unified_library import select_manifest

    src = tmp_path / "src"
    src.mkdir()
    model = src / "pipeline.py"
    body = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.data_oriented
        class Pipeline:
            def __init__(self, enabled: bool):
                self.enabled = enabled
                scope = ti.experimental.ResourceScope(self)
                scope.static("enabled", choices=(False, True))
                scope.value = scope.field(ti.i32, shape=())
                self.extra = None
                if self.enabled:
                    scope.extra = scope.field(ti.i32, shape=())
            @ti.kernel
            def write(self, x: ti.i32):
                self.value[None] = x + self.extra[None]
            @ti.kernel
            def read(self) -> ti.i32:
                return self.value[None] * 2
            @ti.kernel
            def offset(self, bias: ti.template()) -> ti.i32:
                return self.value[None] + bias
        """)
    # Only the other public root supplies this method's template arguments.
    (src / "scene.py").write_text(textwrap.dedent("""\
        import taichi_forge as ti
        from pipeline import Pipeline
        @ti.data_oriented
        class Scene:
            def __init__(self):
                scope = ti.experimental.ResourceScope(self)
                scope.pipeline = Pipeline(True)
            def sample(self):
                return self.pipeline.offset(7)
        """))
    program = textwrap.dedent("""
        import pipeline, scene, sys
        from pathlib import Path
        import taichi_forge as ti
        from taichi_forge_build import FrozenBuildCache
        src, output, cache = map(Path, sys.argv[1:4])
        if sys.argv[4] == "local":
            cache = FrozenBuildCache(src.parent / "frozen", inputs=[src], toolchain=[], settings="pipeline",
                                     unified_library=(src, cache))
        ti.aot.export_package([pipeline, scene], output, source_root=src, build_cache=cache,
                              arch=["cpu"], artifact_format="unified-bc-library")
        """)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(src), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    changed = body.replace("self.value[None] = x + self.extra[None]",
                           "value = x + self.extra[None]\n        if value > 0:\n"
                           "            value += 3\n        self.value[None] = value")
    code = {}
    rejections = {}
    for name, source in (("seed", body), ("edited", changed), ("back", body), ("reference", changed)):
        model.write_text(source, encoding="utf8")
        output = tmp_path / name
        cache = tmp_path / ("independent" if name == "reference" else "producer")
        monkeypatch.setenv("TI_AOT_BUILD_LOG", "1" if name in ("edited", "reference") else "0")
        run = subprocess.run([sys.executable, "-B", "-X", f"pycache_prefix={tmp_path / 'bytecode'}", "-c", program,
                              str(src), str(output), str(cache), "full" if name == "reference" else "local"],
                             stderr=subprocess.PIPE, text=True)
        assert run.returncode == 0, run.stderr
        if name == "edited":
            assert "incremental (selected definitions)" in run.stderr
            assert "slowest definitions" in run.stderr and "verify replacements and relink package" in run.stderr
            assert "entry 1/1] pipeline.Pipeline.write" in run.stderr
            assert "] pipeline.Pipeline.read" not in run.stderr
        elif name == "reference":
            assert "cold: resolve declarations" in run.stderr
            assert "] pipeline.Pipeline.read" in run.stderr and "emitted=" in run.stderr
        else:
            assert "[AOT producer]" not in run.stderr
        with zipfile.ZipFile(output / "code.tcm") as archive:
            code[name] = json.loads(archive.read("unified_llvm.json"))["entries"]
        declaration_file = cache / "portable/declarations/latest.json"
        if name == "back":
            # A restored tree has its own pinned rejection proofs. The live
            # producer still describes the last actual compilation.
            from taichi_forge_build import FrozenBuildCache

            restored = FrozenBuildCache(tmp_path / "frozen", inputs=[src], toolchain=[], settings="pipeline",
                                        unified_library=(src, cache))
            assert restored.is_recorded_output(output)
            assert Path(restored.last["producer_output"]) == tmp_path / "seed"
            _, declaration_file = restored._producer_inputs()
        receipts = json.loads(declaration_file.read_bytes())
        rejections[name] = {digest for group in receipts["rejections"].values() for digest in group}
        if name == "edited":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_kernel"] == "pipeline.Pipeline.write"
        with Runtime("cpu") as runtime, load_package(runtime, output) as package:
            obj = package.module("pipeline").Pipeline(True)
            obj.extra[None] = 1
            obj.write(2)
            assert obj.read() == (12 if source == changed else 6)
            assert package.module("scene").Scene().sample() == 7
    from taichi_forge_runtime.aot import open_indexed_library
    seed = select_manifest(open_indexed_library(tmp_path / "seed").unified_document(), "x64")
    reader, = (s for s, row in seed["entries"].items() if row["definition"] == "pipeline.Pipeline.read")
    assert code["edited"][reader] == code["seed"][reader]
    assert rejections["seed"] and rejections["edited"] and rejections["seed"].isdisjoint(rejections["edited"])
    for actual, expected in (("edited", "reference"), ("back", "seed")):
        assert rejections[actual] == rejections[expected]
        assert code[actual] == code[expected]
        for file in ("package.json", "code.tcm", "host/pipeline.py"):
            assert (tmp_path / actual / file).read_bytes() == (tmp_path / expected / file).read_bytes()


def test_frozen_unified_host_value_edits_keep_device_library(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    import textwrap

    src = tmp_path / "src"
    src.mkdir()
    path = src / "scene.py"
    body = textwrap.dedent("""\
        from typing import Final
        import taichi_forge as ti
        OFFSET: Final[int] = 1
        @ti.kernel
        def evaluate(x: ti.i32) -> ti.i32:
            return x + ti.static(OFFSET)
        def frame():
            return evaluate(INPUT)
        def step(dt):
            return evaluate(dt)
    """)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(src), os.environ.get("PYTHONPATH", ""))))
    script = textwrap.dedent("""
        from pathlib import Path
        import sys
        import taichi_forge as ti
        from taichi_forge_build import FrozenBuildCache
        from taichi_forge.aot import _unified_package
        import scene
        src, output, case = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
        index = src.parent / "producer"
        cache = FrozenBuildCache(src.parent / "frozen", inputs=[src], toolchain=[], settings="host-input",
                                 unified_library=(src, index))
        if case == "host":
            def unexpected(*args, **kwargs):
                raise AssertionError("Host input change started a numerical compiler worker")
            _unified_package.subprocess.run = unexpected
        ti.aot.export_package(scene, output, source_root=src, build_cache=cache,
                              artifact_format="unified-bc-library", arch=["cpu"])
    """)
    original = None
    cases = (("seed", "1", 1, 0), ("host", "0x2", 1, 0), ("host", "3", 1, 0),
             ("mixed", "4", 1, 7), ("kernel", "4", 1, 9), ("static", "5", 5, 11))
    for number, (case, value, offset, extra) in enumerate(cases):
        source = body.replace("INPUT", value).replace("= 1\n", f"= {offset}\n")
        if extra:
            source = source.replace("return x + ti.static(OFFSET)", f"return x + ti.static(OFFSET) + {extra}")
        path.write_text(source, encoding="utf8")
        target = tmp_path / f"build-{number}"
        if number == 1:
            # The numerical producer advanced, but the frozen recipe was
            # interrupted before it published a new baseline. Replace files
            # atomically as the producer does, leaving its old inodes intact.
            for relative in ("unified/latest.json", "portable/declarations/latest.json"):
                live = tmp_path / "producer" / relative
                candidate = live.with_suffix(".next")
                candidate.write_bytes(b"{}")
                candidate.replace(live)
        subprocess.run([sys.executable, "-B", "-X", f"pycache_prefix={tmp_path / 'bytecode'}", "-c", script,
                        str(src), str(target), case], check=True)
        manifest = json.loads((target / "package.json").read_bytes())
        digest = manifest["tcm_sha256"]
        if original is None:
            original = digest
        assert (digest == original) == (case in ("seed", "host"))
        if case in ("mixed", "kernel"):
            receipt = json.loads((tmp_path / "producer/unified/latest.json").read_bytes())
            assert receipt["produce"]["rebuilt_kernel"] == "scene.evaluate"
        with Runtime("cpu") as runtime, load_package(runtime, target) as package:
            scene = package.module("scene")
            assert scene.frame() == int(value, 0) + offset + extra
            assert [scene.step(dt) for dt in (4, 2)] == [dt + offset + extra for dt in (4, 2)]


def test_frozen_unified_rebuild_updates_kernel_derived_module_constant(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    import textwrap

    src = tmp_path / "src"
    src.mkdir()
    (src / "consumer.py").write_text(
        "from typing import Final\nimport taichi_forge as ti\nfrom values import configured\n"
        "FACTOR: Final[int] = configured()\n@ti.kernel\ndef read() -> ti.i32:\n    return ti.static(FACTOR)\n"
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(src), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "bytecode"))
    script = textwrap.dedent("""
        from pathlib import Path
        import sys
        import taichi_forge as ti
        from taichi_forge_build import FrozenBuildCache
        ti.init(arch=ti.cpu)
        import values, consumer
        src, output = map(Path, sys.argv[1:])
        index = src.parent / "producer"
        cache = FrozenBuildCache(src.parent / "frozen", inputs=[src], toolchain=[], settings="constant",
                                 unified_library=(src, index))
        ti.aot.export_package([values, consumer], output, source_root=src, build_cache=cache,
                              artifact_format="unified-bc-library", arch=["cpu"])
    """)
    for factor, argument in ((2, 3), (4, 3), (4, 5)):
        (src / "values.py").write_text(
            f"import taichi_forge as ti\n@ti.kernel\ndef measure(x: ti.i32) -> ti.i32:\n    return x * {factor}\n"
            f"def configured():\n    return measure({argument})\n"
        )
        output = tmp_path / f"build-{factor}-{argument}"
        subprocess.run([sys.executable, "-B", "-c", script, str(src), str(output)], check=True)
        with Runtime("cpu") as runtime, load_package(runtime, output) as package:
            assert package.module("consumer").read() == argument * factor


def test_frozen_module_indexes_unique_methods_alongside_redefinitions(tmp_path):
    from hashlib import sha256
    from taichi_forge_build._kernel_edits import module_bodies

    source = tmp_path / "solver.py"
    original = """
class Solver:
    @ti.func
    def duplicated(self):
        return 1
    @ti.func
    def duplicated(self):
        return 2
    @ti.kernel
    def solve(self):
        self.force[None] += 3
"""
    def index(text):
        data = text.encode()
        source.write_bytes(data)
        return module_bodies(source, sha256(data).hexdigest())

    outside, methods = index(original)
    assert set(methods) == {"Solver.solve"}
    changed, updated = index(original.replace("+= 3", "+= 4"))
    assert outside == changed and methods != updated
    for edits in ("return 1", "return 2"):
        changed, updated = index(original.replace(edits, "return 9"))
        assert outside != changed and methods == updated


def test_frozen_unified_rebuild_keeps_two_independent_kernel_edits(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from taichi_forge_build import FrozenBuildCache

    src = tmp_path / "sources"
    src.mkdir()
    for name in ("left", "right"):
        (src / (name + ".py")).write_text(
            f"import taichi_forge as ti\n@ti.kernel\ndef {name}(x: ti.types.ndarray(dtype=ti.i32, ndim=1)):\n"
            "    x[0] = x[0] + 1\n", encoding="utf8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "bytecode"))
    producer = tmp_path / "producer"
    def frozen():
        return FrozenBuildCache(tmp_path / "freeze", inputs=[src], toolchain=[], settings="fixed",
                                unified_library=(src, producer))

    def full(output, cache):
        code = ("import left, right, sys, taichi_forge as ti; "
                "ti.aot.export_package([left,right], sys.argv[1], source_root=sys.argv[2], "
                "build_cache=sys.argv[3], artifact_format='unified-bc-library')")
        subprocess.run([sys.executable, "-B", "-c", code, str(output), str(src), str(cache)], check=True)
    previous = tmp_path / "original"
    build = frozen()
    assert not build.reuse(previous)
    full(previous, producer)
    build.record(previous)
    edits = [
        {"left": ("x[0] + 1", "3 * x[0] - 7")},
        {"left": ("dtype=ti.i32", "dtype=ti.i64"), "right": ("x[0] + 1", "2 * x[0]")},
        {"right": ("2 * x[0]", "x[0] + 9")},
    ]
    for number, changes in enumerate(edits):
        for name, (old, new) in changes.items():
            path = src / (name + ".py")
            path.write_text(path.read_text().replace(old, new))
        output = tmp_path / f"build-{number}"
        build = frozen()
        assert not build.reuse(previous)
        if number == 1:
            # A kernel edit cannot mask a changed recipe/environment input.
            with monkeypatch.context() as other:
                other.setenv("FORGE_TEST_RECIPE_POLICY", "changed")
                incompatible = frozen()
                assert not incompatible.reuse(previous)
                assert not incompatible.rebuild_kernel(tmp_path / "other-policy")
        assert build.rebuild_kernel(output)
        if number == 0:
            # Stop after numerical publication and retry from the still
            # committed recipe. The new output must have its own destination.
            retry = frozen()
            assert not retry.reuse(previous)
            retry_output = tmp_path / "retried"
            assert retry.rebuild_kernel(retry_output)
            assert (output / "code.tcm").read_bytes() == (retry_output / "code.tcm").read_bytes()
            build, output = retry, retry_output
        if number == 1:
            report = json.loads((producer / "unified/latest.json").read_bytes())["produce"]
            assert report["rebuilt_kernels"] == ["left.left", "right.right"]
        build.record(output)
        previous = output
    reference = tmp_path / "reference"
    full(reference, tmp_path / "fresh-index")
    def members(root):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert members(previous) == members(reference)
    with Runtime("cpu") as runtime, load_package(runtime, previous) as code:
        narrow = runtime.ndarray("i32", (1,))
        wide = runtime.ndarray("i64", (1,))
        wide.from_numpy(np.array([2**33], dtype=np.int64))
        code.module("left").left(wide)
        assert wide.to_numpy().tolist() == [3 * 2**33 - 7]
        with pytest.raises((TypeError, ValueError, RuntimeError), match="(?i)dtype|element|descriptor|type"):
            code.module("left").left(narrow)
    # A broken edited body should report the compiler's error without
    # falling through to a second compilation or changing the saved result.
    path = src / "right.py"
    valid = path.read_text()
    state = producer / "unified/latest.json"
    prior_state = state.read_bytes()
    path.write_text(valid.replace("+ 9", "+ missing_operand"))
    broken = frozen()
    assert not broken.reuse(previous)
    with pytest.raises((ti.aot.PackageExportError, subprocess.CalledProcessError)):
        broken.rebuild_kernel(tmp_path / "broken")
    assert state.read_bytes() == prior_state
    assert not (tmp_path / "broken").exists()
    path.write_text(valid)
    path.write_text(path.read_text().replace("+ 9", "+ 3") + "\npolicy = 4\n")
    left = src / "left.py"
    left.write_text(left.read_text().replace("dtype=ti.i64", "dtype=ti.i32"))
    build = frozen()
    assert not build.reuse(previous)
    # Both edited leaf modules are closed under imports and compiled calls.
    # The structural update must include the new Host binding and the changed ABI.
    mixed = tmp_path / "mixed"
    assert build.rebuild_kernel(mixed)
    report = json.loads(state.read_bytes())["produce"]
    assert report["rebuilt_modules"] == ["left", "right"]
    clean = tmp_path / "clean-mixed"
    full(clean, tmp_path / "clean-mixed-index")
    assert members(mixed) == members(clean)
    with Runtime("cpu") as runtime, load_package(runtime, mixed) as code:
        assert code.module("right").policy == 4
        narrow = runtime.ndarray("i32", (1,))
        narrow.from_numpy(np.array([4], dtype=np.int32))
        code.module("left").left(narrow)
        code.module("right").right(narrow)
        assert narrow.to_numpy().tolist() == [8]


def test_frozen_structural_edits_replace_a_public_root(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    import sys

    src = tmp_path / "src"
    src.mkdir()
    original = ("import taichi_forge as ti\n@ti.kernel\ndef apply(a: ti.types.ndarray(dtype=ti.i32, ndim=1)):\n"
                "    a[0] += 1\n")
    first = src / "first"
    first.mkdir()
    (src / "shared.py").write_text(textwrap.dedent("""\
        import taichi_forge as ti
        @ti.data_oriented
        class Meter:
            def __init__(self):
                scope = ti.experimental.ResourceScope(self)
                scope.value = scope.field(ti.i32, shape=())
            @ti.kernel
            def read(self, bias: ti.template()) -> ti.i32:
                return self.value[None] + bias
        """), encoding="utf8")
    caller = textwrap.dedent("""\
        from shared import Meter
        @ti.data_oriented
        class Scene:
            def __init__(self):
                scope = ti.experimental.ResourceScope(self)
                scope.meter = Meter()
            def sample(self):
                return self.meter.read(3)
        """)
    (first / "__init__.py").write_text(original + caller, encoding="utf8")
    (src / "second.py").write_text(original + caller.replace("read(3)", "read(7)"), encoding="utf8")
    source = first / "support.py"
    host = "import taichi_forge as ti\n@ti.func\ndef dormant(x):\n    return x + 1\n"
    source.write_text(host, encoding="utf8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]))
    cache = tmp_path / "cache"
    script = (
        "from pathlib import Path\nimport sys, first, second, taichi_forge as ti\n"
        "from taichi_forge_build import FrozenBuildCache\n"
        "source, cache, output = map(Path, sys.argv[1:])\n"
        "frozen = FrozenBuildCache(cache / 'frozen', inputs=[source], toolchain=[], settings='structural', "
        "unified_library=(source, cache))\n"
        "ti.aot.export_package([first, second], output, source_root=source, "
        "build_cache=frozen, artifact_format='unified-bc-library')\n"
    )

    def export(label, index=None):
        output = tmp_path / label
        index = cache if index is None else index
        subprocess.run([sys.executable, "-B", "-c", script, str(src), str(index), str(output)], check=True)
        return output, json.loads((index / "unified/latest.json").read_bytes())["produce"]

    def files(path):
        return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}

    baseline, _ = export("baseline")
    kernel = original[original.index("@ti.kernel"):].replace("apply(", "scale(").replace("+= 1", "*= 3")
    source.write_text(host + kernel, encoding="utf8")
    changed, report = export("changed")
    assert report["rebuilt_public_root"] == "first"
    receipt = json.loads((cache / "frozen/last-build").read_bytes().split(b"\n", 1)[1])
    assert str(source.relative_to(src)) in receipt["kernel_modules"]
    # Python can write Host bytecode on import. Keep the producer's retained
    # output intact for the following incremental build.
    deployed = shutil.copytree(changed, tmp_path / "deployed")
    with Runtime("cpu") as runtime, load_package(runtime, deployed) as code:
        a = runtime.ndarray("i32", (1,))
        a.from_numpy(np.array([7], dtype=np.int32))
        code.module("first.support").scale(a)
        code.module("second").apply(a)
        assert a.to_numpy().tolist() == [22]
        assert code.module("first").Scene().sample() == 3
        assert code.module("second").Scene().sample() == 7
    source.write_text(host.replace("x + 1", "x + 2") + kernel, encoding="utf8")
    dormant_edit, report = export("helper-without-captured-callers")
    # No exported kernel calls dormant. Its arithmetic cannot change the library.
    assert (dormant_edit / "code.tcm").read_bytes() == (changed / "code.tcm").read_bytes()
    assert not report["compiled_definitions"]
    assert report["unified_root_emissions"] == 0
    source.write_text(host, encoding="utf8")
    # Force the inverse structural update when the old package is no longer retained.
    baseline = baseline.rename(tmp_path / "retired")
    reverted, report = export("reverted")
    assert report["rebuilt_public_root"] == "first"
    assert files(reverted) == files(baseline)

    # Removing the last caller of bias=3 really changes the shared library.
    (first / "__init__.py").write_text(original + caller.replace("read(3)", "read(7)"), encoding="utf8")
    source.write_text(host + kernel, encoding="utf8")
    removed, _ = export("removed-call")
    reference, _ = export("clean", tmp_path / "independent")
    assert files(removed) == files(reference)


def test_frozen_inherited_method_requires_matching_origins(tmp_path):
    from types import ModuleType, SimpleNamespace
    from taichi_forge_build._numerical_slice import NumericalSlice
    from taichi_forge_build._root_update import complete_method_slice

    module = ModuleType("method_scope")
    wrapper = SimpleNamespace(_is_classkernel=True, _primal=SimpleNamespace(template_slot_locations=[0]))
    module.Base = type("Base", (), {"step": wrapper})
    module.Child = type("Child", (module.Base,), {})
    base, child = "method_scope.Base.step", "method_scope.Child.step"
    actions = [base, child]
    selection = NumericalSlice(tmp_path, [module.__name__], actions)

    def discover():
        return selection.method_receivers({module.__name__: module})

    def view(*symbols):
        return SimpleNamespace(manifest={"entries": {
            s: {"definitions": [child], "arguments": [{"kind": "value"}]} for s in symbols}})

    old, part = view("a"), view("b", "c")
    deps = {"origins": {base: ["a"]}}
    current = {"origins": {base: ["b", "c"]}}
    assert complete_method_slice(old, part, actions, deps, current, discover())
    assert not complete_method_slice(old, part, actions, deps, {"origins": {}}, discover())
    assert not complete_method_slice(old, part, actions, deps, current, {})
    wrapper._primal.template_slot_locations.append(1)
    assert not complete_method_slice(old, part, actions, deps, current, discover())
    wrapper._primal.template_slot_locations.pop()
    module.Child.step = SimpleNamespace(_is_classkernel=True, _primal=wrapper._primal)
    assert not complete_method_slice(old, part, actions, deps, current, discover())
    module.Child = type("Child", (), {"step": wrapper})
    assert not complete_method_slice(old, part, actions, deps, current, discover())


def test_frozen_lazy_receivers_rebuild_once_per_signature_change(tmp_path):
    import re

    src = tmp_path / "src"
    package = src / "motion"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("""import taichi_forge as ti
def devices():
    from .base import Device
    from .child import Derived
    return Device, Derived

@ti.kernel
def independent(i: ti.i32) -> ti.i32:
    return i + 13
""")
    (package / "child.py").write_text("""import taichi_forge as ti
from .base import Device
class Derived(Device):
    @ti.func
    def gain(self, i):
        return i + 3
""")
    initial = """import taichi_forge as ti
@ti.data_oriented
class Device:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.x = scope.field(ti.f32, shape=scope.dim("n"))
    @ti.kernel
    def step(self, prepared: ti.i32):
        for i in range(self.n):
            self.x[i] += self.gain(i) * prepared
    @ti.func
    def gain(self, i):
        return i + 1
"""
    edited = initial.replace("prepared: ti.i32", "prepared: ti.f32")
    script = """import sys, motion, taichi_forge as ti
assert 'motion.base' not in sys.modules and 'motion.child' not in sys.modules
ti.aot.export_package(motion, sys.argv[1], source_root=sys.argv[2], build_cache=sys.argv[3],
                      artifact_format='unified-bc-library', arch=ti.cpu)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]),
               PYTHONDONTWRITEBYTECODE="1", TI_AOT_BUILD_LOG="1")

    def build(tag, code, *, incremental=False, cache="cache"):
        (package / "base.py").write_text(code)
        output = tmp_path / tag
        result = subprocess.run([sys.executable, "-B", "-c", script, str(output), str(src), str(tmp_path / cache)],
                                env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if incremental:
            # The last successful worker alone can hide a discarded first
            # emission. Count the work across the entire public request.
            emissions = re.findall(r"emitted=(\d+)", result.stdout)
            assert sum(map(int, emissions)) == 2, result.stdout
            assert "entry scope insufficient" not in result.stdout
            counts = json.loads((tmp_path / cache / "unified/latest.json").read_bytes())["produce"]
            assert counts["rebuilt_kernel"] == "motion.base.Device.step"
            assert counts["unified_root_emissions"] == 2
        return {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}

    cold = build("cold", initial)
    changed = build("changed", edited, incremental=True)
    (tmp_path / "cold").rename(tmp_path / "retired")
    assert build("restored", initial, incremental=True) == cold
    assert build("fresh", edited, cache="independent") == changed
    with Runtime("cpu") as runtime, load_package(runtime, tmp_path / "changed") as code:
        for module, name, shift in (("motion.base", "Device", 1), ("motion.child", "Derived", 3)):
            instance = getattr(code.module(module), name)(5)
            instance.step(0.5)
            np.testing.assert_array_equal(instance.x.to_numpy(), (np.arange(5) + shift) * 0.5)
        assert code.host.independent(2) == 15


def test_frozen_method_resources_require_complete_target_projection():
    from taichi_forge_build._root_update import _check_method_resources

    a, b = [["A", "x"]], [["B", "y", "choices"], [1, 3]]
    old = {"device_resources": {"cuda": [a, b], "x64": [a]}}
    part = {"owners": {"B": {}}, "device_resources": {"cuda": [b]}}
    _check_method_resources(old, part)
    for changed in ({}, {"cuda": [a, b]}, {"cuda": [b], "x64": [b]}, {"cuda": [[b[0], [3]]]}):
        with pytest.raises(ValueError, match="device resources"):
            _check_method_resources(old, dict(part, device_resources=changed))


def test_frozen_method_layouts_resolve_local_indices_and_reject_changes():
    from taichi_forge_build._root_update import _check_method_layouts

    def layouts(indices, types):
        return json.dumps({"version": 1, "types": types,
                           "layouts": [{"key": name, "value": i} for name, i in indices]})

    old = layouts([("A", 0), ("B", 1)], ["left", "right"])
    _check_method_layouts(old, layouts([("B", 0)], ["right"]))
    for names, types in (([("B", 0)], ["left"]), ([("C", 0)], ["right"]), ([("B", -1)], ["right"]),
                         ([("B", 0), ("B", 0)], ["right"]), ([("B", 0)], ["right", "left"])):
        with pytest.raises(ValueError):
            _check_method_layouts(old, layouts(names, types))


@pytest.mark.parametrize(("public_variants", "change_guard", "helper"),
                         [(False, False, False), (True, False, False), (True, True, False), (True, True, True),
                          (True, True, "inherited")])
def test_frozen_method_resource_change_uses_public_variants_or_owning_root(tmp_path, monkeypatch, public_variants,
                                                                          change_guard, helper):
    import os
    import subprocess
    import sys

    source = tmp_path / "src"
    source.mkdir()
    meter = source / "meter.py"
    parameters = "self, wide: bool" if public_variants else "self"
    layout = """
        self.wide = wide
        scope.static("wide", choices=(False, True))
        scope.bias = scope.field(ti.i64 if self.wide else ti.i32, shape=())""" if public_variants else ""
    bias = " + ti.cast(self.bias[None], ti.i32)" if public_variants else ""
    baseline = f"""import taichi_forge as ti
@ti.data_oriented
class Meter:
    def __init__({parameters}):
        scope = ti.experimental.ResourceScope(self){layout}
        scope.left = scope.field(ti.i32, shape=())
        scope.right = scope.field(ti.i32, shape=())
    @ti.kernel
    def initialize(self):
        self.left[None] = 3
        self.right[None] = 7
    @ti.kernel
    def read(self) -> ti.i32:
        value = self.left[None]
        return value{bias}
"""
    if change_guard:
        baseline = baseline.replace("        return value", "        if ti.static(self.wide):\n"
                                                            "            value += 4\n        return value")
    if helper:
        baseline = baseline.replace("    @ti.kernel\n    def read", "    @ti.func\n    def evaluate")
        baseline += "    @ti.kernel\n    def read(self) -> ti.i32:\n        return self.evaluate()\n"
    if helper == "inherited":
        # Register the bound method on Meter. Its defining mixin is outside
        # the public roots and has no stand-alone dispatch entries.
        owner, methods = baseline.split("    @ti.func")
        meter.write_text("from controls import Controls\n" + owner.replace("class Meter:", "class Meter(Controls):"))
        meter = source / "controls.py"
        baseline = "import taichi_forge as ti\nclass Controls:\n    @ti.func" + methods
    meter.write_text(baseline)
    peer_import = "from meter import Meter\n" if helper else ""
    (source / "peer.py").write_text(peer_import + "import taichi_forge as ti\n@ti.kernel\ndef value() -> ti.i32:\n    return 2\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(source), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    script = (
        "from pathlib import Path\nimport sys, meter, peer, taichi_forge as ti\n"
        "from taichi_forge_build import FrozenBuildCache\n"
        "src, cache, out = map(Path, sys.argv[1:])\n"
        "build = FrozenBuildCache(cache / 'frozen', inputs=[src], toolchain=[], settings='meter', "
        "unified_library=(src, cache))\n"
        "ti.aot.export_package([meter, peer], out, source_root=src, build_cache=build, "
        "artifact_format='unified-bc-library')\n"
    )

    def export(label, cache):
        output = tmp_path / label
        subprocess.run([sys.executable, "-B", "-c", script, str(source), str(cache), str(output)], check=True)
        return {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}

    cache = tmp_path / "cache"
    initial = export("baseline", cache)
    if helper:
        # Drop the use of the layout-dependent field, allowing the two
        # receiver configurations to share one implementation.
        meter.write_text(baseline.replace("if ti.static(self.wide):", "if value > 0:").replace(bias, ""))
    elif change_guard:
        meter.write_text(baseline.replace("ti.static(self.wide)", "ti.static(not self.wide)"))
    else:
        meter.write_text(baseline.replace("value = self.left", "value = self.right"))
    edited = export("edited", cache)
    action, target = "rebuilt_kernel", "meter.Meter.read"
    if helper:
        name = "controls.Controls.evaluate" if helper == "inherited" else "meter.Meter.evaluate"
        action, target = "rebuilt_helpers", [name]
    counts = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert counts[action] == target
    assert "reused_declaration_modules" not in counts
    assert edited == export("reference", tmp_path / "independent")
    with Runtime("cpu") as runtime, load_package(runtime, tmp_path / "edited") as package:
        for arguments in ([(False,), (True,)] if public_variants else [()]):
            instance = package.module("meter").Meter(*arguments)
            instance.initialize()
            expected = 3 + 4 * int(not arguments[0]) if change_guard and not helper else 7
            if public_variants and not helper:
                amount = 2 if arguments[0] else 1
                instance.bias[None] = amount
                expected += amount
            assert instance.read() == expected
        assert package.module("peer").value() == 2
    meter.write_text(baseline)
    assert export("restored", cache) == initial
    assert json.loads((cache / "unified/latest.json").read_bytes())["produce"][action] == target


def test_frozen_guarded_fields_distinguish_arm_and_access_from_arithmetic(tmp_path):
    from hashlib import sha256
    from taichi_forge_build._kernel_edits import module_bodies

    def signature(first, second):
        source = f"""import taichi_forge as ti
class Model:
    @ti.kernel
    def step(self):
        if ti.static(self.enabled):
            {first}
        else:
            {second}
"""
        path = tmp_path / "model.py"
        data = source.encode()
        path.write_bytes(data)
        outline, bodies = module_bodies(path, sha256(data).hexdigest())
        return outline, bodies["Model.step"][2:]

    first, second = "self.y[0] = self.x[1]", "self.y[0] = self.z[1]"
    base = signature(first, second)
    assert signature("self.y[1] = self.x[0] + 3", second) == base
    assert signature("self.x[1] = self.y[0]", second) != base
    assert signature(second, first) != base


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_frozen_guarded_field_edit_rebuilds_only_observer(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache

    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, watch: bool):
        self.n, self.watch = n, watch
        scope = ti.experimental.ResourceScope(self)
        scope.static("watch", choices=(False, True))
        scope.x = scope.field(ti.i32, shape=scope.dim("n"))
        scope.y = scope.field(ti.i32, shape=scope.dim("n"))
        if self.watch:
            scope.output = scope.field(ti.i32, shape=scope.dim("n"))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.x[i] = i
            self.y[i] = i + 7
    @ti.kernel
    def observe(self):
        for i in range(self.n):
            if ti.static(self.watch):
                self.output[i] = self.x[i]
"""
    src = tmp_path / "src"
    src.mkdir()
    module = _source_package(src, monkeypatch, source)
    ti.reset()

    def export(label, text, cache):
        (src / "definition_fixture/model.py").write_text(text, encoding="utf8")
        build = FrozenBuildCache(cache / "receipt", inputs=[src], toolchain=[], settings="observer",
                                 unified_library=(src, cache))
        out = tmp_path / label
        ti.aot.export_package(module, out, arch=[ti.cpu], artifact_format="unified-bc-library",
                              source_root=src, build_cache=build)
        if label in ("edit", "restore"):
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["rebuilt_kernel"] == "definition_fixture.model.Model.observe"
        return {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    cache = tmp_path / "cache"
    initial = export("original", source, cache)
    updated = source.replace("= self.x[i]", "= self.y[i]")
    assert export("edit", updated, cache) == export("clean", updated, tmp_path / "fresh")
    assert export("restore", source, cache) == initial
    ti.reset()
    for label, offset in (("edit", 7), ("restore", 0)):
        with Runtime("cpu") as runtime, load_package(runtime, tmp_path / label) as package:
            for flag in (False, True):
                model = package.host.Model(5, flag)
                model.step()
                model.observe()
                if flag:
                    np.testing.assert_array_equal(model.output.to_numpy(), np.arange(5) + offset)
                else:
                    assert getattr(model, "output", None) is None


def test_frozen_field_rebinding_requires_the_same_declared_layout():
    from taichi_forge_build._helper_relink import _same_field_slots

    old = [{"kind": "dense_field", "name": "left"}]
    new = [{"kind": "dense_field", "name": "right"}]
    layout = {"kind": "dense_field", "shape": [], "group": "state", "element": {"dtype": "i32"}}
    assert _same_field_slots(old, new, {"left": layout, "right": dict(layout)})
    for different in (dict(layout, group="workspace"), dict(layout, shape=[3]),
                      dict(layout, element={"dtype": "f32"}), {}):
        assert not _same_field_slots(old, new, {"left": layout, "right": different})


def test_frozen_family_relink_retires_last_optional_parameter_records():
    from types import SimpleNamespace
    from taichi_forge_build._unified_relink import _native_metadata

    tables = {"unified_absent_inputs.json": {"vulkan": {"old": [3]}},
              "value_parameters.json": {"types": ["i32"], "kernels": [
                  {"key": "old", "value": [{"indices": [1], "type": 0}]}]}}
    baseline = SimpleNamespace(index={"members": tables}, read=lambda n: json.dumps(tables[n]).encode())
    part = SimpleNamespace(index={"members": {}})
    for name, table in tables.items():
        assert json.loads(_native_metadata(name, baseline, part, {}, (), (), retired={"unrelated"})) == table
        assert _native_metadata(name, baseline, part, {}, (), {"new"}, retired={"old"}) == b""


def test_frozen_method_family_follows_inheritance_and_host_call_domain(tmp_path):
    from types import ModuleType
    from taichi_forge_build._numerical_slice import NumericalSlice

    source, child, overrides, host = (ModuleType(name) for name in ("source", "child", "overrides", "host"))
    source.Base = type("Base", (), {"__module__": "source", "solve": lambda self: 0})
    child.Solver = type("Solver", (source.Base,), {"__module__": "child"})
    overrides.Other = type("Other", (source.Base,), {"__module__": "overrides", "solve": lambda self: 1})
    host.Imported = child.Solver
    modules = {m.__name__: m for m in (source, child, overrides, host)}
    for external in (False, True):
        selection = NumericalSlice(tmp_path, ["source"], ["source.Base.solve"],
                                   receiver_families=["source.Base.solve"], external_calls=external)
        assert selection.family_roots(modules) == (None if external else [child, source])
        assert selection.modules == {"source", "child"}
        assert selection.definitions == {"source.Base.solve", "child.Solver.solve"}
