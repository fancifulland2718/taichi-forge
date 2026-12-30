"""Build witnesses, tool identity, frozen cache inputs and invalidation."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _device_code, _source_package


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_build_cache_skips_witnesses_and_rejects_changed_inputs(tmp_path, monkeypatch, capsys):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph

    source = '''import taichi_forge as ti
from typing import Final
BIAS: Final = 2
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.func
    def leaf(self, x: ti.i32) -> ti.i32:
        return x * 3 + BIAS
    @ti.kernel
    def run(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = self.leaf(i + value)
    @ti.kernel
    def copy(self, data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(self.n):
            self.out[i] = data[i]
'''
    package = _source_package(tmp_path, monkeypatch, source)
    arch = ti.lang.impl.current_cfg().arch
    artifact_format = 'bc-library' if arch == ti.cuda else 'bc' if arch == ti.cpu else None
    # Freeze the ordinary path before exercising producer cache behavior.
    baseline = package.model.Model(3)
    baseline.run(2)
    np.testing.assert_array_equal(baseline.out.to_numpy(), (np.arange(3) + 2) * 3 + 2)
    counts = dict(compile=0, witness=0)
    original_compile, original_owner = PackageCompilation.compile, OwnerGraph.context

    def compile(self, *args, **kwargs):
        counts['compile'] += 1
        return original_compile(self, *args, **kwargs)

    def owner(self, *args, **kwargs):
        counts['witness'] += 1
        return original_owner(self, *args, **kwargs)

    monkeypatch.setattr(PackageCompilation, 'compile', compile)
    monkeypatch.setattr(OwnerGraph, 'context', owner)

    def export(name):
        counts.update(compile=0, witness=0)
        path = tmp_path / name
        manifest = ti.aot.export_package(package, path, artifact_format=artifact_format, build_cache=tmp_path / 'cache')
        return path, manifest

    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    cold, cold_manifest = export('cold')
    assert "cold: resolve declarations" in capsys.readouterr().err
    assert counts['compile'] and counts['witness']
    warm, warm_manifest = export('warm')
    assert "up to date (whole package reused)" in capsys.readouterr().err
    assert counts == dict(compile=0, witness=0)
    assert json.loads(json.dumps(cold_manifest)) == warm_manifest
    assert (cold / 'code.tcm').read_bytes() == (warm / 'code.tcm').read_bytes()
    assert not any((tmp_path / 'cache').rglob('*.tcm'))
    with Runtime(arch.name) as runtime, load_package(runtime, warm) as code:
        assert json.loads(json.dumps(code.manifest)) == warm_manifest
        for n in (3, 13):
            aot, jit = code.host.Model(n), package.model.Model(n)
            for value in (2, 11):
                aot.run(value)
                jit.run(value)
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
            values = np.arange(n, dtype=np.int32)
            aot.copy(values)
            jit.copy(values)
            np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
            values += 5
            aot.copy(values)
            np.testing.assert_array_equal(aot.out.to_numpy(), values)

    # Same source bytes but changed actual global input must not hit.
    package.model.BIAS = 9
    changed, _ = export('global')
    assert counts['compile'] and counts['witness']
    with Runtime(arch.name) as runtime, load_package(runtime, changed) as code:
        model = code.host.Model(5)
        model.run(4)
        np.testing.assert_array_equal(model.out.to_numpy(), (np.arange(5) + 4) * 3 + 9)

    # A corrupted optional result rebuilds; published consumer validation is
    # unchanged. Never copy a poisoned payload into a supposedly valid output.
    (changed / 'code.tcm').write_bytes(b'corrupt')
    repaired, _ = export('repaired')
    assert counts['compile'] and counts['witness']
    assert zipfile.is_zipfile(repaired / 'code.tcm')
    config = ti.lang.impl.current_cfg()
    previous = config.fast_math
    config.fast_math = not previous
    try:
        export('config')
        assert counts['compile'] and counts['witness']
    finally:
        config.fast_math = previous

    # Opaque mutable globals have no portable dependency identity yet.
    package.model.opaque = object()
    export('opaque1')
    export('opaque2')
    assert counts['compile'] and counts['witness']


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_build_cache_source_changes_and_missing_index(tmp_path, monkeypatch):
    from taichi_forge.aot import _package
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    source = '''import taichi_forge as ti
@ti.kernel
def compute(x: ti.i32) -> ti.i32:
    return x * 3
'''
    package = _source_package(tmp_path, monkeypatch, source, initializer='from .model import compute\n')
    arch = ti.lang.impl.current_cfg().arch
    artifact_format = 'bc-library' if arch == ti.cuda else 'bc' if arch == ti.cpu else None
    assert package.compute(5) == 15
    cache = tmp_path / 'cache'
    ti.aot.export_package(package, tmp_path / 'first', artifact_format=artifact_format, build_cache=cache)
    path = Path(package.model.__file__)
    path.write_text(source.replace('x * 3', 'x * 7'), encoding='utf8')
    # Execute the changed source without relying on timestamp-granularity pyc.
    exec(compile(path.read_text(encoding='utf8'), str(path), 'exec'), package.model.__dict__)
    package.compute = package.model.compute
    count = []
    original = PackageCompilation.compile

    def compile_entry(self, *args, **kwargs):
        count.append(1)
        return original(self, *args, **kwargs)

    scans = []
    scan = _package._module_syntax

    def scan_module(name, *args):
        scans.append(name)
        return scan(name, *args)

    monkeypatch.setattr(_package, '_module_syntax', scan_module)
    monkeypatch.setattr(PackageCompilation, 'compile', compile_entry)
    ti.aot.export_package(package, tmp_path / 'changed', artifact_format=artifact_format, build_cache=cache)
    assert count
    assert scans == [package.model.__name__]
    with Runtime(arch.name) as runtime, load_package(runtime, tmp_path / 'changed') as code:
        assert code.host.compute(5) == 35
    (cache / 'latest.json').write_text('{unfinished', encoding='utf8')
    count.clear()
    scans.clear()
    ti.aot.export_package(package, tmp_path / 'recovered', artifact_format=artifact_format, build_cache=cache)
    assert count
    record = json.loads((cache / 'latest.json').read_text())
    assert record['output'] == str(tmp_path / 'recovered')
    assert set(scans) == set(record['module_syntax'])
    # Damage one syntax record while a different module changes. Recompute
    # that module's lexical facts even though its source is still identical.
    damaged = record['module_syntax'][package.__name__]['facts']
    damaged[0] = not damaged[0]
    (cache / 'latest.json').write_text(json.dumps(record))
    index = (cache / 'latest.json').read_bytes()
    invalid = source.replace('x * 3', 'missing_capture')
    path.write_text(invalid, encoding='utf8')
    exec(compile(invalid, str(path), 'exec'), package.model.__dict__)
    package.compute = package.model.compute
    scans.clear()
    with pytest.raises(ti.aot.PackageExportError):
        ti.aot.export_package(package, tmp_path / 'failed', artifact_format=artifact_format, build_cache=cache)
    assert set(scans) == {package.__name__, package.model.__name__}
    assert (cache / 'latest.json').read_bytes() == index
    assert not (tmp_path / 'failed').exists()


@pytest.mark.parametrize("source, diagnostic", [
    ("if True:\n    @device\n    def nested(): pass", "numerical definitions"),
    ("@device\nasync def asynchronous(): pass", "numerical definitions"),
    ("class Owner:\n    @ti.data_oriented\n    def method(self): pass", "numerical definitions"),
    ("def host(_forge_package_local): pass", "reserved package-export identifier"),
])
def test_package_module_syntax_retains_declaration_errors(source, diagnostic):
    from taichi_forge.aot._package import PackageExportError, _analyze

    source = "import taichi_forge as ti\nfrom taichi_forge import kernel as device\n" + source
    with pytest.raises(PackageExportError, match=diagnostic):
        _analyze("fixture", source, {}, "vulkan", defer_owners=True)


@pytest.mark.parametrize("artifact_format", ["bc", None])
@test_utils.test(arch=ti.cpu, offline_cache=True)
def test_package_build_cache_reuses_independent_cpu_object(tmp_path, monkeypatch, artifact_format):
    from taichi_forge.aot import _package
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    if artifact_format is None and ti.cfg.arch != ti.x64:
        pytest.skip("The default library format is selected on x64")

    ti.lang.impl.current_cfg().offline_cache_file_path = str(tmp_path / 'native')
    source = '''import taichi_forge as ti
@ti.func
def leaf(x: ti.i32) -> ti.i32:
    return x * 3
@ti.func
def forward(x: ti.i32) -> ti.i32:
    return leaf(x)
@ti.kernel
def left(x: ti.i32) -> ti.i32:
    return forward(x) + 2
@ti.kernel
def right(x: ti.i32) -> ti.i32:
    return leaf(x) - 2
@ti.kernel
def separate(x: ti.i32) -> ti.i32:
    return x + 19
'''
    path = tmp_path / 'inputs' / 'scalar_objects.py'
    path.parent.mkdir()
    path.write_text(source, encoding='utf8')
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.delitem(sys.modules, 'scalar_objects', raising=False)
    model = importlib.import_module('scalar_objects')
    captures = []
    compile_entry = PackageCompilation.compile

    def track_compile(self, code):
        captures.append(code.kernel.func.__name__)
        return compile_entry(self, code)

    def export(name):
        captures.clear()
        output = tmp_path / name
        # Exercise the ordinary cache selection for the default CPU library and
        # an explicitly located index for the single-module bitcode format.
        cache = {} if artifact_format is None else {"build_cache": tmp_path / "cache"}
        ti.aot.export_package(model, output, artifact_format=artifact_format, **cache)
        return output

    monkeypatch.setattr(PackageCompilation, 'compile', track_compile)
    cold = export('cold')
    assert sorted(captures) == ['left', 'right', 'separate']
    with zipfile.ZipFile(cold / 'code.tcm') as archive:
        assert json.loads(archive.read('aot_metadata.json'))['kernel_format'] == (artifact_format or 'bc-library')
    with monkeypatch.context() as guard:
        guard.setattr(_package, '_preflight_package', lambda *a, **kw: pytest.fail('warm declaration analysis'))
        warm = export('warm')
        assert not captures
        assert (warm / 'code.tcm').read_bytes() == (cold / 'code.tcm').read_bytes()

    edited = source.replace('x * 3', 'x * 7')
    path.write_text(edited, encoding='utf8')
    exec(compile(edited, str(path), 'exec'), vars(model))
    changed = export('changed')
    assert sorted(captures) == ['left', 'right']
    with zipfile.ZipFile(cold / 'code.tcm') as before, zipfile.ZipFile(changed / 'code.tcm') as after:
        # A changed neighbour may share a compressed block with the
        # independent object. Compare its actual bytecode, including lanes.
        def roots(archive):
            return {name: data for name, data in _device_code(archive, (".bc",)).items() if "/" not in name}

        initial, updated = roots(before), roots(after)
        assert len(initial) == len(updated) == 3
        assert sum(updated.get(key) == value for key, value in initial.items()) == 1
    with Runtime(ti.lang.impl.current_cfg().arch.name) as runtime:
        with load_package(runtime, changed) as code:
            for x in (0, 7):
                for name in ('left', 'right', 'separate'):
                    assert getattr(code.host, name)(x) == getattr(model, name)(x)


@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=True)
def test_package_build_cache_recovers_bound_vector_entry_before_capture(tmp_path, monkeypatch):
    from taichi_forge.lang.kernel_impl import Kernel

    ti.lang.impl.current_cfg().offline_cache_file_path = str(tmp_path / "native")
    source = """import taichi_forge as ti
from typing import NoReturn
def unsupported() -> NoReturn:
    raise NotImplementedError("unsupported target")
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.cells = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    @ti.func
    def scale(self, x):
        return 2 * x
    @ti.kernel
    def update(self, delta: ti.types.vector(2, ti.i32)) -> ti.i32:
        if ti.static(ti.lang.impl.current_cfg().arch in (ti.cpu, ti.vulkan)):
            self.cells[0] += delta[0] - delta[1]
            return ti.cast(self.cells[0], ti.i32)
        else:
            unsupported()
    @ti.kernel
    def evaluate(self, x: ti.i32) -> ti.i32:
        return self.scale(x)
"""
    root = tmp_path / "src"
    root.mkdir()
    path = root / "bound_objects.py"
    path.write_text(source, encoding="utf8")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.delitem(sys.modules, "bound_objects", raising=False)
    model = importlib.import_module("bound_objects")
    captures = []
    materialize = Kernel.materialize

    def track(kernel, *args, **kwargs):
        if getattr(kernel, "_package_compilation", None) is not None:
            captures.append(kernel.func.__name__)
        return materialize(kernel, *args, **kwargs)

    def export(label, text):
        path.write_text(text, encoding="utf8")
        exec(compile(text, str(path), "exec"), vars(model))
        captures.clear()
        out = tmp_path / label
        ti.aot.export_package(model, out, artifact_format="bc" if ti.cfg.arch == ti.cpu else None,
                              build_cache=tmp_path / "cache")
        return out

    monkeypatch.setattr(Kernel, "materialize", track)
    cold = export("seed", source)
    assert set(captures) == {"update", "evaluate"}
    edited = source.replace("2 * x", "3 * x")
    warm = export("edited", edited)
    assert captures == ["evaluate"]
    with zipfile.ZipFile(cold / "code.tcm") as a, zipfile.ZipFile(warm / "code.tcm") as b:
        assert json.loads(a.read("value_parameters.json")) == json.loads(b.read("value_parameters.json"))
    with Runtime(ti.cfg.arch.name) as runtime, load_package(runtime, warm) as package:
        left, right = package.host.Model(2), package.host.Model(4)
        assert left.update([4, 1]) == 3
        assert right.update([1, 8]) == -7
        assert left.update([2, 1]) == 4
        assert left.evaluate(6) == 18
    index = tmp_path / "cache" / "latest.json"
    records = json.loads(index.read_bytes())
    update = next(symbol for symbol, entry in json.loads((warm / "package.json").read_bytes())["entries"].items()
                  if entry["definition"].endswith(".update"))
    next(bucket[update] for bucket in records["captures"].values() if update in bucket)["object"] = "damaged"
    index.write_text(json.dumps(records), encoding="utf8")
    export("recovered", edited + "\n# Host-only edit\n")
    assert captures == ["update"]
    export("layout", edited.replace("scope.field(ti.i32", "scope.field(ti.f32"))
    assert "update" in captures


@test_utils.test(arch=ti.cpu)
def test_package_capture_rechecks_target_bindings_and_active_resource_abi(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation import capture_cache as cache

    source = """import os as external
import taichi_forge as ti
from taichi_forge import static as guard, cpu as backend
from taichi_forge.lang.impl import current_cfg as config
from typing import NoReturn
live = 2
other = 4
def unavailable(message) -> NoReturn:
    raise RuntimeError(message)
@ti.kernel
def portable() -> ti.i32:
    if guard(config().arch == ti.vulkan):
        return live
    else:
        unavailable("Vulkan only")
@ti.kernel
def two_devices() -> ti.i32:
    if guard(config().arch == ti.vulkan):
        return live
    else:
        return other
@ti.kernel
def both(image: ti.types.rw_texture(2, fmt=ti.Format.rgba32f)) -> ti.i32:
    if guard(config().arch == backend):
        return live
    else:
        return external.call(image)
"""
    (tmp_path / "guard_bindings.py").write_text(source, encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "guard_bindings", raising=False)
    module = importlib.import_module("guard_bindings")
    kernel = module.both._primal
    code = SimpleNamespace(methods={}, functions={}, constants={}, struct_types={})
    memo = {}

    def facts():
        return cache._source_facts(kernel, code, memo, None, None)

    def portable_facts(entry):
        return cache._source_facts(entry._primal, code, memo, None, None, portable=True)

    original = portable_facts(module.portable)
    both = portable_facts(module.two_devices)
    with monkeypatch.context() as patch:
        patch.setattr(module, "other", 8)
        assert portable_facts(module.portable) == original
        assert portable_facts(module.two_devices) != both
        patch.setattr(module, "live", 7)
        assert portable_facts(module.portable) != original
        patch.setattr(module.unavailable, "__annotations__", {})
        with pytest.raises(cache.Unavailable, match="host callable"):
            portable_facts(module.portable)

    first = facts()
    monkeypatch.setattr(module, "external", sys)
    assert facts() == first
    monkeypatch.setattr(kernel.arguments[0].annotation, "fmt", ti.Format.r32f)
    assert facts() != first
    monkeypatch.setattr(kernel.arguments[0].annotation, "fmt", ti.Format.rgba32f)
    assert facts() == first
    monkeypatch.setattr(module, "live", 3)
    assert facts() != first
    monkeypatch.setattr(module, "backend", ti.cuda)
    with pytest.raises(cache.Unavailable, match="external module"):
        facts()
    monkeypatch.setattr(module, "backend", ti.cpu)
    monkeypatch.setattr(module, "guard", bool)
    assert "external" in cache._syntax(kernel._definition, memo)[1]

    rw = ti.types.rw_texture
    annotations = [ti.types.acceleration_structure(), ti.types.texture(2), ti.types.texture(3),
                   ti.types.texture_collection(2, 1), ti.types.texture_collection(2, 4),
                   rw(2, fmt=ti.Format.rgba32f), rw(2, fmt=ti.Format.r32f),
                   rw(2, lod=1, fmt=ti.Format.r32f)]
    assert len({cache._annotation(a) for a in annotations}) == len(annotations)
    assert cache._annotation(ti.types.acceleration_structure()) == cache._annotation(annotations[0])


def test_unified_producer_identity_tracks_shared_runtime_code(tmp_path, monkeypatch):
    import taichi_forge_runtime
    from taichi_forge.aot._package_export.compilation.build_cache import _producer_inputs

    runtime = tmp_path / "runtime"
    (runtime / "aot").mkdir(parents=True)
    monkeypatch.setattr(taichi_forge_runtime, "__file__", str(runtime / "__init__.py"))
    bindings = [runtime / "aot" / name for name in ("_package.py", "_package_closures.py")]
    encoder = runtime / "aot" / "_package_manifest.py"
    for source in [*bindings, encoder]:
        source.write_text("# original\n")
    memo = {}

    def identity(unified):
        return _producer_inputs(memo, memo, unified=unified)["taichi_forge_runtime"]

    before = identity(True)
    dedicated = identity(False)
    for source in bindings:
        source.write_text("# updated consumer binding\n")
    assert identity(True) == before
    assert identity(False) != dedicated
    encoder.write_text("# comments do not change the shared encoder\n")
    assert identity(True) == before
    encoder.write_text("VERSION = 2\n")
    assert identity(True) != before


@pytest.mark.parametrize("name,owner,method", [
    ("_plan", "ExecutionPlan", "value"),
    ("_workspace", "WorkspacePool", "_admit"),
])
def test_unified_recipe_separates_consumer_methods_from_shared_contracts(tmp_path, monkeypatch, name, owner, method):
    import taichi_forge_runtime as runtime
    from taichi_forge.aot._package_export.compilation.build_cache import _producer_inputs
    from taichi_forge_build import FrozenBuildCache

    tools = tmp_path / "tools" / "taichi_forge_runtime"
    (tools / "aot").mkdir(parents=True)
    monkeypatch.setattr(runtime, "__file__", str(tools / "__init__.py"))
    monkeypatch.setattr(runtime.__spec__, "submodule_search_locations", [str(tools)])
    module = tools / "aot" / (name + ".py")
    source = f"""class {owner}:
    def {method}(self, name):
        raise ValueError("old diagnostic")

    def _validate(self, size):
        return size > 0
"""
    module.write_text(source)
    src = tmp_path / "app"
    src.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    (output / "code.tcm").write_bytes(b"frozen definitions")

    def recipe(mode):
        inputs = [src, module] if mode == "explicit" else [src]
        return FrozenBuildCache(tmp_path / mode, inputs=inputs, toolchain=[tools.parent], settings="test",
                                unified_library=None if mode == "generic" else (src, tmp_path / "producer"))

    for mode in ("generic", "explicit", "unified"):
        first = recipe(mode)
        assert not first.reuse(output)
        first.record(output)
    baseline = recipe("unified")
    assert baseline.reuse(output)
    memo = {}

    def capture():
        return _producer_inputs(memo, memo, unified=True)["taichi_forge_runtime"]

    original = capture()
    module.write_text(source.replace("old diagnostic", "new diagnostic"))
    edited = recipe("unified")
    assert edited.reuse(output)
    assert capture() == original
    assert edited.toolchain_identity() != baseline.toolchain_identity()
    assert not recipe("generic").reuse(output)
    assert not recipe("explicit").reuse(output)
    for change in (source.replace("size > 0", "size >= 0"),
                   source.replace("self, name", "self, name, count"),
                   source.replace("    def ", "    @staticmethod\n    def ", 1)):
        module.write_text(change)
        assert not recipe("unified").reuse(output)
        assert capture() != original


def test_unified_loader_edits_keep_the_recipe_but_not_consumer_identity(tmp_path, monkeypatch):
    import taichi_forge_runtime as runtime
    from taichi_forge_build import FrozenBuildCache

    tools = tmp_path / "tools" / "taichi_forge_runtime"
    (tools / "aot").mkdir(parents=True)
    monkeypatch.setattr(runtime.__spec__, "submodule_search_locations", [str(tools)])
    loader = tools / "aot" / "_package.py"
    original = """class LoadedPackage:
    def __init__(self, runtime, directory):
        self.checked = 1

class _AdmissionValidation:
    def admissions(self):
        return []

    def other(self):
        return 1
"""
    loader.write_text(original)
    src = tmp_path / "app"
    src.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    (output / "code.tcm").write_bytes(b"frozen definitions")

    def recipe(mode):
        return FrozenBuildCache(tmp_path / mode, inputs=[src, loader] if mode == "explicit" else [src],
                                toolchain=[tools.parent], settings="test",
                                unified_library=None if mode == "generic" else (src, tmp_path / "producer"))

    for mode in ("generic", "explicit", "unified"):
        first = recipe(mode)
        assert not first.reuse(output)
        first.record(output)
    baseline = recipe("unified")
    assert baseline.reuse(output)
    original_tools = baseline.toolchain_identity()
    assert original_tools is not None
    for change in (original.replace("checked = 1", "checked = 2"), original.replace("return []", "yield {}")):
        loader.write_text(change)
        cached = recipe("unified")
        assert cached.reuse(output)
        assert cached.toolchain_identity() != original_tools
        assert not recipe("generic").reuse(output)
        assert not recipe("explicit").reuse(output)
    for change in (original.replace("runtime, directory", "directory"),
                   original.replace("return 1", "return 2"),
                   original.replace("    def admissions", "    @staticmethod\n    def admissions")):
        loader.write_text(change)
        assert not recipe("unified").reuse(output)


def test_unified_source_identity_separates_analysis_and_lowering(tmp_path):
    from taichi_forge_build._digests import file_digest
    from taichi_forge_build._toolchain import method_rules, source_identity

    source = tmp_path / "producer.py"

    def keys(name, text):
        source.write_text(text, encoding="utf8")
        digest = file_digest(source)
        return tuple(source_identity(source, name, digest, {}, capture=capture) for capture in (False, True))

    module = "aot/_package_export/owners/owner_graph.py"
    analysis = "def _member_paths(): return 1\n"
    layout = "def layout_owner(): return 1\n"
    first = keys(module, analysis + layout)
    methods = method_rules(source)
    updated = keys(module, analysis.replace("1", "2") + layout)
    assert updated[0] != first[0] and updated[1] == first[1]
    assert method_rules(source) != methods
    assert keys(module, analysis + layout.replace("1", "2"))[1] != first[1]
    assert method_rules(source) == methods

    helper = "from taichi_forge.lang.kernel_impl import func as inline\n@inline\ndef f(x): return x + 1\n"
    for name in ("linalg/helper.py", "lang/intrinsic.py"):
        first = keys(name, helper)
        updated = keys(name, helper.replace("+ 1", "+ 2"))
        assert updated[0] != first[0]
        assert (updated[1] == first[1]) == name.startswith("linalg/")


def test_build_cache_toolchain_digest_reuses_only_unchanged_files(tmp_path, monkeypatch):
    from taichi_forge_build import _digests

    library = tmp_path / "compiler.bin"
    library.write_bytes(b"first compiler")
    # A new file might still share one filesystem clock tick with its next write.
    recent = {}
    original = _digests.unchanged_file_digest(library, {}, recent)
    assert not recent
    stamp = library.stat()
    library.write_bytes(b"other compiler")
    os.utime(library, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert _digests.unchanged_file_digest(library, recent, {}) == _digests.file_digest(library) != original
    library.write_bytes(b"first compiler")
    # Simulate a later invocation after the ambiguous tick.
    later = _digests.time.time_ns() + 5_000_000_000
    monkeypatch.setattr(_digests.time, "time_ns", lambda: later)
    first = {}
    assert _digests.unchanged_file_digest(library, {}, first) == original
    if (os.name == "nt" and _digests._fixed_ntfs_volume(library.anchor) is not None
            and library.stat().st_dev == os.stat(library.anchor).st_dev):
        assert first, "a stable single-link file on the same fixed NTFS volume must be memoized"
    if first:  # Filesystems without a reliable stamp always use content.
        with monkeypatch.context() as patch:
            patch.setattr(_digests, "_hash", lambda stream: pytest.fail("stable file was read again"))
            assert _digests.unchanged_file_digest(library, first, {}) == original
    old = library.stat()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"other compiler")
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    os.replace(replacement, library)
    assert _digests.unchanged_file_digest(library, first, {}) == _digests.file_digest(library) != original


def test_frozen_build_cache_checks_inputs_outputs_and_failed_updates(tmp_path, monkeypatch, capsys):
    from taichi_forge_build import FrozenBuildCache, _digests, _frozen

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    code = src / "kernel.py"
    code.write_bytes(b"first")
    config = tmp_path / "recipe"
    config.write_text("1")
    later = _digests.time.time_ns() + 5_000_000_000
    monkeypatch.setattr(_digests.time, "time_ns", lambda: later)

    def attempt():
        return FrozenBuildCache(tmp_path / "cache", inputs=[src, config], toolchain=[], settings=["x64"])

    cache = attempt()
    assert not cache.reuse(out)
    (out / "code.tcm").write_bytes(b"result")
    cache.record(out)
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    copied = tmp_path / "copy"
    cached = attempt()
    eligible = {}
    _digests.unchanged_file_digest(code, {}, eligible)
    if eligible:
        assert str(code) in cached.memo
        with monkeypatch.context() as patch:
            patch.setattr(_digests, "_hash", lambda *_: pytest.fail("reread stable application input"))
            assert cached._snapshot() == cache.key
    assert cached.reuse(out) and attempt().reuse(copied)
    assert "up to date (whole package reused)" in capsys.readouterr().err
    assert (copied / "code.tcm").read_bytes() == b"result"
    (copied / "code.tcm").write_bytes(b"broken")
    assert not attempt().reuse(copied)
    stamp = code.stat()
    code.write_bytes(b"other")
    os.utime(code, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    changed = attempt()
    with monkeypatch.context() as patch:
        patch.setattr(_frozen, "_output_files", lambda *_: pytest.fail("read previous output on input miss"))
        assert not changed.reuse(out)
    assert changed.is_recorded_output(out)
    assert not changed.is_recorded_output(copied)
    # Recording after another edit must preserve the previous successful receipt.
    code.write_bytes(b"first")
    changed.record(out)
    assert attempt().reuse(out)
    extra = src / "added.py"
    extra.touch()
    assert not attempt().reuse(out)
    extra.unlink()
    config.write_text("2")
    assert not attempt().reuse(out)
    config.write_text("1")
    (tmp_path / "cache" / "last-build").write_bytes(b"bad")
    assert not attempt().reuse(out)


def test_frozen_tool_bytecode_preserves_same_stamp_source_edits(tmp_path, monkeypatch):
    from types import ModuleType

    from taichi_forge_build import FrozenBuildCache

    tools, app = tmp_path / "tools", tmp_path / "app"
    tools.mkdir()
    app.mkdir()
    for root, name in ((tools, "cached_tool"), (app, "edited_app")):
        source = root / (name + ".py")
        source.write_bytes(b"value=1\n")
        module = ModuleType(name)
        module.__file__ = str(source)
        monkeypatch.setitem(sys.modules, name, module)
    frozen = FrozenBuildCache(tmp_path / "cache", inputs=[app], toolchain=[tools], settings="unit")
    frozen.reuse(tmp_path / "previous")
    with frozen.preparing_tool_bytecode(tmp_path) as folder:
        prefix = Path(folder)
        assert not (prefix / "prepared").exists()
    assert (prefix / "prepared").read_text("ascii") == frozen.toolchain_identity(include_wheel_tools=False)
    monkeypatch.setattr(frozen, "_compile_tools", lambda *_: pytest.fail("recompiled the same toolchain"))
    assert Path(frozen._tool_bytecode(tmp_path)) == prefix
    pyc, = prefix.rglob("*.pyc")
    assert pyc.name.startswith("cached_tool.") and int.from_bytes(pyc.read_bytes()[4:8], "little") == 3
    for source in (tools / "cached_tool.py", app / "edited_app.py"):
        stamp = source.stat()
        source.write_bytes(b"value=2\n")
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    subprocess.run([sys.executable, "-I", "-B", "-X", "pycache_prefix=" + str(prefix), "-c",
                    "import sys; sys.path[:0]=sys.argv[1:]; import cached_tool, edited_app; "
                    "assert cached_tool.value == edited_app.value == 2", str(tools), str(app)], check=True)


def test_frozen_tool_preparation_is_optional_and_joined(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache

    tools = tmp_path / "tools"
    tools.mkdir()
    frozen = FrozenBuildCache(tmp_path / "cache", inputs=[], toolchain=[tools], settings="unit")
    frozen.reuse(tmp_path / "missing")
    events = []

    class Failed:
        def wait(self):
            events.append("joined")
            return 1

    def start(prefix, work):
        events.append("started")
        return Failed()

    monkeypatch.setattr(frozen, "_compile_tools", start)
    with pytest.raises(OSError, match="producer failed"):
        with frozen.preparing_tool_bytecode(tmp_path) as folder:
            assert events == ["started"]
            raise OSError("producer failed")
    assert events == ["started", "joined"]
    assert not (Path(folder) / "prepared").exists()

    def unavailable(*args):
        raise PermissionError("optional cache unavailable")

    monkeypatch.setattr(frozen, "_compile_tools", unavailable)
    with frozen.preparing_tool_bytecode(tmp_path) as fallback:
        assert Path(fallback) == tmp_path / "bytecode"


def test_worker_bytecode_requires_installed_interpreter_sources(tmp_path, monkeypatch):
    from types import ModuleType
    from taichi_forge_build import _toolchain

    modules = []
    lib, site, app = [tmp_path.resolve() / name for name in ("stdlib", "packages", "project")]

    def loaded(name, file):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("pass")
        module = ModuleType(name)
        module.__file__ = str(file)
        modules.append((name, module))
        return str(file)

    paths = {"stdlib": lib, "purelib": site, "platlib": site}
    monkeypatch.setattr(_toolchain.sysconfig, "get_path", paths.__getitem__)
    standard = loaded("ast", lib / "ast.py")
    array = loaded("numpy", site / "numpy/__init__.py")
    loaded("numpy.local", site / "numpy/local.py")
    loaded("numpy.overlay", app / "numpy/overlay.py")
    loaded("inspect", lib / "renamed.py")
    loaded("unrelated", site / "unrelated.py")
    assert list(_toolchain.loaded_interpreter_sources(modules, [app, site / "numpy/local.py"])) == [standard, array]


def test_wheel_tools_invalidate_assembly_but_not_unified_definitions(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache

    tools = tmp_path / "installed/taichi_forge"
    writer = tools / "tools/_host_wheel.py"
    resolver = tools / "tools/_compiled_host.py"
    writer.parent.mkdir(parents=True)
    writer.write_text("writer v1")
    resolver.write_text("resolver v1")
    monkeypatch.setattr(ti.__spec__, "submodule_search_locations", [str(tools)])
    app = tmp_path / "app"
    app.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "code.tcm").write_bytes(b"definition tree")

    def recipe(kind):
        inputs = [app, writer] if kind == "declared" else [app]
        return FrozenBuildCache(tmp_path / kind, inputs=inputs, toolchain=[tools.parent], settings="test",
                                unified_library=None if kind == "generic" else (app, tmp_path / "index"))

    for kind in ("unified", "generic", "declared"):
        original = recipe(kind)
        assert not original.reuse(out)
        original.record(out)
    before = recipe("unified")
    assert before.reuse(out)
    writer.write_text("writer v2")
    after = recipe("unified")
    assert after.reuse(out)
    assert before.toolchain_identity() != after.toolchain_identity()
    assert before.toolchain_identity(include_wheel_tools=False) == after.toolchain_identity(include_wheel_tools=False)
    assert not recipe("generic").reuse(out)
    assert not recipe("declared").reuse(out)
    resolver.write_text("resolver v2")
    assert not recipe("unified").reuse(out)


def test_wheel_source_edits_respect_definition_and_explicit_inputs(tmp_path):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_build._indexed import apply_updates, metadata_updates, write_index

    src = tmp_path / "src"
    src.mkdir()
    loader = src / "loader.py"
    loader.write_text("def read(): return 1")
    out = tmp_path / "definitions"
    out.mkdir()
    # Use the actual indexed provenance reader used by frozen builds.
    def evidence(sources):
        modules = {name: {"path": name + ".py"} for name in sources}
        return dict(sources=sources, dependencies={"missing_modules": modules})

    manifest = write_index(out, dict(module_roots=["model"], entries={}, **evidence({})),
                           ["x64"], {"x64": []}, "0" * 64)

    def recipe(*extra):
        return FrozenBuildCache(tmp_path / "cache", inputs=[src, *extra], toolchain=[], settings="unit",
                                unified_library=(src, tmp_path / "producer"), wheel_sources=["loader.py"])

    seed = recipe()
    assert not seed.reuse(out)
    seed.record(out)
    loader.write_text("def read(): return 2")
    assert recipe().reuse(out)
    loader.unlink()
    assert not recipe().reuse(out)
    loader.write_text("def read(): return 2")
    # A newly imported module can become part of a subsequent full export.
    (src / "model.py").write_text("import loader")
    apply_updates(out, metadata_updates(manifest, evidence({"loader": "compiled"})))
    active = recipe()
    assert not active.reuse(out)
    active.record(out)
    loader.write_text("def read(): return 3")
    assert not recipe().reuse(out)
    apply_updates(out, metadata_updates(manifest, evidence({})))
    explicit = recipe(loader)
    assert not explicit.reuse(out)
    explicit.record(out)
    loader.write_text("def read(): return 4")
    assert not recipe(loader).reuse(out)


def test_frozen_full_build_refreshes_definition_fingerprints_after_toolchain_change(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache, _kernel_edits

    src = tmp_path / "src"
    src.mkdir()
    kernel = src / "solver.py"
    kernel.write_text("import taichi_forge as ti\n@ti.kernel\ndef solve(x: ti.i32) -> ti.i32:\n    return 2*x\n")
    compiler = tmp_path / "compiler"
    compiler.write_text("old")
    out = tmp_path / "output"
    out.mkdir()
    (out / "package.json").write_text("{}")
    def recipe():
        return FrozenBuildCache(tmp_path / "frozen", inputs=[src], toolchain=[compiler], settings="solver",
                                unified_library=(src, tmp_path / "producer"))

    with monkeypatch.context() as old:
        old.setattr(_kernel_edits, "module_bodies", lambda *args, **kwargs: ["old", {}])
        first = recipe()
        assert not first.reuse(out)
        first.record(out)
    compiler.write_text("new compiler")
    updated = recipe()
    assert not updated.reuse(out)
    updated.record(out)
    digest, bodies = recipe().last["kernel_modules"]["solver.py"]
    assert bodies == _kernel_edits.module_bodies(kernel, digest)


def test_declared_recipe_hit_precedes_import_but_direct_exports_check_the_request(tmp_path):
    from taichi_forge_build import FrozenBuildCache

    src = tmp_path / "src"
    src.mkdir()
    kernel = src / "mod.py"
    kernel.write_text("value = 1")
    output = tmp_path / "previous"
    fresh = tmp_path / "fresh"
    roots = [("mod", str(kernel))]

    def recipe():
        return FrozenBuildCache(tmp_path / "frozen", inputs=[src], toolchain=[], settings="fixed invocation",
                                unified_library=(src, tmp_path / "producer"))

    first = recipe()
    assert not first.reuse(output)
    assert first.restore_unified_export(output, roots, ["x64"], {}, {}) is None
    output.mkdir()
    (output / "package.json").write_text('{"targets":["x64"]}')
    first.record(output)
    assert recipe().reuse(output)
    assert recipe().restore_unified_export(fresh, roots, ["vulkan"], {}, {}) is None
    assert recipe().restore_unified_export(fresh, roots, ["x64"], {}, {"debug": True}) is None
    assert recipe().restore_unified_export(fresh, roots, ["x64"], {}, {}) == {"targets": ["x64"]}
    kernel.write_text("value = 2")
    assert not recipe().reuse(output)


@pytest.mark.parametrize("dtype", ("i32", "f32"))
@test_utils.test(arch=ti.vulkan, offline_cache=True)
def test_vulkan_relink_shared_value_function(tmp_path, monkeypatch, dtype):
    from taichi_forge.lang.kernel_impl import Kernel

    ti.cfg.offline_cache_file_path = str(tmp_path / "native")
    source = """import taichi_forge as ti
@ti.real_func
def leaf(x: ti.i32, y: ti.i32) -> ti.i32:
    return x * 3 + y
@ti.kernel
def left(x: ti.i32) -> ti.i32:
    return leaf(x, 2) + 2
@ti.kernel
def right(x: ti.i32) -> ti.i32:
    return leaf(x, 1) - 3
@ti.kernel
def other(x: ti.i32) -> ti.i32:
    return x + 19
"""
    if dtype == "f32":
        source = source.replace("ti.i32", "ti.f32").replace("3 + y", "3.0 + y")
    path = tmp_path / "src" / "linked_values.py"
    path.parent.mkdir()
    path.write_text(source, encoding="utf8")
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.delitem(sys.modules, "linked_values", raising=False)
    module = importlib.import_module("linked_values")
    generated = []
    original = Kernel.materialize

    def track(kernel, *args, **kwargs):
        generated.append(kernel.func.__name__)
        return original(kernel, *args, **kwargs)

    monkeypatch.setattr(Kernel, "materialize", track)

    def export(label, text, expected, values):
        path.write_text(text, encoding="utf8")
        exec(compile(text, str(path), "exec"), vars(module))
        generated.clear()
        output = tmp_path / label
        ti.aot.export_package(module, output, artifact_format="vulkan-spirv", build_cache=tmp_path / "cache")
        assert sorted(generated) == expected
        with Runtime("vulkan") as runtime, load_package(runtime, output) as lib:
            arg = 7.0 if dtype == "f32" else 7
            assert (lib.host.left(arg), lib.host.right(arg), lib.host.other(arg)) == values
        return (output / "code.tcm").read_bytes()

    export("cold", source, ["left", "other", "right"], (25, 19, 26))
    # Both callers refer to constants used by the old function as well.
    # Changing its literal and operation must leave the caller operands intact.
    formula = "x * 5 - y" if dtype == "i32" else "x * 5.0 - y"
    edited = source.replace("x * 3 + y" if dtype == "i32" else "x * 3.0 + y", formula)
    updated = export("changed", edited, ["invoke"], (35, 31, 26))
    assert export("comment", edited + "\n# documentation\n", [], (35, 31, 26)) == updated
    # Damage only one capture. Its sibling still uses the published value
    # object and the unaffected entry requires no frontend work.
    index = tmp_path / "cache" / "latest.json"
    cache = json.loads(index.read_bytes())
    manifest = json.loads((tmp_path / "comment/package.json").read_bytes())
    left = next(k for k, v in manifest["entries"].items() if v["definition"].endswith(".left"))
    next(group[left] for group in cache["captures"].values() if left in group)["object"] = "damaged"
    index.write_text(json.dumps(cache), encoding="utf8")
    export("recovered", edited + "\n# reload\n", ["left"], (35, 31, 26))
    again = edited.replace(formula, "x + y * x")
    export("again", again, ["invoke"], (23, 11, 26))
    if dtype == "f32":
        # Introduce a frontend module dependency, change its instruction,
        # then remove the dependency. Import IDs differ between shaders.
        root = again.replace("x + y * x", "ti.sqrt(x + y)")
        export("root", root, ["invoke"], pytest.approx((5.0, 8 ** 0.5 - 3, 26.0), abs=1e-6))
        absolute = root.replace("ti.sqrt(x + y)", "ti.abs(x - y)")
        export("absolute", absolute, ["invoke"], (7, 3, 26))
        export("plain", again, ["invoke"], (23, 11, 26))
    # A concurrent caller edit still requires that caller to be lowered.
    combined = source.replace("leaf(x, 2) + 2", "leaf(x, 2) + 4")
    export("combined", combined, ["invoke", "left"], (27, 19, 26))
    # Changing the signature invalidates both uses, even with compatible implicit casts.
    changed_abi = combined.replace("y: ti." + dtype, "y: ti." + ("f32" if dtype == "i32" else "i32"))
    export("abi", changed_abi, ["left", "right"], (27, 19, 26))
    # A new dependency disqualifies the local formula. Recompute callers
    # against the actual global and keep the unrelated object.
    dependent = changed_abi.replace("@ti.real_func", "offset = 4\n@ti.real_func").replace("+ y\n", "+ y + offset\n")
    with pytest.raises(ti.aot.PackageExportError, match="undeclared global/closure capture"):
        export("undeclared", dependent, [], ())
    declared = dependent.replace("offset = 4", "from typing import Final\noffset: Final[int] = 4")
    export("dependency", declared, ["left", "right"], (31, 23, 26))


@test_utils.test(arch=ti.vulkan, offline_cache=True)
def test_vulkan_relink_distinct_slots_with_identical_bodies(tmp_path, monkeypatch):
    from taichi_forge.lang.kernel_impl import Kernel
    from tests.python.aot_package.support.resources import _shader_bytes

    ti.cfg.offline_cache_file_path = str(tmp_path / "native")
    source = """import taichi_forge as ti
@ti.real_func
def leaf(x: ti.i32) -> ti.i32:
    return x * 3 + 2
@ti.real_func
def other(x: ti.i32) -> ti.i32:
    return x * 3 + 2
@ti.real_func
def chain(x: ti.i32) -> ti.i32:
    return other(x) + leaf(x) * 2
@ti.kernel
def left(x: ti.i32) -> ti.i32:
    return leaf(x) + other(x) * 3 + 2
@ti.kernel
def right(x: ti.i32) -> ti.i32:
    return chain(x) - 3
@ti.kernel
def split(x: ti.i32) -> ti.i32:
    accum = leaf(x)
    for i in range(3):
        accum += other(x + i)
    return accum + 11
@ti.kernel
def separate(x: ti.i32) -> ti.i32:
    return x + 19
"""
    path = tmp_path / "src" / "distinct_slots.py"
    path.parent.mkdir()
    path.write_text(source, encoding="utf8")
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.delitem(sys.modules, "distinct_slots", raising=False)
    module = importlib.import_module("distinct_slots")
    generated = []
    original = Kernel.materialize

    def track(kernel, *args, **kwargs):
        generated.append(kernel.func.__name__)
        return original(kernel, *args, **kwargs)

    monkeypatch.setattr(Kernel, "materialize", track)

    def export(label, text, expected, a, b, slope):
        path.write_text(text, encoding="utf8")
        exec(compile(text, str(path), "exec"), vars(module))
        generated.clear()
        output = tmp_path / label
        ti.aot.export_package(module, output, artifact_format="vulkan-spirv", build_cache=tmp_path / "cache")
        assert sorted(generated) == expected
        with Runtime("vulkan") as runtime, load_package(runtime, output) as lib:
            assert lib.host.left(7) == a + 3 * b + 2
            assert lib.host.right(7) == b + 2 * a - 3
            # Serial, parallel and return tasks have different sets of callees.
            assert lib.host.split(7) == a + 3 * b + 3 * slope + 11
            assert lib.host.separate(7) == 26
        with zipfile.ZipFile(output / "code.tcm") as archive:
            for name in archive.namelist():
                if name.endswith((".spv", ".spv.b4")):
                    assert b"$ti.value." not in _shader_bytes(archive, name)
        return (output / "code.tcm").read_bytes()

    export("cold", source, ["left", "right", "separate", "split"], 23, 23, 3)
    first = source.replace("3 + 2", "5 - 7", 1)
    export("first", first, ["invoke"], 28, 23, 3)
    second = first.replace("x * 3 + 2", "x * 7 - 4")
    export("second", second, ["invoke"], 28, 45, 7)
    both = second.replace("5 - 7", "2 + 1").replace("7 - 4", "4 - 9")
    result = export("both", both, ["invoke", "invoke"], 15, 19, 4)
    assert export("comment", both + "\n# keep both edits\n", [], 15, 19, 4) == result

    # Start an independent capture of the final source. Compare actual task
    # code, since names in the archive include per-export kernel counters.
    generated.clear()
    ti.aot.export_package(module, tmp_path / "fresh", artifact_format="vulkan-spirv", build_cache=tmp_path / "fresh_cache")
    assert sorted(generated) == ["left", "right", "separate", "split"]

    def shaders(label):
        with zipfile.ZipFile(tmp_path / label / "code.tcm") as archive:
            return sorted(_shader_bytes(archive, name) for name in archive.namelist()
                          if name.endswith((".spv", ".spv.b4")))

    linked = shaders("both")
    assert linked and linked == shaders("fresh")
    assert (tmp_path / "fresh/code.tcm").read_bytes() == result
    with zipfile.ZipFile(tmp_path / "both/code.tcm") as archive:
        assert any(name.startswith("separate_") for name in archive.namelist())
