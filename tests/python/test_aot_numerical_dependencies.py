"""Built-in numerical code uses the same component and package guards as application code."""
import importlib
from pathlib import Path
import subprocess
import sys

import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge_runtime.aot import Runtime, load_package
from tests import test_utils


@ti.func
def replacement(q):
    return q


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_qualified_helper_rebinding_invalidates_component(monkeypatch):
    @ti.kernel
    def sign(x: ti.f32) -> ti.f32:
        return ti.math.rotation.conjugate(ti.Vector([1.0, x, 0.0, 0.0]))[1]

    env = ti.aot.Component()
    first = env.compile(sign, 2.0)
    assert env.compile(sign, 2.0) is first
    assert any(path == "ti.math.rotation.conjugate" for _, path in first.functions)
    monkeypatch.setattr(ti.math.rotation, "conjugate", replacement)
    assert env.compile(sign, 2.0) is not first


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_static_integer_stage_count():
    @ti.kernel
    def stages() -> ti.i32:
        return ti.static((128).bit_length() - 1)

    @ti.kernel
    def dynamic() -> ti.i32:
        return (128).bit_length()

    assert stages() == 7
    ti.aot.Component().compile(stages)
    with pytest.raises(ti.TaichiCompilationError, match="Uncontrolled Python"):
        ti.aot.Component().compile(dynamic)


SOURCE = """\
import taichi_forge as ti
from taichi_forge._kernels import transform_affine_i32_ndarray as affine
@ti.func
def identity(q):
    return q
@ti.kernel
def sign(x: ti.f32) -> ti.f32:
    return ti.math.rotation.conjugate(ti.Vector([1.0, x, 0.0, 0.0]))[1]
"""


def _model(tmp_path, monkeypatch, text):
    path = tmp_path / "internal_numerics.py"
    path.write_text(text, encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    return importlib.import_module(path.stem)


@test_utils.test(arch=ti.cpu, offline_cache=True)
def test_imported_kernel_and_qualified_function(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch, SOURCE)
    for label in ("cold", "warm"):
        out = tmp_path / label
        ti.aot.export_package(model, out, artifact_format="unified-bitcode-library", build_cache=tmp_path / "cache")
    # No application source or compiler in the consumer. Exercise both the
    # imported entry and the function inlined into the local entry.
    consumer = """\
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
with Runtime("x64") as runtime, load_package(runtime, sys.argv[2]) as package:
    assert package.host.sign(3.0) == -3.0
    src = runtime.ndarray("i32", (3,))
    dst = runtime.ndarray("i32", (3,))
    for bias in (2, -5):
        data = np.arange(3, dtype=np.int32) + bias
        src.from_numpy(data)
        package.host.affine(src, dst, 3, bias, 3)
        np.testing.assert_array_equal(dst.to_numpy(), 3 * data + bias)
assert not {"taichi", "taichi_forge", "internal_numerics"}.intersection(sys.modules)
"""
    runtime_root = Path(taichi_forge_runtime.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-I", "-c", consumer, str(runtime_root), str(out)], check=True)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_imported_kernel_rejects_untyped_ndarray(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch, "from taichi_forge._kernels import complement_sort_keys as bad\n")
    with pytest.raises(ValueError, match="explicit element type/rank"):
        ti.aot.check_package(model)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_imported_kernel_rejects_shadowed_binding(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch, """\
from taichi_forge._kernels import transform_affine_i32_ndarray as affine
affine = None
""")
    with pytest.raises(ValueError, match="unchanged free definition"):
        ti.aot.check_package(model)


@test_utils.test(arch=ti.cpu, offline_cache=True)
def test_imported_kernel_and_helper_cache(tmp_path, monkeypatch):
    from taichi_forge.lang.kernel_impl import Kernel

    ti.lang.impl.current_cfg().offline_cache_file_path = str(tmp_path / "native")
    model = _model(tmp_path, monkeypatch, SOURCE)
    captures = []
    materialize = Kernel.materialize

    def track(kernel, *args, **kwargs):
        if getattr(kernel, "_package_compilation", None) is not None:
            captures.append(kernel.func.__name__)
        return materialize(kernel, *args, **kwargs)

    monkeypatch.setattr(Kernel, "materialize", track)

    def export(label):
        captures.clear()
        out = tmp_path / label
        ti.aot.export_package(model, out, artifact_format="x64-bitcode-library", build_cache=tmp_path / "cache")
        return out

    export("cold")
    assert set(captures) == {"sign", "transform_affine_i32_ndarray"}
    export("warm")
    assert captures == []
    monkeypatch.setattr(ti.math.rotation, "conjugate", model.identity)
    edited = export("edited")
    assert captures == ["sign"]
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, edited) as package:
        assert package.host.sign(3.0) == 3.0


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_capture_workgroup_scan(tmp_path):
    @ti.kernel
    def scan(output: ti.types.ndarray(ti.i32, ndim=1)):
        ti.loop_config(block_dim=128)
        for i in range(128):
            prefix, total = ti.algorithms.workgroup_exclusive_sum(i % 3, 128)
            output[i] = prefix + total

    output = ti.ndarray(ti.i32, shape=(128,))
    code = ti.aot.Component().compile(scan, output)
    assert any(path == "ti.algorithms.workgroup_exclusive_sum" for _, path in code.functions)
    module = ti.aot.Module()
    code.export(module, "scan")
    module.archive(str(tmp_path / "scan.tcm"))


@test_utils.test(arch=ti.cpu, offline_cache=True)
def test_lazy_geometry_export_reuses_package_without_ignoring_rebinding(tmp_path, monkeypatch):
    """The first device lookup must not change a package's namespace digest."""
    from taichi_forge.aot._package_export.compilation.build_cache import _namespace_inputs
    from taichi_forge.aot._component import _module_member
    from taichi_forge.lang.kernel_impl import Kernel

    model = _model(tmp_path, monkeypatch, """\
import taichi_forge as ti
@ti.func
def replacement(x):
    return ti.u32(0)
@ti.kernel
def key(x: ti.i32) -> ti.u32:
    return ti.geometry.morton30(ti.Vector([x, 0, 0]))
""")
    namespace = vars(ti.geometry)
    monkeypatch.delitem(namespace, "morton30", raising=False)
    assert "morton30" not in namespace
    materialize = Kernel.materialize
    captures = []

    def track(kernel, *args, **kwargs):
        if getattr(kernel, "_package_compilation", None) is not None:
            captures.append(kernel.func.__name__)
        return materialize(kernel, *args, **kwargs)

    def export(name):
        captures.clear()
        out = tmp_path / name
        ti.aot.export_package(model, out, artifact_format="x64-bitcode-library", build_cache=tmp_path / "cache")
        return out

    monkeypatch.setattr(Kernel, "materialize", track)
    export("cold")
    assert captures == ["key"]
    assert (tmp_path / "cache/latest.json").is_file()
    recorded = _namespace_inputs({model.__name__: model})
    monkeypatch.delitem(namespace, "morton30")
    export("warm")
    assert not captures
    assert _namespace_inputs({model.__name__: model}) == recorded
    monkeypatch.setattr(ti.geometry, "morton30", model.replacement)
    changed = export("changed")
    assert captures == ["key"]

    # A shadowed lazy hook is never an admissible fallback for a miss.
    monkeypatch.delitem(namespace, "morton30")
    monkeypatch.setattr(ti.geometry, "__getattr__", lambda name: pytest.fail("invoked dynamic lookup"))
    assert _module_member(ti, ("geometry", "morton30")) is None
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, changed) as package:
        assert package.host.key(3) == 0

@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_warp_sum_uses_the_prepared_target(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch, """\
import taichi_forge as ti
from taichi_forge.algorithms import warp_sum
@ti.kernel
def run(y: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
        ti.loop_config(block_dim=32)
        for lane in range(32):
            y[lane] = warp_sum(lane, ti.i32)
    else:
        for lane in range(32):
            y[lane] = lane
""")
    ti.aot.export_package(model, tmp_path / "sdk", artifact_format="unified-bitcode-library")
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, tmp_path / "sdk") as library:
        out = runtime.ndarray("i32", (32,))
        library.host.run(out)
        assert out.to_numpy().tolist() == list(range(32))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_conditional_struct_and_borrowed_member_have_distinct_guards(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch, """\
import taichi_forge as ti

@ti.data_oriented
class Rows:
    def __init__(self, soft: bool):
        self.soft = soft
        s = ti.experimental.ResourceScope(self)
        s.static("soft", choices=(False, True))
        s.values = s.field(ti.i32, shape=2)
        if self.soft:
            s.extra = s.struct_field(dict(scale=ti.i32), shape=2)

    @ti.kernel
    def fill(self, x: ti.i32):
        for i in range(2):
            row = self.extra[i]
            row.scale = x + i
            self.extra[i] = row

@ti.data_oriented
class Storage:
    def __init__(self, active: bool, soft: bool):
        self.active = active
        s = ti.experimental.ResourceScope(self)
        s.static("active", choices=(False, True))
        if self.active:
            s.rows = Rows(soft)

@ti.data_oriented
class Reader:
    def __init__(self, storage: Storage, read: bool):
        self.read = read
        s = ti.experimental.ResourceScope(self)
        s.owner_reference("storage", storage)
        s.static("read", choices=(False, True))
        if self.read:
            s.borrow("scale", self.storage.rows.extra.scale, source_scope=True)

    @ti.kernel
    def sample(self) -> ti.i32:
        x = 0
        if ti.static(self.read):
            x = self.scale[1]
        return x
""")
    out = tmp_path / "sdk"
    m = ti.aot.export_package(model, out, artifact_format="unified-bitcode-library")
    entries = m["base"]["entries"].values()
    assert sum("internal_numerics.Reader.sample" in entry["definitions"] for entry in entries) == 2
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, out) as library:
        host = library.host
        cold = host.Storage(False, False)
        assert host.Reader(cold, False).sample() == 0
        hard = host.Storage(True, False)
        assert host.Reader(hard, False).sample() == 0
        with pytest.raises(ValueError, match="missing or ambiguous"):
            hard.rows.fill(4)
        with pytest.raises((ValueError, AttributeError)):
            host.Reader(hard, True)
        warm = host.Storage(True, True)
        warm.rows.fill(6)
        assert host.Reader(warm, True).sample() == 7
        assert host.Reader(warm, False).sample() == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_local_field_helper_reuses_the_owner_scope(tmp_path, monkeypatch):
    model = _model(tmp_path, monkeypatch, """\
import taichi_forge as ti

def declare_state(scope):
    scope.mass = scope.field(dtype=ti.i32, shape=scope.dim("n"))
    scope.x = scope.vector_field(3, dtype=ti.i32, shape=scope.dim("n"))
    scope.M = scope.matrix_field(2, 2, dtype=ti.i32, shape=scope.dim("n"))

@ti.data_oriented
class Body:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        declare_state(scope)

    @ti.kernel
    def run(self) -> ti.i32:
        total = 0
        for i in self.mass:
            self.mass[i] = 2
            self.x[i] = ti.Vector([1, 2, 3])
            self.M[i] = ti.Matrix([[4, 5], [6, 7]])
            total += self.mass[i] + self.x[i][2] + self.M[i][1, 1]
        return total
""")
    out = tmp_path / "sdk"
    ti.aot.export_package(model, out, artifact_format="unified-bitcode-library")
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, out) as library:
        for n in (3, 7):
            assert library.host.Body(n).run() == 12 * n


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_inherited_device_reads_use_the_defining_module(tmp_path, monkeypatch):
    from taichi_forge.aot._package import _preflight_package
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph

    base = tmp_path / "base_numerics.py"
    base.write_text("""\
import taichi_forge as ti

@ti.func
def sample(owner: ti.template()):
    return owner.values[0]

class Mixin:
    @ti.func
    def read(self):
        return sample(self)
""", encoding="utf8")
    monkeypatch.delitem(sys.modules, base.stem, raising=False)
    model = _model(tmp_path, monkeypatch, """\
import taichi_forge as ti
from base_numerics import Mixin

@ti.func
def sample(owner: ti.template()):
    return owner.other[0]

@ti.data_oriented
class Owner(Mixin):
    def __init__(self):
        s = ti.experimental.ResourceScope(self)
        s.values = s.field(ti.i32, shape=1)
        s.other = s.field(ti.i32, shape=1)

    @ti.kernel
    def run(self) -> ti.i32:
        return self.read()
""")
    declarations = _preflight_package(model, source_root=tmp_path, portable=True)
    sources, imported = declarations[0], declarations[4]
    for order in (sources, list(reversed(sources))):
        graph = OwnerGraph(order, imported, None, field_trees=[])
        methods = graph._device_methods["internal_numerics.Owner"]
        assert methods["read"] == {("values",)}
        assert methods["run"] == {("values",)}


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_application_module_tracks_only_the_selected_dsl_function(monkeypatch):
    from types import ModuleType

    helpers = ModuleType("helpers")
    helpers.scale = replacement
    missing = []
    helpers.__getattr__ = lambda name: missing.append(name)

    @ti.func
    def double(x):
        return 2 * x

    @ti.kernel
    def scaled(x: ti.i32) -> ti.i32:
        return helpers.scale(x)

    env = ti.aot.Component()
    first = env.compile(scaled, 7)
    assert first.run(env, None, 7) == 7
    assert any(name == "helpers.scale" for _, name in first.functions)
    helpers.unrelated = 11
    assert env.compile(scaled, 4) is first
    monkeypatch.setattr(helpers, "scale", double)
    second = env.compile(scaled, 4)
    assert second is not first
    assert second.run(env, None, 4) == 8
    del helpers.scale
    with pytest.raises(ti.TaichiCompilationError, match="undeclared global/closure"):
        env.compile(scaled, 4)
    assert 'scale' not in missing
