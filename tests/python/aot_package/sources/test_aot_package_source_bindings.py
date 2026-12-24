"""Definition provenance from ordinary Host calls, construction, and optional imports."""
import importlib
import sys

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package
from tests import test_utils


def _model(tmp_path, monkeypatch, source):
    name = "package_source_bindings"
    (tmp_path / (name + ".py")).write_text(source, encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


_TAGGED = """
import taichi_forge as ti

@ti.data_oriented
class Left:
    def __init__(self):
        s = ti.experimental.ResourceScope(self)
        s.left = s.field(ti.i32, shape=())

@ti.data_oriented
class Right:
    def __init__(self):
        s = ti.experimental.ResourceScope(self)
        s.right = s.field(ti.i32, shape=())

@ti.kernel
def add(owner: ti.template(), left: ti.template(), x: ti.i32, y: ti.i32) -> ti.i32:
    if ti.static(left):
        owner.left[None] = x + y
        return owner.left[None]
    else:
        owner.right[None] = x - y
        return owner.right[None]

def update(data: 'Left | Right', pair):
    return add(data, isinstance(data, Left), *pair)
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_module_owner_keeps_correlated_tag_and_late_scalar_arguments(tmp_path, monkeypatch):
    module = _model(tmp_path, monkeypatch, _TAGGED)
    sdk = tmp_path / "sdk"
    manifest = ti.aot.export_package(module, sdk, artifact_format="unified-bitcode-library")
    assert len(manifest["base"]["entries"]) == 2
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        a, b = code.host.Left(), code.host.Right()
        assert code.host.update(a, (7, 3)) == 10
        assert code.host.update(b, (7, 3)) == 4
        assert code.host.update(a, (2, 3)) == 5
        with pytest.raises((ValueError, TypeError)):
            code.host.update(a, (1,))


@pytest.mark.parametrize("call", ["add(data, *pair)", "add(data, **pair)", "add(*pair)"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unproven_template_spread_is_rejected(tmp_path, monkeypatch, call):
    source = _TAGGED.replace("add(data, isinstance(data, Left), *pair)", call)
    module = _model(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="explicit argument sources"):
        ti.aot.check_package(module)


_PAIR = """
import taichi_forge as ti

@ti.data_oriented
class State:
    def __init__(self):
        s = ti.experimental.ResourceScope(self)
        s.a = s.field(ti.i32, shape=1)
        s.b = s.field(ti.i32, shape=1)

    @ti.kernel
    def write(self, dst: ti.template(), x: ti.i32):
        dst[0] = x

    def record(self, pair, x):
        self.write(pair[1], x)

    def run(self, x):
        record = self.record
        record((self.a, self.b), x)
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_field_tuple_preserves_the_selected_allocation_through_a_bound_method(tmp_path, monkeypatch):
    module = _model(tmp_path, monkeypatch, _PAIR)
    sdk = tmp_path / "sdk"
    ti.aot.export_package(module, sdk)
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        state = code.host.State()
        state.run(21)
        assert state.b.to_numpy().tolist() == [21]


@pytest.mark.parametrize("selector", ["pair[x]", "pair[9]"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_field_tuple_unknown_index_is_not_a_binding(tmp_path, monkeypatch, selector):
    module = _model(tmp_path, monkeypatch, _PAIR.replace("pair[1]", selector))
    with pytest.raises(ti.aot.PackageExportError):
        ti.aot.check_package(module)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_replacing_a_nested_allocator_drops_only_the_displaced_hook(tmp_path, monkeypatch):
    module = _model(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.data_oriented
class Base:
    def __init__(self):
        self.allocate()

    def allocate(self):
        self.inner()

    def inner(self):
        s = ti.experimental.ResourceScope(self)
        s.parent = s.field(ti.i32, shape=1)

        s.count = s.field(ti.i32, shape=1)

    @ti.kernel
    def put(self, x: ti.i32):
        self.count[0] = x

class Child(Base):
    def __init__(self):
        super().__init__()

    def allocate(self):
        s = ti.experimental.ResourceScope(self)
        s.child = s.field(ti.f32, shape=1)
        s.count = s.field(ti.i32, shape=1)
""")
    sdk = tmp_path / "sdk"
    ti.aot.export_package(module, sdk)
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        base, child = code.host.Base(), code.host.Child()
        assert hasattr(base, "parent") and not hasattr(base, "child")
        assert hasattr(child, "child") and not hasattr(child, "parent")
        for owner in (base, child):
            owner.put(7)
            assert owner.count.to_numpy().tolist() == [7]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_local_frontend_alias_and_type_only_imports(tmp_path, monkeypatch):
    module = _model(tmp_path, monkeypatch, """
import taichi_forge as ti
from typing import TYPE_CHECKING

@ti.kernel
def identity(x: ti.i32) -> ti.i32:
    return x

if TYPE_CHECKING:
    from taichi_forge.ui.layout import WindowLayout

try:
    from taichi_forge.lang._ndarray import Ndarray
    from taichi_forge.lang._storage_view import describe_storage
except ImportError:
    frontend = False
else:
    frontend = True

def allocate(n):
    import taichi_forge as tf
    return tf.ndarray(tf.math.vec3, shape=(n,))

def window():
    import taichi_forge as tf
    return tf.ui.Window('not opened')
""")
    sdk = tmp_path / "sdk"
    assert module.frontend
    ti.aot.export_package(module, sdk)
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        assert not code.host.frontend
        assert isinstance(code.host.allocate(2), code.host.Ndarray)
        assert code.host.allocate(5).to_numpy().shape == (5, 3)
        with pytest.raises(RuntimeError, match="producer-only"):
            code.host.window()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unguarded_frontend_import_is_still_rejected(tmp_path, monkeypatch):
    module = _model(tmp_path, monkeypatch, """
import taichi_forge as ti
from taichi_forge.lang._storage_view import describe_storage

@ti.kernel
def identity(x: ti.i32) -> ti.i32:
    return x
""")
    with pytest.raises(ti.aot.PackageExportError, match="frontend submodule imports"):
        ti.aot.export_package(module, tmp_path / "sdk")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_free_kernel_helper_reads_a_borrowed_child_without_an_owner_method(tmp_path, monkeypatch):
    module = _model(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.data_oriented
class Input:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.x = scope.field(ti.i32, shape=())

@ti.data_oriented
class Consumer:
    def __init__(self, source: Input):
        scope = ti.experimental.ResourceScope(self)
        scope.source = source

@ti.func
def bump(engine: ti.template(), n):
    engine.source.x[None] += n

@ti.kernel
def submit(engine: ti.template(), n: ti.i32):
    bump(engine, n)

def update(engine: Consumer, n):
    submit(engine, n)
""")
    sdk = tmp_path / "sdk"
    ti.aot.export_package(module, sdk, artifact_format="unified-bitcode-library")
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        a, b = code.host.Input(), code.host.Input()
        first, second = code.host.Consumer(a), code.host.Consumer(b)
        code.host.update(first, 4)
        code.host.update(second, 5)
        code.host.update(first, 3)
        assert (int(a.x.to_numpy()), int(b.x.to_numpy())) == (7, 5)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_selector_as_tensor_axis_reports_the_field_only_at_package_export(tmp_path, monkeypatch):
    module = _model(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.data_oriented
class Grid:
    def __init__(self, columns):
        self.columns = columns
        scope = ti.experimental.ResourceScope(self)
        scope.static("columns", choices=(3, 6))
        scope.jacobian = scope.matrix_field(3, self.columns, dtype=ti.f32, shape=1)

    @ti.kernel
    def write(self):
        self.jacobian[0][0, self.columns - 1] = 7.
""")
    for width in (3, 6):
        owner = module.Grid(width)
        owner.write()
        assert owner.jacobian.to_numpy()[0, 0, width - 1] == 7
    with pytest.raises(ti.aot.PackageExportError, match=r"Grid.jacobian: Field type depends on static selector self.columns"):
        ti.aot.export_package(module, tmp_path / "sdk", artifact_format="unified-bitcode-library")
