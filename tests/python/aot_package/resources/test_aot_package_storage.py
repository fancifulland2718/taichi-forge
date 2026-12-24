"""The loaded Host can inspect native Dense roots without a numerical frontend."""
import importlib.util
import sys

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_loaded_dense_storage_tracks_only_live_package_roots(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "dense_inventory.py").write_text("""
import taichi_forge as ti

def snapshot():
    return ti.dense_storage_snapshot()

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim("n"))
        scope.other = scope.field(ti.i32, shape=scope.dim("n"))

    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.values[i] = self.other[i] + 1
""", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("dense_inventory", src / "dense_inventory.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    sdk = tmp_path / "sdk"
    ti.aot.export_package(module, sdk, source_root=src, arch=ti.cpu)
    ti.reset()
    with Runtime("cpu") as runtime, load_package(runtime, sdk) as a, load_package(runtime, sdk) as b:
        assert not a.host.snapshot().groups
        model = a.host.Model(7)
        first = a.host.snapshot()
        assert first.groups == a.dense_storage_snapshot().groups
        group = model.values._group_owner
        assert model.other._group_owner is group
        assert first.groups == ((id(group), len(group.layout["nodes"]), group.nbytes),)
        assert not b.host.snapshot().groups
        b.host.Model(7)
        sibling = b.host.snapshot()
        assert first.runtime_identity == sibling.runtime_identity
        assert first.package_identity != sibling.package_identity
        assert first.groups != sibling.groups
        scope = a.storage_scope()
        scope.check_empty(first)
        with pytest.raises(ValueError, match="another package"):
            scope.check_empty(sibling)
        with pytest.raises(ValueError, match="another package"):
            b.dense_storage_snapshot(exclude_scopes=(scope,))
        with scope.capture():
            view = a.host.Model(7)
        with pytest.raises(ValueError, match="before capturing"):
            scope.check_empty(first)
        assert len(a.host.snapshot().groups) == 2
        filtered = a.dense_storage_snapshot(exclude_scopes=(scope,))
        assert filtered.groups == first.groups
        assert view.values._group_owner is not group
        scope.close()
        filtered.check_active()
        assert a.host.snapshot().groups == first.groups
        assert a.dense_storage_snapshot(exclude_scopes=(scope,)).groups == first.groups
        with pytest.raises(ValueError, match="closed"):
            scope.check_empty(first)
        b.close()
        with pytest.raises(RuntimeError, match="closed"):
            sibling.check_active()
        first.check_active()
        group.close()
        with pytest.raises(RuntimeError, match="closed"):
            first.check_active()
        assert not a.host.snapshot().groups
