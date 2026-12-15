"""Typed owner contexts reuse only their actual native storage witnesses."""

import importlib

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package

from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_sparse_inputs_share_code_and_keep_guarded_instance_storage(tmp_path, monkeypatch):
    path = tmp_path / "typed_sparse_input.py"
    path.write_text('''
import taichi_forge as ti

@ti.data_oriented
class Source:
    def __init__(self, value):
        self.value = value
        scope = ti.experimental.ResourceScope(self)
        scope.value("value", ti.i32)

class Other(Source):
    pass

@ti.data_oriented
class Grid:
    def __init__(self, source: Source | Other, blocks, diagnostic):
        scope = ti.experimental.ResourceScope(self)
        scope.source = source
        self.blocks = blocks
        scope.dim("blocks")
        self.diagnostic = diagnostic
        scope.static("diagnostic", choices=(False, True))
        self.tiles = ti.root.pointer(ti.i, self.blocks)
        self.cells = self.tiles.bitmasked(ti.i, 4)
        scope.grid = scope.field(ti.i32, shape=self.blocks * 4, placement=self.cells)
        if self.diagnostic:
            scope.extra = scope.field(ti.i32, shape=self.blocks * 4, placement=self.cells)

    @ti.kernel
    def store(self, i: ti.i32):
        self.grid[i] += self.source.value
        if ti.static(self.diagnostic):
            self.extra[i] = i

    @ti.kernel
    def total(self) -> ti.i32:
        value = 0
        for i in self.grid:
            value += self.grid[i]
        return value

    @ti.kernel
    def extra_at(self, i: ti.i32) -> ti.i32:
        return self.extra[i]
''')
    monkeypatch.syspath_prepend(str(tmp_path))
    sdk = tmp_path / "sdk"
    module = importlib.import_module(path.stem)
    manifest = ti.aot.export_package(module, sdk, artifact_format="unified-bitcode-library")
    ti.reset()
    base = manifest["base"]
    variants = base["input_families"]["typed_sparse_input.Grid"]
    groups = base["native_storage_groups"]
    assert len(variants) == len(groups) == 2
    assert set(groups) == {variant["owner"] + ":tiles" for variant in variants}
    left, right = groups.values()
    assert left["slots"] == right["slots"]
    assert len(left["slots"]) == 2
    for slot in left["slots"]:
        assert ("extra" in slot["members"]) is slot["conditions"]["diagnostic"]

    with Runtime("cpu") as rt, load_package(rt, sdk) as pkg:
        a = pkg.host.Grid(pkg.host.Source(3), 2, False)
        b = pkg.host.Grid(pkg.host.Other(9), 3, True)
        c = pkg.host.Grid(pkg.host.Other(4), 4, False)
        for model, index in ((a, 7), (b, 11), (c, 15)):
            model.store(index)
        assert (a.total(), b.total(), c.total()) == (3, 9, 4)
        assert b.extra_at(11) == 11
        with pytest.raises(ValueError):
            a.extra_at(7)
        a.tiles.deactivate_all()
        assert (a.total(), b.total(), c.total()) == (0, 9, 4)
