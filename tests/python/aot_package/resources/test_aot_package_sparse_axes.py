"""Sparse axis identity across JIT, unified storage and Vulkan device packages."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import AotError, Runtime, load_package

from tests import test_utils
from tests.python.aot_package.support.fixtures import _source_package


_LAYOUT = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        scope = ti.experimental.ResourceScope(self)
        scope.dim("rows")
        scope.dim("cols")
        self.blocks = ti.root.pointer(ti.k, self.cols)
        self.cells = self.blocks.bitmasked(ti.i, self.rows)
        scope.values = scope.field(ti.i32, shape=(self.rows, self.cols), placement=self.cells)

    @ti.real_func
    def put(self, i: ti.i32, j: ti.i32, value: ti.i32):
        self.values[i, j] += value

    @ti.kernel
    def write(self, i: ti.i32, j: ti.i32, value: ti.i32):
        self.put(i, j, value)

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i, j in self.values:
            s += self.values[i, j] * (i * 101 + j + 1)
        return s

    def clear(self):
        self.blocks.deactivate_all()
"""


def _check(model, rows, cols):
    expected = np.zeros((rows, cols), np.int32)
    assert tuple(model.values.shape) == expected.shape
    for i, j, value in ((0, 1, 5), (2, 0, 7), (1, 4, 11), (rows - 1, cols - 1, 9)):
        model.write(i, j, value)
        expected[i, j] += value
    i, j = np.indices(expected.shape)
    assert model.total() == (expected * (i * 101 + j + 1)).sum()
    np.testing.assert_array_equal(model.values.to_numpy(), expected)
    model.clear()
    assert model.total() == 0
    model.write(1, 4, 11)
    assert model.total() == 1166


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, vulkan_sparse_experimental=True)
def test_reversed_sparse_axes(tmp_path, monkeypatch):
    definitions = _source_package(tmp_path, monkeypatch, _LAYOUT)
    arch = {ti.cpu: "x64", ti.cuda: "cuda", ti.vulkan: "vulkan"}[ti.cfg.arch]
    sdk = tmp_path / "reversed"
    artifact = "vulkan-spirv" if arch == "vulkan" else "unified-bc-library"
    manifest = ti.aot.export_package(definitions, sdk, arch=ti.cfg.arch, artifact_format=artifact)
    root = manifest.get("base", manifest)
    group = root["native_storage_groups"]["definition_fixture.model.Model:blocks"]
    assert set(group["dimensions"]) == {"n0_axis2", "n1_axis0"}
    assert len(group["slots"]) == 1
    _check(definitions.Model(3, 5), 3, 5)
    ti.reset()
    with Runtime(arch) as runtime, load_package(runtime, sdk) as code:
        left = code.host.Model(3, 5)
        _check(left, 3, 5)
        _check(code.host.Model(37, 131), 37, 131)
        assert left.total() == 1166
        if arch == "vulkan":
            read = group["slots"][0]["members"]["values"]["read"]
            for bad in ([5, 3], [5, None, None, 3, None, None]):
                with pytest.raises(AotError, match="rank|axis"):
                    code._module._bind_native_storage([{"accessor": read, "shape": bad}])


@pytest.mark.parametrize("layout", ["split", "mixed", "dense", "hash", "list"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_vulkan_sparse_axis_subsets(tmp_path, monkeypatch, layout):
    source = _LAYOUT
    factor = 1
    if layout == "split":
        factor = 2
        source = source.replace("ti.k, self.cols", "ti.ik, (self.rows, self.cols)").replace(
            "bitmasked(ti.i, self.rows)", "bitmasked(ti.k, 2)"
        ).replace("shape=(self.rows, self.cols)", "shape=(self.rows, self.cols * 2)")
    elif layout == "mixed":
        factor = 2
        source = source.replace("ti.k, self.cols", "ti.k, 2").replace(
            "bitmasked(ti.i, self.rows)", "bitmasked(ti.ik, (self.rows, self.cols))"
        ).replace("shape=(self.rows, self.cols)", "shape=(self.rows, 2 * self.cols)")
    else:
        source = source.replace('scope.dim("rows")', 'scope.static("rows", choices=(3,))')
        if layout == "hash":
            source = source.replace('scope.dim("cols")', 'scope.static("cols", choices=(5,))')
            source = source.replace("pointer(ti.k, self.cols)", "hash(ti.k, self.cols, capacity=4)")
        source = source.replace("bitmasked(ti.i, self.rows)",
                                "dynamic(ti.i, self.rows, chunk_size=2)" if layout == "list" else "dense(ti.i, self.rows)")
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "layout"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    _check(definitions.Model(3, 5), 3, 5 * factor)
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        _check(code.host.Model(3, 5), 3, 5 * factor)
        if layout in ("split", "mixed"):
            _check(code.host.Model(7, 11), 7, 11 * factor)
