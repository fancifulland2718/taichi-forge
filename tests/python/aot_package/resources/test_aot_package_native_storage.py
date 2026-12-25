"""Compile symbolic sparse placement and exercise the original public Field semantics."""

from contextlib import closing
import importlib
import json
import sys

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import AotError, Runtime, load_package

from tests import test_utils
from tests.python.aot_package.support.fixtures import _source_package


_GRID = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, rows, cols, width, diagnostics):
        self.rows, self.cols, self.width = rows, cols, width
        self.diagnostics = diagnostics
        scope = ti.experimental.ResourceScope(self)
        scope.dim("rows")
        scope.dim("cols")
        scope.dim("width")
        scope.static("diagnostics", choices=(False, True))
        self.pointer = ti.root.pointer(ti.ij, (self.rows, self.cols))
        self.cells = self.pointer.bitmasked(ti.ij, self.width)
        shape = (self.rows * self.width, self.cols * self.width)
        scope.grid = scope.struct_field(dict(mass=ti.f32, vel=ti.types.vector(2, ti.f32)),
                                        shape=shape, placement=self.cells)
        if self.diagnostics:
            scope.extra = scope.field(ti.f32, shape=shape, placement=self.cells)
        scope.last_value = scope.field(ti.f32, shape=(), initialization="zero")

    @ti.kernel
    def write(self, i: ti.i32, j: ti.i32, value: ti.f32):
        self.grid[i, j].mass += value
        self.grid[i, j].vel = ti.Vector([value, -value])
        self.last_value[None] = value

    @ti.kernel
    def report(self, i: ti.i32, j: ti.i32, value: ti.f32):
        if ti.static(self.diagnostics):
            self.extra[i, j] = value

    @ti.kernel
    def read_extra(self, i: ti.i32, j: ti.i32) -> ti.f32:
        return self.extra[i, j]

    @ti.kernel
    def sum_active(self) -> ti.f32:
        total = 0.0
        for i, j in self.grid.mass:
            total += self.grid[i, j].mass
            if ti.static(self.diagnostics):
                total += self.extra[i, j]
        return total

    def clear(self):
        self.pointer.deactivate_all()

    def append_clear(self, builder):
        self.pointer.deactivate_all(builder=builder)
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_pointer_bitmasked_groups_preserve_optional_placement_and_field_io(tmp_path, monkeypatch):
    definitions = _source_package(tmp_path, monkeypatch, _GRID)
    sdk = tmp_path / "native"
    manifest = ti.aot.export_package(definitions, sdk, arch=ti.cpu, artifact_format="unified-bc-library")
    model = "definition_fixture.model.Model"
    group = manifest["base"]["native_storage_groups"][model + ":pointer"]
    assert [node["op"] for node in group["nodes"]] == ["pointer", "bitmasked"]
    assert group["dimensions"]["n0_axis0"]["expression"] == ["dim", "rows"]
    assert group["dimensions"]["n0_axis1"]["expression"] == ["dim", "cols"]
    assert len(group["slots"]) == 2
    for slot in group["slots"]:
        assert ("extra" in slot["members"]) is slot["conditions"]["diagnostics"]
        assert [len(slot["members"][name]["places"]) for name in ("grid.mass", "grid.vel")] == [1, 2]
    reference = []
    shapes = ((3, 5, 2, False), (5, 7, 4, True))
    for rows, cols, width, enabled in shapes:
        instance = definitions.Model(rows, cols, width, enabled)
        i, j = rows * width - 1, cols * width - 1
        instance.write(i=i, j=j, value=8.)
        instance.report(i, j, 2.)
        reference.append((instance.grid.mass.to_numpy(), instance.grid.vel.to_numpy(), instance.sum_active()))
    ti.reset()

    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        models = [code.host.Model(*shape) for shape in shapes]
        for obj, shape, expected in zip(models, shapes, reference):
            rows, cols, width, enabled = shape
            i, j = rows * width - 1, cols * width - 1
            obj.write(i=i, j=j, value=8.)
            obj.report(i, j, 2.)
            assert obj.last_value[None] == 8.
            if enabled:
                assert obj.read_extra(i, j) == 2.
            else:
                with pytest.raises(ValueError):
                    obj.read_extra(i, j)
            np.testing.assert_array_equal(obj.grid.mass.to_numpy(), expected[0])
            np.testing.assert_array_equal(obj.grid.vel.to_numpy(), expected[1])
            assert obj.sum_active() == expected[2] == (10 if enabled else 8)
            source = np.full((rows * width, cols * width), 27., np.float32)
            obj.grid.mass.from_numpy(source)
            expected_mass = np.zeros_like(source)
            expected_mass[i, j] = 27.
            np.testing.assert_array_equal(obj.grid.mass.to_numpy(), expected_mass)
        builder = code.graph_builder()
        models[0].append_clear(builder)
        with closing(builder.compile()) as graph:
            graph.run({})
        assert models[0].sum_active() == 0.
        assert models[1].sum_active() == 29.
        models[1].clear()
        assert models[1].sum_active() == 0.


_SPARSE_HELPER = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        scope = ti.experimental.ResourceScope(self)
        scope.static("diagnostics", choices=(False, True))
        self.pointer = ti.root.pointer(ti.ij, (3, 5))
        self.cells = self.pointer.bitmasked(ti.ij, 2)
        scope.grid = scope.struct_field(dict(mass=ti.f32, vel=ti.types.vector(2, ti.f32)),
                                        shape=(6, 10), placement=self.cells)
        if self.diagnostics:
            scope.extra = scope.field(ti.f32, shape=(6, 10), placement=self.cells)

    @ti.real_func
    def store(self, i: ti.i32, j: ti.i32, value: ti.f32):
        self.grid[i, j].mass += value
        self.grid[i, j].vel = ti.Vector([value, -value])
        if ti.static(self.diagnostics):
            self.extra[i, j] = 2.0

    @ti.kernel
    def write(self, i: ti.i32, j: ti.i32, value: ti.f32):
        self.store(i, j, value)

    @ti.kernel
    def total(self) -> ti.f32:
        result = 0.0
        for i, j in self.grid.mass:
            result += self.grid[i, j].mass
            if ti.static(self.diagnostics):
                result += self.extra[i, j]
        return result

    def clear(self):
        self.pointer.deactivate_all()

    def append_clear(self, builder):
        self.pointer.deactivate_all(builder=builder)
"""


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_fixed_sparse_instances(tmp_path, monkeypatch):
    definitions = _source_package(tmp_path, monkeypatch, _SPARSE_HELPER)
    sdk = tmp_path / "fixed"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    group = manifest["native_storage_groups"]["definition_fixture.model.Model:pointer"]
    assert not group["dimensions"]
    assert len(group["slots"]) == 2
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        with code._module.snode_instance() as state:
            assert {entry["code_tree"] for entry in state.info} == {0, 1}
            assert len({entry["state_tree"] for entry in state.info}) == 2
        first, second = [slot["members"]["grid.mass"]["read"] for slot in group["slots"]]
        with pytest.raises(AotError, match="Unknown SNode instance entry"):
            code._module._bind_native_storage(["missing_accessor"])
        with pytest.raises(AotError, match="distinct tree"):
            code._module._bind_native_storage([first, first])
        with closing(code._module._bind_native_storage([first])) as view:
            with pytest.raises(AotError, match="unbound SNode tree"):
                view.kernel(second)
        left, right, extra = [code.host.Model(flag) for flag in (False, False, True)]
        for model, value in ((left, 4), (right, 7), (extra, 11)):
            model.write(5, 9, float(value))
            np.testing.assert_array_equal(model.grid.vel.to_numpy()[5, 9], [value, -value])
        assert (left.total(), right.total(), extra.total()) == (4, 7, 13)
        right.grid.mass.from_numpy(np.full((6, 10), 19.0, np.float32))
        assert right.total() == 19
        builder = code.graph_builder()
        left.append_clear(builder)
        with closing(builder.compile()) as graph:
            graph.run({})
        assert (left.total(), right.total(), extra.total()) == (0, 19, 13)
        extra.clear()
        left.write(1, 1, 3.0)
        assert (left.total(), right.total(), extra.total()) == (3, 19, 0)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_rejects_mismatched_sparse_axes(tmp_path, monkeypatch):
    source = _SPARSE_HELPER.replace("shape=(6, 10)", "shape=(5, 12)")
    definitions = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Sparse Field shape"):
        ti.aot.export_package(definitions, tmp_path / "invalid", artifact_format="vulkan-spirv")
    assert not (tmp_path / "invalid").exists()


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_finite_sparse_extents(tmp_path, monkeypatch):
    source = _SPARSE_HELPER.replace("self, diagnostics", "self, rows, diagnostics").replace(
        "self.pointer = ti.root.pointer(ti.ij, (3, 5))",
        'self.rows = rows\n        scope.static("rows", choices=(3, 257))\n'
        '        self.pointer = ti.root.pointer(ti.ij, (self.rows, 5))',
    ).replace("shape=(6, 10)", "shape=(self.rows * 2, 10)")
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "finite"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    group = manifest["native_storage_groups"]["definition_fixture.model.Model:pointer"]
    assert not group["dimensions"]
    assert {(item["conditions"]["rows"], item["conditions"]["diagnostics"]) for item in group["slots"]} == {
        (3, False), (3, True), (257, False), (257, True),
    }
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        a = code.host.Model(3, False)
        b = code.host.Model(int("257"), True)
        c = code.host.Model(3, False)
        for model, row, value in ((a, 5, 4), (b, 513, 7), (c, 5, 11)):
            model.write(row, 9, float(value))
            assert model.grid.mass.shape == (row + 1, 10)
            assert model.grid.mass.to_numpy()[row, 9] == value
        assert (a.total(), b.total(), c.total()) == (4, 9, 11)
        b.clear()
        assert (a.total(), b.total(), c.total()) == (4, 0, 11)
        with pytest.raises(ValueError):
            code.host.Model(5, False).total()
        changed = code.host.Model(3, False)
        changed.rows = 257
        with pytest.raises(ValueError, match="Native storage layout"):
            changed.total()


def _symbolic_sparse_source():
    return _SPARSE_HELPER.replace("self, diagnostics", "self, rows, diagnostics").replace(
        "self.pointer = ti.root.pointer(ti.ij, (3, 5))",
        'self.rows = rows\n        scope.dim("rows")\n        self.pointer = ti.root.pointer(ti.ij, (self.rows, 5))',
    ).replace("shape=(6, 10)", "shape=(self.rows * 2, 10)")


@pytest.mark.parametrize("artifact", ["vulkan-spirv", "unified-bc-library"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_symbolic_sparse_placement(tmp_path, monkeypatch, artifact):
    definitions = _source_package(tmp_path, monkeypatch, _symbolic_sparse_source())
    sdk = tmp_path / "symbolic"
    manifest = ti.aot.export_package(definitions, sdk, arch=ti.vulkan, artifact_format=artifact)
    if artifact == "vulkan-spirv":
        import zipfile

        group = manifest["native_storage_groups"]["definition_fixture.model.Model:pointer"]
        assert list(group["dimensions"]) == ["n0_axis0"]
        assert len(group["slots"]) == 2  # Only optional placement changes code.
        with zipfile.ZipFile(sdk / "code.tcm") as archive:
            trees = json.loads(archive.read("metadata.json"))["snode_tree_resources"]
            assert [tree["slots_per_row"] for tree in trees] == [5, 5]
            assert not any(name.endswith(".bc") for name in archive.namelist())
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        left, right = code.host.Model(3, False), code.host.Model(5, True)
        left.write(5, 9, 4.0)
        right.write(9, 9, 7.0)
        assert (left.total(), right.total()) == (4, 9)
        if artifact == "vulkan-spirv":
            read = group["slots"][0]["members"]["grid.mass"]["read"]
            with pytest.raises(AotError, match="Missing Vulkan sparse row count"):
                code._module._bind_native_storage([read])
            for bad in (0, -1, True, 2**31, 2**30):
                with pytest.raises(AotError, match="row"):
                    code._module._bind_native_storage([{"accessor": read, "rows": bad}])
            changed = code.host.Model(3, False)
            changed.rows = 8
            with pytest.raises(ValueError, match="dimensions changed"):
                changed.grid.mass.to_numpy()

            # Exercise more than one grid stride, including the last pointer.
            large = code.host.Model(1025, True)
            single = code.host.Model(1, False)
            large.write(2049, 9, 11.0)
            large.write(0, 0, 13.0)
            single.write(1, 9, 19.0)
            assert (large.total(), single.total()) == (28, 19)
            np.testing.assert_array_equal(large.grid.vel.to_numpy()[2049, 9], [11, -11])
            mass = np.zeros((2050, 10), np.float32)
            mass[2049, 9] = 17
            large.grid.mass.from_numpy(mass)
            np.testing.assert_array_equal(large.grid.mass.to_numpy(), mass)
            assert large.total() == 21
            builder = code.graph_builder()
            large.append_clear(builder)
            with closing(builder.compile()) as graph:
                graph.run({})
            assert (large.total(), single.total(), left.total(), right.total()) == (0, 19, 4, 9)
            large.write(2049, 9, 5.0)
            assert large.total() == 7


@pytest.mark.parametrize("artifact", ["vulkan-spirv", "unified-bc-library"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_symbolic_sparse_shape(tmp_path, monkeypatch, artifact):
    source = _symbolic_sparse_source() + """
    @ti.real_func
    def extent(self) -> ti.i32:
        return self.grid.mass.shape[0] * self.grid.vel.shape[1]

    @ti.kernel
    def count(self) -> ti.i32:
        return self.extent() + self.grid.shape[0]
"""
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "shape"
    ti.aot.export_package(definitions, sdk, arch=ti.vulkan, artifact_format=artifact)
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        small, large = code.host.Model(1, True), code.host.Model(9001, False)
        expected = 9001 * 2 * (10 + 1)
        assert (large.count(), small.count(), large.count()) == (expected, 22, expected)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_rejects_symbolic_inner_axis(tmp_path, monkeypatch):
    source = _SPARSE_HELPER.replace("self, diagnostics", "self, cols, diagnostics").replace(
        "self.pointer = ti.root.pointer(ti.ij, (3, 5))",
        'self.cols = cols\n        scope.dim("cols")\n        self.pointer = ti.root.pointer(ti.ij, (3, self.cols))',
    ).replace("shape=(6, 10)", "shape=(6, self.cols * 2)")
    definitions = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="leading pointer axis"):
        ti.aot.export_package(definitions, tmp_path / "invalid", artifact_format="vulkan-spirv")
    assert not (tmp_path / "invalid").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_incremental_sparse_storage_reuses_only_matching_layouts(tmp_path, monkeypatch):
    path = tmp_path / "sparse_edits.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    changed = _GRID.replace("scope.extra = scope.field(ti.f32", "scope.extra = scope.field(ti.f64")
    # Reload the updated module even on filesystems with coarse timestamps.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for label, source in (("seed", _GRID), ("repeat", _GRID), ("edited", changed), ("clean", changed)):
        path.write_text(source, encoding="utf8")
        definitions = importlib.import_module(path.stem)
        cache = tmp_path / ("fresh" if label == "clean" else "cache")
        try:
            ti.aot.export_package(definitions, tmp_path / label, arch=ti.cpu,
                                  artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(path.stem)
        counts = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        if label == "repeat":
            assert counts["unified_root_emissions"] == 0
            assert counts["unified_capture_restores"] > 0
        elif label == "edited":
            assert counts["unified_root_emissions"] > 0
            assert counts["unified_capture_restores"] > 0
    assert (tmp_path / "seed/code.tcm").read_bytes() != (tmp_path / "edited/code.tcm").read_bytes()
    for left, right in (("seed", "repeat"), ("edited", "clean")):
        for name in ("code.tcm", "package.json"):
            assert (tmp_path / left / name).read_bytes() == (tmp_path / right / name).read_bytes()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_native_storage_requires_proven_field_extents(tmp_path, monkeypatch):
    mismatched = _GRID.replace("shape = (self.rows * self.width, self.cols * self.width)",
                               "shape = (self.rows * self.width, self.cols * self.width + 1)")
    definitions = _source_package(tmp_path, monkeypatch, mismatched)
    with pytest.raises(ti.aot.PackageExportError, match="Sparse Field shape must retain"):
        ti.aot.export_package(definitions, tmp_path / "invalid", arch=ti.cpu, artifact_format="unified-bc-library")
    assert not (tmp_path / "invalid").exists()
