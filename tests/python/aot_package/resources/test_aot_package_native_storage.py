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
            assert all(tree["runtime_axes"] == 1 and tree["pointer_shape"] == [1, 5] for tree in trees)
            assert len(trees) == 2
            assert not any(name.endswith(".bc") for name in archive.namelist())
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        left, right = code.host.Model(3, False), code.host.Model(5, True)
        left.write(5, 9, 4.0)
        right.write(9, 9, 7.0)
        assert (left.total(), right.total()) == (4, 9)
        if artifact == "vulkan-spirv":
            read = group["slots"][0]["members"]["grid.mass"]["read"]
            with pytest.raises(AotError, match="Missing Vulkan sparse grid shape"):
                code._module._bind_native_storage([read])
            for bad in (0, -1, True, 2**31, 2**30):
                with pytest.raises(AotError, match="grid"):
                    code._module._bind_native_storage([{"accessor": read, "shape": [bad, None]}])
            for bad in ([3], [None, 5], [3, 5], [3, None, None]):
                with pytest.raises(AotError, match="rank|axis"):
                    code._module._bind_native_storage([{"accessor": read, "shape": bad}])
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


_DYNAMIC_GRID = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        scope = ti.experimental.ResourceScope(self)
        scope.dim("rows")
        scope.dim("cols")
        self.blocks = ti.root.pointer(ti.ij, (self.rows, self.cols))
        self.cells = self.blocks.bitmasked(ti.ij, 2)
        scope.values = scope.field(ti.i32, shape=(self.rows * 2, self.cols * 2), placement=self.cells)

    @ti.real_func
    def add(self, i: ti.i32, j: ti.i32, value: ti.i32):
        self.values[i, j] += value

    @ti.kernel
    def write(self, i: ti.i32, j: ti.i32, value: ti.i32):
        self.add(i, j, value)

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i, j in self.values:
            s += self.values[i, j] * (i * 101 + j + 1)
        return s

    def clear(self):
        self.blocks.deactivate_all()
"""


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_dynamic_grid_coordinates(tmp_path, monkeypatch):
    definitions = _source_package(tmp_path, monkeypatch, _DYNAMIC_GRID)
    sdk = tmp_path / "grid"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    group = manifest["native_storage_groups"]["definition_fixture.model.Model:blocks"]
    assert len(group["slots"]) == 1
    assert set(group["dimensions"]) == {"n0_axis0", "n0_axis1"}
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        # Equal capacities, different strides. Check both the scalar address
        # path and the coordinates reconstructed by sparse traversal.
        instances = []
        for h, w in ((3, 7), (7, 3), (1, 1), (67, 73)):
            model = code.host.Model(h, w)
            grid = np.zeros((2 * h, 2 * w), np.int32)
            row, col = 2 * h - 1, 2 * w - 1
            for i, j, value in ((0, 0, 17), (row, col, 2), (row, 0, 3), (0, col, 5), (h, w, 7)):
                model.write(i, j, value)
                grid[i, j] += value
            i, j = np.indices(grid.shape)
            instances.append((model, grid, (grid * (i * 101 + j + 1)).sum()))
        for model, grid, checksum in reversed(instances):
            assert model.total() == checksum
            np.testing.assert_array_equal(model.values.to_numpy(), grid)
            model.values.from_numpy(grid * 2)
            assert model.total() == checksum * 2
            model.clear()
            assert model.total() == 0


def _shader_opcodes(archive, name):
    from tests.python.aot_package.support.resources import _shader_bytes

    words = np.frombuffer(_shader_bytes(archive, name), dtype="<u4")
    pos = 5
    while pos < len(words):
        width, opcode = divmod(int(words[pos]), 1 << 16)
        assert width > 0
        yield opcode
        pos += width


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_large_fixed_block_clear(tmp_path, monkeypatch):
    import zipfile

    source = _DYNAMIC_GRID.replace("bitmasked(ti.ij, 2)", "bitmasked(ti.ij, 32)").replace("* 2", "* 32")
    source += """
    @ti.kernel
    def activate_all(self):
        for i, j in ti.ndrange(64, 96):
            self.values[i, j] = 1

    @ti.kernel
    def active_count(self) -> ti.i32:
        n = 0
        for i, j in self.values:
            n += 1
        return n
"""
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "large"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()

    # A clear must not generate one OpStore per payload or mask word.
    with zipfile.ZipFile(sdk / "code.tcm") as archive:
        clears = [
            list(_shader_opcodes(archive, name))
            for name in archive.namelist()
            if name.startswith("snode_deactivate_") and name.endswith((".spv", ".spv.b4"))
        ]
        assert max(ops.count(62) for ops in clears) < 32  # OpStore
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        model = code.host.Model(2, 3)
        data = np.ones((64, 96), np.int32)
        model.activate_all()
        assert model.active_count() == data.size
        np.testing.assert_array_equal(model.values.to_numpy(), data)
        model.clear()
        assert model.total() == 0
        # Reactivating each pointer must expose neither old data nor old mask bits.
        for i in (31, 63):
            for j in (31, 63, 95):
                model.write(i, j, 7)
        data.fill(0)
        data[31::32, 31::32] = 7
        assert model.active_count() == 6
        np.testing.assert_array_equal(model.values.to_numpy(), data)
        i, j = np.indices(data.shape)
        assert model.total() == (data * (i * 101 + j + 1)).sum()


@pytest.mark.parametrize("with_block", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_mixed_grid_strides(tmp_path, monkeypatch, with_block):
    # The pointer and its optional child vary on complementary axes.
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, y, w):
        self.y, self.w = y, w
        scope = ti.experimental.ResourceScope(self)
        scope.dim("y")
        scope.dim("w")
        self.blocks = ti.root.pointer(ti.ijkl, (3, self.y, 2, self.w))
        scope.values = scope.field(ti.i32, shape=(3, self.y, 2, self.w), placement=self.blocks)

    @ti.real_func
    def put(self, i: ti.i32, j: ti.i32, k: ti.i32, l: ti.i32, x: ti.i32):
        self.values[i, j, k, l] = x

    @ti.kernel
    def write(self, j: ti.i32, l: ti.i32):
        self.put(2, j, 1, l, 11)
        self.put(1, 0, 0, 0, 7)

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i, j, k, l in self.values:
            s += self.values[i, j, k, l] * (1000 * i + 100 * j + 10 * k + l)
        return s
"""
    if with_block:
        source = source.replace(
            "        scope.values = scope.field(ti.i32, shape=(3, self.y, 2, self.w), placement=self.blocks)",
            "        self.cells = self.blocks.bitmasked(ti.ijkl, (self.w, 1, self.y, 1))\n"
            "        scope.values = scope.field(ti.i32, shape=(3 * self.w, self.y * 1, 2 * self.y, self.w * 1), "
            "placement=self.cells)",
        ).replace("self.put(2, j, 1, l,", "self.put(3 * (l + 1) - 1, j, 2 * (j + 1) - 1, l,")
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "mixed"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()

    # One root in this traversal. Both dynamic axes and every access
    # through that root share a single length query in the function.
    import zipfile

    queries = []
    with zipfile.ZipFile(sdk / "code.tcm") as archive:
        for name in archive.namelist():
            if not name.startswith("total_") or not name.endswith((".spv", ".spv.b4")):
                continue
            for opcode in _shader_opcodes(archive, name):
                if opcode == 54:  # OpFunction
                    queries.append(0)
                elif opcode == 68:  # OpArrayLength
                    queries[-1] += 1
    assert max(queries) == 1

    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        for y, w in ((3, 7), (7, 3), (1, 1)):
            model = code.host.Model(y, w)
            model.write(y - 1, w - 1)
            x, z = (3 * w, 2 * y) if with_block else (3, 2)
            assert model.total() == 7000 + 11 * (1000 * (x - 1) + 100 * (y - 1) + 10 * (z - 1) + w - 1)
            expected = np.zeros((x, y, z, w), np.int32)
            expected[-1, -1, -1, -1], expected[1, 0, 0, 0] = 11, 7
            np.testing.assert_array_equal(model.values.to_numpy(), expected)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_distinct_grid_extents(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        scope = ti.experimental.ResourceScope(self)
        scope.dim("rows")
        scope.dim("cols")
        self.left = ti.root.pointer(ti.ijk, (self.rows, self.cols, 2))
        self.right = ti.root.pointer(ti.ijk, (self.cols, self.rows, 2))
        scope.a = scope.field(ti.i32, shape=(self.rows, self.cols, 2), placement=self.left)
        scope.b = scope.field(ti.i32, shape=(self.cols, self.rows, 2), placement=self.right)

    @ti.real_func
    def store(self, i: ti.i32, j: ti.i32, value: ti.i32):
        if value > 0:
            self.a[i, j, 1] = value
        self.b[j, i, 0] = value + 1
        self.a[i, j, 0] = value + 2

    @ti.kernel
    def write(self, i: ti.i32, j: ti.i32, value: ti.i32):
        self.store(i, j, value)
"""
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "distinct"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        model = code.host.Model(3, 7)
        model.write(1, 1, 13)
        model.write(1, 2, -5)
        a, b = np.zeros((3, 7, 2), np.int32), np.zeros((7, 3, 2), np.int32)
        a[1, 1], a[1, 2, 0] = [15, 13], -3
        b[1, 1, 0], b[2, 1, 0] = 14, -4
        np.testing.assert_array_equal(model.a.to_numpy(), a)
        np.testing.assert_array_equal(model.b.to_numpy(), b)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_symbolic_columns(tmp_path, monkeypatch):
    source = _SPARSE_HELPER.replace("self, diagnostics", "self, cols, diagnostics").replace(
        "self.pointer = ti.root.pointer(ti.ij, (3, 5))",
        'self.cols = cols\n        scope.dim("cols")\n        self.pointer = ti.root.pointer(ti.ij, (3, self.cols))',
    ).replace("shape=(6, 10)", "shape=(6, self.cols * 2)")
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "columns"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        left, right = code.host.Model(1, False), code.host.Model(257, True)
        left.write(5, 1, 11.0)
        right.write(5, 513, 13.0)
        right.write(3, 1, 7.0)
        assert (left.total(), right.total()) == (11, 24)
        np.testing.assert_array_equal(right.grid.vel.to_numpy()[5, 513], [13, -13])
        builder = code.graph_builder()
        right.append_clear(builder)
        with closing(builder.compile()) as graph:
            graph.run({})
        assert (left.total(), right.total()) == (11, 0)
        right.write(0, 0, 3.0)
        assert right.total() == 5


_DYNAMIC_BLOCK = _DYNAMIC_GRID.replace("self, rows, cols", "self, rows, cols, h, w").replace(
    "        self.blocks =",
    '        self.h, self.w = h, w\n        scope.dim("h")\n        scope.dim("w")\n        self.blocks =',
).replace("bitmasked(ti.ij, 2)", "bitmasked(ti.ij, (self.h, self.w))").replace(
    "self.rows * 2, self.cols * 2", "self.rows * self.h, self.cols * self.w"
)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_dynamic_block(tmp_path, monkeypatch):
    definitions = _source_package(tmp_path, monkeypatch, _DYNAMIC_BLOCK)
    sdk = tmp_path / "blocks"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    group = manifest["native_storage_groups"]["definition_fixture.model.Model:blocks"]
    assert len(group["slots"]) == 1
    assert set(group["dimensions"]) == {"n0_axis0", "n0_axis1", "n1_axis0", "n1_axis1"}
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        # Check the native reader separately from the outer package digest.
        import zipfile

        with zipfile.ZipFile(sdk / "code.tcm") as archive:
            for key, value in (("axes", 4), ("shape", [1, 2]), ("block_element_bytes", 8)):
                metadata = json.loads(archive.read("metadata.json"))
                (tree,) = metadata["snode_tree_resources"]
                target = tree if key == "block_element_bytes" else tree["blocks"][0]
                target[key] = value
                invalid = tmp_path / f"bad_{key}.tcm"
                with zipfile.ZipFile(invalid, "w") as writer:
                    for name in archive.namelist():
                        writer.writestr(name, json.dumps(metadata) if name == "metadata.json" else archive.read(name))
                with pytest.raises(AotError, match="block axis mask|sparse block layout"):
                    runtime.load_module(invalid)

        read = group["slots"][0]["members"]["values"]["read"]
        for bad in ([2, 3], [2, 3, None, 1], [2, 3, 0, 3], [1, 1, 65536, 65536], [1024, 1024, 32, 32]):
            with pytest.raises(AotError, match="rank|axis|addressing"):
                code._module._bind_native_storage([{"accessor": read, "shape": bad}])

        # Include the bit positions on both sides of 32 and 64, and two
        # different coordinate decompositions with the same storage size.
        models = []
        for r, c, h, w in ((2, 3, 1, 1), (3, 7, 4, 8), (3, 7, 3, 11), (3, 7, 11, 3),
                           (2, 5, 1, 65), (67, 73, 2, 3)):
            model = code.host.Model(r, c, h, w)
            data = np.zeros((r * h, c * w), np.int32)
            for bit in (0, 1, 31, 32, 63, 64, h * w - 1):
                if bit < h * w:
                    i, j = divmod(bit, w)
                    model.write(i, j, 1 + bit)
                    data[i, j] += 1 + bit
            model.write(r * h - 1, c * w - 1, 13)
            data[-1, -1] = 13
            i, j = np.indices(data.shape)
            models.append((model, data, (data * (i * 101 + j + 1)).sum()))
        for model, data, checksum in reversed(models):
            assert model.total() == checksum
            np.testing.assert_array_equal(model.values.to_numpy(), data)
            model.values.from_numpy(data * 2)
            assert model.total() == checksum * 2
            model.clear()
            assert model.total() == 0
            i, j = (size - 1 for size in data.shape)
            model.write(i, j, 7)
            assert model.total() == 7 * (i * 101 + j + 1)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_dynamic_block_on_fixed_grid(tmp_path, monkeypatch):
    # A fixed first axis and an odd number of mask words require padding
    # before the next 64-bit payload. Grid coordinates remain static.
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, width):
        self.width = width
        scope = ti.experimental.ResourceScope(self)
        scope.dim("width")
        self.blocks = ti.root.pointer(ti.ij, (2, 3))
        self.cells = self.blocks.bitmasked(ti.ij, (2, self.width))
        scope.values = scope.field(ti.i64, shape=(4, 3 * self.width), placement=self.cells)

    @ti.real_func
    def store(self, i: ti.i32, j: ti.i32, x: ti.i32):
        self.values[i, j] = x

    @ti.kernel
    def write(self, i: ti.i32, j: ti.i32, x: ti.i32):
        self.store(i, j, x)

    def clear(self):
        self.blocks.deactivate_all()
"""
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "fixed_grid"
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        pytest.skip("Requires Vulkan shaderInt64")
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv", caps=["spirv_has_int64"])
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        for w in (1, 17, 33):
            model = code.host.Model(w)
            expected = np.zeros((4, 3 * w), np.int64)
            for i in (1, 3):
                for j in (w - 1, 2 * w - 1, 3 * w - 1):
                    model.write(i, j, i * 100 + j)
                    expected[i, j] = i * 100 + j
            np.testing.assert_array_equal(model.values.to_numpy(), expected)
            model.clear()
            assert not model.values.to_numpy().any()


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_dynamic_block_graph(tmp_path, monkeypatch):
    definitions = _source_package(tmp_path, monkeypatch, _GRID)
    sdk = tmp_path / "square"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        small, large = code.host.Model(3, 5, 2, False), code.host.Model(3, 5, 9, True)
        small.write(5, 9, 11.)
        large.write(26, 44, 13.)
        large.report(26, 44, 2.)
        assert (small.sum_active(), large.sum_active()) == (11, 15)
        np.testing.assert_array_equal(large.grid.vel.to_numpy()[26, 44], [13, -13])
        builder = code.graph_builder()
        large.append_clear(builder)
        with closing(builder.compile()) as graph:
            for _ in range(2):
                graph.run({})
                assert (small.sum_active(), large.sum_active()) == (11, 0)
                large.write(26, 44, 5.)
                assert large.sum_active() == 5


_NESTED_BLOCKS = _DYNAMIC_BLOCK.replace(
    "self, rows, cols, h, w", "self, rows, cols, h, w, x, y"
).replace(
    "        self.blocks =",
    '        self.x, self.y = x, y\n        scope.dim("x")\n        scope.dim("y")\n        self.blocks =',
).replace(
    "        scope.values =",
    "        self.sub = self.cells.bitmasked(ti.ij, (self.x, self.y))\n        scope.values =",
).replace(
    "self.h, self.cols * self.w), placement=self.cells",
    "self.h * self.x, self.cols * self.w * self.y), placement=self.sub",
)


@pytest.mark.parametrize("fixed", [None, "outer", "inner", "middle"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_nested_dynamic_blocks(tmp_path, monkeypatch, fixed):
    source = _NESTED_BLOCKS
    if fixed == "outer":
        source = source.replace("(self.h, self.w)", "(2, 3)").replace("* self.h", "* 2").replace("* self.w", "* 3")
    elif fixed == "inner":
        source = source.replace("(self.x, self.y)", "(2, 1)").replace("* self.x", "* 2").replace("* self.y", "* 1")
    elif fixed == "middle":
        source = source.replace(
            "        self.sub = self.cells.bitmasked",
            "        self.mid = self.cells.bitmasked(ti.ij, (2, 1))\n        self.sub = self.mid.bitmasked",
        ).replace("* self.x", "* 2 * self.x").replace("* self.y", "* 1 * self.y")
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "nested"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    group = manifest["native_storage_groups"]["definition_fixture.model.Model:blocks"]
    assert len(group["slots"]) == 1
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        read = group["slots"][0]["members"]["values"]["read"]
        for bad in ([2, 3, 4, 5], [2, 3, 4, 5, None, 1], [2, 3, 4096, 4096, 4096, 4096]):
            with pytest.raises(AotError, match="rank|axis|addressing"):
                code._module._bind_native_storage([{"accessor": read, "shape": bad}])
        instances = []
        for r, c, h, w, x, y in ((2, 3, 1, 1, 1, 1), (3, 7, 4, 8, 2, 1), (3, 7, 2, 1, 4, 8),
                                 (7, 3, 3, 11, 1, 2), (2, 5, 1, 2, 1, 65), (27, 13, 2, 3, 4, 3)):
            if fixed == "outer":
                h, w = 2, 3
            if fixed == "inner":
                x, y = 2, 1
            model = code.host.Model(r, c, h, w, x, y)
            height, width = h * x * (2 if fixed == "middle" else 1), w * y
            data = np.zeros((r * height, c * width), np.int32)
            for i, j in ((0, 0), (height, width), (x - 1, y - 1), (height - 1, 0),
                         (0, width - 1), (data.shape[0] - 1, data.shape[1] - 1)):
                model.write(i, j, 3)
                data[i, j] += 3
            instances.append((model, data))
        for model, data in reversed(instances):
            i, j = np.indices(data.shape)
            checksum = (data * (i * 101 + j + 1)).sum()
            assert model.total() == checksum
            np.testing.assert_array_equal(model.values.to_numpy(), data)
            model.values.from_numpy(data * 2)
            assert model.total() == checksum * 2
            model.clear()
            assert model.total() == 0
            model.write(0, 0, 7)
            assert model.total() == 7


_NESTED_HASH = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        self.rows = ti.root.hash(ti.i, 64, expected_active=4, hash_load_factor=0.5)
        self.cells = self.rows.hash(ti.j, 8, capacity=4)
        self.lanes = self.cells.dense(ti.k, 2)
        scope.values = scope.field(ti.i32, shape=(64, 8, 2), placement=self.lanes)

    @ti.real_func
    def change(self, i: ti.i32, j: ti.i32, k: ti.i32, value: ti.i32):
        if value == 0:
            ti.deactivate(self.cells, [i, j])
        else:
            self.values[i, j, k] += value

    @ti.kernel
    def put(self, i: ti.i32, j: ti.i32, k: ti.i32, value: ti.i32):
        self.change(i, j, k, value)

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i, j, k in self.values:
            s += self.values[i, j, k] * (i * 16 + j * 2 + k + 1)
        return s

    def clear(self):
        self.rows.deactivate_all()
"""


@pytest.mark.parametrize("parent", ["hash", "pointer", "bitmasked"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True, vulkan_listgen_reuse=True)
def test_package_vulkan_real_function_nested_hash(tmp_path, monkeypatch, parent):
    source = _NESTED_HASH
    if parent != "hash":
        source = source.replace("hash(ti.i, 64, expected_active=4, hash_load_factor=0.5)", f"{parent}(ti.i, 64)")
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "nested_hash"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        first, second = code.host.Model(), code.host.Model()
        first.put(3, 1, 1, 5)
        first.put(3, 7, 0, 2)
        first.put(61, 1, 0, 4)
        second.put(3, 1, 1, 7)
        assert (first.total(), second.total()) == (4302, 364)
        first.put(3, 1, 0, 0)
        assert first.total() == 4042
        first.put(3, 1, 0, 3)
        expected = np.zeros((64, 8, 2), np.int32)
        expected[3, 1, 0], expected[3, 7, 0], expected[61, 1, 0] = 3, 2, 4
        np.testing.assert_array_equal(first.values.to_numpy(), expected)
        first.clear()
        assert (first.total(), second.total()) == (0, 364)
        first.put(61, 1, 0, 1)
        assert first.total() == 979


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_grid_hash_capacity(tmp_path, monkeypatch):
    import zipfile

    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, rows):
        self.rows = rows
        scope = ti.experimental.ResourceScope(self)
        scope.dim("rows")
        self.blocks = ti.root.pointer(ti.i, self.rows)
        self.cells = self.blocks.hash(ti.j, 8, capacity=4)
        self.lanes = self.cells.dense(ti.k, 2)
        scope.values = scope.field(ti.i32, shape=(self.rows, 8, 2), placement=self.lanes)

    @ti.real_func
    def put(self, i: ti.i32, j: ti.i32):
        self.values[i, j, 1] = i + j + 1

    @ti.kernel
    def fill(self):
        for i in range(self.values.shape[0]):
            for j in range(3):
                self.put(i, j)

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i, j, k in self.values:
            s += self.values[i, j, k]
        return s

    def clear(self):
        self.blocks.deactivate_all()
"""
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "grid_hash"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    group = manifest["native_storage_groups"]["definition_fixture.model.Model:blocks"]
    assert len(group["slots"]) == 1
    with zipfile.ZipFile(sdk / "code.tcm") as archive:
        tree, = json.loads(archive.read("metadata.json"))["snode_tree_resources"]
        assert tree["listgen_capacity_entries"] == tree["pointer_shape"][0] * 4 * 2
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        # More than the fixed dispatch width of 4096 active lanes.
        for rows in (1, 1031):
            model = code.host.Model(rows)
            model.fill()
            expected = np.zeros((rows, 8, 2), np.int32)
            expected[:, :3, 1] = np.arange(rows)[:, None] + np.arange(3) + 1
            assert model.total() == expected.sum()
            np.testing.assert_array_equal(model.values.to_numpy(), expected)
            model.clear()
            assert model.total() == 0


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True, vulkan_listgen_reuse=True)
def test_package_vulkan_real_function_grid_hash_keys(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        scope = ti.experimental.ResourceScope(self)
        scope.dim("rows")
        scope.dim("cols")
        self.blocks = ti.root.pointer(ti.ij, (self.rows, self.cols))
        self.cells = self.blocks.hash(ti.k, 29, capacity=4)
        self.lanes = self.cells.dense(ti.l, 2)
        scope.values = scope.field(ti.i32, shape=(self.rows, self.cols, 29, 2), placement=self.lanes)

    @ti.real_func
    def put(self, i: ti.i32, j: ti.i32, k: ti.i32, x: ti.i32):
        self.values[i, j, k, 1] = x

    @ti.kernel
    def write(self, i: ti.i32, j: ti.i32, k: ti.i32, x: ti.i32):
        self.put(i, j, k, x)

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i, j, k, l in self.values:
            s += self.values[i, j, k, l] * (i * 1000 + j * 100 + k * 2 + l)
        return s

    def clear(self):
        self.blocks.deactivate_all()
"""
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "grid_keys"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        for rows, cols in ((1, 1), (3, 7), (7, 3)):
            model = code.host.Model(rows, cols)
            expected = np.zeros((rows, cols, 29, 2), np.int32)
            for i, j, k, x in ((0, 0, 27, 3), (rows - 1, cols - 1, 18, 9), (0, cols - 1, 7, 2)):
                model.write(i, j, k, x)
                expected[i, j, k, 1] = x
            i, j, k, lane = np.indices(expected.shape)
            assert model.total() == (expected * (i * 1000 + j * 100 + k * 2 + lane)).sum()
            np.testing.assert_array_equal(model.values.to_numpy(), expected)
            model.clear()
            assert model.total() == 0
        with pytest.raises(ValueError, match="hash.*32-bit"):
            code.host.Model(100_000, 1000)


_GROUP_LISTS = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, rows):
        self.rows = rows
        scope = ti.experimental.ResourceScope(self)
        scope.dim("rows")
        self.bins = ti.root.pointer(ti.i, self.rows)
        self.queue = self.bins.dynamic(ti.j, 8, chunk_size=2)
        scope.items = scope.field(ti.i32, shape=(self.rows, 8), placement=self.queue)

    @ti.real_func
    def push(self, k: ti.i32, x: ti.i32):
        ti.append(self.queue, k, x)

    @ti.kernel
    def add(self, k: ti.i32, x: ti.i32):
        self.push(k, x)

    @ti.kernel
    def size(self, k: ti.i32) -> ti.i32:
        return ti.length(self.queue, k)

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i, j in self.items:
            s += self.items[i, j] * (i * 101 + j + 1)
        return s

    def clear(self):
        self.bins.deactivate_all()
"""


@pytest.mark.parametrize("parent", ["pointer", "hash", "bitmasked"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True, vulkan_listgen_reuse=True)
def test_package_vulkan_real_function_group_lists(tmp_path, monkeypatch, parent):
    source = _GROUP_LISTS
    if parent != "pointer":
        source = source.replace('scope.dim("rows")', 'scope.static("rows", choices=(6, 13))')
        node = "hash(ti.i, self.rows, capacity=4)" if parent == "hash" else "bitmasked(ti.i, self.rows)"
        source = source.replace("pointer(ti.i, self.rows)", node)
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "group_lists"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    if parent == "pointer":
        group = manifest["native_storage_groups"]["definition_fixture.model.Model:bins"]
        assert len(group["slots"]) == 1
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        first, second = code.host.Model(6), code.host.Model(13)
        first.add(1, 3)
        first.add(4, 2)
        second.add(12, 7)
        assert first.total() == 1116
        first.add(1, 5)
        assert [first.size(k) for k in range(6)] == [0, 2, 0, 0, 1, 0]
        assert (first.total(), second.total()) == (1631, 8491)
        expected = np.zeros((6, 8), np.int32)
        expected[1, :2], expected[4, 0] = [3, 5], 2
        np.testing.assert_array_equal(first.items.to_numpy(), expected)
        first.clear()
        assert (first.total(), first.size(1), first.size(4)) == (0, 0, 0)
        assert second.size(12) == 1
        first.add(4, 2)
        assert (first.total(), second.total()) == (810, 8491)


@pytest.mark.parametrize(
    "replacement, message",
    [
        ("ti.i, 8, chunk_size=2", "one independent axis"),
        ("ti.j, 8, chunk_size=self.rows", "chunk_size requires a constant or scope.static"),
        ("ti.j, self.rows, chunk_size=2", "constant or scope.static"),
    ],
)
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_group_lists_reject_invalid(tmp_path, monkeypatch, replacement, message):
    source = _GROUP_LISTS.replace("ti.j, 8, chunk_size=2", replacement)
    if "ti.j, self.rows" in replacement:
        source = source.replace("shape=(self.rows, 8)", "shape=(self.rows, self.rows)")
    definitions = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=message):
        ti.aot.export_package(definitions, tmp_path / "invalid", artifact_format="vulkan-spirv")
    assert not (tmp_path / "invalid").exists()


_LIST_AND_HASH = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        self.table = ti.root.hash(ti.i, 64, capacity=8)
        scope.items = scope.field(ti.i32, shape=(64,), placement=self.table)
        self.queue = ti.root.dynamic(ti.i, 16, chunk_size=4)
        scope.values = scope.field(ti.i32, shape=(16,), placement=self.queue)

    @ti.real_func
    def put(self, key: ti.i32, value: ti.i32):
        self.items[key] += value
        ti.append(self.queue, [], value)

    @ti.kernel
    def push(self, key: ti.i32, value: ti.i32):
        self.put(key, value)

    @ti.real_func
    def length(self) -> ti.i32:
        return ti.length(self.queue, [])

    @ti.kernel
    def total(self) -> ti.i32:
        s = 0
        for i in self.items:
            s += self.items[i] * (i + 1)
        for j in self.values:
            s += self.values[j] * (j + 1)
        return s + 1000 * self.length()

    @ti.real_func
    def drop(self, key: ti.i32):
        if ti.is_active(self.table, key):
            ti.deactivate(self.table, key)

    @ti.kernel
    def erase(self, key: ti.i32):
        self.drop(key)

    def append_clear(self, builder):
        self.table.deactivate_all(builder=builder)
        self.queue.deactivate_all(builder=builder)

    def clear(self):
        self.table.deactivate_all()
        self.queue.deactivate_all()
"""


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_list_and_hash(tmp_path, monkeypatch):
    definitions = _source_package(tmp_path, monkeypatch, _LIST_AND_HASH)
    sdk = tmp_path / "list_hash"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        first, second = code.host.Model(), code.host.Model()
        first.push(3, 2)
        second.push(31, 6)
        first.push(13, 4)
        first.push(3, 7)
        assert (first.total(), second.total()) == (3123, 1198)
        np.testing.assert_array_equal(first.values.to_numpy(), [2, 4, 7] + [0] * 13)
        table = np.zeros(64, np.int32)
        table[3], table[13] = 9, 4
        np.testing.assert_array_equal(first.items.to_numpy(), table)
        first.erase(13)
        assert first.total() == 3067
        first.clear()
        assert (first.total(), second.total()) == (0, 1198)
        builder = code.graph_builder()
        second.append_clear(builder)
        with closing(builder.compile()) as graph:
            for _ in range(2):
                graph.run({})
                assert second.total() == 0
                second.push(31, 6)
                assert second.total() == 1198
                assert first.total() == 0


@pytest.mark.parametrize("kind", ["hash", "dynamic"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_list_and_hash_overflow(tmp_path, monkeypatch, kind):
    definitions = _source_package(tmp_path, monkeypatch, _LIST_AND_HASH)
    sdk = tmp_path / "bounded"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        model = code.host.Model()
        capacity = 8 if kind == "hash" else 16
        for i in range(capacity):
            model.push(i if kind == "hash" else 0, 1)
        runtime.wait()
        reason = "Hash SNode table overflow" if kind == "hash" else "Dynamic SNode capacity overflow"
        with pytest.raises(AotError, match=reason):
            model.push(10, 1)
            runtime.wait()


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_real_function_list_and_bitmasked_choices(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, size):
        self.size = size
        scope = ti.experimental.ResourceScope(self)
        scope.static("size", choices=(4, 33))
        self.mask = ti.root.bitmasked(ti.i, self.size)
        scope.seen = scope.field(ti.i32, shape=(self.size,), placement=self.mask)
        self.queue = ti.root.dynamic(ti.i, self.size, 2)
        scope.values = scope.field(ti.i32, shape=(self.size,), placement=self.queue)

    @ti.real_func
    def enqueue(self, value: ti.i32):
        ti.append(self.queue, [], value)

    @ti.kernel
    def push(self, value: ti.i32):
        self.seen[value] += 1
        self.enqueue(value)

    @ti.kernel
    def count(self) -> ti.i32:
        return ti.length(self.queue, [])

    def clear(self):
        self.mask.deactivate_all()
        self.queue.deactivate_all()
"""
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "bounded_choices"
    ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        small, large = code.host.Model(4), code.host.Model(33)
        small.push(3)
        large.push(32)
        large.push(0)
        assert (small.count(), large.count()) == (1, 2)
        np.testing.assert_array_equal(large.values.to_numpy(), [32] + [0] * 32)
        np.testing.assert_array_equal(large.seen.to_numpy(), [1] + [0] * 31 + [1])
        large.clear()
        assert (small.count(), large.count()) == (1, 0)
        assert not large.seen.to_numpy().any()
        np.testing.assert_array_equal(small.seen.to_numpy(), [0, 0, 0, 1])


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


@pytest.mark.parametrize("sizing", ["capacity=self.slots", "expected_active=self.slots // 2, hash_load_factor=0.5"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_sparse_storage_policy(tmp_path, monkeypatch, sizing):
    source = _LIST_AND_HASH.replace("def __init__(self):", "def __init__(self, slots, chunk):").replace(
        "self.table = ti.root", """self.slots = slots
        self.chunk = chunk
        scope.static("slots", choices=(4, 16))
        scope.static("chunk", choices=(2, 8))
        self.table = ti.root""").replace("capacity=8", sizing).replace("chunk_size=4", "chunk_size=self.chunk")
    definitions = _source_package(tmp_path, monkeypatch, source)
    sdk = tmp_path / "sparse_policy"
    manifest = ti.aot.export_package(definitions, sdk, artifact_format="vulkan-spirv")
    for name in ("table", "queue"):
        group = manifest["native_storage_groups"]["definition_fixture.model.Model:" + name]
        assert len(group["slots"]) == 2
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
        small, large = code.host.Model(4, 8), code.host.Model(16, 2)
        for i in range(10):
            large.push(i, 1)
        for i in range(4):
            small.push(i, 1)
        assert (small.total(), large.total()) == (4020, 10110)
        with pytest.raises(AotError, match="Hash SNode table overflow"):
            small.push(4, 1)
            runtime.wait()


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_package_vulkan_hash_does_not_freeze_runtime_capacity(tmp_path, monkeypatch):
    source = _LIST_AND_HASH.replace("def __init__(self):", "def __init__(self, slots):").replace(
        "self.table = ti.root", 'scope.dim("slots")\n        self.table = ti.root'
    ).replace("capacity=8", "capacity=self.slots")
    definitions = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="capacity requires a constant or scope.static"):
        ti.aot.export_package(definitions, tmp_path / "runtime_capacity", artifact_format="vulkan-spirv")
