import ctypes as C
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
from taichi_forge_runtime.aot import AotError, Runtime
from taichi_forge_runtime.aot import _c_api as abi
from taichi_forge._lib import core
from tests import test_utils
from tests.python.storage.test_dense_snode_schema import _group
from tests.python.storage.test_dense_snode_schema import _tensor_group


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scalarized_tensor_axes_share_kernel_abi_across_model_sizes(tmp_path):
    from taichi_forge.lang._storage_view import _scalarized_ndarray_view, describe_storage

    @ti.kernel
    def increment(values: ti.types.ndarray(ti.f32, 2)):
        for i, j in values:
            values[i, j] += i * 100 + j + 1

    @ti.kernel
    def matrix_increment(values: ti.types.ndarray(ti.f32, 3)):
        for i, j, k in values:
            values[i, j, k] += i * 100 + j * 10 + k + 1

    # An actual original interleaved Field proves affine code generation. A
    # contiguous stand-in would incorrectly omit the runtime record stride.
    builder = ti.FieldsBuilder()
    vector = ti.Vector.field(7, ti.f32)
    neighbor = ti.field(ti.f32)
    builder.dense(ti.i, 3).place(neighbor, vector)
    matrix = ti.Matrix.field(2, 7, ti.f32)
    builder.dense(ti.i, 3).place(matrix)
    tree = builder.finalize()
    scalar_vector, scalar_matrix = _scalarized_ndarray_view(vector), _scalarized_ndarray_view(matrix)
    assert scalar_vector.shape == (3, 7) and scalar_matrix.shape == (3, 2, 7)
    assert scalar_vector.descriptor.byte_offset == describe_storage(vector).descriptor.byte_offset
    neighbor.fill(123)
    vector.fill(0)
    increment(scalar_vector)
    np.testing.assert_array_equal(vector.to_numpy(), np.arange(3)[:, None] * 100 + np.arange(7) + 1)
    np.testing.assert_array_equal(neighbor.to_numpy(), np.full(3, 123))
    module = ti.aot.Module()
    module.add_kernel(increment, template_args={"values": scalar_vector})
    module.add_kernel(matrix_increment, template_args={"values": scalar_matrix})
    archive = tmp_path / "scalar_axes.tcm"
    module.archive(str(archive))
    schema, producer, source_root, parameters, tensors = _tensor_group(3, 7)
    projected, member_nodes = core.DenseSNodeSchema.capture_tensor_members(source_root, parameters, tensors)
    assert projected.to_json() == schema.to_json()
    vector_nodes = list(dict.fromkeys(member_nodes[node.id] for node in tensors[0][0]))
    matrix_nodes = list(dict.fromkeys(member_nodes[node.id] for node in tensors[1][0]))
    fixed_nodes = [member_nodes[source_root.get_ch(0).get_ch(8 + i).id] for i in range(3)]
    with Runtime(ti.cfg.arch.name) as runtime:
        loaded = runtime.load_module(archive)
        groups, views, prepared = [], [], []
        for n, dofs in ((5, 19), (2, 65)):
            group = runtime.dense_snode_group(schema.to_json(), {"N": n, "D": dofs})
            groups.append(group)
            paths = [[0, 1 + i] for i in range(dofs)]
            original = group.member(paths, "f32", element_shape=(dofs,))
            scalar = group.schema_member(vector_nodes, "f32", element_shape=(dofs,), scalar_axes=True)
            fixed = group.schema_member(fixed_nodes, "f64", element_shape=(3,))
            matrices = group.schema_member(matrix_nodes, "f32", element_shape=(2, dofs), scalar_axes=True)
            for invalid in ([-1], [0], [999999], vector_nodes * 2):
                with pytest.raises(AotError):
                    group.schema_member(invalid, "f32", element_shape=(dofs,), scalar_axes=True)
            assert scalar.shape == (n, dofs) and scalar.element_shape == ()
            assert scalar.nbytes == original.nbytes
            assert matrices.shape == (n, 2, dofs)
            original.write(np.zeros(n * dofs, np.float32))
            matrices.write(np.zeros(n * 2 * dofs, np.float32))
            fixed.write(np.full(n * 3, 123, np.float64))
            with pytest.raises(AotError, match="ABI"):
                loaded.kernel("increment")(original)
            prepared.append(loaded.kernel("increment").prepare(scalar))
            loaded.kernel("matrix_increment")(matrices)
            np.testing.assert_array_equal(
                matrices.to_numpy(),
                np.arange(n)[:, None, None] * 100 + np.arange(2)[None, :, None] * 10 + np.arange(dofs) + 1,
            )
            views.append((original, scalar, fixed, matrices))
        # The same loaded code has two independent descriptor snapshots.
        prepared[0]()
        prepared[1]()
        prepared[0]()
        for (n, dofs), count, resources in zip(((5, 19), (2, 65)), (2, 1), views):
            expected = (np.arange(n)[:, None] * 100 + np.arange(dofs) + 1) * count
            np.testing.assert_array_equal(resources[0].to_numpy(), expected)
            np.testing.assert_array_equal(resources[2].to_numpy(), np.full((n, 3), 123))
        groups[0].close()
        with pytest.raises(AotError, match="retired"):
            views[0][1].read()
        prepared[1]()
        for item in prepared:
            item.close()
        for resources in views:
            for view in resources:
                view.close()
        groups[1].close()
    producer.destroy()
    tree.destroy()
    # A fresh process cannot import the producer or frontend. New extents must
    # bind the same frozen numerical code and the same native layout recipe.
    recipe = tmp_path / "layout.json"
    recipe.write_text(json.dumps(dict(schema=schema.to_json(), vector=vector_nodes)))
    consumer = textwrap.dedent("""
        import importlib.abc, json, sys
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, name, *args):
                if name.split('.')[0] in ('taichi', 'taichi_forge', 'tests'):
                    raise AssertionError('consumer attempted frontend import: ' + name)
        sys.meta_path.insert(0, NoFrontend())
        import numpy as np
        from pathlib import Path
        from taichi_forge_runtime.aot import Runtime
        with Runtime(sys.argv[1]) as runtime:
            module = runtime.load_module(sys.argv[2])
            contract = json.loads(Path(sys.argv[3]).read_text())
            with runtime.dense_snode_group(contract['schema'], {'N': 3, 'D': 129}) as group:
                view = group.schema_member(contract['vector'], 'f32',
                                    element_shape=(129,), scalar_axes=True)
                try:
                    module.kernel('increment')(view)
                    np.testing.assert_array_equal(view.to_numpy(),
                        np.arange(3)[:, None] * 100 + np.arange(129) + 1)
                finally:
                    view.close()
        print('SCALAR_AXES_SOURCE_FREE_OK')
    """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", consumer, ti.cfg.arch.name, str(archive), str(recipe)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[4] / "packaging/runtime/src")},
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SCALAR_AXES_SOURCE_FREE_OK" in result.stdout


def _compiled_nodes(root):
    nodes = []

    def visit(node, parent):
        index = len(nodes)
        nodes.append(
            dict(
                parent=parent,
                type=int(node.type),
                dtype=str(node.data_type()),
                shape=[node.get_shape_along_axis(i) for i in range(node.num_active_indices())],
                cell_size=node.cell_size_bytes,
                offset=node.offset_bytes_in_parent_cell,
            )
        )
        for child in range(node.get_num_ch()):
            visit(node.get_ch(child), index)

    visit(root, -1)
    return nodes


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_live_dense_recipe_rechecks_new_dimensions_and_tensor_lanes():
    schema, producer, _, _, _ = _tensor_group(3, 7)
    frozen = schema.to_json()
    try:
        with Runtime(ti.cfg.arch.name) as runtime:
            with runtime.dense_snode_group(frozen, {"N": 5, "D": 3}) as anchor:
                before = anchor.layout
                for dims in ({"N": 3}, {"N": 3, "D": 0}, {"N": 5, "D": 2**31 - 1},
                             {"N": 5, "D": 3, "extra": 1}):
                    with pytest.raises(AotError):
                        runtime.dense_snode_group(frozen, dims)
                with runtime.dense_snode_group(frozen, {"N": 2, "D": 11}) as resized:
                    assert resized.layout != before
                    anchor.close()
                    # A surviving sibling keeps the recipe, not the previous
                    # projection. Recreate the first extent in reversed order.
                    with runtime.dense_snode_group(frozen, {"D": 3, "N": 5}) as fresh:
                        assert fresh.layout == before
                        with pytest.raises(AotError):
                            fresh.member([[0, 11]], "f32")
                        last = resized.member([[0, 11]], "f32")
                        assert last.shape == (2,)
                        last.close()
            assert not runtime._dense_layouts and not runtime._resources
    finally:
        producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_layout_only_dense_groups_match_nested_compiled_trees():
    from tests.python.storage.test_dense_snode_schema import _soa_tensor_group

    schema, _, producer, _, _, _ = _soa_tensor_group(2, 1)
    try:
        with Runtime(ti.cfg.arch.name) as runtime:
            # Revisit an extent after its layout is retired. Each projected
            # lane has its own nested branch and must use the current tree.
            for n, width in ((5, 7), (3, 2), (5, 7)):
                _, _, reference, root, _, _ = _soa_tensor_group(n, width)
                try:
                    with runtime.dense_snode_group(schema.to_json(), {"N": n, "D": width}) as group:
                        expected = {"version": 1, "root_size": root.cell_size_bytes, "nodes": _compiled_nodes(root)}
                        assert group.layout == expected
                        assert group._memory.layout.document == json.dumps(
                            expected, sort_keys=True, separators=(",", ":")
                        ).encode()
                        assert group.nbytes == root.cell_size_bytes
                finally:
                    reference.destroy()
    finally:
        producer.destroy()


def test_flat_dense_projection_preserves_ineligible_child_ordinals():
    from taichi_forge_runtime.aot._dense_group import _DenseLayout

    nodes = [dict(parent=-1)]
    for size, offsets in ((12, (0, 4)), (8, (4, 0)), (9, (0, 4)), (8, (0, 4))):
        parent = len(nodes)
        nodes.append(dict(type=1, parent=0, shape=[3], cell_size=size, offset=parent * 16))
        nodes.extend(dict(parent=parent, type=6, offset=offset) for offset in offsets)
    document = dict(version=1, root_size=192, nodes=nodes)
    layout = _DenseLayout(json.dumps(document).encode())
    assert "flat_children" not in vars(layout)
    cells = layout.flat_children
    assert cells == (None, None, None, ((3,), 2, 4, 160))
    assert layout.flat_children is cells
    assert json.loads(layout.document) == document
    document["version"] = 2
    assert _DenseLayout(json.dumps(document).encode()).flat_children is None


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_indexed_host_transfers_preserve_dense_neighbors_and_bounds():
    builder = ti.FieldsBuilder()
    block = builder.dense(ti.ij, (3, 2))
    scalar = ti.field(ti.i32)
    vector = ti.Vector.field(3, ti.f32)
    neighbor = ti.field(ti.i32)
    block.place(scalar, vector, neighbor)
    schema = core.DenseSNodeSchema.capture(builder.ptr, [])
    producer = builder.finalize()
    scalar.fill(10)
    vector.fill(17)
    neighbor.fill(23)
    scalar[1, 0] = -4
    vector[2, 1] = [3, 7, 11]
    expected_scalar, expected_vector = scalar.to_numpy(), vector.to_numpy()
    with Runtime(ti.cfg.arch.name) as runtime:
        group = runtime.dense_snode_group(schema.to_json(), {})
        a = group.member([[0, 0]], "i32")
        b = group.member([[0, i] for i in range(1, 4)], "f32", element_shape=(3,))
        c = group.member([[0, 4]], "i32")
        a.fill(10)
        b.fill(17)
        c.fill(23)
        resources = len(runtime._resources)
        a[1, 0] = -4
        b[2, 1] = [3, 7, 11]
        assert a[1, 0] == -4
        np.testing.assert_array_equal(a.to_numpy(), expected_scalar)
        np.testing.assert_array_equal(b.to_numpy(), expected_vector)
        np.testing.assert_array_equal(c.to_numpy(), neighbor.to_numpy())
        assert len(runtime._resources) == resources
        for key in ((-1, 0), (3, 0), (1,), (0, 2)):
            with pytest.raises(IndexError):
                a[key] = 8
        with pytest.raises(ValueError, match="element shape"):
            b[0, 0] = [1, 2]
        with pytest.raises(TypeError, match="component writeback"):
            b[0, 0]
        descriptor = a._descriptor(runtime)
        index = abi.Shape(2, (abi.UInt * 16)(3, 0))
        value = C.c_int32(99)
        with pytest.raises(AotError, match="out of bounds"):
            runtime._api.call(runtime._api.ti_copy_ndarray_element_from_host_ext,
                runtime._handle, C.byref(descriptor), C.byref(index), C.byref(value), 4)
        index.dims[0] = 0
        descriptor.shape.dims[0] = 2
        with pytest.raises(AotError, match="differs"):
            runtime._api.call(runtime._api.ti_copy_ndarray_element_from_host_ext,
                runtime._handle, C.byref(descriptor), C.byref(index), C.byref(value), 4)
        packed = runtime.ndarray("i32", (3, 2))
        try:
            packed.fill(10)
            packed[1, 0] = -4
            np.testing.assert_array_equal(packed.to_numpy(), expected_scalar)
        finally:
            packed.close()
        group.close()
        with pytest.raises(AotError, match="retired"):
            a[0, 0] = 1
        for field in (a, b, c):
            field.close()
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_indexed_host_tensor_transfer_uses_soa_and_permuted_axes():
    from tests.python.storage.test_dense_snode_schema import _soa_tensor_group

    schema, members, producer, _, _, tensors = _soa_tensor_group(3, 3)
    selectors = tuple(dict.fromkeys(members[node.id] for node in tensors[0][0]))
    with Runtime(ti.cfg.arch.name) as runtime, runtime.dense_snode_group(schema.to_json(), {"N": 3, "D": 3}) as group:
        tensor = group.schema_member(selectors, "f32", element_shape=(3,))
        scalar = group.schema_member(selectors, "f32", element_shape=(3,), scalar_axes=True)
        original = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
        scalar.from_numpy(original)
        tensor[1, 2] = [-2, -3, -5]
        original[1, 2] = [-2, -3, -5]
        np.testing.assert_array_equal(scalar.to_numpy(), original)
        assert scalar[1, 2, 1] == -3
        tensor.close()
        scalar.close()
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_parameterized_tensor_group_matches_native_jit_and_isolates_instances():
    schema, producer, _, _, _ = _tensor_group(3, 7)
    frozen = schema.to_json()
    with Runtime(ti.cfg.arch.name) as runtime:
        first = runtime.dense_snode_group(frozen, {"N": 5, "D": 19})
        second = runtime.dense_snode_group(frozen, {"N": 2, "D": 65})
        resources = []
        for group, n, dofs in ((first, 5, 19), (second, 2, 65)):
            expected, reference, root, _, _ = _tensor_group(n, dofs)
            try:
                assert expected.to_json() == frozen
                assert group.layout["nodes"] == _compiled_nodes(root)
                assert group.nbytes == root.cell_size_bytes
            finally:
                reference.destroy()
            vector = group.member([[0, 1 + i] for i in range(dofs)], "f32", element_shape=(dofs,))
            fixed = group.member([[0, 1 + dofs + i] for i in range(3)], "f64", element_shape=(3,))
            matrix = group.member([[1, i] for i in range(2 * dofs)], "f32", element_shape=(2, dofs))
            values = np.arange(n * dofs, dtype=np.float32)
            vector.write(values)
            fixed.write(np.arange(n * 3, dtype=np.float64))
            matrix.write(np.arange(n * 2 * dofs, dtype=np.float32))
            np.testing.assert_array_equal(np.frombuffer(vector.read(), np.float32), values)
            np.testing.assert_array_equal(np.frombuffer(fixed.read(), np.float64), np.arange(n * 3))
            np.testing.assert_array_equal(np.frombuffer(matrix.read(), np.float32), np.arange(n * 2 * dofs))
            resources.append((vector, fixed, matrix))
        first.close()
        with pytest.raises(AotError, match="retired"):
            resources[0][0].read()
        assert len(resources[1][0].read()) == 2 * 65 * 4
        for views in resources:
            for view in views:
                view.close()
        second.close()
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_dense_group_uses_actual_tree_bounds_above_legacy_node_limit():
    # Ordinary SNodes already support this tree. Deployment must not introduce
    # a separate 4096-node, child-index or tensor-lane limit.
    count = 4098
    builder = ti.FieldsBuilder()
    block = builder.dense(ti.i, 2)
    fields = [ti.field(ti.i32) for _ in range(count)]
    for field in fields:
        block.place(field)
    schema = core.DenseSNodeSchema.capture(builder.ptr, [])
    producer = builder.finalize()
    arch = "cpu" if ti.cfg.arch == ti.cpu else "cuda"
    try:
        with Runtime(arch) as runtime, runtime.dense_snode_group(schema.to_json(), {}) as group:
            assert group.layout["nodes"] == _compiled_nodes(builder.ptr)
            paths = [[0, lane] for lane in range(count)]
            vector = group.member(paths, "i32", element_shape=(count,))
            tail = group.member([paths[-1]], "i32")
            values = np.arange(2 * count, dtype=np.int32).reshape(2, count)
            vector.write(values)
            np.testing.assert_array_equal(np.frombuffer(tail.read(), np.int32), values[:, -1])
            tail.write(np.array([-17, 29], dtype=np.int32))
            values[:, -1] = [-17, 29]
            np.testing.assert_array_equal(np.frombuffer(vector.read(), np.int32).reshape(2, count), values)

            resources = len(runtime._resources)
            for bad_paths, shape in (
                ([[0, count]], ()),
                ([[0, 2**31]], ()),
                ([paths[-1]], (2**31, 2**31)),
                ([paths[-1]], (0,)),
                ([paths[-1]], (2,)),
            ):
                with pytest.raises((AotError, ValueError)):
                    group.member(bad_paths, "i32", element_shape=shape)
                assert len(runtime._resources) == resources
            tail.close()
            vector.close()
    finally:
        producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_standalone_group_uses_jit_layout_and_owns_member_storage():
    schema, producer, _ = _group(7)
    frozen = schema.to_json()
    arch = ti.cfg.arch.name
    with Runtime(arch) as runtime:
        first = runtime.dense_snode_group(frozen, {"N": 37})
        second = runtime.dense_snode_group(frozen, {"N": 113})
        for group, n in ((first, 37), (second, 113)):
            _, expected_tree, root = _group(n)
            try:
                assert group.layout["nodes"] == _compiled_nodes(root)
                assert group.nbytes == root.cell_size_bytes
            finally:
                expected_tree.destroy()
        assert first.layout["nodes"][3]["offset"] != second.layout["nodes"][3]["offset"]
        x = first.member([[0, 0]], "f32")
        alias = first.member([[0, 0]], "f32")
        v = first.member([[1, i] for i in range(3)], "f64", element_shape=(3,))
        m = first.member([[2, i] for i in range(4)], "f32", element_shape=(2, 2))
        scalar = first.member([[3, 0]], "i32")
        other = second.member([[0, 0]], "f32")
        assert x.shape == (37,) and v.shape == m.shape == x.shape
        assert scalar.shape == ()
        for array in (x, v, m, scalar, other):
            assert not any(array.read())
        x.write(np.arange(37, dtype=np.float32))
        np.testing.assert_array_equal(np.frombuffer(alias.read(), np.float32), np.arange(37))
        vector_data = np.arange(111, dtype=np.float64)
        v.write(vector_data)
        np.testing.assert_array_equal(np.frombuffer(v.read(), np.float64), vector_data)
        m.write(np.arange(148, dtype=np.float32))
        scalar.write(np.array([91], dtype=np.int32))
        assert np.frombuffer(scalar.read(), np.int32)[0] == 91
        assert not any(other.read())

        resources = len(runtime._resources)
        for paths, dtype, shape in (([[99]], "f32", ()), ([[0, 0]], "i32", ()), ([[1, 0], [1, 0]], "f64", (2,))):
            with pytest.raises(AotError):
                first.member(paths, dtype, element_shape=shape)
            assert len(runtime._resources) == resources
        first.close()
        with pytest.raises(AotError, match="retired"):
            alias.read()
        assert not any(other.read())
        # Revoked member shells remain closeable, in arbitrary order.
        for array in (alias, scalar, x, m, v):
            array.close()
        second.close()
        other.close()
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_reproject_interleaved_members_onto_fresh_roots():
    schema, producer, _ = _interleaved_group(7)
    paths = [[0, i] for i in range(4, 8)]
    with Runtime(ti.cfg.arch.name) as runtime:
        first = runtime.dense_snode_group(schema.to_json(), {"N": 7})
        old = first.member(paths, "f64", element_shape=(2, 2))
        old.write(np.full((7, 3, 2, 2), -1, np.float64))
        with runtime.dense_snode_group(schema.to_json(), {"N": 7}) as other:
            fresh = other.member(paths, "f64", element_shape=(2, 2))
            assert not any(fresh.read())
            data = np.arange(7 * 3 * 4, dtype=np.float64)
            fresh.write(data)
            assert (np.frombuffer(old.read(), np.float64) == -1).all()
            first.close()
            with pytest.raises(AotError, match="retired"):
                old.read()
            old.close()
            for shape in ((4,), (4, 1), (2, 2)):
                alias = other.member(paths, "f64", element_shape=shape)
                assert alias.shape == (7, 3) and alias.element_shape == shape
                np.testing.assert_array_equal(np.frombuffer(alias.read(), np.float64), data)
                alias.close()
            projected = other.member(paths, "f64", element_shape=(2, 2), scalar_axes=True)
            assert projected.shape == (7, 3, 2, 2) and projected.element_shape == ()
            np.testing.assert_array_equal(np.frombuffer(projected.read(), np.float64), data)
            projected.close()
            for bad, dtype, shape in ((paths, "i64", (2, 2)), (paths, "f64", (2,)),
                                      (paths[::-1], "f64", (2, 2))):
                with pytest.raises(AotError):
                    other.member(bad, dtype, element_shape=shape)
            np.testing.assert_array_equal(np.frombuffer(fresh.read(), np.float64), data)
            fresh.close()
        assert not runtime._resources and not runtime._dense_layouts
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_equal_dense_layouts_keep_independent_storage_and_revocation(monkeypatch):
    schema, producer, _ = _group(7)
    frozen = schema.to_json()
    with Runtime(ti.cfg.arch.name) as runtime:
        runtime._api.load_dense_snode_groups()
        query = runtime._api.ti_get_dense_snode_group_layout_ext
        calls = []

        def count(*args):
            calls.append(args[1])
            return query(*args)

        monkeypatch.setattr(runtime._api, "ti_get_dense_snode_group_layout_ext", count)
        first = runtime.dense_snode_group(frozen, {"N": 37})
        assert len(calls) == 2
        first.layout["nodes"].clear()
        x = first.member([[0, 0]], "f32")
        x.write(np.full(37, 3, dtype=np.float32))
        second = runtime.dense_snode_group(frozen, {"N": 37})
        assert first.layout == second.layout and second.layout["nodes"]
        assert len(calls) == 2
        with runtime.dense_snode_group(frozen, {"N": 19}) as resized:
            assert resized.nbytes != first.nbytes
            assert len(calls) == 4
        y = second.member([[0, 0]], "f32")
        assert not any(y.read())
        y.write(np.full(37, 7, dtype=np.float32))
        np.testing.assert_array_equal(np.frombuffer(x.read(), np.float32), np.full(37, 3))
        for invalid in ({"N": 0}, {"N": 37, "extra": 1}):
            with pytest.raises(AotError):
                runtime.dense_snode_group(frozen, invalid)
        first.close()
        with pytest.raises(AotError, match="retired"):
            x.read()
        # Resolve a new member after the original layout owner has retired.
        alias = second.member([[0, 0]], "f32")
        np.testing.assert_array_equal(np.frombuffer(alias.read(), np.float32), np.full(37, 7))
        second.close()
        for array in (x, y, alias):
            array.close()
        assert not runtime._resources
        # Retaining closed groups must not keep the layout index populated.
        assert not runtime._dense_layouts
        with runtime.dense_snode_group(frozen, {"N": 37}) as fresh:
            assert len(calls) == 6
            array = fresh.member([[0, 0]], "f32")
            assert not any(array.read())
            array.close()
    producer.destroy()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_dense_group_rejects_stale_or_other_runtime_and_invalid_dimensions():
    schema, producer, _ = _group(7)
    with Runtime("cpu") as runtime, Runtime("cpu") as wrong:
        for dimensions in ({}, {"N": 0}, {"N": -1}, {"N": 7, "unknown": 3}):
            with pytest.raises(AotError):
                runtime.dense_snode_group(schema.to_json(), dimensions)
            assert not runtime._resources
        group = runtime.dense_snode_group(schema.to_json(), {"N": 11})
        handle = group._memory._handle
        wrong._api.load_dense_snode_groups()
        with pytest.raises(AotError, match="runtime"):
            wrong._api.call(
                wrong._api.ti_get_dense_snode_group_layout_ext, wrong._handle, handle, C.byref(C.c_uint64()), None
            )
        group.close()
        with pytest.raises(AotError, match="runtime"):
            runtime._api.call(
                runtime._api.ti_get_dense_snode_group_layout_ext, runtime._handle, handle, C.byref(C.c_uint64()), None
            )
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_group_members_bind_loaded_code_and_retire_prepared_users(tmp_path):
    @ti.kernel
    def advance(x: ti.types.ndarray(ti.f32, 1)):
        for i in range(x.shape[0]):
            x[i] += i + 1

    schema, producer, _ = _group(7)
    exported = ti.aot.Module()
    exported.add_kernel(advance)
    artifact = tmp_path / "group.tcm"
    exported.archive(str(artifact))
    with Runtime("cpu" if ti.cfg.arch == ti.cpu else "cuda") as runtime:
        module = runtime.load_module(artifact)
        entry = module.kernel("advance")
        a = runtime.dense_snode_group(schema.to_json(), {"N": 37})
        b = runtime.dense_snode_group(schema.to_json(), {"N": 113})
        ax = a.member([[0, 0]], "f32")
        bx = b.member([[0, 0]], "f32")
        with entry.prepare(ax) as pa, entry.prepare(bx) as pb:
            pa.run()
            pb.run()
            pa.run()
            a.close()  # Cold drain/revocation, not an asynchronous close claim.
            with pytest.raises(AotError, match="retired|invalid|live|closed"):
                pa.run()
            pb.run()
            np.testing.assert_array_equal(np.frombuffer(bx.read(), np.float32), 2 * np.arange(1, 114))
    producer.destroy()


def _interleaved_group(n):
    before, after = ti.field(ti.i32), ti.field(ti.i32)
    vector, matrix = ti.Vector.field(3, ti.f32), ti.Matrix.field(2, 2, ti.f64)
    builder = ti.FieldsBuilder()
    block = builder.dense(ti.ij, (n, 3))
    block.place(before, vector, matrix, after)
    schema = core.DenseSNodeSchema.capture(builder.ptr, [(block.ptr, 0, "N")])
    tree = builder.finalize()
    return schema, tree, builder.ptr


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_aot_tensor_addresses_in_packed_and_interleaved_storage(tmp_path):
    vector_type = ti.types.vector(3, ti.f32)

    @ti.kernel
    def update(x: ti.types.ndarray(dtype=vector_type, ndim=2),
               bias: ti.types.ndarray(dtype=ti.i32, ndim=0)):
        for i, j in x:
            x[i, j][1] += x[i, j][0] + 10 * i + j + bias[None]

    exemplar = ti.Vector.ndarray(3, dtype=ti.f32, shape=(12, 3))
    view = ti.experimental.ndarray_view(exemplar, slices=(slice(0, 12, 2), slice(None)))
    module = ti.aot.Module()
    module.add_kernel(update, template_args={"x": view, "bias": ti.ndarray(ti.i32, ())})
    artifact = tmp_path / "tensor-addresses.tcm"
    module.archive(str(artifact))
    schema, tree, _ = _interleaved_group(7)
    tree.destroy()
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(artifact) as loaded:
        with runtime.dense_snode_group(schema.to_json(), {"N": 9}) as group:
            packed = runtime.ndarray("f32", (9, 3), element_shape=(3,))
            interleaved = group.member([[0, axis] for axis in (1, 2, 3)], "f32", element_shape=(3,))
            guard = group.member([[0, 8]], "i32")
            guard.write(np.full((9, 3), 73, dtype=np.int32))
            bias = runtime.ndarray("i32", ())
            bias.write(np.int32(7).tobytes())
            for array in (packed, interleaved):
                expected = np.arange(81, dtype=np.float32).reshape(9, 3, 3)
                array.write(expected)
                i, j = np.indices((9, 3))
                for specialize in (False, True):
                    with loaded.kernel("update").bind(array, bias).prepare(specialize=specialize) as ready:
                        with ready.submit() as ticket:
                            ticket.wait()
                    expected[:, :, 1] += expected[:, :, 0] + 10 * i + j + 7
                    np.testing.assert_array_equal(array.to_numpy(), expected)
                np.testing.assert_array_equal(guard.to_numpy(), np.full((9, 3), 73))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_interleaved_members_transfer_logical_elements_without_touching_neighbors():
    schema, producer, _ = _interleaved_group(7)
    with Runtime(ti.cfg.arch.name) as runtime:
        with runtime.dense_snode_group(schema.to_json(), {"N": 37}) as group:
            _, expected_tree, root = _interleaved_group(37)
            assert group.layout["nodes"] == _compiled_nodes(root)
            expected_tree.destroy()
            before = group.member([[0, 0]], "i32")
            vector = group.member([[0, i] for i in range(1, 4)], "f32", element_shape=(3,))
            matrix = group.member([[0, i] for i in range(4, 8)], "f64", element_shape=(2, 2))
            after = group.member([[0, 8]], "i32")
            alias = group.member([[0, i] for i in range(1, 4)], "f32", element_shape=(3,))
            before.write(np.full((37, 3), 71, dtype=np.int32))
            after.write(np.full((37, 3), 73, dtype=np.int32))
            vector_data = np.arange(37 * 3 * 3, dtype=np.float32)
            matrix_data = np.arange(37 * 3 * 4, dtype=np.float64)
            vector.write(vector_data)
            matrix.write(matrix_data)
            np.testing.assert_array_equal(np.frombuffer(alias.read(), np.float32), vector_data)
            np.testing.assert_array_equal(np.frombuffer(matrix.read(), np.float64), matrix_data)
            assert (np.frombuffer(before.read(), np.int32) == 71).all()
            assert (np.frombuffer(after.read(), np.int32) == 73).all()
            # Legacy packed transfers and forged shape/type must fail before IO.
            raw = abi.MemorySlice(vector._memory._handle, 0, vector.nbytes)
            output = (C.c_char * vector.nbytes)()
            with pytest.raises(AotError, match="logical ndarray"):
                runtime._api.call(runtime._api.ti_copy_memory_to_host_ext, runtime._handle, output, C.byref(raw))
            for change in ("shape", "type"):
                descriptor = vector._descriptor(runtime)
                if change == "shape":
                    descriptor.shape.dims[0] -= 1
                else:
                    descriptor.elem_type = before._code
                with pytest.raises(AotError, match="differs"):
                    runtime._api.call(runtime._api.ti_copy_ndarray_to_host_ext, runtime._handle, output,
                                      C.byref(descriptor), vector.nbytes)
        with pytest.raises(AotError, match="retired"):
            alias.read()
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_interleaved_first_member_uses_kernel_strides_and_rejects_packed_graph(tmp_path):
    @ti.kernel
    def increment(x: ti.types.ndarray(ti.i32, 2)):
        for i, j in x:
            x[i, j] += i * 3 + j

    schema, producer, _ = _interleaved_group(7)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(increment, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=2))
    # Component tests cover bitcode; exercise the metadata-only CUDA code path.
    exported = ti.aot.Module(artifact_format="ptx" if ti.cfg.arch == ti.cuda else "bc")
    exported.add_kernel(increment)
    exemplar = ti.ndarray(ti.i32, (14, 3))
    exported.add_kernel(increment, name="affine", template_args={
        "x": ti.experimental.ndarray_view(exemplar, slices=(slice(0, 14, 2), slice(None)))
    })
    exported.add_graph("increment", builder.compile())
    archive = tmp_path / "interleaved.tcm"
    exported.archive(str(archive))
    if ti.cfg.arch == ti.cpu:
        # The loader must not accept a changed stride qualification independently
        # of the compiled ABI. Reuse this small artifact; no second compilation.
        corrupted = tmp_path / "missing_layout_checksum.tcm"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(corrupted, "w") as target:
            for name in source.namelist():
                payload = source.read(name)
                if name == "aot_metadata.json":
                    metadata = json.loads(payload)
                    assert metadata["kernel_runtime_affine_arrays"]
                    metadata["array_layout_sha256"] = ""
                    payload = json.dumps(metadata).encode()
                target.writestr(name, payload)
        with Runtime("cpu") as runtime:
            with pytest.raises(AotError, match="layout qualification checksum"):
                runtime.load_module(corrupted)
    with Runtime("cpu" if ti.cfg.arch == ti.cpu else "cuda") as runtime:
        module = runtime.load_module(archive)
        with runtime.dense_snode_group(schema.to_json(), {"N": 37}) as group:
            first = group.member([[0, 0]], "i32")
            neighbor = group.member([[0, i] for i in range(1, 4)], "f32", element_shape=(3,))
            neighbor.write(np.full(37 * 3 * 3, 17, dtype=np.float32))
            with pytest.raises(AotError, match="compiler-proven runtime stride"):
                module.kernel("increment")(first)
            module.kernel("affine")(first)
            np.testing.assert_array_equal(np.frombuffer(first.read(), np.int32), np.arange(37 * 3))
            bound = module.graph("increment").bind(dict(x=first))
            for operation in (bound, bound.prepare):
                with pytest.raises(AotError, match="Strided views require"):
                    operation()
            np.testing.assert_array_equal(np.frombuffer(neighbor.read(), np.float32), np.full(37 * 3 * 3, 17))
    producer.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_plan_reuses_offset_views_without_merging_shapes_or_instances(tmp_path):
    from taichi_forge_runtime.aot import ExecutionPlan
    from taichi_forge_runtime.aot._runtime import NdArray

    @ti.kernel
    def advance(x: ti.types.ndarray(ti.i32, 1)):
        for i in range(x.shape[0]):
            x[i] += 1

    @ti.kernel
    def incompatible(x: ti.types.ndarray(ti.f32, 1)):
        x[0] += 1

    first, second = ti.field(ti.i32), ti.field(ti.i32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, 4).place(first)
    block = builder.dense(ti.i, 8)
    block.place(second)
    schema = core.DenseSNodeSchema.capture(builder.ptr, [(block.ptr, 0, "N")])
    tree = builder.finalize()
    archive = tmp_path / "offset.tcm"
    exported = ti.aot.Module()
    exported.add_kernel(advance)
    exported.add_kernel(incompatible)
    exported.archive(str(archive))

    def step(name, entry="advance"):
        return dict(kind="kernel", entry=entry, arguments=[name])

    plan = ExecutionPlan([step(k) for k in ("all", "all", "prefix", "prefix", "all")])
    with Runtime(ti.cfg.arch.name) as runtime:
        module = runtime.load_module(archive)

        def prepare(n):
            group = runtime.dense_snode_group(schema.to_json(), {"N": n})
            assert group.layout["nodes"][3]["offset"] > 0
            array = group.member([[1, 0]], "i32")
            # The C ABI permits shorter packed descriptors on the same handle.
            prefix = NdArray(array._memory, array.dtype, array._code, (3,), ())
            call = module.prepare_execution(plan, {"all": array, "prefix": prefix})
            return group, array, call

        a, x, old = prepare(7)
        b, y, new = prepare(11)
        with old, new:
            # The first two dispatches validate the same handle. A later
            # projection must still fit its own retained storage window.
            too_long = NdArray(x._memory, x.dtype, x._code, (8,), ())
            with pytest.raises(AotError, match="smaller than its declared shape"):
                module.prepare_execution(plan, {"all": x, "prefix": too_long})
            bad = ExecutionPlan([step("x"), step("x"), step("x", "incompatible")])
            with pytest.raises(AotError, match="dtype or shape"):
                module.prepare_execution(bad, {"x": x})
            old.run()
            new.run()
            np.testing.assert_array_equal(np.frombuffer(x.read(), np.int32), [5] * 3 + [3] * 4)
            a.close()
            with pytest.raises(AotError, match="retired|invalid|live|closed"):
                old.run()
            new.run()
            np.testing.assert_array_equal(np.frombuffer(y.read(), np.int32), [10] * 3 + [6] * 8)
        b.close()
    tree.destroy()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_retire_dense_aliases_after_out_of_order_member_closes():
    schema, producer, _ = _group(7)
    with Runtime(ti.cfg.arch.name) as runtime:
        groups = [runtime.dense_snode_group(schema.to_json(), {"N": 7}) for _ in range(2)]
        # Interleave registrations across owners and grow the memory registry.
        pairs = [[g.member([[0, 0]], "f32") for g in groups] for _ in range(97)]
        for i in (48, 96, 0, 21, 95):
            for member in pairs[i]:
                member.close()
        last = groups[0].member([[0, 0]], "f32")
        last.write(np.full(7, 3, np.float32))
        np.testing.assert_array_equal(pairs[1][0].to_numpy(), np.full(7, 3))
        groups[0].close()
        for stale in (last, pairs[94][0], pairs[1][0]):
            with pytest.raises(AotError, match="retired"):
                stale.read()
        # Release invalidated shells around the still-live sibling's updates.
        for a, b in reversed(pairs):
            a.close()
            if b is not pairs[1][1]:
                b.close()
        last.close()
        survivor = pairs[1][1]
        assert not any(survivor.read())
        survivor.write(np.full(7, 5, np.float32))
        survivor.close()
        fresh = groups[1].member([[0, 0]], "f32")
        np.testing.assert_array_equal(fresh.to_numpy(), np.full(7, 5))
        fresh.close()
        groups[1].close()
        assert not runtime._resources
    producer.destroy()
