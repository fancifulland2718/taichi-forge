import gc

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.lang.exception import TaichiRuntimeError
from tests import test_utils
from taichi_forge.lang import impl


def test_clear_without_program_does_not_collect_the_process_heap(monkeypatch):
    runtime = impl.PyTaichi()
    with monkeypatch.context() as patch:
        patch.setattr(gc, "collect", lambda: pytest.fail("An empty runtime has no native owners to retire"))
        runtime.clear()


@test_utils.test(arch=[ti.vulkan])
def test_reset_invalidates_live_runtime_wrappers():
    arr = ti.ndarray(ti.i32, shape=32)
    arr.fill(7)
    vec = ti.Vector.ndarray(2, ti.f32, shape=8)
    vec.fill([1.0, 2.0])
    tex = ti.Texture(ti.Format.rgba8, (8, 8))
    pack_type = ti.types.argpack(a=ti.i32, b=ti.f32)
    pack = pack_type(a=1, b=2.0)

    ti.reset()
    del arr, vec, tex, pack
    gc.collect()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_reset_rejects_sparse_matrix_and_keeps_native_owner_alive():
    row_offsets_host = np.asarray([0, 1], dtype=np.int32)
    column_indices_host = np.asarray([0], dtype=np.int32)
    values_host = np.eye(2, dtype=np.float32).reshape(-1)
    row_offsets = ti.ndarray(ti.i32, shape=2)
    column_indices = ti.ndarray(ti.i32, shape=1)
    values = ti.ndarray(ti.f32, shape=4)
    row_offsets.from_numpy(row_offsets_host)
    column_indices.from_numpy(column_indices_host)
    values.from_numpy(values_host)
    prog = impl.get_runtime().prog
    arch = impl.current_cfg().arch
    try:
        if arch == ti.cpu:
            core = prog._create_cpu_bsr_matrix(
                1, 1, 2, row_offsets.arr, column_indices.arr, values.arr
            )
        elif arch == ti.cuda:
            core = prog._create_cuda_bsr_matrix(
                1, 1, 2, row_offsets.arr, column_indices.arr, values.arr
            )
        else:
            core = prog._create_vulkan_bsr_matrix(
                1, 1, 2, row_offsets.arr, column_indices.arr, values.arr
            )
    except RuntimeError as exc:
        if arch == ti.cuda and "does not support generic BSR SpMV" in str(
            exc
        ):
            pytest.skip("loaded cuSPARSE provider lacks generic BSR SpMV")
        raise
    matrix = ti.linalg.SparseMatrix(sm=core)
    del core

    ti.reset()
    ti.init(arch=arch)
    with pytest.raises(
        TaichiRuntimeError,
        match="SparseMatrix cannot be used after its Taichi runtime has been reset",
    ):
        matrix._debug_runtime_stats()

    del matrix
    gc.collect()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_reset_keeps_shared_sparse_pattern_owner_alive_and_rejects_rebind():
    row_offsets = ti.ndarray(ti.i32, shape=2)
    column_indices = ti.ndarray(ti.i32, shape=1)
    values = ti.ndarray(ti.f32, shape=4)
    row_offsets.from_numpy(np.asarray([0, 1], dtype=np.int32))
    column_indices.from_numpy(np.asarray([0], dtype=np.int32))
    values.from_numpy(np.eye(2, dtype=np.float32).reshape(-1))
    prog = impl.get_runtime().prog
    arch = impl.current_cfg().arch
    pattern = prog._create_bsr_pattern(
        1, 1, 2, row_offsets.arr, column_indices.arr
    )
    try:
        core = prog._create_bsr_matrix_from_pattern(pattern, values.arr)
    except RuntimeError as exc:
        if arch == ti.cuda and "does not support generic BSR SpMV" in str(
            exc
        ):
            pytest.skip("loaded cuSPARSE provider lacks generic BSR SpMV")
        raise
    matrix = ti.linalg.SparseMatrix(sm=core)
    del core
    pattern_id = pattern._debug_runtime_stats()["identity"]["pattern_id"]

    ti.reset()
    ti.init(arch=arch)
    with pytest.raises(
        TaichiRuntimeError,
        match="SparseMatrix cannot be used after its Taichi runtime has been reset",
    ):
        matrix._debug_runtime_stats()
    assert (
        pattern._debug_runtime_stats()["identity"]["pattern_id"]
        == pattern_id
    )
    assert pattern._debug_runtime_stats()["lifecycle"][
        "operator_references"
    ] == 1

    new_values = ti.ndarray(ti.f32, shape=4)
    new_values.from_numpy(np.eye(2, dtype=np.float32).reshape(-1))
    with pytest.raises(RuntimeError, match="same Program"):
        impl.get_runtime().prog._create_bsr_matrix_from_pattern(
            pattern, new_values.arr
        )

    del matrix
    gc.collect()
    assert pattern._debug_runtime_stats()["lifecycle"]["operator_references"] == 0
    del pattern
    gc.collect()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_reset_rejects_public_sparse_pattern_and_matrix():
    row_offsets = ti.ndarray(ti.i32, shape=2)
    column_indices = ti.ndarray(ti.i32, shape=1)
    values = ti.ndarray(ti.f32, shape=4)
    row_offsets.from_numpy(np.asarray([0, 1], dtype=np.int32))
    column_indices.from_numpy(np.asarray([0], dtype=np.int32))
    values.from_numpy(np.eye(2, dtype=np.float32).reshape(-1))
    arch = impl.current_cfg().arch
    pattern = ti.linalg.SparsePattern.bsr(1, 1, 2, row_offsets, column_indices)
    try:
        matrix = pattern.matrix(values)
    except RuntimeError as exc:
        if arch == ti.cuda and "does not support generic BSR SpMV" in str(exc):
            pytest.skip("loaded cuSPARSE provider lacks generic BSR SpMV")
        raise

    ti.reset()
    ti.init(arch=arch)
    with pytest.raises(
        TaichiRuntimeError,
        match="SparsePattern cannot be used after its Taichi runtime has been reset",
    ):
        pattern._debug_runtime_stats()
    new_values = ti.ndarray(ti.f32, shape=4)
    with pytest.raises(
        TaichiRuntimeError,
        match="SparsePattern cannot be used after its Taichi runtime has been reset",
    ):
        pattern.matrix(new_values)
    with pytest.raises(
        TaichiRuntimeError,
        match="SparseMatrix cannot be used after its Taichi runtime has been reset",
    ):
        matrix.update_values(new_values)

    del matrix, pattern
    gc.collect()


@test_utils.test(
    arch=[ti.cpu, ti.cuda, ti.vulkan],
    offline_cache=False,
)
def test_reset_rejects_matrix_free_graph_adapter_before_native_access():
    size = 4
    topology = ti.ndarray(ti.i32, shape=size)
    numeric = ti.ndarray(ti.f32, shape=size)
    input_array = ti.ndarray(ti.f32, shape=size)
    topology.from_numpy(np.arange(size, dtype=np.int32))
    numeric.from_numpy(np.asarray([2.0, 3.0, 4.0, 5.0], dtype=np.float32))
    input_array.from_numpy(
        np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    )

    @ti.kernel
    def apply_diagonal(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    sym_active_size = ti.graph.Arg(
        ti.graph.ArgKind.SCALAR, "active_size", ti.i32
    )
    sym_topology = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "topology", ti.i32, ndim=1
    )
    sym_numeric = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "numeric", ti.f32, ndim=1
    )
    sym_input = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "input", ti.f32, ndim=1
    )
    sym_output = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=1
    )
    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        apply_diagonal,
        sym_active_size,
        sym_topology,
        sym_numeric,
        sym_input,
        sym_output,
    )
    graph = builder.compile()
    prog = impl.get_runtime().prog
    arch = impl.current_cfg().arch
    core = prog._create_compiled_graph_linear_operator(
        graph._compiled_graph,
        size,
        1,
        1,
        {"active_size": size},
        {"topology": topology.arr},
        {"numeric": numeric.arr},
        {},
    )
    operator = ti.linalg.SparseMatrix(sm=core)
    contract = operator._get_format_contract()
    assert contract["identity"]["storage_format"] == "matrix_free_graph"
    assert contract["pattern"]["ownership"] == "typed_operator_snapshot"
    assert not contract["pattern"]["canonical_compressed_indices"]
    assert contract["pattern"][
        "numeric_update_requires_complete_typed_role_set"
    ]
    assert contract["operations"]["ndarray_spmv"]
    assert not contract["operations"]["value_update"]
    assert not contract["operations"]["public_cg"]
    assert contract["constraints"]["matrix_free_provider_private"]

    result = operator @ input_array
    ti.sync()
    np.testing.assert_array_equal(
        result.to_numpy(),
        np.asarray([2.0, 6.0, 12.0, 20.0], dtype=np.float32),
    )
    with pytest.raises(
        TaichiRuntimeError,
        match="operation 'public_cg'.*matrix_free_graph",
    ):
        ti.linalg.SparseCG(operator, input_array)

    ti.reset()
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    replacement_input = ti.ndarray(ti.f32, shape=size)
    replacement_output = ti.ndarray(ti.f32, shape=size)
    replacement_input.fill(1.0)
    replacement_output.fill(23.0)
    with pytest.raises(
        TaichiRuntimeError,
        match="SparseMatrix cannot be used after its Taichi runtime has been reset",
    ):
        operator @ replacement_input
    with pytest.raises(RuntimeError, match="requires its owning Program"):
        core.spmv(
            impl.get_runtime().prog,
            replacement_input.arr,
            replacement_output.arr,
        )
    ti.sync()
    np.testing.assert_array_equal(
        replacement_output.to_numpy(),
        np.full(size, 23.0, dtype=np.float32),
    )

    del operator, core, result, graph
    del topology, numeric, input_array
    gc.collect()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_reset_retires_inflight_argpack():
    sink = ti.field(ti.i32, shape=())
    pack_type = ti.types.argpack(value=ti.i32)
    pack = pack_type(value=9)

    @ti.kernel
    def consume(value: pack_type):
        sink[None] += value.value

    consume(pack)
    arch = impl.current_cfg().arch
    ti.reset()

    # A new Program may reuse native addresses, but an invalidated Python view
    # must fail before it can resolve against that Program's registry.
    ti.init(arch=arch)

    @ti.kernel
    def consume_after_reset(value: pack_type) -> ti.i32:
        return value.value

    with pytest.raises(
        ti.TaichiRuntimeError,
        match="Cannot submit an ArgPack after its Taichi runtime has been reset",
    ):
        consume_after_reset(pack)
    del pack
    gc.collect()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_reset_rejects_invalidated_ndarray_submission():
    arr = ti.ndarray(ti.i32, shape=1)
    arr.fill(9)
    arch = impl.current_cfg().arch
    ti.reset()
    ti.init(arch=arch)

    @ti.kernel
    def consume_after_reset(value: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        value[0] += 1

    with pytest.raises(
        ti.TaichiRuntimeError,
        match="Cannot submit an Ndarray after its Taichi runtime has been reset",
    ):
        consume_after_reset(arr)
    del arr
    gc.collect()


@test_utils.test(arch=[ti.vulkan])
def test_reset_rejects_invalidated_texture_submission():
    tex = ti.Texture(ti.Format.rgba8, (1, 1))
    ti.reset()
    ti.init(arch=ti.vulkan)

    @ti.kernel
    def consume_after_reset(
        value: ti.types.rw_texture(
            num_dimensions=2, fmt=ti.Format.rgba8, lod=0
        ),
    ):
        value.store(ti.Vector([0, 0]), ti.Vector([1.0, 0.0, 0.0, 1.0]))

    with pytest.raises(
        ti.TaichiRuntimeError,
        match="Cannot submit a Texture after its Taichi runtime has been reset",
    ):
        consume_after_reset(tex)
    del tex
    gc.collect()
