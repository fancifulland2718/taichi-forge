import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("order", ["C", "F"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_nested_real_function_reads_readonly_input(order):
    array = ti.types.ndarray(ti.i32, ndim=2)
    options = ti.types.struct(scale=ti.i32, bias=ti.types.vector(2, ti.i32))

    @ti.real_func
    def read(settings: options, source: array, i: ti.i32, j: ti.i32) -> ti.i32:
        return settings.scale * source[i, j] + settings.bias[1]

    @ti.real_func
    def combine(output: array, settings: options, source: array):
        for i, j in source:
            output[i, j] = read(settings, source, i, j)

    @ti.kernel
    def run(source: array, output: array, settings: options) -> ti.i32:
        combine(output, settings, source)
        return output[1, 1]

    backing = np.array(np.arange(12).reshape(3, 4), dtype=np.int32, order=order)
    source = backing.view()
    source.setflags(write=False)
    output = np.full_like(backing, -1)
    settings = options(scale=2, bias=[1, 3])
    for _ in range(2):
        assert run(source, output, settings) == 2 * backing[1, 1] + 3
        np.testing.assert_array_equal(output, 2 * backing + 3)
        assert not source.flags.writeable
        backing += 10


@pytest.mark.parametrize("order", ["C", "F"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_real_function_write_failure_preserves_state(order):
    array = ti.types.ndarray(ti.i32, ndim=2)
    calls = ti.field(ti.i32, shape=())
    calls[None] = 19

    @ti.real_func
    def update(source: array, output: array):
        output[1, 1] = source[1, 1] + 7

    @ti.kernel
    def run(output: array, source: array):
        calls[None] += 1
        update(source, output)

    source = np.full((3, 2), 4, dtype=np.int32, order=order)
    source.setflags(write=False)
    output = np.full_like(source, 3)
    readonly_output = output.view()
    readonly_output.setflags(write=False)
    with pytest.raises(ti.TaichiRuntimeTypeError, match="read-only"):
        run(readonly_output, source)
    assert calls[None] == 19
    np.testing.assert_array_equal(output, 3)
    np.testing.assert_array_equal(source, 4)
    run(output, source)
    assert calls[None] == 20
    assert output[1, 1] == 11


@test_utils.test(arch=ti.cpu, compile_tier="full", offline_cache=False)
def test_readonly_real_function_preserves_different_layout_aliases():
    array = ti.types.ndarray(ti.i32, ndim=2)

    @ti.real_func
    def read(source: array) -> ti.i32:
        return source[1, 2]

    @ti.kernel
    def run(source: array, output: array) -> ti.i32:
        output[1, 3] += 5
        return read(source)

    output = np.zeros((2, 6), dtype=np.int32, order="F")
    source = output.reshape((3, 4), order="F")
    source.setflags(write=False)
    for expected in (5, 10):
        assert run(source, output) == expected
        assert output[1, 3] == expected
        assert not source.flags.writeable


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_matrix_mmap_through_real_function_and_argpack(tmp_path):
    matrix_array = ti.types.ndarray(ti.types.matrix(2, 3, ti.i32), ndim=1)
    pack_type = ti.types.argpack(source=matrix_array, scale=ti.i32)

    @ti.real_func
    def read(source: matrix_array, index: ti.i32) -> ti.types.matrix(2, 3, ti.i32):
        return source[index]

    @ti.kernel
    def run(increment: ti.template(), args: pack_type, output: matrix_array):
        for i in output:
            output[i] = read(args.source, i) * args.scale + increment

    expected = np.asfortranarray(np.arange(24, dtype=np.int32).reshape(4, 2, 3))
    path = tmp_path / "source.npy"
    np.save(path, expected)
    source = np.load(path, mmap_mode="r")
    output = np.zeros_like(expected)
    args = pack_type(source=source, scale=2)
    for increment in (3, 7):
        run(increment, args, output)
        np.testing.assert_array_equal(output, expected * 2 + increment)
        np.testing.assert_array_equal(source, expected)
        assert not source.flags.writeable


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_reused_function_maps_each_call_site_before_launch():
    array = ti.types.ndarray(ti.i32, ndim=2)

    @ti.real_func
    def copy(source: array, output: array):
        for i, j in source:
            output[i, j] = source[i, j] + 1

    @ti.kernel
    def run(source: array, temporary: array, output: array):
        copy(source, temporary)
        copy(temporary, output)

    source = np.full((3, 2), 4, dtype=np.int32, order="F")
    source.setflags(write=False)
    temporary = np.full_like(source, -1)
    output = np.full_like(source, -2)
    readonly_output = output.view()
    readonly_output.setflags(write=False)
    with pytest.raises(ti.TaichiRuntimeTypeError, match="read-only"):
        run(source, temporary, readonly_output)
    np.testing.assert_array_equal(temporary, -1)
    np.testing.assert_array_equal(output, -2)
    run(source, temporary, output)
    np.testing.assert_array_equal(temporary, 5)
    np.testing.assert_array_equal(output, 6)

    # The same callee can receive one caller argument for both roles. Its read
    # effect must not conceal the write when the summary is merged.
    with pytest.raises(ti.TaichiRuntimeTypeError, match="read-only"):
        run(source, source, output)
    np.testing.assert_array_equal(source, 4)
    np.testing.assert_array_equal(output, 6)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_real_function_effects_keep_graph_call_boundary():
    array = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def copy(source: array, output: array):
        for i in source:
            output[i] = source[i] + 1

    @ti.kernel
    def run(source: array, output: array):
        copy(source, output)

    a = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "a", ti.i32, ndim=1)
    b = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "b", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder(_explicit_map_source_groups=())
    builder.dispatch(run, a, b)
    builder.dispatch(run, b, a)
    graph = builder.compile()
    records = graph._spec.nodes[0].compiled_graph._dispatch_metadata
    for record in records:
        assert not record["opaque"]
        assert not record["elementwise"]
        assert record["synchronization"]
        assert "call" in record["side_effects"]
        assert all(e["footprint"]["pattern"] == "opaque" for e in record["effects"])
    assert not graph._parallel_candidate_report(((0,), (1,))).safe
    left, right = ti.ndarray(ti.i32, 4), ti.ndarray(ti.i32, 4)
    left.fill(3)
    right.fill(0)
    for expected in (5, 7):
        graph.run({"a": left, "b": right})
        np.testing.assert_array_equal(left.to_numpy(), expected)
        np.testing.assert_array_equal(right.to_numpy(), expected - 1)
    graph.close()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_real_function_reads_readonly_input_into_dense_field():
    values = ti.Vector.field(2, ti.i32, shape=3)

    @ti.real_func
    def add(source: ti.types.ndarray(ti.i32, ndim=2), i: ti.i32, j: ti.i32):
        values[i][j] += source[i, j]

    @ti.kernel
    def run(source: ti.types.ndarray(ti.i32, ndim=2)):
        for i, j in source:
            add(source, i, j)

    source = np.asfortranarray(np.arange(6, dtype=np.int32).reshape(3, 2))
    source.setflags(write=False)
    values.fill(10)
    for repeat in (1, 2):
        run(source)
        np.testing.assert_array_equal(values.to_numpy(), 10 + repeat * source)
        assert not source.flags.writeable
