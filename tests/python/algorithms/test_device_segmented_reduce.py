"""Device partition validation, numerical order and binding contracts."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils
from tests.python.graph.test_graph_reduction_recipe import _require_extrema_capabilities


def _arrays(dtype, capacity, groups):
    return dict(
        values=ti.ndarray(dtype, capacity),
        offsets=ti.ndarray(ti.i32, groups + 1),
        output=ti.ndarray(dtype, groups),
        status=ti.ndarray(ti.i32, 1),
        extent=ti.DeviceExtent(capacity),
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_partition_recovery():
    args = _arrays(ti.f32, 7, 4)
    slots = ti.ndarray(ti.i32, 4)
    data = np.array([3.25, 4, 1.5, 1.5, -2, 999, -999], np.float32)
    args["values"].from_numpy(data)
    full, short = [0, 2, 4, 5, 5], [0, 0, 0, 1, 3]
    frames = (
        (full, [5, 0], 0), (short, [3, 0], 0), ([0] * 5, [0, 0], 0),
        ([1, 2, 4, 5, 5], [5, 0], 2), ([0, 2, 4, 3, 5], [5, 0], 2),
        ([0, 2, 4, 2**31 - 1, 5], [5, 0], 2), ([0, -1, 4, 5, 5], [5, 0], 2),
        (full, [4, 0], 2), (full, [-1, 0], 1), (full, [8, 0], 1),
        (full, [5, 7], 1), (full, [5, 0], 0),
    )
    for op in ("sum", "max"):
        options = dict(args, op=op, indices=slots if op == "max" else None)
        builder = ti.graph.GraphBuilder().device_segmented_reduce(**options)
        with closing(builder.compile()) as graph:
            bound = graph.bind({})
            for offsets, state, error in frames:
                args["offsets"].from_numpy(np.array(offsets, np.int32))
                args["extent"].state.from_numpy(np.array(state, np.int32))
                rows = [data[a:b].tolist() if not error else [] for a, b in zip(offsets, offsets[1:])]
                expected = [sum(row) if op == "sum" else max(row, default=np.nan) for row in rows]
                for live in (False, True):
                    args["status"].fill(42)
                    args["output"].fill(42)
                    slots.fill(42)
                    if live:
                        graph.submit(bound).wait()
                    else:
                        ti.algorithms.device_segmented_reduce(**options)
                    assert args["status"][0] == error
                    np.testing.assert_array_equal(args["output"].to_numpy(), expected)
                    if op == "max":
                        indices = [a + row.index(max(row)) if row else -1 for a, row in zip(offsets, rows)]
                        np.testing.assert_array_equal(slots.to_numpy(), indices)
                    np.testing.assert_array_equal(args["offsets"].to_numpy(), offsets)
                    np.testing.assert_array_equal(args["extent"].state.to_numpy(), state)
                    np.testing.assert_array_equal(args["values"].to_numpy(), data)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("dtype,host", [(ti.f32, np.float32), (ti.f64, np.float64)])
def test_device_extremum_order(dtype, host):
    _require_extrema_capabilities(dtype)
    args = _arrays(dtype, 10, 5)
    args["extent"].set(9)
    args["offsets"].from_numpy(np.array([0, 3, 5, 7, 7, 9], np.int32))
    data = [np.nan, 0.0, -0.0, np.nan, np.nan, np.inf, np.inf, -np.inf, -np.inf, 7]
    args["values"].from_numpy(np.array(data, host))
    for op, pos in (("min", 2), ("max", 1)):
        slots = ti.ndarray(ti.i32, 5)
        for indices in (slots, None):
            ti.algorithms.device_segmented_reduce(**args, op=op, indices=indices)
            result = args["output"].to_numpy()
            np.testing.assert_array_equal(result, [data[pos], np.nan, np.inf, np.nan, -np.inf])
            assert np.signbit(result[0]) == (op == "min")
            assert args["status"][0] == 0
            if indices is not None:
                np.testing.assert_array_equal(slots.to_numpy(), [pos, -1, 5, -1, 7])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("dtype,host", [(ti.i32, np.int32), (ti.u32, np.uint32), (ti.i64, np.int64), (ti.u64, np.uint64)])
def test_integer_identities_and_wrap(dtype, host):
    _require_extrema_capabilities(dtype)
    info = np.iinfo(host)
    args = _arrays(dtype, 5, 4)
    args["extent"].set(5)
    args["offsets"].from_numpy(np.array([0, 2, 2, 3, 5], np.int32))
    args["values"].from_numpy(np.array([info.max, 1, info.max, info.min, info.min], host))
    ti.algorithms.device_segmented_reduce(**args)
    np.testing.assert_array_equal(args["output"].to_numpy(), np.array([info.min, 0, info.max, 0], host))
    for op, expected, origins in (
        ("min", [1, info.max, info.max, info.min], [1, -1, 2, 3]),
        ("max", [info.max, info.min, info.max, info.min], [0, -1, 2, 3]),
    ):
        slots = ti.ndarray(ti.i32, 4)
        ti.algorithms.device_segmented_reduce(**args, op=op, indices=slots)
        np.testing.assert_array_equal(args["output"].to_numpy(), np.array(expected, host))
        np.testing.assert_array_equal(slots.to_numpy(), origins)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_single_segment():
    args = _arrays(ti.i32, 4, 1)
    args["values"].from_numpy(np.array([3, 7, 1, 9], np.int32))
    with closing(ti.graph.GraphBuilder().device_segmented_reduce(**args).compile()) as graph:
        for n, expected in ((4, 20), (0, 0), (2, 10)):
            args["extent"].set(n)
            args["offsets"].from_numpy(np.array([0, n], np.int32))
            graph.run({})
            assert args["status"][0] == 0 and args["output"][0] == expected


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_segmented_reduce_contracts():
    args = _arrays(ti.i32, 2, 2)
    for bad in (
        dict(op="mean"), dict(indices=ti.ndarray(ti.i32, 2)), dict(op="max", indices=args["output"]),
        dict(op="min", indices=ti.ndarray(ti.i32, 1)), dict(op="max", indices=ti.ndarray(ti.u32, 2)),
        dict(values=args["output"]), dict(output=args["extent"].state), dict(values=ti.ndarray(ti.i32, 3)),
        dict(extent=ti.DeviceExtent(0)), dict(extent=2), dict(status=ti.ndarray(ti.i32, 2)),
        dict(output=ti.ndarray(ti.u32, 2)), dict(offsets=ti.ndarray(ti.u32, 3)),
        dict(offsets=ti.ndarray(ti.i32, 4)), dict(values=ti.ndarray(ti.i32, (2, 1))),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.algorithms.device_segmented_reduce(**dict(args, **bad))
    with closing(ti.graph.GraphBuilder().device_segmented_reduce(**args).compile()) as graph:
        with pytest.raises(RuntimeError, match="source_bindings"):
            ti.aot.Module().add_execution_plan("missing", graph)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("dtype,host", [(ti.f32, np.float32), (ti.f64, np.float64)])
def test_device_segmented_statistics(dtype, host):
    _require_extrema_capabilities(dtype)
    a = _arrays(dtype, 7, 4)
    a["values"].from_numpy(np.array([3, -4, 1, 2, 6, np.nan, 99], host))
    for op, expected, empty in (
        ("mean", [-0.5, np.nan, 3, np.nan], np.nan),
        ("sum_sq", [25, 0, 41, np.nan], 0),
    ):
        for error in (0, 1, 2, 0):
            a["extent"].state.from_numpy(np.array([6, int(error == 1)], np.int32))
            a["offsets"].from_numpy(np.array([0, 2, 7 if error == 2 else 2, 5, 6], np.int32))
            ti.algorithms.device_segmented_reduce(**a, op=op)
            assert a["status"][0] == error
            np.testing.assert_array_equal(a["output"].to_numpy(), [empty] * 4 if error else expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_record_sum():
    for shape in ((3,), (2, 3)):
        element = ti.types.vector(3, ti.f32) if len(shape) == 1 else ti.types.matrix(2, 3, ti.f32)
        a = _arrays(element, 7, 3)
        x = np.arange(7 * np.prod(shape), dtype=np.float32).reshape(7, *shape)
        x[:3, 0] = np.array([2**24, 1, -(2**24)], np.float32).reshape(3, *([1] * (len(shape) - 1)))
        a["values"].from_numpy(x)
        a["extent"].set(5)
        expected = np.stack([x[0] + x[1] + x[2], np.zeros_like(x[0]), x[3] + x[4]])
        for end in (3, 6, 3):
            a["offsets"].from_numpy(np.array([0, end, end, 5], np.int32))
            ti.algorithms.device_segmented_reduce(**a)
            assert a["status"][0] == (0 if end == 3 else 2)
            np.testing.assert_array_equal(a["output"].to_numpy(), expected if end == 3 else np.zeros_like(expected))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_integer_squares():
    a = _arrays(ti.u32, 3, 2)
    a["values"].from_numpy(np.array([2**16, 3, 2**32 - 1], np.uint32))
    a["extent"].set(3)
    a["offsets"].from_numpy(np.array([0, 2, 3], np.int32))
    ti.algorithms.device_segmented_reduce(**a, op="sum_sq")
    assert a["status"][0] == 0
    np.testing.assert_array_equal(a["output"].to_numpy(), [9, 1])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_segmented_statistics_contracts():
    a = _arrays(ti.f32, 5, 2)
    for op in ("mean", "sum_sq"):
        with pytest.raises(ValueError, match="Indices"):
            ti.algorithms.device_segmented_reduce(**a, op=op, indices=ti.ndarray(ti.i32, 2))
    vector = _arrays(ti.types.vector(2, ti.f32), 5, 2)
    for bad in (dict(output=a["output"]), dict(output=ti.Vector.ndarray(3, ti.f32, 2)), dict(op="mean")):
        with pytest.raises(TypeError):
            ti.algorithms.device_segmented_reduce(**dict(vector, **bad))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_segmented_statistics_reuse_with_changing_layout():
    runtime = ti.lang.impl.get_runtime()
    # A large payload can select the parallel CPU loop even for a few groups.
    for groups, capacity in ((3, 8), (129, 131), (5, 32769), (4097, 4097), (1, 1)):
        args = _arrays(ti.f32, capacity, groups)
        args["extent"].set(groups)
        data = np.arange(1, capacity + 1, dtype=np.float32)
        args["values"].from_numpy(data)
        args["offsets"].from_numpy(np.arange(groups + 1, dtype=np.int32))
        before = runtime.get_num_compiled_functions()
        for op in ("mean", "sum_sq"):
            ti.algorithms.device_segmented_reduce(**args, op=op)
            assert args["status"][0] == 0
            expected = data[:groups]
            np.testing.assert_array_equal(args["output"].to_numpy(), expected if op == "mean" else expected**2)
        if groups != 3 and not (ti.cfg.arch == ti.cpu and capacity == 32769):
            assert runtime.get_num_compiled_functions() == before


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_parallel_extrema_reuse_with_short_active_prefix():
    runtime = ti.lang.impl.get_runtime()
    # Capacity selects a large schedule, while only three rows have payload.
    for groups in (2048, 2049, 4097):
        capacity = groups * 64
        args = _arrays(ti.f32, capacity, groups)
        slots = ti.ndarray(ti.i32, groups)
        args["extent"].set(7)
        offsets = np.full(groups + 1, 5, np.int32)
        offsets[:2] = [0, 3]
        offsets[-1] = 7
        data = np.full(capacity, np.nan, np.float32)
        data[:7] = [np.nan, 0.0, -0.0, np.nan, np.nan, -3.0, -3.0]
        args["values"].from_numpy(data)
        args["offsets"].from_numpy(offsets)
        before = runtime.get_num_compiled_functions()
        ti.algorithms.device_segmented_reduce(**args, op="min", indices=slots)
        if groups != 2048:
            assert runtime.get_num_compiled_functions() == before
        assert args["status"][0] == 0
        result = args["output"].to_numpy()
        assert result[0] == 0 and np.signbit(result[0])
        assert np.isnan(result[1:-1]).all() and result[-1] == -3.0
        indices = np.full(groups, -1, np.int32)
        indices[[0, -1]] = [2, 5]
        np.testing.assert_array_equal(slots.to_numpy(), indices)
