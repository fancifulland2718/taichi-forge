"""Exercise independent target and contribution extents without rebinding."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _args(m=5, n=4):
    return dict(
        values=(ti.ndarray(ti.i32, m), ti.ndarray(ti.f32, m)),
        indices=ti.ndarray(ti.i32, m),
        output=(ti.ndarray(ti.i32, n), ti.ndarray(ti.f32, n)),
        contribution_extent=ti.DeviceExtent(m),
        target_extent=ti.DeviceExtent(n),
        output_extent=ti.DeviceExtent(n),
        status=ti.ndarray(ti.i32, 1),
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scatter_sum_frames():
    args = _args()
    counts, weights = args["values"]
    counts.from_numpy(np.array([2, -1, 3, 7, -5], np.int32))
    weights.from_numpy(np.array([0.1, 0.2, 0.3, -1.2, 2.4], np.float32))
    records, targets = args["contribution_extent"].state, args["target_extent"].state
    inputs = counts, weights, args["indices"], records, targets
    table = [1, 0, 1, 2, -1]
    frames = (
        ([3, 0], [2, 0], table, 0), ([4, 0], [2, 0], table, 2), ([4, 0], [3, 0], table, 0),
        ([5, 0], [4, 0], table, 2), ([5, 0], [1, 0], [0] * 5, 0),
        ([1, 0], [2, 0], [2**31 - 1, 0, 0, 0, 0], 2),
        ([0, 0], [4, 0], table, 0), ([0, 0], [0, 0], table, 0), ([1, 0], [0, 0], table, 2),
        ([-1, 0], [2, 0], table, 1), ([0, 0], [-1, 0], table, 1),
        ([6, 0], [2, 0], table, 1), ([0, 0], [5, 0], table, 1),
        ([4, 1], [2, 0], table, 1), ([0, 0], [3, 9], table, 1), ([3, 0], [2, 0], table, 0),
    )
    outputs = list(args["output"])
    builder = ti.graph.GraphBuilder().device_scatter_sum(**dict(args, output=outputs))
    outputs.clear()
    with closing(builder.compile()) as graph:
        bound = graph.bind({})
        for m, n, indices, error in frames:
            records.from_numpy(np.array(m, np.int32))
            targets.from_numpy(np.array(n, np.int32))
            args["indices"].from_numpy(np.array(indices, np.int32))
            before = [a.to_numpy() for a in inputs]
            for eager in (True, False):
                for array in args["output"]:
                    array.fill(42)
                args["status"].fill(42)
                if eager:
                    ti.algorithms.device_scatter_sum(**args)
                else:
                    graph.submit(bound).wait()
                assert args["status"][0] == error
                expected_state = [0, 1] if error else [n[0], 0]
                np.testing.assert_array_equal(args["output_extent"].state.to_numpy(), expected_state)
                for src, dst in zip(before, args["output"]):
                    expected = np.zeros(4, src.dtype)
                    if not error:
                        np.add.at(expected, indices[:m[0]], src[:m[0]])
                    np.testing.assert_array_equal(dst.to_numpy(), expected)
                for original, array in zip(before, inputs):
                    np.testing.assert_array_equal(array.to_numpy(), original)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scatter_sum_single_column_order_and_precision():
    cases = [
        (ti.f32, np.float32, [2**24, 1, -(2**24)], 0),
        (ti.i32, np.int32, [2**31 - 2, 1, -1], 2**31 - 2),
        (ti.u32, np.uint32, [2**32 - 3, 1, 1], 2**32 - 1),
    ]
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if ti.cfg.arch != ti.vulkan or caps.get("spirv_has_int64"):
        cases.extend([
            (ti.i64, np.int64, [-(2**63) + 2, -1, -1], -(2**63)),
            (ti.u64, np.uint64, [2**64 - 3, 1, 1], 2**64 - 1),
        ])
        if ti.cfg.arch != ti.vulkan or caps.get("spirv_has_float64"):
            cases.append((ti.f64, np.float64, [1, 2**-33, -1], 2**-33))
    args = _args(3, 2)
    args["indices"].fill(1)
    args["contribution_extent"].set(3)
    args["target_extent"].set(2)
    for dtype, host, values, total in cases:
        src, dst = ti.ndarray(dtype, 3), ti.ndarray(dtype, 2)
        src.from_numpy(np.array(values, host))
        options = dict(args, values=src, output=dst)
        with closing(ti.graph.GraphBuilder().device_scatter_sum(**options).compile()) as graph:
            ti.algorithms.device_scatter_sum(**options)
            np.testing.assert_array_equal(dst.to_numpy(), np.array([0, total], host))
            graph.run({})
            np.testing.assert_array_equal(dst.to_numpy(), np.array([0, total], host))
            assert args["status"][0] == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_scatter_sum_rejects_bad_layout_before_writes():
    args = _args(4, 4)
    src, dst = args["values"], args["output"]
    dst[0].fill(42)
    for bad in (
        dict(values=[]), dict(output=dst[0]), dict(output=dst[::-1]),
        dict(values=(src[0], ti.ndarray(ti.f32, 3))), dict(values=(src[0], ti.ndarray(ti.f32, (2, 2)))),
        dict(indices=ti.ndarray(ti.u32, 4)), dict(indices=ti.ndarray(ti.i32, 3)),
        dict(status=ti.ndarray(ti.i32, 2)), dict(output=(dst[0], ti.ndarray(ti.f32, 3))),
        dict(indices=src[0]), dict(indices=dst[0]), dict(output=(dst[0], src[1])),
        dict(values=(src[0], src[0])), dict(output=(dst[0], dst[0]), values=(src[0], ti.ndarray(ti.i32, 4))),
        dict(target_extent=args["contribution_extent"]), dict(output_extent=args["target_extent"]),
        dict(output_extent=ti.DeviceExtent(3)), dict(contribution_extent=ti.DeviceExtent(0)),
        dict(target_extent=ti.DeviceExtent(0)), dict(contribution_extent=4),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.algorithms.device_scatter_sum(**dict(args, **bad))
    assert dst[0].to_numpy().tolist() == [42] * 4
    with closing(ti.graph.GraphBuilder().device_scatter_sum(**args).compile()) as graph:
        with pytest.raises(RuntimeError, match="source_bindings"):
            ti.aot.Module().add_execution_plan("unnamed", graph)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scatter_extrema_frames():
    args = _args(7, 5)
    labels, weights = args["values"]
    labels.from_numpy(np.array([-4, 1, 2, -2, 0, 8, 9], np.int32))
    weights.from_numpy(np.array([np.nan, 0, -0., 1, 3, np.nan, 8], np.float32))
    args["indices"].from_numpy(np.array([0, 1, 1, 0, 0, 2, 5], np.int32))
    args["target_extent"].set(4)
    bounds = np.iinfo(np.int32)
    for fn, empty, labels_expected, weights_expected in (
        (ti.algorithms.device_scatter_min, bounds.max, [-4, 1, 8, bounds.max, 0], [1, -0., np.nan, np.nan, 0]),
        (ti.algorithms.device_scatter_max, bounds.min, [0, 2, 8, bounds.min, 0], [3, 0., np.nan, np.nan, 0]),
    ):
        for n, flag, code in ((6, 0, 0), (7, 0, 2), (0, 0, 0), (6, 1, 1), (6, 0, 0)):
            args["contribution_extent"].state.from_numpy(np.array([n, flag], np.int32))
            fn(**args)
            assert args["status"][0] == code
            np.testing.assert_array_equal(args["output_extent"].state.to_numpy(), [0, 1] if code else [4, 0])
            ints, floats = (x.to_numpy() for x in args["output"])
            if code:
                np.testing.assert_array_equal(ints, np.zeros(5))
                np.testing.assert_array_equal(floats, np.zeros(5))
            elif n == 0:
                np.testing.assert_array_equal(ints, [empty] * 4 + [0])
                np.testing.assert_array_equal(floats, [np.nan] * 4 + [0])
            else:
                np.testing.assert_array_equal(ints, labels_expected)
                np.testing.assert_array_equal(floats, weights_expected)
                assert np.signbit(floats[1]) == np.signbit(weights_expected[1])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_scatter_extrema_validate_columns_before_writes():
    args = _args()
    dst = args["output"][0]
    dst.fill(77)
    args["values"] = (args["values"][0], ti.Vector.ndarray(2, ti.f32, 5))
    args["output"] = (dst, ti.Vector.ndarray(2, ti.f32, 4))
    for fn in (ti.algorithms.device_scatter_min, ti.algorithms.device_scatter_max):
        with pytest.raises(TypeError, match="scalar"):
            fn(**args)
        np.testing.assert_array_equal(dst.to_numpy(), [77] * 4)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scatter_extrema_reuse_with_changing_contributions():
    runtime = ti.lang.impl.get_runtime()
    for m in (4, 129, 2):
        args = _args(m, 2)
        args["contribution_extent"].set(m)
        args["target_extent"].set(2)
        args["indices"].from_numpy(np.arange(m, dtype=np.int32) % 2)
        for column in args["values"]:
            column.from_numpy(np.arange(m, dtype=np.int32 if column.dtype == ti.i32 else np.float32))
        before = runtime.get_num_compiled_functions()
        for fn, expected in (
            (ti.algorithms.device_scatter_min, [0, 1]),
            (ti.algorithms.device_scatter_max, [m - 2 + m % 2, m - 1 - m % 2]),
        ):
            fn(**args)
            assert args["status"][0] == 0
            for column in args["output"]:
                np.testing.assert_array_equal(column.to_numpy(), expected)
        if m != 4:
            assert runtime.get_num_compiled_functions() == before
