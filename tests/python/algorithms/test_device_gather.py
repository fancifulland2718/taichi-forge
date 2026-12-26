"""Eager and Graph gathers must reject a whole frame before any column copy."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _args(n=7, m=4):
    return dict(
        values=(ti.ndarray(ti.i32, n), ti.ndarray(ti.f32, n)),
        indices=ti.ndarray(ti.i32, m),
        output=(ti.ndarray(ti.i32, m), ti.ndarray(ti.f32, m)),
        source_extent=ti.DeviceExtent(n),
        index_extent=ti.DeviceExtent(m),
        output_extent=ti.DeviceExtent(m),
        status=ti.ndarray(ti.i32, 1),
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_gather_frames():
    args = _args()
    points, weights = args["values"]
    points.from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
    weights.from_numpy(np.array([1.5, 3.25, 1.5, -2, 4, 99, 88], np.float32))
    source, table = args["source_extent"].state, args["index_extent"].state
    inputs = points, weights, args["indices"], source, table
    order = [3, 0, 3, 4]
    frames = (
        ([4, 0], [3, 0], order, 0), ([4, 0], [4, 0], order, 2),
        ([5, 0], [4, 0], order, 0), ([4, 0], [3, 0], [3, 0, 3, 2**31 - 1], 0),
        ([4, 0], [4, 0], [3, 0, 3, 2**31 - 1], 2), ([4, 0], [2, 0], [3, -1, 0, 0], 2),
        ([2, 0], [4, 0], [1, 0, 1, 1], 0), ([0, 0], [0, 0], order, 0),
        ([0, 0], [1, 0], order, 2), ([-1, 0], [0, 0], order, 1), ([8, 0], [4, 0], order, 1),
        ([4, 0], [-1, 0], order, 1), ([4, 0], [5, 0], order, 1), ([4, 3], [0, 0], order, 1),
        ([4, 0], [4, 1], order, 1), ([4, 0], [3, 0], order, 0),
    )
    columns = list(args["values"])
    builder = ti.graph.GraphBuilder().device_gather(**dict(args, values=columns))
    columns.clear()  # Recording freezes column order, not the array contents.
    with closing(builder.compile()) as graph:
        bound = graph.bind({})
        for n, m, indices, error in frames:
            source.from_numpy(np.array(n, np.int32))
            table.from_numpy(np.array(m, np.int32))
            args["indices"].from_numpy(np.array(indices, np.int32))
            before = [a.to_numpy() for a in inputs]
            live = [] if error else indices[:m[0]]
            for eager in (True, False):
                for out in args["output"]:
                    out.fill(42)
                args["status"].fill(42)
                if eager:
                    ti.algorithms.device_gather(**args)
                else:
                    graph.submit(bound).wait()
                assert args["status"][0] == error
                np.testing.assert_array_equal(args["output_extent"].state.to_numpy(), [len(live), int(bool(error))])
                for src, out in zip(before, args["output"]):
                    expected = np.zeros(4, src.dtype)
                    expected[:len(live)] = src[live]
                    np.testing.assert_array_equal(out.to_numpy(), expected)
                for original, array in zip(before, inputs):
                    np.testing.assert_array_equal(array.to_numpy(), original)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_single_column_and_wide_values():
    cases = [(ti.u32, np.uint32, 2**32 - 1)]
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if ti.cfg.arch != ti.vulkan or caps.get("spirv_has_int64"):
        cases.extend([(ti.u64, np.uint64, 2**64 - 1), (ti.i64, np.int64, -(2**63))])
        if ti.cfg.arch != ti.vulkan or caps.get("spirv_has_float64"):
            cases.append((ti.f64, np.float64, 1 + 2**-33))
    args = _args(2, 5)
    args["indices"].from_numpy(np.array([1, 1, 0, 1, -1], np.int32))
    args["source_extent"].set(2)
    args["index_extent"].set(4)
    for dtype, host, value in cases:
        src, dst = ti.ndarray(dtype, 2), ti.ndarray(dtype, 5)
        options = dict(args, values=src, output=dst)
        with closing(ti.graph.GraphBuilder().device_gather(**options).compile()) as graph:
            for live, item in ((False, value), (True, value), (True, 7)):
                src.from_numpy(np.array([9, item], host))
                if live:
                    graph.run({})
                else:
                    ti.algorithms.device_gather(**options)
                np.testing.assert_array_equal(dst.to_numpy(), np.array([item, item, 9, item, 0], host))
                assert args["status"][0] == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_gather_rejects_invalid_bindings():
    args = _args(4, 4)
    src, dst = args["values"], args["output"]
    for bad in (
        dict(values=()), dict(output=dst[0]), dict(output=dst[::-1]), dict(indices=ti.ndarray(ti.u32, 4)),
        dict(indices=ti.ndarray(ti.i32, 3)), dict(output=(ti.ndarray(ti.i32, 3), dst[1])),
        dict(values=(src[0], ti.ndarray(ti.f32, (2, 2)))), dict(values=(src[0], ti.ndarray(ti.f32, 3))),
        dict(status=ti.ndarray(ti.i32, 2)), dict(output=(args["indices"], dst[1])),
        dict(values=(src[0], src[0]), output=(dst[0], dst[0])), dict(output=(dst[0], src[1])),
        dict(source_extent=4), dict(source_extent=ti.DeviceExtent(0)), dict(index_extent=ti.DeviceExtent(3)),
        dict(output_extent=ti.DeviceExtent(3)), dict(output_extent=args["index_extent"]),
        dict(source_extent=args["output_extent"]),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.algorithms.device_gather(**dict(args, **bad))
    with closing(ti.graph.GraphBuilder().device_gather(**args).compile()) as graph:
        with pytest.raises(RuntimeError, match="source_bindings"):
            ti.aot.Module().add_execution_plan("unnamed", graph)
