"""Coalesce unsorted per-group contributions without changing the source lists."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils
from tests.python.aot.algorithms.aot_device_segmented_coalesce_probe import check_float, float_cases


def _inputs(n=8, m=6, groups=4, dtype=ti.i32):
    return dict(
        ids=ti.ndarray(ti.i32, n),
        offsets=ti.ndarray(ti.i32, groups + 1),
        values=ti.ndarray(dtype, n),
        unique_ids=ti.ndarray(ti.i32, m),
        output_offsets=ti.ndarray(ti.i32, groups + 1),
        counts=ti.ndarray(ti.i32, m),
        sums=ti.ndarray(dtype, m),
        inverse=ti.ndarray(ti.i32, n),
        status=ti.ndarray(ti.i32, 1),
        extent=ti.DeviceExtent(n),
        output_extent=ti.DeviceExtent(m),
    )


def _results(args):
    data = {
        k: args[k].to_numpy().tolist() for k in ("unique_ids", "output_offsets", "counts", "sums", "inverse", "status")
    }
    data["output_state"] = args["output_extent"].state.to_numpy().tolist()
    return data


def _reference(ids, offsets, values, capacity, error):
    result = dict(
        unique_ids=[0] * capacity,
        output_offsets=[0] * len(offsets),
        counts=[0] * capacity,
        sums=[0] * capacity,
        inverse=[-1] * len(ids),
        status=[error],
        output_state=[0, int(bool(error))],
    )
    if error:
        return result
    lookup = {}
    for g, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        for i in range(begin, end):
            j = lookup.setdefault((g, ids[i]), len(lookup))
            result["unique_ids"][j] = ids[i]
            result["counts"][j] += 1
            result["sums"][j] = (result["sums"][j] + values[i] + 2**31) % 2**32 - 2**31
            result["inverse"][i] = j
        result["output_offsets"][g + 1] = len(lookup)
    result["output_state"][0] = len(lookup)
    return result


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_coalesce():
    args = _inputs()
    hi, lo = 2**31 - 1, -(2**31)
    ids = [hi, -1, hi, lo, lo, hi, 0, 0]
    values = [hi, 11, 1, lo, -1, 7, -1, -2]
    good = [0, 0, 5, 6, 8]
    valid = (ids, [8, 0], good, 0)
    with closing(ti.graph.GraphBuilder().device_segmented_coalesce(**args).compile()) as graph:
        bound = graph.bind({})
        for keys, state, offsets, error in (
            valid,
            ([0, 1, 2, 3, 4, 5, 5, 0], [8, 0], [0, 8, 8, 8, 8], 0),
            (list(range(8)), [8, 0], good, 3),
            (ids, [2, 0], [0, 0, 1, 1, 2], 0),
            (ids, [0, 0], [0] * 5, 0),
            (ids, [0, -1], [0] * 5, 1),
            (ids, [8, 1], good, 1),
            (ids, [-1, 0], good, 1),
            (ids, [9, 0], [0, 0, 5, 6, 9], 1),
            (ids, [8, 0], [1, 1, 5, 6, 8], 2),
            (ids, [8, 0], [0, -1, 5, 6, 8], 2),
            (ids, [8, 0], [0, 6, 5, 6, 8], 2),
            (ids, [8, 0], [0, hi, 5, 6, 8], 2),
            (ids, [7, 0], good, 2),
            valid,
        ):
            inputs = [
                (args["ids"], keys),
                (args["values"], values),
                (args["offsets"], offsets),
                (args["extent"].state, state),
            ]
            for buffer, items in inputs:
                buffer.from_numpy(np.array(items, np.int32))
            expected = _reference(keys, offsets, values, 6, error)
            for eager in (True, False):
                for key in ("unique_ids", "output_offsets", "counts", "sums", "inverse", "status"):
                    args[key].fill(77)
                args["output_extent"].set(7)
                if eager:
                    ti.algorithms.device_segmented_coalesce(**args)
                else:
                    graph.submit(bound).wait()
                assert _results(args) == expected
                for buffer, items in inputs:
                    assert buffer.to_numpy().tolist() == items


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_coalesce_float():
    args = _inputs(6, 3, 2, ti.f32)
    args["ids"].from_numpy(np.array([-1, 42, -1, 42, -1, -1], np.int32))
    args["offsets"].from_numpy(np.array([0, 5, 6], np.int32))
    args["extent"].set(6)
    with closing(ti.graph.GraphBuilder().device_segmented_coalesce(**args).compile()) as graph:
        bound = graph.bind({})
        for values, error in float_cases():
            args["values"].from_numpy(np.array(values, np.float32))
            ti.algorithms.device_segmented_coalesce(**args)
            check_float(_results(args), error)
            graph.submit(bound).wait()
            check_float(_results(args), error)
        # A nonfinite value outside the active prefix is harmless.
        args["extent"].set(5)
        args["offsets"].from_numpy(np.array([0, 5, 5], np.int32))
        args["values"].from_numpy(np.array(values[:-1] + [np.nan], np.float32))
        graph.submit(bound).wait()
        data = _results(args)
        assert data["status"] == [0] and data["output_state"] == [2, 0]
        assert data["sums"] == [0, 0.5, 0] and data["inverse"][-1] == -1


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_segmented_coalesce_contract():
    args = _inputs(2, 2, 1)
    for op in (ti.algorithms.device_segmented_coalesce, ti.graph.GraphBuilder().device_segmented_coalesce):
        for override in (
            dict(ids=args["unique_ids"]),
            dict(offsets=args["output_offsets"]),
            dict(inverse=args["values"]),
            dict(counts=args["sums"]),
            dict(output_extent=args["extent"]),
            dict(inverse=args["extent"].state),
            dict(offsets=args["output_extent"].state),
        ):
            with pytest.raises(ValueError, match="alias"):
                op(**dict(args, **override))
        for name in args:
            if name.endswith("extent"):
                with pytest.raises(TypeError, match="DeviceExtent"):
                    op(**dict(args, **{name: args[name].state}))
                with pytest.raises(ValueError, match="capacity"):
                    op(**dict(args, **{name: ti.DeviceExtent(3)}))
            else:
                with pytest.raises(TypeError, match="i32"):
                    op(**dict(args, **{name: ti.ndarray(ti.u32, 2)}))
                with pytest.raises(ValueError, match="capacity|length"):
                    op(**dict(args, **{name: ti.ndarray(ti.i32, 3)}))
        with pytest.raises(TypeError, match="same dtype"):
            op(**dict(args, sums=ti.ndarray(ti.f32, 2)))
        with pytest.raises(TypeError, match="one-dimensional"):
            op(**dict(args, ids=ti.ndarray(ti.i32, (2, 1))))
    plans = set()
    for shape in ((2, 2, 1), (3, 2, 1), (2, 3, 1), (2, 2, 2), (2, 2, 1, ti.f32)):
        with closing(ti.graph.GraphBuilder().device_segmented_coalesce(**_inputs(*shape)).compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(plans) == 5
    frozen = ti.graph.GraphBuilder().device_segmented_coalesce(**args).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.algorithms.device_segmented_coalesce(**args)
