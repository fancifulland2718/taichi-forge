"""State-free segmented matching with independent capacities and mutable inputs."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _inputs(p=7, c=8, groups=4):
    return dict(
        previous_ids=ti.ndarray(ti.i32, p),
        previous_offsets=ti.ndarray(ti.i32, groups + 1),
        current_ids=ti.ndarray(ti.i32, c),
        current_offsets=ti.ndarray(ti.i32, groups + 1),
        current_to_previous=ti.ndarray(ti.i32, c),
        previous_to_current=ti.ndarray(ti.i32, p),
        status=ti.ndarray(ti.i32, 1),
        previous_extent=ti.DeviceExtent(p),
        current_extent=ti.DeviceExtent(c),
    )


def _reference(values, bounds):
    return {(g, values[i]): i for g, (start, end) in enumerate(zip(bounds, bounds[1:])) for i in range(start, end)}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_match():
    args = _inputs()
    a = [40, 10, 20, 40, 70, 70, 70]
    b = [10, 50, 40, 40, 70, 70, 70, 70]
    x = [0, 2, 4, 4, 5]
    y = [0, 3, 4, 5, 5]
    hi, lo = 2**31 - 1, -(2**31)
    baseline = (a, x, [5, 0], b, y, [5, 0], 0)
    with closing(ti.graph.GraphBuilder().device_segmented_match(**args).compile()) as graph:
        bound = graph.bind({})
        for old, prev_offsets, prev_state, new, cur_offsets, cur_state, error in (
            baseline,
            (
                [hi, -1, lo, 0, hi, lo, -1],
                [0, 4, 4, 6, 7],
                [7, 0],
                [-1, lo, hi, 0, lo, -1, hi, -1],
                [0, 3, 4, 7, 8],
                [8, 0],
                0,
            ),
            (a, [0, 0, 1, 1, 2], [2, 0], b, [0, 2, 2, 2, 2], [2, 0], 0),
            (a, x, [5, 0], b, [0] * 5, [0, 0], 0),
            (a, [0] * 5, [0, 0], b, y, [5, 0], 0),
            (a, [0] * 5, [0, 0], b, [0] * 5, [0, 0], 0),
            (a, x, [5, 1], b, y, [5, 0], 1),
            (a, x, [5, 0], b, y, [5, -1], 1),
            (a, x, [-1, 0], b, y, [5, 0], 1),
            (a, x, [5, 0], b, y, [-1, 0], 1),
            (a, [0, 2, 4, 4, 8], [8, 0], b, y, [5, 0], 1),
            (a, x, [5, 0], b, [0, 3, 4, 5, 9], [9, 0], 1),
            (a, [1, 2, 4, 4, 5], [5, 0], b, y, [5, 0], 2),
            (a, x, [5, 0], b, [0, -1, 4, 5, 5], [5, 0], 2),
            (a, [0, 2, 1, 4, 5], [5, 0], b, y, [5, 0], 2),
            (a, x, [5, 0], b, [0, 3, hi, 5, 5], [5, 0], 2),
            (a, x, [4, 0], b, y, [5, 0], 2),
            (a, x, [5, 0], b, y, [4, 0], 2),
            (a, [0, 2, 4, 4, 6], [6, 0], b, [0] * 5, [0, 0], 3),
            (a, x, [5, 0], b, [0, 3, 4, 6, 6], [6, 0], 4),
            (a, [0] * 5, [0, 0], b, [0, 3, 4, 6, 6], [6, 0], 4),
            baseline,
        ):
            inputs = [
                (args["previous_ids"], old),
                (args["previous_offsets"], prev_offsets),
                (args["previous_extent"].state, prev_state),
                (args["current_ids"], new),
                (args["current_offsets"], cur_offsets),
                (args["current_extent"].state, cur_state),
            ]
            for array, data in inputs:
                array.from_numpy(np.array(data, np.int32))
            forward, reverse = [-1] * len(new), [-1] * len(old)
            if error == 0:
                previous = _reference(old, prev_offsets)
                current = _reference(new, cur_offsets)
                for key in current.keys() & previous.keys():
                    forward[current[key]] = previous[key]
                    reverse[previous[key]] = current[key]
            for eager in (True, False):
                for key in ("current_to_previous", "previous_to_current", "status"):
                    args[key].fill(77)
                if eager:
                    ti.algorithms.device_segmented_match(**args)
                else:
                    graph.submit(bound).wait()
                assert args["status"].to_numpy().tolist() == [error]
                assert args["current_to_previous"].to_numpy().tolist() == forward
                assert args["previous_to_current"].to_numpy().tolist() == reverse
                for array, data in inputs:
                    assert array.to_numpy().tolist() == data


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_segmented_match_contract():
    args = _inputs(2, 2, 1)
    for match in (ti.algorithms.device_segmented_match, ti.graph.GraphBuilder().device_segmented_match):
        for override in (
            dict(current_ids=args["previous_ids"]),
            dict(previous_offsets=args["current_offsets"]),
            dict(previous_to_current=args["current_to_previous"]),
            dict(current_to_previous=args["previous_extent"].state),
            dict(current_extent=args["previous_extent"]),
            dict(previous_to_current=args["current_ids"]),
            dict(current_offsets=args["current_extent"].state),
        ):
            with pytest.raises(ValueError, match="alias"):
                match(**dict(args, **override))
        for name in args:
            if name.endswith("_extent"):
                with pytest.raises(TypeError, match="DeviceExtent"):
                    match(**dict(args, **{name: args[name].state}))
                with pytest.raises(ValueError, match="capacity"):
                    match(**dict(args, **{name: ti.DeviceExtent(3)}))
            else:
                with pytest.raises(TypeError, match="i32"):
                    match(**dict(args, **{name: ti.ndarray(ti.u32, 2)}))
                with pytest.raises(ValueError, match="capacity|length"):
                    match(**dict(args, **{name: ti.ndarray(ti.i32, 3)}))
        with pytest.raises(TypeError, match="one-dimensional"):
            match(**dict(args, current_ids=ti.ndarray(ti.i32, (2, 1))))
    plans = set()
    for shape in ((2, 2, 1), (3, 2, 1), (2, 3, 1), (2, 2, 2)):
        with closing(ti.graph.GraphBuilder().device_segmented_match(**_inputs(*shape)).compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(plans) == 4
    frozen = ti.graph.GraphBuilder().device_segmented_match(**args).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.algorithms.device_segmented_match(**args)
