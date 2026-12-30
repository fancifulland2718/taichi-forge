"""Mutable device offsets, checked integer prefixes and whole-frame failure recovery."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("dtype,host", [(ti.i32, np.int32), (ti.u32, np.uint32)], ids=["i32", "u32"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_segmented_scan(dtype, host):
    values, output, totals = (ti.ndarray(dtype, n) for n in (7, 7, 4))
    offsets, status = ti.ndarray(ti.i32, 5), ti.ndarray(ti.i32, 1)
    extent = ti.DeviceExtent(7)
    args = (values, offsets, output, totals, status)
    low, high = np.iinfo(host).min, np.iinfo(host).max
    full = [0, 2, 4, 5, 5]
    short = [0, 0, 0, 1, 3]
    first = [1, 2, 2, 3, 4, high, high]
    modes = set()
    for inclusive, limit in ((False, None), (True, None), (False, 5), (True, 5)):
        kwargs = dict(extent=extent, inclusive=inclusive, segment_capacity=limit)
        builder = ti.graph.GraphBuilder().device_segmented_scan(*args, **kwargs)
        with closing(builder.compile()) as graph:
            modes.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
            cases = [
                (full, [5, 0], first, 0),
                (short, [3, 0], [4, 2, 3, high, high, high, high], 0),
                ([0] * 5, [0, 0], first, 0),
                ([1, 2, 4, 5, 5], [5, 0], first, 2),
                ([0, -1, 4, 5, 5], [5, 0], first, 2),
                ([0, 3, 2, 5, 5], [5, 0], first, 2),
                ([0, 2, 2**31 - 1, 5, 5], [5, 0], first, 2),
                (full, [4, 0], first, 2),
                (full, [5, 1], first, 1),
                (full, [8, 0], first, 1),
                (full, [-1, 0], first, 1),
                (full, [5, 0], [1, 2, high, 1, 0, 0, 0], 4 if limit else 3),
                (full, [5, 0], [0, 0, high, 0, low, 0, 0], 4 if limit else 0),
                (full, [5, 0], [0, 0, 3, 3, 4, 0, 0], 4 if limit else 0),
            ]
            if dtype == ti.i32:
                cases.extend(
                    [
                        (full, [5, 0], [1, 1, low, -1, 4, 0, 0], 4 if limit else 3),
                        (full, [5, 0], [high, low, low, high, -2, 0, 0], 4 if limit else 0),
                        (full, [5, 0], [1, 1, 3, -1, 4, 0, 0], 4 if limit else 0),
                    ]
                )
            cases.append((full, [5, 0], first, 0))
            for bounds, state, data, error in cases:
                values.from_numpy(np.array(data, host))
                offsets.from_numpy(np.array(bounds, np.int32))
                extent.state.from_numpy(np.array(state, np.int32))
                expected = [0] * 7
                sums = [0] * 4
                if error == 0:
                    for group in range(4):
                        for i in range(bounds[group], bounds[group + 1]):
                            expected[i] = sums[group] + (data[i] if inclusive else 0)
                            sums[group] += data[i]
                for eager in (True, False):
                    output.fill(91)
                    totals.fill(92)
                    status.fill(93)
                    if eager:
                        ti.algorithms.device_segmented_scan(*args, **kwargs)
                    else:
                        graph.run({})
                    np.testing.assert_array_equal(status.to_numpy(), [error])
                    np.testing.assert_array_equal(output.to_numpy(), np.array(expected, host))
                    np.testing.assert_array_equal(totals.to_numpy(), np.array(sums, host))
                    np.testing.assert_array_equal(extent.state.to_numpy(), state)
                    np.testing.assert_array_equal(offsets.to_numpy(), bounds)
                    np.testing.assert_array_equal(values.to_numpy(), data)
    assert len(modes) == 4


@pytest.mark.parametrize("dtype,inclusive,limit", [(ti.i32, False, None), (ti.u32, True, None), (ti.i32, True, 512)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_parallel_segmented_scan_recovery(dtype, inclusive, limit):
    groups = 2048
    capacity = 524288 if ti.cfg.arch == ti.cpu else 8192
    host = np.int32 if dtype == ti.i32 else np.uint32
    values, output, totals = (ti.ndarray(dtype, n) for n in (capacity, capacity, groups))
    offsets, status = ti.ndarray(ti.i32, groups + 1), ti.ndarray(ti.i32, 1)
    extent = ti.DeviceExtent(capacity)
    args = values, offsets, output, totals, status
    options = dict(extent=extent, inclusive=inclusive, segment_capacity=limit)
    width = capacity // groups
    full = np.arange(groups + 1, dtype=np.int32) * width
    short = np.full(groups + 1, 4, np.int32)
    short[:3] = [0, 2, 2]
    broken = full.copy()
    broken[-2] = np.iinfo(np.int32).max
    ones = np.ones(capacity, host)
    overflow = ones.copy()
    overflow[::2 * width] = np.iinfo(host).max
    if limit is not None:
        overflow[-width] = -1

    with closing(ti.graph.GraphBuilder().device_segmented_scan(*args, **options).compile()) as graph:
        bound = graph.bind({})
        for data, bounds, count, code in (
            (ones, full, capacity, 0),
            (overflow, full, capacity, 4 if limit is not None else 3),
            (ones, short, 4, 0),
            (overflow, broken, capacity, 2),
            (ones, broken, -1, 1),
            (ones, full, capacity, 0),
        ):
            values.from_numpy(data)
            offsets.from_numpy(bounds)
            extent.state.from_numpy(np.array([count, 0], np.int32))
            expected = np.zeros(capacity, host)
            sums = np.zeros(groups, host)
            if code == 0:
                sums[:] = np.diff(bounds)
                expected[:count] = np.arange(count) - np.repeat(bounds[:-1], sums) + int(inclusive)
            for direct in (True, False):
                output.fill(91)
                totals.fill(92)
                if direct:
                    ti.algorithms.device_segmented_scan(*args, **options)
                else:
                    graph.submit(bound).wait()
                assert status[0] == code
                np.testing.assert_array_equal(output.to_numpy(), expected)
                np.testing.assert_array_equal(totals.to_numpy(), sums)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_segmented_contracts():
    extent = ti.DeviceExtent(2)
    values, offsets, output, totals, status = (ti.ndarray(ti.i32, n) for n in (2, 3, 2, 2, 1))
    args = values, offsets, output, totals, status
    for scan in (ti.algorithms.device_segmented_scan, ti.graph.GraphBuilder().device_segmented_scan):
        for alias in (values, totals, extent.state):
            with pytest.raises(ValueError, match="alias"):
                scan(values, offsets, alias, totals, status, extent=extent)
        with pytest.raises(ValueError, match="capacity"):
            scan(*args, extent=ti.DeviceExtent(1))
        with pytest.raises(TypeError, match="DeviceExtent"):
            scan(*args, extent=extent.state)
        with pytest.raises(ValueError, match="Offsets"):
            scan(values, ti.ndarray(ti.i32, 2), output, totals, status, extent=extent)
        with pytest.raises(TypeError, match="dtype"):
            scan(values, offsets, output, ti.ndarray(ti.f32, 2), status, extent=extent)
        with pytest.raises(ValueError, match="status"):
            scan(values, offsets, output, totals, ti.ndarray(ti.i32, 2), extent=extent)
        with pytest.raises(TypeError, match="inclusive"):
            scan(*args, extent=extent, inclusive=1)
        for invalid in (-1, 2**30):
            with pytest.raises(ValueError, match="segment_capacity"):
                scan(*args, extent=extent, segment_capacity=invalid)
        with pytest.raises(TypeError, match="segment_capacity"):
            scan(*args, extent=extent, segment_capacity=True)
    frozen = ti.graph.GraphBuilder().device_segmented_scan(*args, extent=extent).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
