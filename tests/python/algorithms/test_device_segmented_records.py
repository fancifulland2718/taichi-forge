"""Full-width record keys, floating order and retained buffer contracts."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def require_wide(*, floating=False):
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not caps.get("spirv_has_int64") or (floating and not caps.get("spirv_has_float64")):
            pytest.skip("Missing Vulkan 64-bit capability")


def put(buf, items):
    buf.from_numpy(np.asarray(items, {ti.i32: np.int32, ti.i64: np.int64, ti.f64: np.float64}[buf.dtype]))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_double_order():
    require_wide(floating=True)
    source, selected = ti.DeviceExtent(12), ti.DeviceExtent(6)
    scores = ti.ndarray(ti.f64, 12)
    offsets, indices, ends, status = (ti.ndarray(ti.i32, n) for n in (4, 6, 4, 1))
    args = scores, offsets, indices, ends, selected, status
    put(source.state, [12, 0])
    put(offsets, [0, 7, 10, 12])
    d = 2**-33
    values = [math.nan, 0.0, -0.0, 0.0, math.inf, -math.inf, -math.nan, 1, 1 + d, 1 + d, math.nan, math.nan]
    for largest, expected in ((True, [4, 1, 3, 8, 9, 7]), (False, [5, 2, 1, 7, 8, 9])):
        opts = dict(extent=source, k=3, largest=largest)
        builder = ti.graph.GraphBuilder().device_segmented_topk(*args, **opts)
        with closing(builder.compile()) as graph:
            bound = graph.bind({})
            for data, error in ((values, 0), ([0.0] * 12, 3), (values, 0)):
                put(scores, data)
                before = scores.to_numpy().tobytes()
                for direct in (True, False):
                    if direct:
                        ti.algorithms.device_segmented_topk(*args, **opts)
                    else:
                        graph.submit(bound).wait()
                    assert status[0] == error
                    assert selected.state.to_numpy().tolist() == ([0, 1] if error else [6, 0])
                    assert indices.to_numpy().tolist() == ([-1] * 6 if error else expected)
                    assert ends.to_numpy().tolist() == ([0] * 4 if error else [0, 3, 6, 6])
                    assert scores.to_numpy().tobytes() == before


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_signed_duplicates():
    require_wide()
    previous, current = ti.DeviceExtent(3), ti.DeviceExtent(4)
    old, new = ti.ndarray(ti.i64, 3), ti.ndarray(ti.i64, 4)
    x, y, forward, reverse, status = (ti.ndarray(ti.i32, n) for n in (2, 2, 4, 3, 1))
    args = old, x, new, y, forward, reverse, status
    opts = dict(previous_extent=previous, current_extent=current)
    put(previous.state, [3, 0])
    put(current.state, [2, 0])
    put(x, [0, 3])
    put(y, [0, 2])
    a, b, c = -1, 2**32 - 1, -(2**63)
    builder = ti.graph.GraphBuilder().device_segmented_match(*args, **opts)
    with closing(builder.compile()) as graph:
        bound = graph.bind({})
        for p, q, error in ((b, a, 0), (a, a, 3), (b, b, 4), (b, a, 0)):
            put(old, [a, p, c])
            put(new, [b, q, q, q])
            for direct in (True, False):
                if direct:
                    ti.algorithms.device_segmented_match(*args, **opts)
                else:
                    graph.submit(bound).wait()
                assert status[0] == error
                assert forward.to_numpy().tolist() == ([-1] * 4 if error else [1, 0, -1, -1])
                assert reverse.to_numpy().tolist() == ([-1] * 3 if error else [1, 0, -1])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_record_contracts():
    src, dst = ti.DeviceExtent(2), ti.DeviceExtent(2)
    ids, unique = ti.ndarray(ti.u64, 2), ti.ndarray(ti.u64, 2)
    signed, scores = ti.ndarray(ti.i64, 2), ti.ndarray(ti.f64, 2)
    offsets, ends, counts, inverse, status = (ti.ndarray(ti.i32, n) for n in (2, 2, 2, 2, 1))
    values, sums = ti.ndarray(ti.f32, 2), ti.ndarray(ti.f32, 2)
    status.fill(42)
    for ops in (ti.algorithms, ti.graph.GraphBuilder()):
        merge = ops.device_segmented_coalesce
        match = ops.device_segmented_match
        reduce_args = ends, counts, sums, inverse, status
        opts = dict(extent=src, output_extent=dst)
        previous = dict(previous_extent=src, current_extent=dst)
        with pytest.raises(TypeError, match="u64"):
            merge(ids, offsets, values, signed, *reduce_args, **opts)
        with pytest.raises(TypeError, match="u64"):
            match(ids, offsets, signed, ends, counts, inverse, status, **previous)
        with pytest.raises(ValueError, match="alias"):
            merge(ids, offsets, values, ids, *reduce_args, **opts)
        with pytest.raises(ValueError, match="alias"):
            match(ids, offsets, ids, ends, counts, inverse, status, **previous)
        for buf, size in ((ids, 2**28), (scores, 2**28), (offsets, 2**29)):
            # Exercise byte limits without allocating two GiB.
            try:
                buf.shape = (size,)
                if buf is not scores:
                    with pytest.raises(ValueError, match="byte range"):
                        merge(ids, offsets, values, unique, *reduce_args, **opts)
                    with pytest.raises(ValueError, match="byte range"):
                        match(ids, offsets, unique, ends, counts, inverse, status, **previous)
                if buf is not ids:
                    with pytest.raises(ValueError, match="byte range"):
                        ops.device_segmented_topk(scores, offsets, inverse, ends, dst, status, extent=src, k=1)
            finally:
                buf.shape = (2,)
        assert status[0] == 42
    put(src.state, [2, 0])
    put(offsets, [0, 2])
    ids.from_numpy(np.asarray([2**64 - 1] * 2, np.uint64))
    values.from_numpy(np.asarray([0.25, 0.5], np.float32))
    ti.algorithms.device_segmented_coalesce(ids, offsets, values, unique, *reduce_args, **opts)
    assert status[0] == 0 and sums.to_numpy().tolist() == [0.75, 0.0]
    assert unique.to_numpy().tolist() == [2**64 - 1, 0]
