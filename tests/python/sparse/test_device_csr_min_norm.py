"""Check raw CSR prefixes, cancellation, stopping and retained resources."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def buffers(dtype=ti.f32, rows=3, cols=2, capacity=4, slots=1):
    indices = dict(shapes=2, states=2, row_offsets=rows + 1, column_indices=capacity, limit=1,
                   status=1, iterations=1)
    floats = dict(values=capacity, b=rows, weights=rows, x=cols, scratch=3 * cols, metrics=2)
    a = {k: ti.ndarray(ti.i32, slots * n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * n) for k, n in floats.items()})
    return a


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_min_norm_contract():
    a = buffers(ti.f64)
    for v in a.values():
        v.fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        solve = owner.device_csr_min_norm
        for bad in (-1, 1, 2.0**-1023, math.inf, math.nan, True, "0", 2**2000):
            with pytest.raises((ValueError, TypeError), match="rtol"):
                solve(**a, rtol=bad)
        for key in ("scratch", "metrics", "weights", "b", "states", "limit", "upstream_status"):
            dt = ti.i32 if key in ("states", "limit", "upstream_status") else ti.f64
            with pytest.raises(ValueError):
                solve(**dict(a, **{key: ti.ndarray(dt, 5)}))
        for key in ("x", "scratch", "weights", "metrics", "shapes"):
            with pytest.raises(TypeError):
                solve(**dict(a, **{key: ti.ndarray(ti.f32, 2)}))
        for key, other in (("x", "metrics"), ("limit", "status"), ("x", "scratch"),
                           ("upstream_status", "iterations"), ("weights", "b"), ("shapes", "states")):
            with pytest.raises(ValueError, match="alias"):
                solve(**dict(a, **{key: a[other]}))
        for key, size in (("metrics", 2**28), ("scratch", 2**28), ("column_indices", 2**29)):
            old = a[key].shape
            try:
                a[key].shape = (size,)
                with pytest.raises(ValueError, match="byte range"):
                    solve(**a)
            finally:
                a[key].shape = old

    ids = set()
    for options in (
        dict(a, rtol=0), dict(a, rtol=0.5), dict(a, rtol=0.5 + 2**-34),
        dict(a, upstream_status=ti.ndarray(ti.i32, 1)),
        *(buffers(**kw) for kw in ({}, dict(cols=3), dict(rows=2), dict(slots=2), dict(capacity=5))),
    ):
        with closing(ti.graph.GraphBuilder().device_csr_min_norm(**options).compile()) as graph:
            op = graph._spec.nodes[0].executable
            ids.add(op.graph_physical_plan_id)
            assert op.exclusive_graph_submission
            writes = {"x", "scratch", "metrics", "iterations", "status"}
            assert [effect.access for effect in op.resource_effects] == [
                GraphAccess.WRITE if name in writes else GraphAccess.READ for name in op._arrays
            ]
    assert len(ids) == 9
    assert a["status"].to_numpy().tolist() == [42]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_min_norm_repeated_columns():
    a = buffers()
    # Unsorted duplicate coefficients sum to one despite an absorbed addend.
    upload(a, dict(
        shapes=[1, 2], states=[3, 0], row_offsets=[0, 3, -1, -1], column_indices=[1, 1, 1, -1],
        values=[2**24, 1, -(2**24), math.inf], weights=[1, -1, -1], b=[1, math.nan, math.inf], limit=[4],
    ))
    with closing(ti.graph.GraphBuilder().device_csr_min_norm(**a).compile()) as graph:
        bound = graph.bind({})
        for edits, code in (({}, 0), (dict(states=[5, 0]), 4), (dict(states=[3, 1]), 4),
                            (dict(states=[3, 0], row_offsets=[1, 3, 3, 3]), 2),
                            (dict(row_offsets=[0, 3, 3, 3], limit=[-1]), 2), (dict(limit=[4]), 0)):
            upload(a, edits)
            graph.submit(bound).wait()
            assert a["status"][0] == code
            np.testing.assert_allclose(a["x"].to_numpy(), [0, 0 if code else 1], atol=2e-6)
            if not code:
                assert a["iterations"][0] == 1


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=True, offline_cache=False)
def test_min_norm_scaling():
    a = buffers()
    for scale in (2.0**-80, 2.0**80):
        upload(a, dict(
            shapes=[2, 2], states=[4, 0], row_offsets=[0, 2, 4, -1], column_indices=[1, 0, 0, 1],
            values=[scale] * 4, b=[scale, 5 * scale, 0], weights=[1, 3, 0], limit=[4],
        ))
        ti.linalg.device_csr_min_norm(**a)
        ti.sync()
        assert a["status"][0] == 0 and a["iterations"][0] == 1
        np.testing.assert_allclose(a["x"].to_numpy(), [2, 2], atol=2e-5)
        assert a["metrics"][0] / scale == pytest.approx(math.sqrt(12), rel=2e-5)
