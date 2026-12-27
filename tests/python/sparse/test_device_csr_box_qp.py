"""Storage, coordinate updates and failure isolation for device CSR box QPs."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_box_qp import buffers, upload
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def arguments(a, extents):
    layout = dict(extent=extents[1]) if extents else dict(orders=a["orders"], states=a["states"])
    return dict(
        row_offsets=a["rows"], column_indices=a["columns"], values=a["values"], b=a["b"],
        lower=a["lower"], upper=a["upper"], x=a["x"], gradient=a["gradient"], limit=a["limit"],
        status=a["status"], iterations=a["steps"], error=a["error"], **layout,
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_box_qp_contracts():
    ids = set()
    for single in (False, True):
        a, extents = buffers(single=single)
        args = arguments(a, extents)
        a["status"].fill(42)
        n = a["b"].shape[0]
        for owner in (ti.linalg, ti.graph.GraphBuilder()):
            solve = owner.device_csr_box_qp
            for bad in (
                dict(lower=ti.ndarray(ti.f64, n)), dict(upper=ti.ndarray(ti.f32, n-1)),
                dict(error=ti.ndarray(ti.f32, n)), dict(gradient=a["x"]), dict(upper=a["lower"]),
                dict(initial=a["gradient"]), dict(initial=a["b"]), dict(upstream_status=a["status"]),
                dict(atol=-1), dict(atol=math.nan), dict(atol=2**-140), dict(atol=True),
                dict(extent=ti.DeviceExtent(8)), dict(extent=None, states=None),
                dict(extent=None, orders=None), dict(orders=a["prior"], states=a["states"], extent=ti.DeviceExtent(9)),
            ):
                with pytest.raises((TypeError, ValueError)):
                    solve(**dict(args, **bad))
            try:
                a["lower"].shape = (2**29,)
                with pytest.raises(ValueError, match="byte range"):
                    solve(**args)
            finally:
                a["lower"].shape = (n,)
        for extra in ({}, dict(atol=0), dict(initial=a["seed"]), dict(upstream_status=a["prior"])):
            builder = ti.graph.GraphBuilder().device_csr_box_qp(**args, **extra)
            with closing(builder.compile()) as graph:
                node = graph._spec.nodes[0].executable
                ids.add(node.graph_physical_plan_id)
                writes = {"x", "gradient", "error", "iterations", "status"}
                assert [e.access for e in node.resource_effects] == [
                    GraphAccess.WRITE if k in writes else GraphAccess.READ for k in node._arrays
                ]
        assert (a["status"].to_numpy() == 42).all()
    assert len(ids) == 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_box_qp_direct_csr():
    # Unsorted CSR with duplicate diagonal and off-diagonal entries, no COO coalescing.
    a, extents = buffers(single=True)
    inf = math.inf
    upload(a, dict(
        rows=[0, 3, 6, 7], columns=[1, 0, 0, 0, 1, 0, 2, -1, -1],
        values=[1, 3, -1, 2, 2, -1, 1, inf, inf], states=[7, 0],
        lower=[0, 0, -1], upper=[inf, inf, -1], b=[-1, 2, 7], limit=[1],
    ))
    solve = ti.linalg.device_csr_box_qp
    args = arguments(a, extents)
    solve(**args)
    assert a["status"][0] == 0 and a["steps"][0] == 1 and a["error"][0] == 0
    np.testing.assert_array_equal(a["x"].to_numpy(), [0, 1, -1])
    np.testing.assert_array_equal(a["gradient"].to_numpy(), [2, 0, -8])
    # Even an all-locked solution requires a valid CSR, diagonal and finite gradient.
    upload(a, dict(lower=[1, 0, -1], upper=[1, 0, -1], limit=[0]))
    for name, i, value, code in (
        ("states", 0, 10, 4), ("states", 1, 1, 4), ("rows", 1, 8, 2), ("columns", 4, 3, 2),
        ("values", 1, 1, 2), ("values", 6, -1, 2), ("values", 2, inf, 2), ("limit", 0, -1, 2),
        ("upper", 2, -inf, 2), ("lower", 0, math.nan, 2), ("b", 2, inf, 2),
    ):
        old = a[name][i]
        a[name][i] = value
        solve(**args)
        assert a["status"][0] == code and a["error"][0] == -1 and a["steps"][0] == 0
        assert not a["x"].to_numpy().any() and not a["gradient"].to_numpy().any()
        a[name][i] = old
    # Scalar conversion may flush a subnormal before the solver sees it.
    rhs = a["b"].to_numpy()
    tiny = rhs.copy()
    tiny.view(np.uint32)[1] = 1024
    a["b"].from_numpy(tiny)
    assert a["b"].to_numpy().view(np.uint32)[1] == 1024
    solve(**args)
    assert a["status"][0] == 3 and a["error"][0] == -1
    a["b"].from_numpy(rhs)
    solve(**args)
    assert a["status"][0] == 0 and a["error"][0] == 0 and a["steps"][0] == 0
    np.testing.assert_array_equal(a["gradient"].to_numpy(), [3, -1, -8])


@test_utils.test(arch=ti.cpu, fast_math=False, offline_cache=False)
def test_box_qp_rounded_step_and_overflow():
    a, extents = buffers()
    args = arguments(a, extents)
    upload(a, dict(
        orders=[1, 1], states=[1, 0]*2, rows=[0, 1, -1, -1]*2, columns=[0]*18,
        values=[11] + [0]*8 + [2] + [0]*8, lower=[-math.inf]*6, upper=[math.inf]*6,
        b=[13, 0, 0, 4, 0, 0], limit=[1, 1],
    ))
    # Rounded 13/11 does not exactly solve 11*x=13 in f32.
    with closing(ti.graph.GraphBuilder().device_csr_box_qp(**args, atol=0).compile()) as graph:
        bound = graph.bind({})
        graph.submit(bound).wait()
        assert a["status"].to_numpy().tolist() == [1, 0] and a["error"][0] > 0
        a["limit"][0] = 2
        graph.submit(bound).wait()
        assert a["status"].to_numpy().tolist() == [3, 0] and a["steps"][0] == 2
        a["values"][0], a["b"][0] = 2.0**-120, 2.0**120
        graph.submit(bound).wait()
        assert a["status"].to_numpy().tolist() == [3, 0] and a["error"][0] == -1
        assert a["x"].to_numpy().tolist() == [0, 0, 0, 2, 0, 0]
        assert not a["gradient"].to_numpy().any()
        a["values"][0], a["b"][0] = 4, 8
        graph.submit(bound).wait()
        assert a["status"].to_numpy().tolist() == [0, 0] and a["x"][0] == 2
