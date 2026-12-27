"""Shared-CSR column indexing, validation and isolation outside the assembly path."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_multi_solve import buffers, upload
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def arguments(a, extents):
    layout = dict(extent=extents[1]) if extents else dict(orders=a["orders"], states=a["states"])
    return dict(
        row_offsets=a["rows"], column_indices=a["columns"], values=a["values"], b=a["b"],
        x=a["x"], residual=a["residual"], workspace=a["work"], limit=a["limit"],
        status=a["status"], iterations=a["steps"], **layout,
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_multi_contracts():
    ids = set()
    for single in (False, True):
        a, extents = buffers(single=single)
        args = arguments(a, extents)
        a["status"].fill(42)
        shape = a["b"].shape
        for owner in (ti.linalg, ti.graph.GraphBuilder()):
            solve = owner.device_csr_multi_solve
            for bad in (
                dict(b=ti.ndarray(ti.f32, 6)), dict(x=ti.ndarray(ti.f64, shape)),
                dict(residual=ti.ndarray(ti.f32, shape[:-2] + (3, 2))),
                dict(workspace=ti.ndarray(ti.f32, a["work"].shape[0] - 1)), dict(workspace=a["values"]),
                dict(x=a["b"]), dict(residual=a["x"]), dict(initial=a["b"]), dict(initial=a["residual"]),
                dict(upstream_status=a["status"]), dict(limit=a["prior"]), dict(iterations=a["limit"]),
                dict(atol=-1), dict(rtol=math.nan), dict(atol=2**-140), dict(atol=True),
                dict(method="minres"), dict(transpose=True), dict(restart=1), dict(method="gmres", restart=0),
                dict(method="gmres", restart=33), dict(method="gmres", restart=True),
                dict(extent=ti.DeviceExtent(4)), dict(extent=None, states=None), dict(extent=None, orders=None),
                dict(orders=a["prior"], states=a["states"], extent=ti.DeviceExtent(5)),
            ):
                with pytest.raises((TypeError, ValueError)):
                    solve(**dict(args, **bad))
            for k, huge in (("b", shape[:-2] + (2**27, 4)), ("work", (2**29,))):
                saved = a[k].shape
                try:
                    a[k].shape = huge
                    with pytest.raises(ValueError, match="byte range"):
                        solve(**args)
                finally:
                    a[k].shape = saved
            multiply = owner.device_csr_matmul if single else owner.device_csr_batch_matmul
            active = dict(extent=extents[1]) if single else dict(orders=a["orders"], states=a["states"])
            for bad in (
                dict(column_status=1), dict(status=a["prior"]), dict(upstream_status=a["prior"]),
                dict(upstream_status=a["verified"]), dict(column_status=False),
            ):
                kw = dict(active, status=a["verified"], column_status=True, upstream_status=a["status"])
                with pytest.raises((TypeError, ValueError)):
                    multiply(a["rows"], a["columns"], a["values"], a["x"], a["product"], **{**kw, **bad})
        for extra in ({}, dict(rtol=1e-5), dict(initial=a["seed"]), dict(upstream_status=a["prior"])):
            builder = ti.graph.GraphBuilder().device_csr_multi_solve(**args, **extra)
            with closing(builder.compile()) as graph:
                node = graph._spec.nodes[0].executable
                ids.add(node.graph_physical_plan_id)
                writes = {"x", "residual", "workspace", "iterations", "status"}
                assert [e.access for e in node.resource_effects] == [
                    GraphAccess.WRITE if k in writes else GraphAccess.READ for k in node._arrays
                ]
        assert (a["status"].to_numpy() == 42).all()
    assert len(ids) == 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_multi_direct():
    # Unsorted raw CSR with a repeated diagonal. No seed or assembly dependency.
    a, extents = buffers(single=True)
    upload(a, dict(
        rows=[0, 3, 5], columns=[1, 0, 0, 0, 1], values=[1, 3, -1, 1, 2], states=[5, 0],
        b=[1, 1, 2, 1, 0, -2], limit=[1, 2, 1],
    ))
    args = arguments(a, extents)
    solve = ti.linalg.device_csr_multi_solve
    solve(**args)
    np.testing.assert_array_equal(a["status"].to_numpy(), [0, 0, 0])
    np.testing.assert_allclose(a["x"].to_numpy(), [[1/3, 2/3, 2], [1/3, -1/3, -2]], atol=1e-6)
    for key, idx, bad, code in (
        ("states", 0, 6, 4), ("states", 1, 1, 4), ("rows", 1, 8, 2),
        ("columns", 2, -1, 2), ("values", 2, math.inf, 2),
    ):
        old = a[key][idx]
        a[key][idx] = bad
        solve(**args)
        assert (a["status"].to_numpy() == code).all()
        assert not any(a[name].to_numpy().any() for name in ("steps", "x", "residual"))
        a[key][idx] = old
    # Underflow and overflow belong to just the offending column.
    rhs = a["b"].to_numpy()
    for bits in (1024, 0x71800000):
        changed = rhs.copy()
        changed.view(np.uint32)[0, 1] = bits
        a["b"].from_numpy(changed)
        assert a["b"].to_numpy().view(np.uint32)[0, 1] == bits
        solve(**args)
        np.testing.assert_array_equal(a["status"].to_numpy(), [0, 3, 0])
        assert not any(a[name].to_numpy()[:, 1].any() for name in ("x", "residual"))
    a["b"].from_numpy(rhs)
    solve(**args)
    np.testing.assert_array_equal(a["status"].to_numpy(), [0, 0, 0])
    a["x"][0, 1] = math.inf
    product = a["rows"], a["columns"], a["values"], a["x"], a["product"]
    ti.linalg.device_csr_matmul(*product, a["verified"], extent=extents[1], column_status=True)
    np.testing.assert_array_equal(a["verified"].to_numpy(), [0, 4, 0])
    np.testing.assert_allclose(a["product"].to_numpy(), [[1, 0, 2], [1, 0, -2]], atol=1e-6)
    ti.linalg.device_csr_matmul(*product, a["prior"], extent=extents[1])
    assert a["prior"][0] == 4 and not a["product"].to_numpy().any()
