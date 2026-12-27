"""Validation, specialization and the omitted equation of a graph Laplacian."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_laplacian_solve import buffers
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def inputs(a, e):
    return dict(
        src=a["src"], dst=a["dst"], weights=a["weights"], b=a["loads"], x=a["x"], removed=a["removed"],
        residual=a["residual"], labels=a["labels"], forest=a["forest"], workspace=a["work"], limit=a["limit"],
        status=a["status"], info=a["info"], extent=e["edges"],
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_laplacian_contracts():
    a, e = buffers()
    args = inputs(a, e)
    a["status"].fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        run = owner.device_laplacian_solve
        for bad in (
            dict(labels=a["loads"]), dict(forest=a["labels"]), dict(x=a["loads"]), dict(dst=a["src"]),
            dict(upstream_status=a["status"]), dict(status=a["info"]), dict(info=a["edges"]),
            dict(removed=a["residual"]), dict(upstream_status=a["labels"]), dict(b=ti.ndarray(ti.f64, 7)),
            dict(extent=None), dict(extent=ti.DeviceExtent(9)), dict(workspace=ti.ndarray(ti.f32, 69)),
            dict(src=ti.ndarray(ti.i32, (2, 4))), dict(dst=ti.ndarray(ti.i64, 8)), dict(project=1),
            dict(flux=a["flux"]), dict(flux=a["weights"], balance=a["balance"]),
            dict(flux=a["flux"], balance=a["x"]), dict(flux=a["flux"], balance=a["labels"]),
            dict(atol=-1), dict(rtol=float("nan")), dict(rtol=1e-42),
        ):
            with pytest.raises((TypeError, ValueError)):
                run(**{**args, **bad})
        for key, size in (("src", 2**29), ("loads", 2**26), ("work", 2**29)):
            old = a[key].shape
            try:
                a[key].shape = (size,)
                with pytest.raises(ValueError, match="byte range"):
                    run(**args)
            finally:
                a[key].shape = old

    plans = set()
    for extra in ({}, dict(upstream_status=a["assembled"]), dict(project=True), dict(atol=1e-7), dict(rtol=1e-7),
                  dict(flux=a["flux"], balance=a["balance"])):
        builder = ti.graph.GraphBuilder().device_laplacian_solve(**args, **extra)
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            plans.add(node.graph_physical_plan_id)
            reads = {"src", "dst", "values", "b", "limit", "state", "upstream_status"}
            assert [effect.access for effect in node.resource_effects] == [
                GraphAccess.READ if k in reads else GraphAccess.WRITE for k in node._arrays
            ]
    assert len(plans) == 6 and a["status"][0] == 42


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_laplacian_pin_and_tolerance():
    a, e = buffers()
    args = inputs(a, e)
    e["edges"].set(1)
    a["src"][0], a["dst"][0], a["weights"][0] = 0, 1, 1
    a["loads"].from_numpy(np.array([1, -1 + 2**-20, 0, 0, 0, 0, 0], np.float32))
    a["limit"][0] = 1
    # Just inside the absolute threshold. The reduced equation is exact,
    # but the reference row retains the entire imbalance. No projection.
    ti.linalg.device_laplacian_solve(**args, rtol=0, atol=2**-20)
    assert a["status"][0] == 0
    np.testing.assert_array_equal(a["removed"].to_numpy(), np.zeros(7))
    np.testing.assert_array_equal(a["residual"].to_numpy(), [2**-20, 0, 0, 0, 0, 0, 0])
    ti.linalg.device_laplacian_solve(**args, rtol=0, atol=2**-21)
    assert a["status"][0] == 6 and a["info"][1] == 0
    assert not a["x"].to_numpy().any()
    a["limit"][0] = -1
    ti.linalg.device_laplacian_solve(**args)
    assert a["status"][0] == 2
    a["limit"][0] = 0
    ti.linalg.device_laplacian_solve(**args)
    assert a["status"][0] == 1
    a["limit"][0] = 1
    ti.linalg.device_laplacian_solve(**args)
    assert a["status"][0] == 0
