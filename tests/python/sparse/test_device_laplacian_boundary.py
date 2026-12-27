"""Mixed Laplacian bindings, free-row scaling and component conservation."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_laplacian_boundary import buffers
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def inputs(a, e):
    return dict(
        src=a["src"], dst=a["dst"], weights=a["weights"], b=a["loads"], x=a["x"], removed=a["removed"],
        residual=a["residual"], labels=a["labels"], forest=a["forest"], workspace=a["work"], limit=a["limit"],
        status=a["status"], info=a["info"], extent=e["edges"],
    )


def boundary(a):
    return tuple(a[k] for k in ("fixed", "prescribed", "conductance", "external", "exchange", "reaction"))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_boundary_contracts():
    a, e = buffers()
    args = inputs(a, e)
    bc = boundary(a)
    for key in a:
        a[key].fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        run = owner.device_laplacian_solve
        for bad in (
            bc[:-1], list(bc), (a["labels"], *bc[1:]), (*bc[:-1], a["loads"]),
            (*bc[:-1], a["x"]), (*bc[:-1], a["exchange"]), (*bc[:-1], a["balance"]),
            (ti.ndarray(ti.i32, 5), *bc[1:]), (*bc[:-1], ti.ndarray(ti.f64, 6)),
            (*bc[:3], ti.ndarray(ti.f32, (2, 3)), *bc[4:]),
        ):
            with pytest.raises((ValueError, TypeError)):
                run(**args, boundary=bad, flux=a["flux"], balance=a["balance"])
        old = a["exchange"].shape
        try:
            a["exchange"].shape = (2**29,)
            with pytest.raises(ValueError, match="byte range"):
                run(**args, boundary=bc)
        finally:
            a["exchange"].shape = old
    plans = set()
    for extra in ({}, dict(boundary=bc), dict(boundary=bc, project=True)):
        builder = ti.graph.GraphBuilder().device_laplacian_solve(**args, **extra)
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            plans.add(node.graph_physical_plan_id)
            reads = {"src", "dst", "values", "b", "limit", "state", "fixed", "prescribed", "conductance", "external"}
            assert [effect.access for effect in node.resource_effects] == [
                GraphAccess.READ if k in reads else GraphAccess.WRITE for k in node._arrays
            ]
    assert len(plans) == 3
    assert all((arr.to_numpy() == 42).all() for arr in a.values())


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_mixed_residual_and_rounding():
    a, e = buffers()
    args = dict(**inputs(a, e), boundary=boundary(a))
    for arr in a.values():
        arr.fill(0)
    e["edges"].set(1)
    a["dst"][0] = 1
    a["weights"][0] = 1
    a["fixed"][0] = 1
    a["loads"][0], a["loads"][1] = 2**25, 1
    # A large prescribed load must not set the stopping scale of a free row.
    ti.linalg.device_laplacian_solve(**args)
    assert a["status"][0] == 1
    a["limit"][0] = 1
    ti.linalg.device_laplacian_solve(**args)
    assert a["status"][0] == 0 and a["x"][1] == 1 and a["reaction"][1] == 0

    # A one-unit exchange is unrepresentable near this external potential.
    # The initial residual is large enough to pass the relative row bound
    # at the rounded solution. Independent supply accounting still rejects it.
    e["edges"].set(0)
    a["loads"].from_numpy(np.array([0, 0, 0, 0, 0, 1], np.float32))
    a["conductance"][5] = 1
    a["external"][5] = 2**25
    ti.linalg.device_laplacian_solve(**args)
    assert a["status"][0] == 3
    for key in ("x", "reaction", "exchange", "removed", "residual"):
        assert not a[key].to_numpy().any()
    a["external"][5] = 8
    ti.linalg.device_laplacian_solve(**args)
    assert a["status"][0] == 0 and a["x"][5] == 9 and a["exchange"][5] == 1
