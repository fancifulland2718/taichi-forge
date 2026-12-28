"""Independent graph slots, layout checks and arithmetic isolation."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_laplacian_batch import buffers
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def inputs(a):
    return dict(
        src=a["src"], dst=a["dst"], weights=a["weights"], b=a["loads"], x=a["x"], removed=a["removed"],
        residual=a["residual"], labels=a["labels"], forest=a["forest"], workspace=a["work"], limit=a["limit"],
        status=a["status"], info=a["info"], counts=a["counts"],
    )


def boundary(a):
    return tuple(a[k] for k in ("fixed", "prescribed", "conductance", "external", "exchange", "reaction"))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_laplacian_batch_contracts():
    a, _ = buffers()
    args = inputs(a)
    bc = boundary(a)
    for key in a:
        a[key].fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        run = owner.device_laplacian_batch_solve
        for bad in (
            bc[:-1], list(bc), (a["labels"], *bc[1:]), (*bc[:-1], a["loads"]),
            (*bc[:-1], a["x"]), (*bc[:-1], a["exchange"]), (*bc[:-1], a["balance"]),
            (ti.ndarray(ti.i32, 5), *bc[1:]), (*bc[:-1], ti.ndarray(ti.f64, 18)),
            (*bc[:3], ti.ndarray(ti.f32, (3, 6)), *bc[4:]),
        ):
            with pytest.raises((ValueError, TypeError)):
                run(**args, boundary=bad, flux=a["flux"], balance=a["balance"])
        for kwargs in (
            dict(counts=a["info"]), dict(counts=ti.ndarray(ti.i32, 5)), dict(limit=ti.ndarray(ti.i32, 4)),
            dict(upstream_status=a["limit"]), dict(workspace=ti.ndarray(ti.f32, 179)),
            dict(forest=a["labels"]), dict(x=a["removed"]), dict(residual=ti.ndarray(ti.f64, 18)),
            dict(src=ti.ndarray(ti.i32, 23)), dict(balance=a["x"], flux=a["flux"]),
            dict(flux=a["weights"], balance=a["balance"]), dict(balance=a["balance"]),
            dict(project=1), dict(atol=-1.0), dict(rtol=np.inf),
        ):
            with pytest.raises((ValueError, TypeError)):
                run(**{**args, **kwargs})
        old = a["loads"].shape
        try:
            a["loads"].shape = (3*2**25,)
            with pytest.raises(ValueError, match="workspace"):
                run(**args)
        finally:
            a["loads"].shape = old
        old = a["exchange"].shape
        try:
            a["exchange"].shape = (2**29,)
            with pytest.raises(ValueError, match="byte range"):
                run(**args, boundary=bc)
        finally:
            a["exchange"].shape = old
    plans = set()
    for extra in ({}, dict(boundary=bc), dict(boundary=bc, project=True)):
        builder = ti.graph.GraphBuilder().device_laplacian_batch_solve(**args, **extra)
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
def test_batch_floating_without_optional_ports():
    a, _ = buffers()
    for buf in a.values():
        buf.fill(0)
    a["counts"].from_numpy(np.array([1, 0, 2, 1, 2, 1], np.int32))
    a["limit"].fill(2)
    for offset in (8, 16):
        a["weights"][offset] = 1
        a["dst"][offset] = 1
    a["loads"][6], a["loads"][7] = 2, -2
    a["loads"][12], a["loads"][13] = 2, -1
    args = inputs(a)
    ti.linalg.device_laplacian_batch_solve(**args)
    assert a["status"].to_numpy().tolist() == [0, 0, 6]
    assert a["info"].to_numpy().tolist() == [0, -1, 1, -1, 0, 0]
    assert a["x"].to_numpy().tolist() == [0]*6 + [1, -1] + [0]*10
    with closing(ti.graph.GraphBuilder().device_laplacian_batch_solve(**args).compile()) as graph:
        call = graph.bind({})
        a["loads"][13] = -2
        graph.submit(call).wait()
        assert a["status"].to_numpy().tolist() == [0, 0, 0]
        assert a["x"][12] == 1 and a["x"][13] == -1
        a["counts"][2] = 1
        a["limit"][2] = -1
        graph.submit(call).wait()
        assert a["status"].to_numpy().tolist() == [0, 2, 2]
        assert not a["x"].to_numpy().any() and (a["labels"].to_numpy()[1:] == -1).all()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_batch_dispatch_count_and_local_offsets():
    for slots in (1, 257):
        args = {k: ti.ndarray(ti.i32, slots) for k in ("src", "dst", "limit", "status")}
        args.update({k: ti.ndarray(ti.i32, 2*slots) for k in ("counts", "info", "labels", "forest")})
        args.update({k: ti.ndarray(ti.f32, slots) for k in ("weights", "flux")})
        args.update({k: ti.ndarray(ti.f32, 2*slots) for k in ("b", "x", "residual", "removed", "balance")})
        args["workspace"] = ti.ndarray(ti.f32, 20*slots)
        loads = np.arange(1, slots+1, dtype=np.float32)
        args["src"].fill(0)
        args["dst"].fill(1)
        args["weights"].fill(1)
        args["counts"].from_numpy(np.tile(np.array([2, 1], np.int32), slots))
        args["b"].from_numpy(np.stack([loads, -loads], axis=1).ravel())
        builder = ti.graph.GraphBuilder().device_laplacian_batch_solve(**args)
        with closing(builder.compile()) as graph:
            plan = graph._spec.nodes[0].executable.backend_command_plan
            assert plan.command_count_exact and plan.command_count == 2
            bound = graph.bind({})
            for budget in (1, 0, 9):
                args["limit"].fill(budget)
                graph.submit(bound).wait()
                np.testing.assert_array_equal(args["status"].to_numpy(), int(budget == 0))
                np.testing.assert_array_equal(args["labels"].to_numpy(), 0 if budget else -1)
                np.testing.assert_allclose(args["flux"].to_numpy(), loads if budget else 0, rtol=1e-5)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_batch_retired_counts():
    from taichi_forge.lang.exception import TaichiRuntimeError

    counts = ti.ndarray(ti.i32, 6)
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    a, _ = buffers()
    a["status"].fill(42)
    a["counts"] = counts
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        with pytest.raises(TaichiRuntimeError, match="runtime"):
            owner.device_laplacian_batch_solve(**inputs(a))
    assert a["status"].to_numpy().tolist() == [42]*3
