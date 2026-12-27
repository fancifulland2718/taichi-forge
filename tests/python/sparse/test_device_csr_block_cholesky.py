"""Device block preconditioner bindings, reuse and numerical failure paths."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_block_cholesky import KINDS, buffers, upload
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.linalg._device_csr_block_preconditioner import bind_blocks
from tests import test_utils


def system(a, active, kind):
    options = dict(method=kind) if kind in ("cg", "minres") else dict(
        method="gmres", restart=2, transpose=kind == "transpose",
    )
    return dict(
        row_offsets=a["rows"], column_indices=a["columns"], values=a["values"], b=a["b"], x=a["x"],
        residual=a["residual"], workspace=a["workspace"], limit=a["limit"], status=a["status"],
        iterations=a["steps"], block_cholesky=(a["factor"], a["factor_status"]), **options, **active,
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_block_contracts():
    ids = set()
    for single in (False, True):
        name = "device_csr_solve" if single else "device_csr_batch_solve"
        for kind in KINDS:
            a, extents = buffers(single=single, kind=kind)
            active = dict(extent=extents[-1]) if single else dict(orders=a["orders"], states=a["states"])
            args = system(a, active, kind)
            factor, state = args["block_cholesky"]
            count = state.shape[0]
            a["status"].fill(42)
            for owner in (ti.linalg, ti.graph.GraphBuilder()):
                solve = getattr(owner, name)
                for bad in (
                    factor, (factor,), (a["x"], state), (factor, a["states"]), (factor, ti.ndarray(ti.i32, count-1)),
                    (factor, ti.ndarray(ti.i64, count)), (ti.ndarray(ti.f64, factor.shape), state),
                    (ti.ndarray(ti.f32, (count, 2, 3)), state), (ti.ndarray(ti.f32, (count, 1, 2)), state),
                    (ti.ndarray(ti.f32, (count-1, 2, 2)), state),
                ):
                    with pytest.raises((TypeError, ValueError)):
                        solve(**dict(args, block_cholesky=bad))
                for bad in (
                    dict(method="bicgstab"), dict(inverse_diagonal=a["seed"]), dict(preconditioner="jacobi"),
                    dict(workspace=ti.ndarray(ti.f32, a["workspace"].shape[0]-1)),
                ):
                    with pytest.raises(ValueError):
                        solve(**dict(args, **bad))
            with pytest.raises(ValueError, match="byte range"):
                bind_blocks({}, (factor, state), ti.f32, 2**28, 1, "cg", None)
            other = ti.ndarray(ti.f32, (count//2, 4, 4))
            with pytest.raises(ValueError, match="alias"):
                getattr(ti.linalg, name)(**dict(args, block_cholesky=(other, a["limit"])))
            for pair in ((factor, state), (other, ti.ndarray(ti.i32, count//2))):
                builder = getattr(ti.graph.GraphBuilder(), name)(**dict(args, block_cholesky=pair))
                with closing(builder.compile()) as graph:
                    node = graph._spec.nodes[0].executable
                    ids.add(node.graph_physical_plan_id)
                    writes = {"x", "residual", "workspace", "status", "iterations"}
                    assert [e.access for e in node.resource_effects] == [
                        GraphAccess.WRITE if k in writes else GraphAccess.READ for k in node._arrays
                    ]
            assert (a["status"].to_numpy() == 42).all()
    assert len(ids) == 16


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_reuse_three_component_factor():
    # M = L L.T with L = [[2,0,0],[1,1,0],[1,-1,2]]. One factorization, two RHS.
    a = {k: ti.ndarray(ti.i32, n) for k, n in dict(rows=4, columns=9, limit=1, status=1, steps=1, factor_status=1).items()}
    a.update({k: ti.ndarray(ti.f32, n) for k, n in dict(values=9, b=3, x=3, residual=3, workspace=12).items()})
    a["factor"], a["blocks"] = [ti.ndarray(ti.f32, (1, 3, 3)) for _ in range(2)]
    extent = ti.DeviceExtent(9)
    a["state"] = extent.state
    m = [4, 2, 2, 2, 2, 0, 2, 0, 6]
    upload(a, dict(rows=[0, 3, 6, 9], columns=[0, 1, 2]*3, state=[9, 0], values=m, blocks=m, limit=[1]))
    ti.linalg.device_cholesky_factor(a["blocks"], a["factor"], a["factor_status"])
    pair = a["factor"].to_numpy()
    assert a["factor_status"][0] == 0
    args = system(a, dict(extent=extent), "cg")
    with closing(ti.graph.GraphBuilder().device_csr_solve(**args).compile()) as graph:
        bound = graph.bind({})
        for rhs, x in (([2, 2, 0], [0, 1, 0]), ([2, 0, 6], [0, 0, 1])):
            upload(a, dict(b=rhs))
            graph.submit(bound).wait()
            assert a["status"][0] == 0 and a["steps"][0] == 1
            np.testing.assert_allclose(a["x"].to_numpy(), x, atol=1e-6)
            np.testing.assert_array_equal(a["factor"].to_numpy(), pair)

        for i, j, v, code in ((0, 0, 0, 2), (1, 1, -1, 2), (2, 1, math.nan, 2),
                              (1, 1, 2**-140, 2), (0, 0, 2**-120, 3), (0, 1, math.inf, 0)):
            trial = pair.copy()
            trial[0, i, j] = v
            upload(a, dict(factor=trial))
            graph.submit(bound).wait()
            assert a["status"][0] == code
            if code:
                assert not a["x"].to_numpy().any() and not a["residual"].to_numpy().any()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_incomplete_active_block_is_local():
    a, _ = buffers(kind="cg")
    upload(a, dict(
        orders=[1, 2], states=[1, 0, 2, 0], rows=[0, 1, -1, -1, -1, 0, 1, 2, -1, -1],
        columns=[0]*12 + [0, 1] + [0]*10, values=[1]*24, b=[1]*8, limit=[1, 1],
        factor=[1, 0, 0, 1]*4, factor_status=[0]*4,
    ))
    ti.linalg.device_csr_batch_solve(**system(a, dict(orders=a["orders"], states=a["states"]), "cg"))
    assert a["status"].to_numpy().tolist() == [2, 0]
    assert a["x"].to_numpy().tolist() == [0]*4 + [1, 1, 0, 0]
