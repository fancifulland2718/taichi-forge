"""Direct CSR input, GMRES plan identities, bounds and failure isolation."""

from contextlib import closing
import math

import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_gmres import buffers, upload
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def system(a, extents):
    active = dict(extent=extents[1]) if extents else dict(orders=a["orders"], states=a["states"])
    return dict(
        row_offsets=a["rows"], column_indices=a["columns"], values=a["values"], b=a["b"], x=a["x"],
        residual=a["residual"], workspace=a["workspace"], limit=a["limit"], status=a["status"],
        iterations=a["steps"], method="gmres", restart=2, **active,
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_gmres_contracts():
    ids = set()
    for single in (False, True):
        a, extents = buffers(single=single)
        args = system(a, extents)
        count = 1 if single else 2
        name = "device_csr_solve" if single else "device_csr_batch_solve"
        a["status"].fill(42)
        for owner in (ti.linalg, ti.graph.GraphBuilder()):
            solve = getattr(owner, name)
            for bad in (
                dict(restart=0), dict(restart=33), dict(restart=True), dict(restart=2.0),
                dict(transpose=1), dict(preconditioner="jacobi"), dict(initial=a["x"]),
                dict(method="cg"), dict(method="minres", restart=None, transpose=True),
                dict(x=a["residual"]), dict(status=a["limit"]), dict(rtol=math.inf),
                dict(workspace=ti.ndarray(ti.f32, 25 * count - 1)), dict(workspace=ti.ndarray(ti.f64, 25 * count)),
            ):
                with pytest.raises((TypeError, ValueError)):
                    solve(**dict(args, **bad))
            old = a["workspace"].shape
            try:
                a["workspace"].shape = (2**29,)
                with pytest.raises(ValueError, match="byte range"):
                    solve(**args)
            finally:
                a["workspace"].shape = old
        for restart, size, transpose in ((2, 25, False), (2, 25, True), (1, 15, False), (32, 37, False), (None, 37, False)):
            solve = getattr(ti.graph.GraphBuilder(), name)
            params = dict(args, restart=restart, workspace=ti.ndarray(ti.f32, size * count), transpose=transpose)
            with closing(solve(**params).compile()) as graph:
                node = graph._spec.nodes[0].executable
                ids.add(node.graph_physical_plan_id)
                assert node.debug_info["restart"] == (restart or 16)
                writes = {"x", "residual", "workspace", "status", "iterations"}
                assert [e.access for e in node.resource_effects] == [
                    GraphAccess.WRITE if k in writes else GraphAccess.READ for k in node._arrays
                ]
        assert a["status"].to_numpy().tolist() == [42] * count
    assert len(ids) == 10


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_gmres_direct_csr():
    for single in (False, True):
        a, extents = buffers(single=single)
        args = system(a, extents)
        name = "device_csr_solve" if single else "device_csr_batch_solve"
        count = 1 if single else 2
        # Quarter turn with a separate unit diagonal in the third row.
        data = dict(
            rows=[0, 1, 2, 3], columns=[1, 0, 2, -1, -1, -1], states=[3, 0],
            values=[-1, 1, 1] + [math.inf] * 3, b=[1, 0, 0], limit=[2],
        )
        upload(a, {k: v * count for k, v in data.items()})
        if not single:
            a["orders"].fill(3)
        solve = getattr(ti.linalg, name)
        solve(**args, rtol=1.0, atol=0)
        assert a["steps"].to_numpy().tolist() == a["status"].to_numpy().tolist() == [0] * count
        solve(**dict(args, restart=1, workspace=ti.ndarray(ti.f32, 15 * count)))
        # A full cycle with no change cannot seed a different subspace.
        assert a["steps"].to_numpy().tolist() == [1] * count
        assert a["status"].to_numpy().tolist() == [6 if single else 7] * count
        params = dict(args, restart=32, workspace=ti.ndarray(ti.f32, 37 * count))
        with closing(getattr(ti.graph.GraphBuilder(), name)(**params).compile()) as graph:
            bound = graph.bind({})
            # A zero column is only a breakdown diagnostic outside the solve domain.
            for value, code in ((1, 0), (0, 6 if single else 7), (math.inf, 2), (2**-126, 3), (1, 0)):
                # A normal coefficient with an unrepresentable solution.
                a["b"][0] = 4 if code == 3 else 1
                a["values"][0] = -value
                graph.submit(bound).wait()
                assert a["status"].to_numpy().tolist() == [code] + [0] * (count - 1)
                exact = [0, -1, 0]
                assert a["x"].to_numpy().tolist() == ([0] * 3 if code else exact) + exact * (count - 1)
                assert a["residual"].to_numpy().tolist() == [0] * (3 * count)
