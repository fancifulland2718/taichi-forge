"""Positive inverse diagonals, including graph-produced scales and failure recovery."""

from contextlib import closing
import math

import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_diagonal import buffers, upload
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def system(a, active, kind):
    options = dict(method="minres") if kind == "minres" else dict(method="gmres", restart=2, transpose=kind == "transpose")
    return dict(
        row_offsets=a["rows"], column_indices=a["columns"], values=a["values"], b=a["b"], x=a["x"],
        residual=a["residual"], workspace=a["workspace"], limit=a["limit"], status=a["status"],
        iterations=a["steps"], inverse_diagonal=a["p"], **options, **active,
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_diagonal_contracts():
    ids = set()
    for single in (False, True):
        name = "device_csr_solve" if single else "device_csr_batch_solve"
        for kind in ("minres", "forward", "transpose"):
            a, extents = buffers(single=single, kind=kind)
            active = dict(extent=extents[-1]) if single else dict(orders=a["orders"], states=a["states"])
            args = system(a, active, kind)
            size = a["p"].shape[0]
            a["status"].fill(42)
            for owner in (ti.linalg, ti.graph.GraphBuilder()):
                solve = getattr(owner, name)
                for bad in (a["x"], a["b"], a["residual"], ti.ndarray(ti.f32, size-1), ti.ndarray(ti.f64, size)):
                    with pytest.raises((TypeError, ValueError)):
                        solve(**dict(args, inverse_diagonal=bad))
                for bad in (dict(method="cg"), dict(method="bicgstab"), dict(initial=a["p"]),
                            dict(preconditioner="jacobi"), dict(workspace=ti.ndarray(ti.f32, a["workspace"].shape[0]-1))):
                    with pytest.raises(ValueError):
                        solve(**dict(args, **bad))
                try:
                    a["p"].shape = (2**29,)
                    with pytest.raises(ValueError, match="byte range"):
                        solve(**args)
                finally:
                    a["p"].shape = (size,)
            for p in (None, a["p"]):
                builder = getattr(ti.graph.GraphBuilder(), name)(**dict(args, inverse_diagonal=p))
                with closing(builder.compile()) as graph:
                    node = graph._spec.nodes[0].executable
                    ids.add(node.graph_physical_plan_id)
                    assert ("inverse_diagonal" in node._arrays) == (p is not None)
                    writes = {"x", "residual", "workspace", "status", "iterations"}
                    assert [e.access for e in node.resource_effects] == [
                        GraphAccess.WRITE if k in writes else GraphAccess.READ for k in node._arrays
                    ]
            assert (a["status"].to_numpy() == 42).all()
    assert len(ids) == 12


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_device_generated_inverse_diagonal():
    for kind in ("minres", "forward", "transpose"):
        a, _ = buffers(kind=kind)
        width = a["x"].shape[0] // 2
        capacity = a["values"].shape[0] // 2
        active = dict(orders=a["orders"], states=a["states"])
        # Both slots use a one-entry CSR. The first product writes P on the
        # device. Vary that input without touching the graph or its bindings.
        upload(a, dict(
            orders=[1, 1], states=[1, 0] * 2, rows=([0, 1] + [-1] * (width-1)) * 2,
            columns=([0] + [-1] * (capacity-1)) * 2, values=([4] + [0] * (capacity-1)) * 2,
            b=([8] + [math.inf] * (width-1)) * 2, seed=([1/16] + [0] * (width-1)) * 2, limit=[1, 1],
        ))
        builder = ti.graph.GraphBuilder()
        builder.device_csr_batch_matvec(
            a["rows"], a["columns"], a["values"], a["seed"], a["p"], a["assembled"], **active,
        )
        builder.device_csr_batch_solve(**system(a, active, kind), upstream_status=a["assembled"])
        with closing(builder.compile()) as graph:
            bound = graph.bind({})
            # P=2**126 is representable but the effective operator is not.
            for source, code in ((1/16, 0), (2**124, 3), (0, 2), (math.inf, 5), (1/8, 0)):
                a["seed"][0] = source
                graph.submit(bound).wait()
                assert a["status"].to_numpy().tolist() == [code, 0]
                assert a["x"][0] == pytest.approx(0 if code else 2)
                assert a["x"][width] == 2
                assert abs(a["residual"][0]) < 1e-5
                if code != 5:
                    assert a["p"][0] == source * 4
