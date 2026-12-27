"""Verify direct batch MINRES, layout guards and block plan identities."""

from contextlib import closing
import math

import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch_block import buffers, frames, upload
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def assembly(a):
    def triple(p):
        return a[p + "r"], a[p + "c"], a[p + "v"]

    return dict(a=triple("a"), j=triple("j"), h=triple("h"), out=(a["rows"], a["columns"], a["values"]),
                status=a["assembled"], shapes=a["shapes"], a_states=a["as"], j_states=a["js"], h_states=a["hs"],
                orders=a["orders"], states=a["states"])


def system(a):
    return dict(row_offsets=a["rows"], column_indices=a["columns"], values=a["values"], b=a["b"],
                x=a["x"], residual=a["residual"], workspace=a["workspace"], limit=a["limit"],
                status=a["status"], iterations=a["steps"], orders=a["orders"], states=a["states"], method="minres")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_batch_block_contract():
    a = buffers()
    args = assembly(a)
    a["assembled"].fill(42)
    for op in (ti.linalg, ti.graph.GraphBuilder()):
        for bad in (
            dict(shapes=a["as"]), dict(status=a["orders"]), dict(a_status=a["assembled"]),
            dict(h=(a["hr"], a["jc"], a["hv"])), dict(j=(a["jr"], a["jc"], ti.ndarray(ti.f64, 8))),
            dict(j_states=ti.ndarray(ti.i32, 3)), dict(orders=ti.ndarray(ti.i32, 1)),
            dict(a=(a["ar"], ti.ndarray(ti.i32, 7), a["av"])), dict(h_status=ti.ndarray(ti.i32, 4)),
            dict(out=(ti.ndarray(ti.i32, 8), a["columns"], a["values"])),
        ):
            with pytest.raises((ValueError, TypeError)):
                op.device_csr_batch_symmetric_block(**dict(args, **bad))
        old = a["columns"].shape
        try:
            a["columns"].shape = (2**29,)
            with pytest.raises(ValueError, match="byte range"):
                op.device_csr_batch_symmetric_block(**args)
        finally:
            a["columns"].shape = old
        for bad in (dict(rtol=math.nan), dict(preconditioner="jacobi"), dict(initial=a["x"])):
            with pytest.raises(ValueError):
                op.device_csr_batch_solve(**system(a), **bad)
    assert a["assembled"].to_numpy().tolist() == [42, 42]

    ids = set()
    for change in ({}, dict(a_status=a["aprior"]), dict(h_status=a["hprior"]), dict(j_status=a["jprior"]),
                   dict(j=(a["jr"], ti.ndarray(ti.i32, 4), ti.ndarray(ti.f32, 4)))):
        builder = ti.graph.GraphBuilder().device_csr_batch_symmetric_block(**dict(args, **change))
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            ids.add(node.graph_physical_plan_id)
            writes = {"offsets", "columns", "values", "states", "orders", "status"}
            assert [e.access for e in node.resource_effects] == [
                GraphAccess.WRITE if k in writes else GraphAccess.READ for k in node._arrays
            ]
    for method in ("minres", "cg", "bicgstab"):
        builder = ti.graph.GraphBuilder().device_csr_batch_solve(**dict(system(a), method=method))
        with closing(builder.compile()) as graph:
            ids.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(ids) == 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_batch_minres_from_csr():
    a = buffers()
    upload(a, dict(orders=[2, 1], states=[2, 0, 1, 0], rows=[0, 1, 2, -1, -1, 0, 1, -1, -1, -1],
                   columns=[1, 0] + [-1] * 6 + [0] + [-1] * 7, values=[1, 1] + [math.inf] * 6 + [-2] + [math.inf] * 7,
                   b=[1, 0, math.inf, math.inf, 4, math.inf, math.inf, math.inf], limit=[2, 1]))
    ti.linalg.device_csr_batch_solve(**system(a), rtol=1.0, atol=0)
    assert a["steps"].to_numpy().tolist() == [0, 0]
    assert a["status"].to_numpy().tolist() == [0, 0]
    with closing(ti.graph.GraphBuilder().device_csr_batch_solve(**system(a)).compile()) as graph:
        bound = graph.bind({})
        # The zero operator is only a breakdown diagnostic, outside the solve domain.
        for n, value, expected in ((1, -2, 0), (1, 0, 7), (0, 0, 6), (1, math.inf, 2), (1, 2**-126, 3), (1, -2, 0)):
            a["orders"][1] = n
            a["values"][8] = value
            graph.submit(bound).wait()
            assert a["status"].to_numpy().tolist() == [0, expected]
            assert a["x"].to_numpy().tolist() == [0, 1, 0, 0, -2 if not expected else 0, 0, 0, 0]
            assert a["residual"].to_numpy().tolist() == [0] * 8


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_batch_block_guards():
    a = buffers()
    frame = next(frames())
    for change, code in (
        (dict(shapes=[2**31-1, 1, 1, 1]), 2), (dict(js=[3, 1, 1, 0]), 4),
        (dict(jv=[math.inf] + frame["jv"][1:]), 3), ({}, 0),
    ):
        upload(a, dict(frame, **change))
        ti.linalg.device_csr_batch_symmetric_block(**assembly(a))
        assert a["assembled"].to_numpy().tolist() == [code, 0]
        assert a["orders"].to_numpy().tolist() == [-1 if code == 2 else 3, 2]
        ti.linalg.device_csr_batch_solve(**system(a), upstream_status=a["assembled"])
        assert a["status"].to_numpy().tolist() == [5 if code else 0, 0]
