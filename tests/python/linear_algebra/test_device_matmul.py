"""Check shape arithmetic, retained access modes and storage aliasing for dense products."""

from array import array
from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.linalg._device_matmul import _layout
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_matmul_contract():
    # Product of dimensions and scalar width, including independent batches.
    for fp, limit in ((ti.f32, 2**29), (ti.f64, 2**28)):
        assert _layout((limit - 1, 1), (1, 1), (limit - 1, 1), fp, False, False) == (limit - 1, 1, 1)
        for shapes in (
            ((1, limit), (limit, 1), (1, 1)),
            ((1, 1), (limit, 1, 1), (limit, 1, 1)),
            ((2, 2**14, 1), (1, 2**14), (2, 2**14, 2**14)),
        ):
            with pytest.raises(ValueError, match="byte range"):
                _layout(*shapes, fp, False, False)

    a, b, out = (ti.ndarray(ti.f32, (3, 3)) for _ in range(3))
    for x in (a, b, out):
        x.fill(42)
    for mm in (ti.linalg.device_matmul, ti.graph.GraphBuilder().device_matmul):
        for x in (a, b):
            with pytest.raises(ValueError, match="alias"):
                mm(a, b, x)
        with pytest.raises(ValueError, match="2D or 3D"):
            mm(a, ti.ndarray(ti.f32, (3,)), out)
        with pytest.raises(ValueError, match="inner"):
            mm(a, ti.ndarray(ti.f32, (3, 2)), out, transpose_b=True)
        with pytest.raises(ValueError, match="batch"):
            mm(ti.ndarray(ti.f32, (2, 3, 3)), ti.ndarray(ti.f32, (1, 3, 3)), out)
        with pytest.raises(ValueError, match="output shape"):
            mm(ti.ndarray(ti.f32, (1, 3, 3)), b, out)
        with pytest.raises(TypeError, match="same dtype"):
            mm(a, b, ti.ndarray(ti.f64, (3, 3)))
        with pytest.raises(TypeError, match="scalar"):
            mm(a, ti.ndarray(ti.i32, (3, 3)), out)
        for kw in (dict(transpose_a=1), dict(transpose_b=None), dict(alpha=True), dict(beta="0")):
            with pytest.raises(TypeError):
                mm(a, b, out, **kw)
        for value in (np.inf, np.nan, 2**2000, 2**-130, 2**-180):
            with pytest.raises(ValueError, match="beta"):
                mm(a, b, out, beta=value)
    for x in (a, b, out):
        assert (x.to_numpy() == 42).all()


@test_utils.test(arch=ti.cpu, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_matmul_identity():
    ids = set()
    for fp, left_batch, right_batch, ta, tb, alpha, beta in (
        (ti.f64, True, True, False, False, 1, 0),
        (ti.f64, True, True, True, False, 1, 0),
        (ti.f64, True, True, False, True, 1, 0),
        (ti.f64, True, True, False, False, 1 + 2**-33, 0),
        (ti.f64, True, True, False, False, 1, 2**-33),
        (ti.f64, True, False, False, False, 1, 0),
        (ti.f64, False, True, False, False, 1, 0),
        (ti.f32, True, True, False, False, 1, 0),
    ):
        a = ti.ndarray(fp, (2, 2, 2) if left_batch else (2, 2))
        b = ti.ndarray(fp, (2, 2, 2) if right_batch else (2, 2))
        out = ti.ndarray(fp, (2, 2, 2))
        builder = ti.graph.GraphBuilder().device_matmul(
            a, b, out, transpose_a=ta, transpose_b=tb, alpha=alpha, beta=beta,
        )
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            ids.add(node.graph_physical_plan_id)
            access = [e.access for e in node.resource_effects]
            assert access == [GraphAccess.READ, GraphAccess.READ, GraphAccess.READ_WRITE if beta else GraphAccess.WRITE]
    assert len(ids) == 8


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_matmul_shared_read(tmp_path):
    # A single retained array can occupy both read-only slots of a Gram product.
    x = ti.ndarray(ti.f32, (2, 3))
    out = ti.ndarray(ti.f32, (2, 2))
    src = np.array([[1, 2, 3], [-1, 2, 0]], dtype=np.float32)
    x.from_numpy(src)
    out.fill(float("nan"))
    ti.linalg.device_matmul(x, x, out, transpose_b=True)
    np.testing.assert_array_equal(out.to_numpy(), src @ src.T)
    path = tmp_path / "shared_read.tcm"
    with closing(ti.graph.GraphBuilder().device_matmul(x, x, out, transpose_b=True).compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("self_product", graph, source_bindings=dict(x=x, out=out))
        module.archive(str(path))
        graph.submit(graph.bind({})).wait()
        np.testing.assert_array_equal(out.to_numpy(), src @ src.T)
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as loaded:
        a = runtime.ndarray("f32", (2, 3))
        d = runtime.ndarray("f32", (2, 2))
        a.write(array("f", src.ravel()))
        with loaded.execution_plan("self_product").prepare(loaded, dict(x=a, out=d)) as call:
            with call.submit() as ticket:
                ticket.wait()
            np.testing.assert_array_equal(np.frombuffer(d.read(), dtype=np.float32).reshape(2, 2), src @ src.T)
