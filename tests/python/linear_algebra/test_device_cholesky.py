"""Storage, numerical guards and graph dependencies for Cholesky solves."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.linalg._device_dense_factor import _layout
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_cholesky_contract():
    for width in (4, 8):
        limit = 2**31 // width
        assert _layout((limit - 1, 1, 1), width) == limit - 1
        assert _layout((1, 1), width, (1, limit - 1)) == 1
        for shape, rhs_shape in (((limit, 1, 1), None), ((1, 1), (1, limit)), ((2, 2, 2), (2, 2, limit // 4))):
            with pytest.raises(ValueError, match="byte range"):
                _layout(shape, width, rhs_shape)
    for shape in ((0, 0), (2,), (3, 2), (0, 1, 1), (1, 2, 2, 2)):
        with pytest.raises(ValueError):
            _layout(shape, 4)
    for rhs_shape in ((3,), (2, 2), (1, 3), (2, 3, 0)):
        with pytest.raises(ValueError):
            _layout((2, 3, 3), 4, rhs_shape)
    a, l, b, x = (ti.ndarray(ti.f32, (3, 3)) for _ in range(4))
    fs, status = (ti.ndarray(ti.i32, (1,)) for _ in range(2))
    for buf in (a, l, b, x, fs, status):
        buf.fill(42)
    for ops in (ti.linalg, ti.graph.GraphBuilder()):
        factor = ops.device_cholesky_factor
        solve = ops.device_cholesky_solve
        with pytest.raises(ValueError, match="alias"):
            factor(a, a, fs)
        with pytest.raises(ValueError, match="same shape"):
            factor(ti.ndarray(ti.f32, (1, 3, 3)), l, fs)
        with pytest.raises(TypeError, match="factor_status"):
            factor(a, l, ti.ndarray(ti.f32, (1,)))
        with pytest.raises(ValueError, match="status"):
            solve(l, fs, b, x, ti.ndarray(ti.i32, (2,)))
        with pytest.raises(ValueError, match="rhs"):
            solve(l, fs, ti.ndarray(ti.f32, (1, 3, 3)), x, status)
        with pytest.raises(ValueError, match="same shape"):
            solve(l, fs, b, ti.ndarray(ti.f32, (3, 2)), status)
        with pytest.raises(TypeError, match="rhs"):
            solve(l, fs, ti.ndarray(ti.f64, (3, 3)), x, status)
        for rhs, out, code in ((l, x, status), (b, l, status), (b, b, status), (b, x, fs)):
            with pytest.raises(ValueError, match="alias"):
                solve(l, fs, rhs, out, code)
    for buf in (a, l, b, x, fs, status):
        assert (buf.to_numpy() == 42).all()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_cholesky_identity():
    ids = set()
    for dtype, prefix, n, r in (
        (ti.f32, (), 2, 1), (ti.f64, (), 2, 1), (ti.f32, (1,), 2, 1),
        (ti.f32, (2,), 2, 1), (ti.f32, (), 3, 1), (ti.f32, (), 2, 2),
    ):
        a, l = (ti.ndarray(dtype, (*prefix, n, n)) for _ in range(2))
        b, x = (ti.ndarray(dtype, (*prefix, n, r)) for _ in range(2))
        fs, status = (ti.ndarray(ti.i32, prefix or (1,)) for _ in range(2))
        builder = ti.graph.GraphBuilder().device_cholesky_factor(a, l, fs)
        builder.device_cholesky_solve(l, fs, b, x, status)
        with closing(builder.compile()) as graph:
            f, s = (node.executable for node in graph._spec.nodes)
            ids.update([f.graph_physical_plan_id, s.graph_physical_plan_id])
            read, write = GraphAccess.READ, GraphAccess.WRITE
            assert [e.access for e in f.resource_effects] == [read, write, write]
            assert [e.access for e in s.resource_effects] == [read, read, read, write, write]
    # Changing only the RHS count reuses the factor plan.
    assert len(ids) == 11


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_cholesky_bad_arithmetic():
    a, l, b, x = (ti.ndarray(ti.f32, (7, 1, 1)) for _ in range(4))
    fs, status = (ti.ndarray(ti.i32, (7,)) for _ in range(2))
    a.from_numpy(np.array([4, -1, 0, np.inf, np.nan, 2.0**-130, 0.25], np.float32).reshape(a.shape))
    b.from_numpy(np.array([8] * 6 + [np.finfo(np.float32).max], np.float32).reshape(b.shape))
    l.fill(42)
    x.fill(42)
    ti.linalg.device_cholesky_factor(a, l, fs)
    ti.linalg.device_cholesky_solve(l, fs, b, x, status)
    np.testing.assert_array_equal(fs.to_numpy(), [0, 1, 1, -1, -1, 1, 0])
    np.testing.assert_array_equal(status.to_numpy(), [0, -2, -2, -2, -2, -2, -1])
    np.testing.assert_array_equal(l.to_numpy().ravel(), [2, 0, 0, 0, 0, 0, 0.5])
    np.testing.assert_array_equal(x.to_numpy().ravel(), [2, 0, 0, 0, 0, 0, 0])
    fs.fill(0)
    b.fill(8)
    l.from_numpy(np.array([2, -1, 0, np.inf, np.nan, 2.0**-130, 0.5], np.float32).reshape(l.shape))
    ti.linalg.device_cholesky_solve(l, fs, b, x, status)
    np.testing.assert_array_equal(status.to_numpy(), [0, -2, -2, -2, -2, -2, 0])
    np.testing.assert_array_equal(x.to_numpy().ravel(), [2, 0, 0, 0, 0, 0, 32])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_cholesky_vector_rhs():
    matrix = np.array([[4, 2], [2, 5]], np.float32)
    a, l = (ti.ndarray(ti.f32, (2, 2)) for _ in range(2))
    b, x = (ti.ndarray(ti.f32, 2) for _ in range(2))
    fs, status = (ti.ndarray(ti.i32, 1) for _ in range(2))
    a.from_numpy(matrix)
    ti.linalg.device_cholesky_factor(a, l, fs)
    with closing(ti.graph.GraphBuilder().device_cholesky_solve(l, fs, b, x, status).compile()) as graph:
        for rhs, expected in (([8, 12], [1, 2]), ([6, -1], [2, -1])):
            b.from_numpy(np.array(rhs, np.float32))
            graph.run({})
            assert status[0] == 0
            np.testing.assert_allclose(x.to_numpy(), expected, atol=1e-6)

    a, l = (ti.ndarray(ti.f32, (3, 2, 2)) for _ in range(2))
    b, x = (ti.ndarray(ti.f32, (3, 2)) for _ in range(2))
    fs, status = (ti.ndarray(ti.i32, 3) for _ in range(2))
    a.from_numpy(np.stack([matrix] * 3))
    b.from_numpy(np.array([[8, 12], [1, np.inf], [6, -1]], np.float32))
    x.fill(42)
    ti.linalg.device_cholesky_factor(a, l, fs)
    ti.linalg.device_cholesky_solve(l, fs, b, x, status)
    np.testing.assert_array_equal(status.to_numpy(), [0, -1, 0])
    np.testing.assert_allclose(x.to_numpy(), [[1, 2], [0, 0], [2, -1]], atol=1e-6)
