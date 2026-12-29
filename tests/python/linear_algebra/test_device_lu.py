"""Device LU contract, resource effects and plan specialization."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_lu_contract():
    a, lu, b, x = (ti.ndarray(ti.f32, (3, 3)) for _ in range(4))
    perm = ti.ndarray(ti.i32, 3)
    fs, status = (ti.ndarray(ti.i32, 1) for _ in range(2))
    for ops in (ti.linalg, ti.graph.GraphBuilder()):
        factor, solve = ops.device_lu_factor, ops.device_lu_solve
        with pytest.raises(ValueError, match="alias"):
            factor(a, a, perm, fs)
        with pytest.raises(ValueError, match="same shape"):
            factor(ti.ndarray(ti.f32, (1, 3, 3)), lu, perm, fs)
        with pytest.raises(TypeError, match="perm"):
            factor(a, lu, ti.ndarray(ti.f32, 3), fs)
        with pytest.raises(ValueError, match="perm"):
            factor(a, lu, ti.ndarray(ti.i32, (1, 3)), fs)
        with pytest.raises(ValueError, match="factor_status"):
            factor(a, lu, perm, ti.ndarray(ti.i32, 2))
        with pytest.raises(ValueError, match="alias"):
            solve(lu, perm, fs, b, x, fs)
        with pytest.raises(TypeError, match="transpose"):
            solve(lu, perm, fs, b, x, status, transpose=1)
        with pytest.raises(TypeError, match="rhs"):
            solve(lu, perm, fs, ti.ndarray(ti.f64, (3, 3)), x, status)
        with pytest.raises(ValueError, match="rhs"):
            solve(lu, perm, fs, ti.ndarray(ti.f32, 2), ti.ndarray(ti.f32, 2), status)
        with pytest.raises(ValueError, match="same shape"):
            solve(lu, perm, fs, ti.ndarray(ti.f32, 3), ti.ndarray(ti.f32, (3, 1)), status)
        for rhs, out in ((b, b), (lu, x), (b, lu)):
            with pytest.raises(ValueError, match="alias"):
                solve(lu, perm, fs, rhs, out, status, transpose=True)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_lu_identity():
    ids = set()
    for dtype, prefix, n, r in (
        (ti.f32, (), 2, 1), (ti.f64, (), 2, 1), (ti.f32, (1,), 2, 1),
        (ti.f32, (2,), 2, 1), (ti.f32, (), 3, 1), (ti.f32, (), 2, 2),
    ):
        a, lu = (ti.ndarray(dtype, (*prefix, n, n)) for _ in range(2))
        b, x = (ti.ndarray(dtype, (*prefix, n, r)) for _ in range(2))
        fs, status = (ti.ndarray(ti.i32, prefix or (1,)) for _ in range(2))
        perm = ti.ndarray(ti.i32, (*prefix, n))
        builder = ti.graph.GraphBuilder().device_lu_factor(a, lu, perm, fs)
        for transpose in (False, True):
            builder.device_lu_solve(lu, perm, fs, b, x, status, transpose=transpose)
        with closing(builder.compile()) as graph:
            f, s, t = (node.executable for node in graph._spec.nodes)
            for op in (f, s, t):
                ids.add(op.graph_physical_plan_id)
                assert op.exclusive_graph_submission
            read, write = GraphAccess.READ, GraphAccess.WRITE
            assert [e.access for e in f.resource_effects] == [read, write, write, write]
            for op in (s, t):
                assert [e.access for e in op.resource_effects] == [read, read, read, read, write, write]
    # Changing only the RHS count reuses the factor plan.
    assert len(ids) == 17


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_lu_scalar_batch():
    a, lu, rhs, out = (ti.ndarray(ti.f32, (3, 1, 1)) for _ in range(4))
    perm = ti.ndarray(ti.i32, (3, 1))
    fs, status = (ti.ndarray(ti.i32, 3) for _ in range(2))
    a.from_numpy(np.array([-2, 0, 2**-90], np.float32).reshape(3, 1, 1))
    rhs.from_numpy(np.array([4, 1, 2**-89], np.float32).reshape(3, 1, 1))
    ti.linalg.device_lu_factor(a, lu, perm, fs)
    assert fs.to_numpy().tolist() == [0, 1, 0]
    for transpose in (False, True):
        ti.linalg.device_lu_solve(lu, perm, fs, rhs, out, status, transpose=transpose)
        assert status.to_numpy().tolist() == [0, -2, 0]
        np.testing.assert_allclose(out.to_numpy().ravel(), [-2, 0, 2], atol=1e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_lu_vector_rhs():
    # A row swap exercises the permutation on different sides for A and A.T.
    matrix = np.array([[0, 2], [1, 3]], np.float32)
    a, lu = (ti.ndarray(ti.f32, (2, 2)) for _ in range(2))
    b, x = (ti.ndarray(ti.f32, 2) for _ in range(2))
    perm = ti.ndarray(ti.i32, 2)
    fs, status = (ti.ndarray(ti.i32, 1) for _ in range(2))
    a.from_numpy(matrix)
    b.from_numpy(np.array([4, 7], np.float32))
    ti.linalg.device_lu_factor(a, lu, perm, fs)
    for transpose, expected in ((False, [1, 2]), (True, [-2.5, 4])):
        ti.linalg.device_lu_solve(lu, perm, fs, b, x, status, transpose=transpose)
        assert status[0] == 0
        np.testing.assert_allclose(x.to_numpy(), expected, atol=1e-6)

    a, lu = (ti.ndarray(ti.f32, (3, 2, 2)) for _ in range(2))
    b, x = (ti.ndarray(ti.f32, (3, 2)) for _ in range(2))
    perm = ti.ndarray(ti.i32, (3, 2))
    fs, status = (ti.ndarray(ti.i32, 3) for _ in range(2))
    a.from_numpy(np.stack([matrix, np.zeros_like(matrix), matrix]))
    b.from_numpy(np.array([[4, 7], [1, 1], [2, 5]], np.float32))
    x.fill(42)
    builder = ti.graph.GraphBuilder().device_lu_factor(a, lu, perm, fs)
    builder.device_lu_solve(lu, perm, fs, b, x, status, transpose=True)
    with closing(builder.compile()) as graph:
        graph.run({})
        np.testing.assert_array_equal(status.to_numpy(), [0, -2, 0])
        np.testing.assert_allclose(x.to_numpy(), [[-2.5, 4], [0, 0], [-0.5, 2]], atol=1e-6)
