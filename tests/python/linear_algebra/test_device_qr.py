"""QR resource contract, plan identity and square boundary cases."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.linalg._device_dense_factor import check_matrix_sizes
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_qr_contract():
    for width in (4, 8):
        limit = 2**31 // width
        check_matrix_sizes(width, (limit - 1, 1))
        with pytest.raises(ValueError, match="byte range"):
            check_matrix_sizes(width, (2, limit // 2, 1))
        with pytest.raises(ValueError, match="positive"):
            check_matrix_sizes(width, (2, 0))
    a, f, b, w = (ti.ndarray(ti.f32, (3, 2)) for _ in range(4))
    fs, status = (ti.ndarray(ti.i32, 1) for _ in range(2))
    t = ti.ndarray(ti.f32, 2)
    x = ti.ndarray(ti.f32, (2, 2))
    for ops in (ti.linalg, ti.graph.GraphBuilder()):
        factor, apply, solve = ops.device_qr_factor, ops.device_qr_apply, ops.device_qr_solve
        with pytest.raises(ValueError, match="M >= N"):
            factor(a, ti.ndarray(ti.f32, (2, 3)), t, fs)
        with pytest.raises(ValueError, match="same shape"):
            factor(b, ti.ndarray(ti.f32, (1, 3, 2)), ti.ndarray(ti.f32, (1, 2)), fs)
        with pytest.raises(TypeError, match="tau"):
            factor(a, f, ti.ndarray(ti.f64, 2), fs)
        with pytest.raises(ValueError, match="tau"):
            factor(a, f, ti.ndarray(ti.f32, 3), fs)
        with pytest.raises(ValueError, match="factor_status"):
            factor(a, f, t, ti.ndarray(ti.i32, 2))
        with pytest.raises(ValueError, match="alias"):
            factor(a, a, t, fs)
        with pytest.raises(ValueError, match="alias"):
            apply(f, t, fs, b, b, status)
        with pytest.raises(TypeError, match="transpose"):
            apply(f, t, fs, b, w, status, transpose=1)
        with pytest.raises(ValueError, match="out"):
            apply(f, t, fs, b, x, status)
        with pytest.raises(ValueError, match="rhs"):
            solve(f, t, fs, x, b, w, status)
        with pytest.raises(ValueError, match="workspace"):
            solve(f, t, fs, b, x, ti.ndarray(ti.f32, (3, 1)), status)
        with pytest.raises(ValueError, match="out"):
            solve(f, t, fs, b, a, w, status)
        for work, code in ((b, status), (f, status), (w, fs)):
            with pytest.raises(ValueError, match="alias"):
                solve(f, t, fs, b, x, work, code)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_qr_plan_identity():
    ids = set()
    for dtype, prefix, m, n, r in (
        (ti.f32, (), 3, 2, 1), (ti.f64, (), 3, 2, 1), (ti.f32, (1,), 3, 2, 1),
        (ti.f32, (2,), 3, 2, 1), (ti.f32, (), 4, 2, 1), (ti.f32, (), 3, 3, 1), (ti.f32, (), 3, 2, 2),
    ):
        a, f = (ti.ndarray(dtype, (*prefix, m, n)) for _ in range(2))
        b, y, w = (ti.ndarray(dtype, (*prefix, m, r)) for _ in range(3))
        x = ti.ndarray(dtype, (*prefix, n, r))
        fs, status = (ti.ndarray(ti.i32, prefix or (1,)) for _ in range(2))
        t = ti.ndarray(dtype, (*prefix, n))
        builder = ti.graph.GraphBuilder().device_qr_factor(a, f, t, fs)
        for transpose in (False, True):
            builder.device_qr_apply(f, t, fs, b, y, status, transpose=transpose)
        builder.device_qr_solve(f, t, fs, b, x, w, status)
        with closing(builder.compile()) as graph:
            for node, reads, writes in zip(graph._spec.nodes, (1, 4, 4, 4), (3, 2, 2, 3)):
                op = node.executable
                ids.add(op.graph_physical_plan_id)
                assert op.exclusive_graph_submission
                effects = [e.access for e in op.resource_effects]
                assert effects == [GraphAccess.READ] * reads + [GraphAccess.WRITE] * writes
    assert len(ids) == 27  # Factor plan is independent of RHS width.


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_qr_scaled_square():
    a, f, b, y, x, w = (ti.ndarray(ti.f32, (2, 2)) for _ in range(6))
    tau = ti.ndarray(ti.f32, 2)
    fs, status = (ti.ndarray(ti.i32, 1) for _ in range(2))
    # Different column scales, zero tail and a negative diagonal.
    a.from_numpy(np.array([[-2**-90, 0], [0, 2**90]], np.float32))
    b.from_numpy(a.to_numpy())
    ti.linalg.device_qr_factor(a, f, tau, fs)
    assert fs[0] == 0 and tau.to_numpy().tolist() == [0, 0]
    ti.linalg.device_qr_solve(f, tau, fs, b, x, w, status)
    assert status[0] == 0
    np.testing.assert_allclose(x.to_numpy(), np.eye(2), atol=1e-6)
    # A reciprocal of 2**127 is subnormal. The solution is still representable.
    a.from_numpy(np.array([[2**127, 0], [0, -2**127]], np.float32))
    b.from_numpy(a.to_numpy())
    ti.linalg.device_qr_factor(a, f, tau, fs)
    ti.linalg.device_qr_solve(f, tau, fs, b, x, w, status)
    assert fs[0] == status[0] == 0
    np.testing.assert_allclose(x.to_numpy(), np.eye(2), atol=1e-6)
    b[1, 0] = float("inf")
    for transpose in (True, False):
        y.fill(42)
        ti.linalg.device_qr_apply(f, tau, fs, b, y, status, transpose=transpose)
        assert status[0] == -1 and not y.to_numpy().any()
    a[0, 1] = float("nan")
    ti.linalg.device_qr_factor(a, f, tau, fs)
    assert fs[0] == -1 and not f.to_numpy().any() and not tau.to_numpy().any()
