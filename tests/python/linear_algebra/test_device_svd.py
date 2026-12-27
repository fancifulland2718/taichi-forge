"""Resource checks, physical plan identity and cancellation boundaries for device SVD."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_svd as example
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.linalg._device_dense_factor import check_matrix_sizes
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_svd_contract():
    for width in (4, 8):
        limit = 2**31 // width
        check_matrix_sizes(width, (limit - 1, 1))
        with pytest.raises(ValueError, match="byte range"):
            check_matrix_sizes(width, (2, limit // 2, 1))
        with pytest.raises(ValueError, match="positive"):
            check_matrix_sizes(width, (2, 0))
    a = example.buffers(shape=(3, 2))
    u, s, v, fs, b, x, rank, status = (a[k] for k in ("u", "s", "v", "factor_status", "rhs", "out", "rank", "status"))
    for ops in (ti.linalg, ti.graph.GraphBuilder()):
        factor, solve = ops.device_svd_factor, ops.device_svd_solve
        for value in (0, -1, 2**31, False, 1.5):
            with pytest.raises(ValueError, match="max_sweeps"):
                factor(a["a"], u, s, v, fs, max_sweeps=value)
        for value in (-1, 1.1, np.nan, np.inf, True, "0", 2.0**-127):
            with pytest.raises(ValueError, match="rcond"):
                solve(u, s, v, fs, b, x, rank, status, rcond=value)
        with pytest.raises(ValueError, match="alias"):
            factor(u, u, s, v, fs)
        with pytest.raises(ValueError, match="thin factors"):
            factor(a["a"], u, ti.ndarray(ti.f32, 1), v, fs)
        with pytest.raises(ValueError, match="a must"):
            factor(ti.ndarray(ti.f32, (1, 3, 2)), u, s, v, fs)
        with pytest.raises(TypeError, match="v must"):
            factor(a["a"], u, s, ti.ndarray(ti.f64, (2, 2)), fs)
        with pytest.raises(TypeError, match="rank"):
            solve(u, s, v, fs, b, x, ti.ndarray(ti.f32, 1), status)
        with pytest.raises(ValueError, match="status"):
            solve(u, s, v, fs, b, x, rank, ti.ndarray(ti.i32, 2))
        with pytest.raises(ValueError, match="rhs"):
            solve(u, s, v, fs, x, b, rank, status)
        with pytest.raises(ValueError, match="out"):
            solve(u, s, v, fs, b, ti.ndarray(ti.f32, (2, 1)), rank, status)
        for dest, number in ((v, rank), (b, rank), (x, status), (x, fs)):
            with pytest.raises(ValueError, match="alias"):
                solve(u, s, v, fs, b, dest, number, status)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_svd_plans():
    ids = set()
    for dtype, shape, r in (
        (ti.f32, (3, 2), 1), (ti.f64, (3, 2), 1), (ti.f32, (1, 3, 2), 1),
        (ti.f32, (2, 3, 2), 1), (ti.f32, (2, 3), 1), (ti.f32, (3, 2), 2),
    ):
        a = example.buffers(dtype, shape=shape, columns=r)
        factors = a["u"], a["s"], a["v"], a["factor_status"]
        builder = ti.graph.GraphBuilder()
        for count in (1, 32):
            builder.device_svd_factor(a["a"], *factors, max_sweeps=count)
        for relative in (0, None, 1):
            builder.device_svd_solve(*factors, a["rhs"], a["out"], a["rank"], a["status"], rcond=relative)
        with closing(builder.compile()) as graph:
            for node, reads, writes in zip(graph._spec.nodes, (1, 1, 5, 5, 5), (4, 4, 3, 3, 3)):
                op = node.executable
                ids.add(op.graph_physical_plan_id)
                assert op.exclusive_graph_submission
                effects = [e.access for e in op.resource_effects]
                assert effects == [GraphAccess.READ] * reads + [GraphAccess.WRITE] * writes
    assert len(ids) == 28  # Two factor plans are independent of RHS width.


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_svd_rank_one_and_extreme_scales():
    arrays = example.buffers(shape=(4, 6), columns=1)
    arrays["a"].fill(1)
    arrays["rhs"].fill(6)
    example.apply(arrays, "refresh")
    assert arrays["factor_status"][0] == arrays["status"][0] == 0
    assert arrays["rank"][0] == 1
    np.testing.assert_allclose(arrays["out"].to_numpy(), np.ones((6, 1)), atol=2e-5)

    a = example.buffers(shape=(2, 2))
    factors = a["u"], a["s"], a["v"], a["factor_status"]
    for high, low in ((2.0**90, 2.0**-90), (2.0**127, 2.0**127)):
        matrix = np.diag([low, -high]).astype(np.float32)
        a["a"].from_numpy(matrix)
        a["rhs"].from_numpy(matrix)
        ti.linalg.device_svd_factor(a["a"], *factors)
        assert a["factor_status"][0] == 0
        np.testing.assert_allclose(a["s"].to_numpy(), [high, low], rtol=1e-6, atol=0)
        for cutoff, rank in ((0, 2), (1, 0)):
            ti.linalg.device_svd_solve(*factors, a["rhs"], a["out"], a["rank"], a["status"], rcond=cutoff)
            assert a["status"][0] == 0 and a["rank"][0] == rank
            np.testing.assert_allclose(a["out"].to_numpy(), np.eye(2) * (rank == 2), atol=1e-6)
        a["rhs"].from_numpy(np.array([[low, -low], [-high, -high]], np.float32))
        ti.linalg.device_svd_solve(*factors, a["rhs"], a["out"], a["rank"], a["status"], rcond=0)
        assert a["status"][0] == 0 and a["rank"][0] == 2
        np.testing.assert_allclose(a["out"].to_numpy(), [[1, -1], [1, 1]], atol=1e-6)
