"""Dynamic CSR equation contracts, breakdowns and true residual stopping."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def put(buf, data):
    buf.from_numpy(np.asarray(data, {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[buf.dtype]))


def require_precision(dtype):
    if ti.cfg.arch == ti.vulkan and dtype == ti.f64:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_int64") and caps.get("spirv_has_float64")):
            pytest.skip("Vulkan f64 requires shaderFloat64 and shaderInt64")


def problem(dtype=ti.f32):
    require_precision(dtype)
    a = dict(
        extent=ti.DeviceExtent(8), row_offsets=ti.ndarray(ti.i32, 3), column_indices=ti.ndarray(ti.i32, 8),
        values=ti.ndarray(dtype, 8), b=ti.ndarray(dtype, 2), x=ti.ndarray(dtype, 2), residual=ti.ndarray(dtype, 2),
        workspace=ti.ndarray(dtype, 8), limit=ti.ndarray(ti.i32, 1), status=ti.ndarray(ti.i32, 1),
        iterations=ti.ndarray(ti.i32, 1),
    )
    put(a["extent"].state, [4, 0])
    put(a["row_offsets"], [0, 2, 4])
    put(a["column_indices"], [0, 0, 1, 1] + [-1] * 4)
    put(a["values"], [-1, 2, 0, 1] + [math.inf] * 4)
    put(a["b"], [3, 4])
    a["limit"].fill(1)
    return a


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_diagonal_refresh_and_bad_indices():
    a = problem()
    a.update(preconditioner="jacobi", atol=0.0)
    with closing(ti.graph.GraphBuilder().device_csr_solve(**a).compile()) as graph:
        bound = graph.bind({})
        for diag, answer in (([-1, 2, 0, 1], [3, 4]), ([3, -3, 1, 1], None), ([1, 2, 3, 1], [1, 1])):
            put(a["values"], diag + [math.inf] * 4)
            graph.submit(bound).wait()
            assert a["status"][0] == (3 if answer is None else 0)
            assert a["iterations"][0] == int(answer is not None)
            assert a["x"].to_numpy().tolist() == (answer or [0, 0])
            assert a["residual"].to_numpy().tolist() == [0, 0]
        for state, rows, col, limit, expected in (
            ([9, 0], [0, 2, 9], 0, 1, 4),
            ([4, 1], [0, 2, 4], 0, 1, 4),
            ([4, 0], [0, 2**31 - 1, 4], 0, 1, 2),
            ([4, 0], [0, 2, 4], 2**31 - 1, 1, 2),
            ([4, 0], [0, 2, 4], 0, -1, 2),
            ([4, 0], [0, 2, 4], 0, 1, 0),
        ):
            put(a["extent"].state, state)
            put(a["row_offsets"], rows)
            a["column_indices"][0] = col
            a["limit"][0] = limit
            graph.submit(bound).wait()
            assert a["status"][0] == expected
            assert a["x"].to_numpy().tolist() == ([0, 0] if expected else [1, 1])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_curvature_and_zero_diagonal():
    a = problem()
    put(a["column_indices"], [1, 0, 0, 1] + [-1] * 4)
    put(a["values"], [2, 1, 2, 1] + [0] * 4)
    put(a["b"], [1, -1])
    for preconditioner in (None, "jacobi"):
        ti.linalg.device_csr_solve(**a, preconditioner=preconditioner)
        assert a["status"][0] == 3 and a["iterations"][0] == 0
    # Invertible with zero diagonal. BiCGSTAB can finish at alpha, or break
    # down on the first shadow product, depending on the right hand side.
    put(a["values"], [1, 0, 1, 0] + [0] * 4)
    for rhs, status in (([1, 1], 0), ([1, 0], 3), ([0, 0], 0)):
        put(a["b"], rhs)
        ti.linalg.device_csr_solve(**a, method="bicgstab")
        assert a["status"][0] == status and a["iterations"][0] == int(rhs == [1, 1])
        assert a["x"].to_numpy().tolist() == ([0, 0] if status else rhs)
        assert a["residual"].to_numpy().tolist() == [0, 0]

    # With b = e0 the intermediate residual is -e1. A zero t or zero
    # projection onto t must fail before accepting the intermediate x.
    put(a["b"], [1, 0])
    for coupling in (0, 1):
        put(a["values"], [coupling, 1, 1, 0] + [0] * 4)
        ti.linalg.device_csr_solve(**a, method="bicgstab")
        assert a["status"][0] == 3 and a["iterations"][0] == 0
        assert a["x"].to_numpy().tolist() == [0, 0]

    # True residual (2^-32, 0). The CG increment rounds away at x[0] = 1.
    put(a["values"], [-1, 2, -1, 2] + [0] * 4)
    put(a["b"], [2**-32, 3])
    seed = ti.ndarray(ti.f32, 2)
    put(seed, [1, 2])
    ti.linalg.device_csr_solve(**a, initial=seed, atol=0)
    assert a["status"][0] == 3 and a["iterations"][0] == 1
    assert seed.to_numpy().tolist() == [1, 2]


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=True, offline_cache=False)
def test_scaled_norm_keeps_small_components(dtype):
    require_precision(dtype)

    # Each small square rounds away after 1, but together they change the
    # norm by many ulps. Check both sides of the stopping test on A = I.
    n = 257
    fp, small = (np.float32, 2**-12) if dtype == ti.f32 else (np.float64, 2**-27)
    rtol = 2**-5
    a = dict(
        extent=ti.DeviceExtent(n), row_offsets=ti.ndarray(ti.i32, n + 1), column_indices=ti.ndarray(ti.i32, n),
        values=ti.ndarray(dtype, n), b=ti.ndarray(dtype, n), initial=ti.ndarray(dtype, n), x=ti.ndarray(dtype, n),
        residual=ti.ndarray(dtype, n), workspace=ti.ndarray(dtype, 4 * n), limit=ti.ndarray(ti.i32, 1),
        status=ti.ndarray(ti.i32, 1), iterations=ti.ndarray(ti.i32, 1), atol=0, rtol=rtol,
    )
    put(a["extent"].state, [n, 0])
    put(a["row_offsets"], np.arange(n + 1))
    put(a["column_indices"], np.arange(n))
    a["values"].fill(1)
    a["limit"].fill(0)

    # Keep detecting a normalized square that underflows, then recover.
    underflow = np.zeros(n, fp)
    underflow[:2] = (1, 2**-100 if dtype == ti.f32 else 2**-600)
    put(a["b"], underflow)
    a["initial"].fill(0)
    ti.linalg.device_csr_solve(**a)
    assert a["status"][0] == 3

    for dominant in (0, n - 1):
        unit = np.zeros(n, fp)
        unit[dominant] = 1
        mixed = np.full(n, small, fp)
        mixed[dominant] = 1
        for rhs, residual in (
            (unit, rtol * mixed),
            (mixed, rtol * (1 + 16 * np.finfo(fp).eps) * unit),
            (unit, rtol * unit),
        ):
            seed = rhs - residual
            put(a["b"], rhs)
            put(a["initial"], seed)
            ti.linalg.device_csr_solve(**a)
            expected = rhs - seed
            assert a["status"][0] == int(math.hypot(*expected) > rtol * math.hypot(*rhs))
            assert a["iterations"][0] == 0
            np.testing.assert_array_equal(a["x"].to_numpy(), seed)
            np.testing.assert_array_equal(a["residual"].to_numpy(), expected)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_scaled_norm_and_underflow(dtype):
    a = problem(dtype)
    seed = ti.ndarray(dtype, 2)
    a.update(initial=seed, atol=0.0, rtol=0.0)
    tiny = 2.0**(-100 if dtype == ti.f32 else -600)
    huge = 1.0 / tiny
    with closing(ti.graph.GraphBuilder().device_csr_solve(**a).compile()) as graph:
        bound = graph.bind({})
        for scale, start, rhs, budget, code in (
            (1, 0, tiny, 0, 1),  # squaring the residual directly would give zero
            (1, 0, tiny, 1, 3),  # rho underflows
            (tiny, tiny, 0, 0, 3),  # a nonzero matrix product underflows
            (huge, huge, 0, 0, 3),
            (1, 0, huge, 0, 1),
            (1, math.inf, 0, 0, 2),
            (1, 0, math.nan, 0, 2),
            (math.inf, 0, 0, 0, 2),
            (1, 1, 1, 0, 0),
        ):
            put(a["values"], [scale, 0, 1, 0] + [0] * 4)
            put(seed, [start, 0])
            put(a["b"], [rhs, 0])
            a["limit"][0] = budget
            graph.submit(bound).wait()
            assert a["status"][0] == code, (scale, start, rhs, budget)
            assert a["iterations"][0] == 0
            assert a["x"][0] == (start if code < 2 else 0)
            assert a["residual"][0] == (rhs if code == 1 else 0)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_solver_options_and_storage():
    a = problem(ti.f64)
    seed = ti.ndarray(ti.f64, 2)
    put(seed, [3, 2])
    a["limit"][0] = 0
    a["status"][0] = 42
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        op = owner.device_csr_solve
        for change in (dict(workspace=a["values"]), dict(initial=a["x"]), dict(upstream_status=a["limit"])):
            with pytest.raises(ValueError, match="alias"):
                op(**dict(a, **change))
        for key in ("x", "residual", "workspace", "initial"):
            with pytest.raises(TypeError, match="same dtype"):
                op(**dict(a, **{key: ti.ndarray(ti.f32, 2)}))
        for key in ("workspace", "x", "b", "limit", "status", "initial"):
            dtype = ti.i32 if key in ("limit", "status") else ti.f64
            with pytest.raises(ValueError):
                op(**dict(a, **{key: ti.ndarray(dtype, 3)}))
        for key in ("atol", "rtol"):
            for v in (-1, math.inf, math.nan, True, 2**2000, 1e-310):
                with pytest.raises((ValueError, TypeError), match=key):
                    op(**a, **{key: v})
        with pytest.raises(ValueError, match="preconditioner"):
            op(**a, method="bicgstab", preconditioner="jacobi")
        with pytest.raises(ValueError, match="method"):
            op(**a, method="auto")
        for key, size in (("workspace", 2**28), ("column_indices", 2**29)):
            shape = a[key].shape
            try:
                a[key].shape = (size,)
                with pytest.raises(ValueError, match="byte range"):
                    op(**a)
            finally:
                a[key].shape = shape
    assert a["status"][0] == 42
    plans = set()
    for options, expected in (
        (dict(initial=seed, rtol=0.5), 0),
        (dict(initial=seed, rtol=0.25), 1),
        (dict(initial=seed, atol=2.0), 0),
        (dict(initial=seed, atol=2.0 - 2**-33), 1),
        (dict(atol=2.0), 1),
    ):
        with closing(ti.graph.GraphBuilder().device_csr_solve(**a, **options).compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
            graph.submit(graph.bind({})).wait()
            assert a["status"][0] == expected and a["iterations"][0] == 0
    assert len(plans) == 5
