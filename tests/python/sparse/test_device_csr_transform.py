"""Ordinary CSR transforms and fused vector products on changing prefixes."""

from contextlib import closing

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _array(data, dtype=ti.f32):
    a = ti.ndarray(dtype, len(data))
    a.from_numpy(np.asarray(data, {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[dtype]))
    return a


def _matrix(dtype):
    # Duplicate and unsorted columns, an empty row and a poisoned inactive tail.
    offsets = _array([0, 3, 3, 5], ti.i32)
    columns = _array([2, 0, 0, 0, 2, -9], ti.i32)
    values = _array([1, 4, -1, 2, 3, np.nan], dtype)
    extent = ti.DeviceExtent(6)
    extent.set(5)
    return (offsets, columns, values), extent, ti.ndarray(ti.i32, 1)


def _check(status, out, expected, code=0):
    assert status[0] == code
    np.testing.assert_array_equal(out.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_transform():
    for dtype in (ti.f32, ti.f64):
        if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
            caps = ti.lang.impl.get_runtime().prog.get_device_caps()
            if not (caps.get("spirv_has_int64") and caps.get("spirv_has_float64")):
                continue
        a, extent, status = _matrix(dtype)
        diagonal = ti.ndarray(dtype, 3)
        values = ti.ndarray(dtype, 6)
        delta = _array([2, 0, -3], dtype)
        ti.linalg.device_csr_diagonal(*a, diagonal, status, extent=extent)
        _check(status, diagonal, [3, 0, 3])
        for increment, code in ((0, 0), (2, 6), (np.inf, 4), (0, 0)):
            delta[1] = increment
            ti.linalg.device_csr_add_diagonal(*a, delta, values, status, extent=extent)
            _check(status, values, [1, 6, -1, 2, 0, 0] if not code else [0] * 6, code)

        left = _array([3, 2, -1], dtype)
        right = _array([2, 1, 4], dtype)
        for kwargs, expected in (
            (dict(row_scale=left), [3, 12, -3, -2, -3, 0]),
            (dict(column_scale=right), [4, 8, -2, 4, 12, 0]),
            (dict(row_scale=left, column_scale=right), [12, 24, -6, -4, -12, 0]),
        ):
            ti.linalg.device_csr_scale(*a, values, status, extent=extent, **kwargs)
            _check(status, values, expected)
        a[1][0] = 3
        ti.linalg.device_csr_scale(*a, values, status, extent=extent, row_scale=left, cols=4)
        _check(status, values, [3, 12, -3, -2, -3, 0])
        ti.linalg.device_csr_scale(*a, values, status, extent=extent, row_scale=left)
        _check(status, values, [0] * 6, 3)
        a[1][0] = 2
        right[2] = np.inf
        ti.linalg.device_csr_scale(*a, values, status, extent=extent, column_scale=right)
        _check(status, values, [0] * 6, 4)
        np.testing.assert_array_equal(a[2].to_numpy(), [1, 4, -1, 2, 3, np.nan])

        prior = _array([7], ti.i32)
        a[0][2] = -100
        for code in (5, 2, 1, 0):
            diagonal.fill(77)
            ti.linalg.device_csr_diagonal(*a, diagonal, status, extent=extent, upstream_status=prior)
            _check(status, diagonal, [0, 0, 0], code)
            prior.fill(0)
            if code == 2:
                extent.state[1] = 1
            if code == 1:
                extent.set(0)
                a[0].fill(0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_affine_and_residual():
    for dtype in (ti.f32, ti.f64):
        if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
            caps = ti.lang.impl.get_runtime().prog.get_device_caps()
            if not (caps.get("spirv_has_int64") and caps.get("spirv_has_float64")):
                continue
        a, extent, status = _matrix(dtype)
        x = _array([2, 10, -1], dtype)
        rhs = _array([8, 1, -2], dtype)
        out = _array([4, -1, 3], dtype)
        ti.linalg.device_csr_matvec(*a, x, out, status, extent=extent, alpha=-2, beta=0.5)
        _check(status, out, [-8, -0.5, -0.5])
        out.fill(np.nan)
        ti.linalg.device_csr_matvec(*a, x, out, status, extent=extent, beta=-1)
        _check(status, out, [0, 0, 0], 4)
        out.fill(np.nan)
        ti.linalg.device_csr_matvec(*a, x, out, status, extent=extent, alpha=0.5, beta=0)
        _check(status, out, [2.5, 0, 0.5])
        ti.linalg.device_csr_matvec(*a, x, out, status, extent=extent, alpha=0, beta=2)
        _check(status, out, [5, 0, 1])
        out.fill(np.nan)
        ti.linalg.device_csr_matvec(*a, x, out, status, extent=extent, beta=0)
        _check(status, out, [5, 0, 1])
        prior = _array([10], ti.i32)
        for upstream, code in ((None, 0), (prior, 5), (prior, 4), (prior, 0)):
            ti.linalg.device_csr_residual(*a, x, rhs, out, status, extent=extent, upstream_status=upstream)
            _check(status, out, [3, 1, -3] if not code else [0] * 3, code)
            if code == 5:
                prior.fill(0)
                rhs[1] = np.inf
            if code == 4:
                rhs[1] = 1
        np.testing.assert_array_equal(rhs.to_numpy(), [8, 1, -2])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_csr_transform_contract():
    a, extent, status = _matrix(ti.f32)
    x = ti.ndarray(ti.f32, 3)
    out = ti.ndarray(ti.f32, 3)
    with pytest.raises(ValueError, match="alias"):
        ti.linalg.device_csr_scale(*a, a[2], status, extent=extent, row_scale=x)
    with pytest.raises(ValueError, match="alias"):
        ti.linalg.device_csr_residual(*a, x, out, out, status, extent=extent)
    with pytest.raises(ValueError, match="row_scale"):
        ti.linalg.device_csr_scale(*a, a[2], status, extent=extent)
    with pytest.raises(ValueError, match="column"):
        ti.linalg.device_csr_scale(*a, ti.ndarray(ti.f32, 6), status, extent=extent, column_scale=x, cols=4)
    with pytest.raises(ValueError, match="length"):
        ti.linalg.device_csr_diagonal(*a, ti.ndarray(ti.f32, 1), status, extent=extent)
    with pytest.raises(TypeError, match="delta"):
        ti.linalg.device_csr_add_diagonal(*a, None, out, status, extent=extent)
    for name in ("alpha", "beta"):
        for bad in (np.nan, np.inf, 1e-50, 1e-40, True):
            with pytest.raises((TypeError, ValueError), match=name):
                ti.linalg.device_csr_matvec(*a, x, out, status, extent=extent, **{name: bad})


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_parallel_row_failure_recovery():
    # Include one partial group, repeated columns and a late numerical failure.
    n = 257
    offsets = _array(np.arange(n + 1) * 2, ti.i32)
    columns = _array(np.repeat(np.arange(n), 2), ti.i32)
    values = _array(np.tile([1, 2], n))
    extent = ti.DeviceExtent(2 * n)
    extent.set(2 * n)
    status, prior = ti.ndarray(ti.i32, 1), _array([0], ti.i32)
    x, rhs, out = _array(np.arange(n)), _array(np.ones(n)), ti.ndarray(ti.f32, n)
    args = offsets, columns, values, x
    expected = 3 * np.arange(n)
    builder = ti.graph.GraphBuilder()
    builder.device_csr_matvec(*args, out, status, extent=extent, upstream_status=prior)
    with closing(builder.compile()) as graph:
        bound = graph.bind({})
        for code in (0, 4, 3, 5, 0):
            prior[0] = int(code == 5)
            columns[2 * n - 1] = n if code in (3, 5) else n - 1
            values[2 * n - 1] = np.inf if code == 4 else 2
            graph.submit(bound).wait()
            _check(status, out, np.zeros(n) if code else expected, code)
            out.fill(2)
            ti.linalg.device_csr_matvec(*args, out, status, extent=extent, alpha=2, beta=-1, upstream_status=prior)
            _check(status, out, np.zeros(n) if code else 2 * expected - 2, code)
            ti.linalg.device_csr_residual(*args, rhs, out, status, extent=extent, upstream_status=prior)
            _check(status, out, np.zeros(n) if code else 1 - expected, code)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_csr_forward_reuses_parallel_checks_across_sizes():
    runtime = ti.lang.impl.get_runtime()
    status = ti.ndarray(ti.i32, 1)
    for rows, capacity in ((2048, 524288), (4097, 524289), (2049, 524291)):
        # Vary all three dimensions, including the invalid inactive tail.
        extent = ti.DeviceExtent(capacity).set(rows)
        offsets = _array(np.arange(rows + 1), ti.i32)
        columns = _array(np.pad(np.arange(rows), (0, capacity - rows), constant_values=-1), ti.i32)
        values = _array(np.pad(np.full(rows, 2.0), (0, capacity - rows), constant_values=np.nan))
        args = offsets, columns, values, _array(np.arange(rows))
        rhs = _array(np.full(rows, 7))
        out = _array(np.full(rows, 4))
        expected = 2 * np.arange(rows)
        before = runtime.get_num_compiled_functions()
        ti.linalg.device_csr_matvec(*args, out, status, extent=extent, alpha=-2, beta=0.5)
        _check(status, out, 2 - 2 * expected)
        ti.linalg.device_csr_residual(*args, rhs, out, status, extent=extent)
        _check(status, out, 7 - expected)
        ti.linalg.device_csr_matvec(*args, out, status, extent=extent)
        _check(status, out, expected)
        if rows != 2048:
            assert runtime.get_num_compiled_functions() == before


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_csr_transform_reuses_kernels_across_sizes():
    # Rectangular scale and square transforms share validation, never a stale bound.
    runtime = ti.lang.impl.get_runtime()
    status = ti.ndarray(ti.i32, 1)
    upstream = _array([0], ti.i32)
    # Warm both scheduling modes and revisit the small size after a large one.
    for n, tail in ((3, 2), (257, 1), (4097, 1), (8192, 3), (1, 5), (127, 0)):
        extent = ti.DeviceExtent(n + tail)
        extent.set(n)
        offsets = _array(np.arange(n + 1), ti.i32)
        columns = _array(np.r_[np.arange(n), np.full(tail, -1)], ti.i32)
        values = _array(np.r_[np.arange(1, n + 1), np.full(tail, np.nan)])
        matrix = offsets, columns, values
        delta = _array(np.full(n, 2))
        diag = ti.ndarray(ti.f32, n)
        out = ti.ndarray(ti.f32, n + tail)
        args = dict(extent=extent, upstream_status=upstream)
        expected = np.arange(1, n + 1)
        before = runtime.get_num_compiled_functions()
        ti.linalg.device_csr_diagonal(*matrix, diag, status, **args)
        _check(status, diag, expected)
        ti.linalg.device_csr_add_diagonal(*matrix, delta, out, status, **args)
        _check(status, out, np.pad(expected + 2, (0, tail)))
        columns[n - 1] = n + 1
        for width, prior, code in ((n + 2, 0, 0), (n, 0, 3), (n, 7, 5), (n + 2, 0, 0)):
            upstream[0] = prior
            ti.linalg.device_csr_scale(*matrix, out, status, row_scale=delta, cols=width, **args)
            _check(status, out, np.zeros(n + tail) if code else np.pad(expected * 2, (0, tail)), code)
        if n != 3 and not (ti.cfg.arch == ti.cpu and n == 4097):
            assert runtime.get_num_compiled_functions() == before
