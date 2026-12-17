import cmath

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("dtype,host", [(ti.f32, np.float32), (ti.f64, np.float64)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_csqrt_signed_zeros_and_branch_cut(dtype, host):
    @ti.kernel
    def evaluate(x: ti.types.ndarray(dtype, 2), out: ti.types.ndarray(dtype, 2)):
        for i in range(x.shape[0]):
            root = ti.math.csqrt(ti.Vector([x[i, 0], x[i, 1]]))
            out[i, 0], out[i, 1] = root[0], root[1]

    real = (-16, -4, -1, -0.25, 0.25, 1, 4, 16)
    values = [(x, y) for x in real for y in (0.0, -0.0, 0.125, -0.125)]
    values += [(x, y) for x in (0.0, -0.0) for y in (0.0, -0.0)]
    inputs = np.asarray(values, dtype=host)
    out = np.empty_like(inputs)
    evaluate(inputs, out)
    roots = [cmath.sqrt(complex(x, y)) for x, y in inputs]
    expected = np.array([(w.real, w.imag) for w in roots], dtype=host)
    np.testing.assert_allclose(out, expected, rtol=8 * np.finfo(host).eps, atol=0)
    np.testing.assert_array_equal(np.signbit(out), np.signbit(expected))


@pytest.mark.parametrize("dtype,host", [(ti.f32, np.float32), (ti.f64, np.float64)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_scaled_complex_arithmetic(dtype, host):
    # Vulkan has no FP64 log or atan2. The algebraic operations do not need them.
    with_log = dtype == ti.f32 or ti.cfg.arch != ti.vulkan

    @ti.kernel
    def evaluate(x: ti.types.ndarray(dtype, 2), out: ti.types.ndarray(dtype, 3)):
        for i in range(x.shape[0]):
            z = ti.Vector([x[i, 0], x[i, 1]])
            root, quotient, inv = ti.math.csqrt(z), ti.math.cdiv(z, z), ti.math.cinv(z)
            for j in ti.static(range(2)):
                out[i, 0, j], out[i, 1, j], out[i, 2, j] = root[j], quotient[j], inv[j]
            if ti.static(with_log):
                log = ti.math.clog(z)
                out[i, 3, 0], out[i, 3, 1] = log[0], log[1]

    scales = [1.0, 0.5, 0.25, 1e-10, 1e-18, 1e-20, 1e-25, 1e-30, 1e10, 1e18, 1e20, 1e30]
    if dtype == ti.f64:
        scales += [1e-200, 1e200]
    values = [(s, s) for s in scales]
    values += [(1, 0), (0, 1), (-1, 0), (-1, -0.0), (-1, 1e-7), (-1, -1e-7), (1e-30, -1e30), (-1e30, 1e-20)]
    x = np.asarray(values, dtype=host)
    out = np.empty((len(x), 4 if with_log else 3, 2), host)
    evaluate(x, out)
    assert np.isfinite(out).all()
    rtol = 5e-6 if dtype == ti.f32 else 1e-13
    for xy, row in zip(x, out):
        z = complex(*xy)
        expected = [cmath.sqrt(z), 1 + 0j, 1 / z]
        if with_log:
            expected.append(cmath.log(z))
        for pair, value in zip(row, expected):
            assert abs(complex(*pair) - value) <= rtol * max(abs(value), 1e-300)
    # The small real root is representable even when the component ratio underflows.
    np.testing.assert_allclose(out[-1, 0, 0], cmath.sqrt(complex(*x[-1])).real, rtol=rtol)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_complex_division_unequal_operands_and_zero():
    @ti.kernel
    def evaluate(x: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 2)):
        for i in range(x.shape[0]):
            a = ti.math.vec2(x[i, 0], x[i, 1])
            b = ti.math.vec2(x[i, 2], x[i, 3])
            q = ti.math.cdiv(a, b)
            out[i, 0], out[i, 1] = q[0], q[1]
            if i == 0:
                root = ti.math.csqrt(a)
                out[i, 2], out[i, 3] = root[0], root[1]

    pairs = np.array([
        [0, 0, -4, 2],
        [1e30, -1e30, 1e30, 1e30],
        [-1e-30, 1e-30, 2e-30, 1e-30],
        [3e38, 0, 0.75, -0.75],
        [1e-20, -1e-20, 0, 1e10],
        [1e10, 1e-10, 1e-30, 1e-20],
    ], dtype=np.float32)
    out = np.empty_like(pairs)
    evaluate(pairs, out)
    np.testing.assert_array_equal(out[0], 0.0)
    for (x, y, u, v), (a, b) in zip(pairs, out[:, :2]):
        expected = complex(x, y) / complex(u, v)
        assert abs(complex(a, b) - expected) <= 2e-6 * abs(expected)
