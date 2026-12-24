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
            z = ti.Vector([x[i, 0], x[i, 1]])
            root = ti.math.csqrt(z)
            power = ti.math.cpow(z, 0.5)
            out[i, 0], out[i, 1] = root[0], root[1]
            out[i, 2], out[i, 3] = power[0], power[1]

    real = (-16, -4, -1, -0.25, 0.25, 1, 4, 16)
    values = [(x, y) for x in real for y in (0.0, -0.0, 0.125, -0.125)]
    values += [(x, y) for x in (0.0, -0.0) for y in (0.0, -0.0)]
    inputs = np.asarray(values, dtype=host)
    out = np.empty((len(inputs), 4), dtype=host)
    evaluate(inputs, out)
    roots = [cmath.sqrt(complex(x, y)) for x, y in inputs]
    expected = np.array([(w.real, w.imag) for w in roots], dtype=host)
    for pair in (out[:, :2], out[:, 2:]):
        np.testing.assert_allclose(pair, expected, rtol=8 * np.finfo(host).eps, atol=0)
        np.testing.assert_array_equal(np.signbit(pair), np.signbit(expected))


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
def test_cpow_dynamic_scale_and_literal_powers():
    @ti.kernel
    def evaluate(x: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 3)):
        for i in range(x.shape[0]):
            z = ti.Vector([x[i, 0], x[i, 1]])
            dyn = ti.math.cpow(z, x[i, 2])
            identity = ti.math.cpow(z, 1)
            root = ti.math.cpow(z, 0.5)
            inverse = ti.math.cpow(z, -1)
            for j in ti.static(range(2)):
                out[i, 0, j], out[i, 1, j] = dyn[j], identity[j]
                out[i, 2, j], out[i, 3, j] = root[j], inverse[j]

    scales = [2.**k for k in (*range(-120, 120, 10), -64, -63, -62, 62, 63, 64)]
    x = np.array([(s, t, n) for s in scales for t in (0., s) for n in (1., 0.5, -1., 0.75)], np.float32)
    x = np.vstack((x, np.array([[-4, 0., 0.5], [-4, -0., 0.5]], np.float32)))
    out = np.empty((len(x), 4, 2), np.float32)
    evaluate(x, out)
    np.testing.assert_array_equal(out[:, 1], x[:, :2])
    for (a, b, n), row in zip(x, out):
        z = complex(a, b)
        for pair, ref in zip(row, (z**float(n), z, cmath.sqrt(z), 1 / z)):
            assert abs(complex(*pair) - ref) <= 1e-5 * abs(ref)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_cpow_component_variable_exponent():
    from tests.python.aot.components.test_aot_component_dense import _DenseModel, _environment

    @ti.data_oriented
    class Model(_DenseModel):
        @ti.kernel
        def evaluate(self, n: ti.f32):
            z = ti.Vector([ti.cast(self.x[0], ti.i32), 1])
            a, b = ti.math.cpow(z, n), ti.math.cpow(z, 0.5)
            self.m[0] = ti.Matrix([[a[0], a[1]], [b[0], b[1]]])
            self.y[0] = ti.math.cpow(z, self.gravity[0])[0]

    model, env = Model(1, 1), _environment()
    code = env.compile(model.evaluate, 1.)
    for exponent in (1., 0.5, -1., 0.75):
        model.gravity = ti.Vector([exponent, 0., 0.])
        assert env.compile(model.evaluate, exponent) is code
        code.run(env, model, exponent)
        values = model.m.to_numpy()[0]
        np.testing.assert_allclose(model.y[0], values[0, 0], rtol=1e-5)
        for pair, n in zip(values, (exponent, 0.5)):
            assert abs(complex(*pair) - (-11 + 1j)**n) <= 1e-5 * 11**n


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_cpow_origin_derivatives():
    x = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=6, needs_grad=True, needs_dual=True)

    @ti.kernel
    def evaluate(n: ti.f32):
        z = ti.Vector([x[None], 0.])
        y[0] = ti.math.cpow(z, 1)[0]
        y[1] = ti.math.cpow(ti.Vector([0., x[None]]), 1.)[1]
        y[2] = ti.math.cpow(z, 2)[0]
        y[3] = ti.math.cpow(z, n)[0]
        axis = ti.Vector([1., x[None]])
        y[4] = ti.math.cpow(axis, n)[1]
        y[5] = ti.math.clog(axis)[1]

    for n in (1., 2.):
        expected = [1, 1, 0, int(n == 1), n, 1]
        for i, deriv in enumerate(expected):
            x.grad[None] = 0
            y.grad.fill(0)
            y.grad[i] = 1
            evaluate.grad(n)
            assert x.grad[None] == deriv
        with ti.ad.FwdMode(loss=y, param=x):
            evaluate(n)
        np.testing.assert_array_equal(y.dual.to_numpy(), expected)

    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def objective():
        loss[None] = 0.5 * (ti.math.cpow(ti.Vector([x[None], 0.]), 1)[0] - 0.25)**2

    with ti.ad.Tape(loss=loss):
        objective()
    assert x.grad[None] == -0.25
    x[None] -= 0.5 * x.grad[None]
    objective()
    assert loss[None] == 0.0078125


@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_csqrt_smooth_derivatives(dt):
    x = ti.field(dt, shape=(), needs_grad=True, needs_dual=True)
    y = ti.field(dt, shape=6, needs_grad=True, needs_dual=True)

    @ti.kernel
    def evaluate():
        t = x[None]
        a = ti.math.csqrt(ti.Vector([dt(1.), t]))
        b = ti.math.csqrt(ti.Vector([t, dt(1.)]))
        c = ti.math.csqrt(ti.Vector([t, dt(-1.)]))
        y[0], y[1], y[2], y[3], y[4], y[5] = a[0], a[1], b[0], b[1], c[0], c[1]

    tol = 1e-6 if dt == ti.f32 else 1e-13
    for t in (-1., -.25, 0., .25, 1.):
        x[None] = t
        expected = []
        for z, dz in ((complex(1, t), 1j), (complex(t, 1), 1), (complex(t, -1), 1)):
            d = dz / (2 * cmath.sqrt(z))
            expected.extend([d.real, d.imag])
        with ti.ad.FwdMode(loss=y, param=x):
            evaluate()
        np.testing.assert_allclose(y.dual.to_numpy(), expected, rtol=tol, atol=tol)
        for i, deriv in enumerate(expected):
            x.grad[None] = 0
            y.grad.fill(0)
            y.grad[i] = 1
            evaluate.grad()
            np.testing.assert_allclose(x.grad[None], deriv, rtol=tol, atol=tol)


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
