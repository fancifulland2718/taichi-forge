"""Explicit f64 must survive default f32. Strict mode tests include valid payloads near exponent limits."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils

_ARCH = dict(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)


@pytest.mark.parametrize("fp", [ti.f32, ti.f64])
@test_utils.test(**_ARCH)
def test_ordered_double_roots(fp):
    ti.init(arch=ti.lang.impl.current_cfg().arch, default_fp=fp, fast_math=False, offline_cache=False,
            enable_fallback=False)

    @ti.kernel
    def roots(a: ti.f64, b: ti.f64, c: ti.f64, d: ti.f64) -> ti.types.vector(2, ti.f64):
        x, y = ti.math.stable.quadratic(a, b, c, d)
        return ti.Vector([x, y])

    h = 2.0**-34
    for args, expected in (
        ((3, -2, 1, 1), [1/3, 1]),
        ((9, -3, 1, 0), [1/3, 1/3]),
        ((1, -1 - h/2, 1 + h, h*h/4), [1, 1 + h]),
        ((1, -1, 1 - 2.0**-52, 2.0**-52), [1 - 2.0**-26, 1 + 2.0**-26]),
        ((1, 0, 1, -1), [np.inf, np.inf]),
    ):
        np.testing.assert_allclose(roots(*args).to_numpy(), expected, rtol=4e-16, atol=0)


@test_utils.test(**_ARCH)
def test_double_quaternion_range():
    vec = ti.types.vector(4, ti.f64)

    @ti.kernel
    def check(q: vec) -> ti.types.vector(6, ti.f64):
        v, ok = ti.math.rotation.inverse(q)
        u, unit = ti.math.rotation.normalize(q)
        p = ti.math.rotation.mul(q, v)
        return ti.Vector([v[0], u[0], p[0], p[1], ti.cast(ok, ti.i32), ti.cast(unit, ti.i32)])

    for x in (2.0**-160, 2.0**160):
        np.testing.assert_array_equal(check([x, 0, 0, 0]).to_numpy(), [1/x, 1, 1, 0, 1, 1])
    np.testing.assert_allclose(check([1, 0.75, 0, 0]).to_numpy(), [0.64, 0.8, 1, 0, 1, 1], atol=2e-16, rtol=3e-16)
    np.testing.assert_array_equal(check([0, 0, 0, 0]).to_numpy(), [1, 1, 0, 0, 0, 0])
    assert check([np.inf, 0, 0, 0])[4] == 0

    @ti.kernel
    def rotated_y(q: vec) -> ti.f64:
        unit, _ = ti.math.rotation.normalize(q)
        return ti.math.rotation.rotate(unit, ti.Vector([0., 1., 0.], dt=ti.f64))[1]

    h = 2.0**-26
    expected = -h * (2 + h) / (1 + (1 + h)**2)
    np.testing.assert_allclose(rotated_y([1, 1 + h, 0, 0]), expected, atol=1.e-15, rtol=0)


@pytest.mark.parametrize("dt,default,threshold_exp", [
    (ti.f32, ti.f32, 12), (ti.f64, ti.f32, 26), (ti.f64, ti.f64, 26),
])
@test_utils.test(**_ARCH)
def test_equal_endpoint_norm_increments(dt, default, threshold_exp):
    ti.init(arch=ti.lang.impl.current_cfg().arch, default_fp=default, fast_math=False,
            offline_cache=False, enable_fallback=False)

    @ti.kernel
    def increments(h: dt, eps: dt) -> ti.types.vector(2, dt):
        p = ti.Vector([dt(1.), dt(0.)])
        across = ti.math.stable.smooth_increment(p, ti.Vector([dt(-2.), h]), eps)
        along = ti.math.stable.smooth_increment(p, ti.Vector([dt(0.), h]), eps)
        return ti.Vector([across.delta, along.delta])

    for epsilon in (0., 1.):
        for n in range(threshold_exp - 4, 30 if dt == ti.f32 else 53):
            h = 2.0**-n
            s = 1 + epsilon**2
            expected = h*h / (np.sqrt(s + h*h) + np.sqrt(s))
            np.testing.assert_allclose(increments(h, epsilon).to_numpy(), expected,
                                       rtol=5e-7 if dt == ti.f32 else 1e-15, atol=0)


@pytest.mark.parametrize("dt,exponents", [(ti.f32, (80, 100)), (ti.f64, (560, 600))])
@test_utils.test(**_ARCH)
def test_scaled_orthogonal_step(dt, exponents):
    @ti.kernel
    def change(x: dt, dx: dt, dy: dt) -> ti.types.vector(7, dt):
        p, h = ti.Vector([x, dt(0.0)]), ti.Vector([dx, dy])
        norm, v = ti.math.stable.smooth_increment_with_norm(p, h, dt(0.0))
        w = ti.math.stable.smooth_increment(p, h, dt(0.0))
        return ti.Vector([norm, v.delta, v.linear, v.remainder, w.delta, w.remainder,
                          ti.cast(v.differentiable, ti.i32)])

    for n in exponents:
        m, tiny = 2.0**n, 2.0**(-n - 1)
        np.testing.assert_array_equal(change(m, 0, 1).to_numpy(), [m, tiny, 0, tiny, tiny, tiny, 1])
        np.testing.assert_array_equal(change(tiny, 1, 0).to_numpy(), [tiny, 1, 1, 0, 1, 0, 1])
    if dt == ti.f64:
        x = 2.0**-160
        np.testing.assert_array_equal(change(x, 1, 0).to_numpy(), [x, 1, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(change(0, 1, 0).to_numpy(), [0, 1, 0, 0, 1, 0, 0])
    eps = np.finfo(np.float64 if dt == ti.f64 else np.float32).eps
    parallel = change(.75, .25, 0).to_numpy()
    np.testing.assert_allclose(parallel[[0, 1, 2, 4, 6]], [.75, .25, .25, .25, 1], rtol=8*eps, atol=0)
    # A rounded normalization and projection can leave a few eps * |step|
    # in the orthogonal component. Only its square enters the remainder,
    # whose denominator for this step is 2 * |x + step| = 2.
    remainder = parallel[[3, 5]]
    assert np.all((0 <= remainder) & (remainder <= (4 * eps * .25)**2 / 2))
