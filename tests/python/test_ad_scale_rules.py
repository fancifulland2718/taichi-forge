"""First-order AD where the primal remains finite across scales."""

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _derivatives(run, x, y, count, *args):
    x.grad.fill(0)
    y.grad.fill(1)
    run(*args)
    run.grad(*args)
    reverse = x.grad.to_numpy()
    with ti.ad.FwdMode(loss=y, param=x, seed=[1.0] * count):
        run(*args)
    return reverse, y.dual.to_numpy()


@pytest.mark.parametrize("dtype,host,limit", [(ti.f32, np.float32, 80), (ti.f64, np.float64, 600)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_scaled_quotients(dtype, host, limit):
    if ti.cfg.arch == ti.vulkan and dtype == ti.f64:
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
            pytest.skip("Vulkan requires shaderFloat64")
    values = np.exp2([-limit, -1, 0, 1, limit]).astype(host)
    n = len(values)
    x = ti.field(dtype, shape=n, needs_grad=True, needs_dual=True)
    s = ti.field(dtype, shape=n)
    y = ti.field(dtype, shape=n, needs_grad=True, needs_dual=True)

    @ti.kernel
    def quotient(mode: ti.template()):
        for i in range(n):
            scaled = s[i] * x[i]
            if ti.static(mode == 0):
                y[i] = s[i] / scaled
            elif ti.static(mode == 1):
                y[i] = scaled / scaled
            elif ti.static(mode == 2):
                y[i] = x[i] / s[i]
            else:
                y[i] = s[i] / x[i]

    s.from_numpy(values)
    for mode, expected in enumerate((-1.0, 0.0, 1 / values, -1 / values)):
        if mode < 2:
            x.fill(1.0)
        else:
            x.from_numpy(values)
        for derivative in _derivatives(quotient, x, y, n, mode):
            np.testing.assert_array_equal(derivative, expected)
        np.testing.assert_array_equal(y.to_numpy(), 1.0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_scaled_atan2():
    values = np.exp2([-80, -2, 0, 3, 80]).astype(np.float32)
    n = len(values)
    x = ti.field(ti.f32, shape=n, needs_grad=True, needs_dual=True)
    s = ti.field(ti.f32, shape=n)
    y = ti.field(ti.f32, shape=n, needs_grad=True, needs_dual=True)

    @ti.kernel
    def angle():
        for i in range(n):
            y[i] = ti.atan2(s[i] * x[i], s[i])

    @ti.kernel
    def first():
        for i in range(n):
            y[i] = ti.atan2(x[i], s[i])

    @ti.kernel
    def second():
        for i in range(n):
            y[i] = ti.atan2(s[i], x[i])

    s.from_numpy(values)
    x.fill(1.0)
    for derivative in _derivatives(angle, x, y, n):
        np.testing.assert_array_equal(derivative, 0.5)
    x.from_numpy(values)
    for run, sign in ((first, 1), (second, -1)):
        for derivative in _derivatives(run, x, y, n):
            np.testing.assert_array_equal(derivative, sign * 0.5 / values)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_rounding_tangents():
    values = np.array([-2, -1.75, -0.5, -0.1, 0, 0.25, 0.5, 1, 1.25], np.float32)
    n = len(values)
    x = ti.field(ti.f32, shape=n, needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=n, needs_grad=True, needs_dual=True)

    @ti.kernel
    def steps():
        for i in range(n):
            y[i] = ti.floor(x[i]) + ti.ceil(x[i]) + ti.round(x[i])

    @ti.kernel
    def fract():
        for i in range(n):
            y[i] = ti.math.fract(x[i])

    x.from_numpy(values)
    for run, slope in ((steps, 0), (fract, 1)):
        for derivative in _derivatives(run, x, y, n):
            np.testing.assert_array_equal(derivative, slope)
