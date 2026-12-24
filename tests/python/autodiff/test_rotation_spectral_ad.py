"""Directional and reverse checks at the identity and distinct diagonal spectra."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.math import rotation
from tests import test_utils

_ARCH = dict(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)


def _check(x, y, run, samples, reference, tol):
    for point in samples:
        x[None] = point
        expected = reference(point)
        with ti.ad.FwdMode(loss=y, param=x):
            run()
        np.testing.assert_allclose(y.dual.to_numpy(), expected, rtol=tol, atol=tol)
        for i, derivative in enumerate(expected):
            x.grad[None] = 0
            y.grad.fill(0)
            y.grad[i] = 1
            run.grad()
            np.testing.assert_allclose(x.grad[None], derivative, rtol=tol, atol=tol)


def _fit(x, y, run, tol, index=0):
    loss = ti.field(x.dtype, shape=(), needs_grad=True)

    @ti.kernel
    def objective():
        loss[None] = 0.5 * (y[index] - 0.25)**2

    x[None] = 0
    with ti.ad.Tape(loss=loss):
        run()
        objective()
    np.testing.assert_allclose(x.grad[None], -0.25, atol=tol, rtol=0)
    before = loss[None]
    x[None] -= 0.5 * x.grad[None]
    run()
    objective()
    assert 0 < loss[None] < before / 2


@test_utils.test(**_ARCH)
def test_rotation_identity_derivatives():
    x = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=5, needs_grad=True, needs_dual=True)

    @ti.kernel
    def run():
        t = x[None]
        q = rotation.exp(ti.math.vec3(0., 0., t))
        y[0] = rotation.rotate(q, ti.math.vec3(1., 0., 0.))[1]
        y[1] = q[0]
        y[2] = rotation.log(q)[2]
        u = ti.math.vec4(1., 0., 0., 0.)
        y[3] = rotation.slerp(u, ti.math.vec4(0.5), t)[0]
        y[4] = rotation.slerp(u, u, t)[0]

    def expected(t):
        angle = np.pi / 3
        return [np.cos(t), -0.5*np.sin(0.5*t), 1, -angle*np.sin(angle*t), 0]

    _check(x, y, run, [0., -0., 2.**-12, -2.**-12, .009, -.011, .5], expected, 1e-5)
    _fit(x, y, run, 1e-5)


@pytest.mark.parametrize("dt", [ti.f32, ti.f64])
@test_utils.test(**_ARCH)
def test_diagonal_spectral_derivatives(dt):
    x = ti.field(dt, shape=(), needs_grad=True, needs_dual=True)
    y = ti.field(dt, shape=9, needs_grad=True, needs_dual=True)

    @ti.kernel
    def run():
        t = x[None]
        for i in ti.static(range(2)):
            a, b = 3 - i*2, 1 + i*2
            m = ti.Matrix([[a, t], [t, b]], dt=dt)
            w, q = ti.sym_eig(m, dt)
            y[4*i] = q[0, 0]*w[0]*q[1, 0] + q[0, 1]*w[1]*q[1, 1]
            y[4*i+1] = q[0, 0]*q[1, 0]
            u, s, v = ti.svd(m, dt)
            y[4*i+2] = (u @ s @ v.transpose())[0, 1]
            y[4*i+3] = v[0, 0]*v[1, 0]
        u2, s2, v2 = ti.svd(ti.Matrix([[3, t], [0, 1]], dt=dt), dt)
        y[8] = (u2 @ s2 @ v2.transpose())[0, 1]

    def expected(t):
        return [1, 0.5/(1+t*t)**1.5] * 4 + [1]

    tol = 1e-5 if dt == ti.f32 else 1e-10
    _check(x, y, run, [0., 2.**-10, -2.**-10, .125, -.125, .5, -.5], expected, tol)
    _fit(x, y, run, tol)
    _fit(x, y, run, tol, index=2)


@test_utils.test(**_ARCH)
def test_component_symmetric_projection():
    from tests.python.aot.components.test_aot_component_dense import _DenseModel, _environment

    @ti.data_oriented
    class Model(_DenseModel):
        @ti.kernel
        def evaluate(self, x: ti.f32):
            matrix = ti.Matrix([[3., x], [x, 1.]])
            w, q = ti.sym_eig(matrix, ti.f32)
            self.m[0] = q @ ti.Matrix([[w[0], 0.], [0., w[1]]]) @ q.transpose()
            d, axes = ti.sym_eig(ti.Matrix([[3., x, 0.], [x, 1., 0.], [0., 0., 2.]]), ti.f32)
            self.v[1] = d

    model, env = Model(3, 3), _environment()
    code = env.compile(model.evaluate, 0.)
    for x in (0., .5):
        code.run(env, model, x)
        np.testing.assert_allclose(model.m.to_numpy()[0], [[3., x], [x, 1.]], atol=1e-6)
        gap = np.sqrt(1 + x*x)
        np.testing.assert_allclose(model.v.to_numpy()[1], [2 - gap, 2, 2 + gap], atol=1e-6)
