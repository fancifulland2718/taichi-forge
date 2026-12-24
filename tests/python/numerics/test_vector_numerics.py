"""Vector range and angle precision regressions."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("dtype,host,limit", [(ti.f32, np.float32, 80), (ti.f64, np.float64, 600)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_strict_vector_norm_range(dtype, host, limit):
    @ti.kernel
    def run(src: ti.types.ndarray(dtype, 1), result: ti.types.ndarray(dtype, 2)):
        for i in range(src.shape[0]):
            x = src[i]
            v = ti.Vector([3*x, -4*x, dtype(0.0)])
            result[i, 0] = v.norm()
            result[i, 1] = v.norm_inv()
            result[i, 2] = ti.math.length(v)
            result[i, 3] = v.normalized()[0]
            result[i, 4] = ti.math.normalize(v)[1]
            result[i, 5] = v.norm(4.0)
            result[i, 6] = v.normalized(2.0)[0]

    src = np.exp2([-limit, -limit // 2, -1, 0, 1, limit // 2, limit]).astype(host)
    result = np.empty((len(src), 7), host)
    run(src, result)
    x = src.astype(np.float64)
    y = np.full_like(x, 0.6)
    expected = np.column_stack([5*x, 0.2/x, 5*x, y, y-1.4, np.hypot(5*x, 2), (3*x)/(5*x+2)])
    np.testing.assert_allclose(result, expected, rtol=8*np.finfo(host).eps, atol=0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_angle_conversion_f64_constants():
    @ti.kernel
    def run(x: ti.f64) -> ti.types.vector(4, ti.f64):
        v = ti.Vector([x, -x])
        return ti.Vector([ti.math.degrees(x), ti.math.radians(x), ti.math.degrees(v)[1], ti.math.radians(v)[1]])

    for x in [1.0, 2.0**-32, np.pi]:
        y = run(x).to_numpy()
        ref = [x * (180 / np.pi), x * (np.pi / 180)]
        np.testing.assert_allclose(y, ref + [-v for v in ref], rtol=2e-15, atol=0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f64, fast_math=False, offline_cache=False)
def test_angle_literals_default_f64():
    @ti.kernel
    def run() -> ti.types.vector(2, ti.f64):
        return ti.Vector([ti.math.degrees(1.0), ti.math.radians(180.0)])

    np.testing.assert_allclose(run().to_numpy(), [180 / np.pi, np.pi], rtol=2e-15, atol=0)


@test_utils.test(arch=ti.cpu, fast_math=False, offline_cache=False)
def test_strict_norm_gradient():
    x = ti.Vector.field(3, ti.f32, shape=1, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def run():
        for i in x:
            loss[None] += x[i].norm()

    x[0] = [3, 4, 0]
    with ti.ad.Tape(loss=loss):
        run()
    np.testing.assert_allclose(x.grad[0].to_numpy(), [0.6, 0.8, 0.0], atol=1e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_component_strict_norm():
    from tests.python.aot.components.test_aot_component_dense import _DenseModel, _environment

    @ti.data_oriented
    class Model(_DenseModel):
        @ti.kernel
        def step(self, x: ti.f32):
            v = ti.Vector([3 * x, 4 * x])
            self.v[0] = ti.Vector([v.norm(), v.norm_inv(), ti.math.normalize(v)[1]])

    model, env = Model(3, 3), _environment()
    code = env.compile(model.step, 1.0)
    for x in (2.0**-80, 1.0, 2.0**80):
        code.run(env, model, x)
        np.testing.assert_allclose(model.v.to_numpy()[0], [5*x, 0.2/x, 0.8], rtol=1e-6, atol=0)
