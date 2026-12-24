import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_ad_loop_history(dtype):
    n = 257
    x = ti.field(dtype, shape=n, needs_grad=True)
    y = ti.field(dtype, shape=n, needs_grad=True)

    @ti.kernel
    def power(count: ti.template()):
        for i in x:
            u = x[i]
            for j in range(count):
                u = u * u
            y[i] = u

    values = np.resize([.25, .5, .75, 1.], n)
    x.from_numpy(values)
    for count in (1, 2, 3, 6):
        x.grad.fill(0.)
        power(count)
        y.grad.fill(1.)
        power.grad(count)
        exponent = 2**count
        # The last iteration can yield a subnormal forward value on f32.
        np.testing.assert_allclose(y.to_numpy(), values**exponent, rtol=1.e-6, atol=np.finfo("f").tiny)
        np.testing.assert_allclose(x.grad.to_numpy(), exponent * values**(exponent - 1), rtol=1.e-6)

    # Replay the same specialization with prior gradients and changing seeds.
    acc = np.resize([.125, -.25, .5, 1.], n)
    x.grad.from_numpy(acc)
    for seed in (-.5, 2., .25):
        power(2)
        y.grad.fill(seed)
        power.grad(2)
        acc += 4 * seed * values**3
        np.testing.assert_array_equal(x.grad.to_numpy(), acc)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_vector_ad_per_invocation_history():
    x = ti.Vector.field(2, ti.f32, shape=15, needs_grad=True)
    y = ti.field(ti.f32, shape=15, needs_grad=True)

    @ti.kernel
    def iterate():
        for i in x:
            u = x[i]
            for j in range(i % 5):
                u = u * u + 0.125
            y[i] = u[0] - u[1]

    v = np.linspace(-.6, .6, 30).reshape(15, 2)
    x.from_numpy(v)
    iterate()
    y.grad.fill(1.)
    iterate.grad()
    grad = np.tile([1., -1.], (15, 1))
    for i in range(15):
        for _ in range(i % 5):
            grad[i] *= 2 * v[i]
            v[i] = v[i]**2 + .125
    np.testing.assert_allclose(x.grad.to_numpy(), grad, atol=1.e-6, rtol=2.e-6)
