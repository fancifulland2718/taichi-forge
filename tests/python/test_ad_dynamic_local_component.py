import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_reverse_dynamic_local_add():
    x = ti.field(ti.f32, shape=2, needs_grad=True)
    y = ti.field(ti.f32, shape=2, needs_grad=True)

    @ti.kernel
    def evaluate():
        for i in range(2):
            a = x[i]
            v = ti.Vector([a, 2 * a])
            v[i] += 3 * a
            y[i] = v[0] + 2 * v[1]

    x.fill(1)
    evaluate()
    y.grad.fill(1)
    evaluate.grad()
    np.testing.assert_array_equal(y.to_numpy(), [8, 11])
    np.testing.assert_array_equal(x.grad.to_numpy(), [8, 11])


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("update", ["add", "multiply", "swap"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_reverse_dynamic_component_history(dtype, matrix, update):
    x = ti.field(dtype, shape=4, needs_grad=True)
    y = ti.field(dtype, shape=4, needs_grad=True)

    @ti.kernel
    def evaluate():
        for i in x:
            a = x[i]
            j = (i + 1) % 4
            if ti.static(matrix):
                m = ti.Matrix([[a, 2 * a], [3 * a, 4 * a]])
                if ti.static(update == "add"):
                    m[i // 2, i % 2] += 3 * a
                elif ti.static(update == "multiply"):
                    m[i // 2, i % 2] *= a
                else:
                    saved = m[i // 2, i % 2]
                    m[i // 2, i % 2] = m[j // 2, j % 2]
                    m[j // 2, j % 2] = saved
                y[i] = m[0, 0] - m[0, 1] + 2 * m[1, 0] - 3 * m[1, 1]
            else:
                v = ti.Vector([a, 2 * a, 3 * a, 4 * a])
                if ti.static(update == "add"):
                    v[i] += 3 * a
                elif ti.static(update == "multiply"):
                    v[i] *= a
                else:
                    saved = v[i]
                    v[i] = v[j]
                    v[j] = saved
                y[i] = v[0] - v[1] + 2 * v[2] - 3 * v[3]

    fp = np.float32 if dtype == ti.f32 else np.float64
    data = np.array([-1.0, 0.5, 0.0, 2.0], dtype=fp)
    seed = np.array([2.0, -1.0, 3.0, 0.5], dtype=fp)
    x.from_numpy(data)
    evaluate()
    y.grad.from_numpy(seed)
    evaluate.grad()

    weights = np.array([1.0, -1.0, 2.0, -3.0])
    expected = []
    for i, a in enumerate(data.astype(complex) + 1e-20j):
        lanes = a * np.arange(1, 5)
        j = (i + 1) % 4
        if update == "add":
            lanes[i] += 3 * a
        elif update == "multiply":
            lanes[i] *= a
        else:
            lanes[i], lanes[j] = lanes[j], lanes[i]
        expected.append(lanes @ weights)
    np.testing.assert_allclose(y.to_numpy(), np.real(expected), rtol=0, atol=1e-6)
    np.testing.assert_allclose(x.grad.to_numpy(), seed * np.imag(expected) / 1e-20, rtol=0, atol=1e-6)
