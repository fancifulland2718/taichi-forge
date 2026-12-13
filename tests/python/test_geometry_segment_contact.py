from itertools import product

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.examples.features.segment_contact import closest
from taichi_forge.geometry._queries import _double_rays
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@ti.kernel
def static_batch(x: ti.types.ndarray(ti.f32, 3), y: ti.types.ndarray(ti.f64, 2)):
    for i in range(x.shape[0]):
        p, q, r, s = [ti.Vector([x[i, j, k] for k in ti.static(range(3))]) for j in ti.static(range(4))]
        w = closest(p, q, r, s)
        y[i, 0], y[i, 1], y[i, 2] = w.u, w.v, w.distance
        y[i, 3], y[i, 4] = ti.cast(w.resolved, ti.f64), ti.cast(w.normal_valid, ti.f64)
        for k in ti.static(range(3)):
            y[i, k + 5], y[i, k + 8], y[i, k + 11] = w.first[k], w.second[k], w.normal[k]


def static_results(x):
    if not _double_rays():
        pytest.skip("the segment example requires f64 arithmetic")
    x = np.array(x, "f")
    y = np.empty((len(x), 14), "d")
    static_batch(x, y)
    return y


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_interior_witness():
    rows = []
    expected = []
    for power, swap, flip_a, flip_b in product((-33, -16, 0, 27), range(2), range(2), range(2)):
        scale = 2.0**power
        # Skew directions, with parameters 1/4 and 3/4 in the original order.
        a = np.array([[-1, -2, 0.25], [3, 6, 0.25]])
        b = np.array([[-3, 3, 0], [1, -1, 0]])
        a, b = a[::-1] if flip_a else a, b[::-1] if flip_b else b
        uv = [0.75 if flip_a else 0.25, 0.25 if flip_b else 0.75]
        rows.append(np.vstack((b, a) if swap else (a, b)) * scale)
        expected.append([*(uv[::-1] if swap else uv), 0.25 * scale, 1.0, 1.0])
    y = static_results(rows)
    np.testing.assert_allclose(y[:, :5], expected, atol=0, rtol=1.0e-12)
    np.testing.assert_allclose(y[:, 5:8] - y[:, 8:11], y[:, 2:3] * y[:, 11:], atol=1.0e-12, rtol=1.0e-12)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_limits():
    z = [0, 0, 0]
    a = [2, 0, 0]
    eps = 2.0**-26
    x = [
        [z, z, z, z],
        [z, z, a, a],
        [z, a, [0.5, 1, 0], [0.5, 1, 0]],
        [z, a, [1, 0, 0], [3, 0, 0]],
        [z, a, [1, 1, 0], [4, 1, 0]],
        [z, a, [0, -eps, 0.125], [2, 3 * eps, 0.125]],
        [z, a, [3, -1, 0], [3, 3, 0]],
        [z, a, [2, 0, 0], [2, 1, 0]],
    ]
    y = static_results(x)
    assert np.all((0 <= y[:, :2]) & (y[:, :2] <= 1))
    np.testing.assert_allclose(y[:, 2], [0, 2, 1, 0, 1, 0.125, 1, 0], atol=1.0e-14)
    np.testing.assert_allclose(y[5, :2], [0.25, 0.25], atol=1.0e-12)
    assert np.all(y[:, 3] == 1)
    np.testing.assert_array_equal(y[:, 4], y[:, 2] > 0)
    for (p, q, r, s), row in zip(np.array(x), y):
        u, v, d = row[:3]
        np.testing.assert_allclose(np.linalg.norm((1 - u) * p + u * q - (1 - v) * r - v * s), d, atol=1.0e-14)
    assert static_results([[z, a, z, [np.nan, 0, 0]]])[0, 3] == 0
