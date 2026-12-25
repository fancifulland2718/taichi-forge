from itertools import permutations
from pathlib import Path
from runpy import run_path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry.experimental import sliding

from tests import test_utils


sample = run_path(str(Path(ti.__file__).parent / "examples/features/closed_triangle.py"))["sample"]
TRI = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)


@test_utils.test(arch=ti.cpu)
def test_closed_features_and_permutations():
    # Unit sphere tangent at a face-interior point. Even the three closed
    # edges miss the sphere, so a corner or edge test alone cannot detect it.
    center = np.array([0.5, 0.5, 1])
    assert np.all(np.linalg.norm(TRI - center, axis=1) > 1)
    other = np.array([TRI[1], TRI[0], -TRI[2]])
    line = np.array([TRI[0], TRI[1] / 2, TRI[1]])
    point = np.tile([1, 2, 3], (3, 1))
    # The first two coordinates give a determinant of -2**-26.
    # Rounded f32 products alone can classify this as a segment.
    u = 2.0**-13
    thin = np.array([[0, 0, 0], [1 + u, 1, 0], [1, 1 - u, 0]])
    mid = (thin[1] + thin[2]) / 4
    cases = [
        (thin, mid + [0, 0, 1], mid, 2, 2, [0.5, 0.25, 0.25]),
        (TRI, center, [0.5, 0.5, 0], 2, 2, [0.5, 0.25, 0.25]),
        (TRI, [0.5, 0, 1], [0.5, 0, 0], 2, 1, [0.75, 0.25, 0]),
        (other, [0.5, 0, 1], [0.5, 0, 0], 2, 1, [0.25, 0.75, 0]),
        (TRI, [-1, -1, 1], [0, 0, 0], 2, 0, [1, 0, 0]),
        (line, [1, 0, 1], [1, 0, 0], 1, 1, None),
        (line, [3, 1, 0], [2, 0, 0], 1, 0, [0, 0, 1]),
        (point, [2, 1, 0], [1, 2, 3], 0, 0, None),
    ]
    for tri, p, expected, hull, feature, weights in cases:
        representations = set()
        for order in permutations(range(3)):
            x = tri[list(order)]
            h = sample(p, *x)
            w = np.array(h.weights)
            assert (h.hull, h.feature) == (hull, feature)
            assert w.min() >= 0 and w.sum() == 1
            np.testing.assert_array_equal(h.point, expected)
            np.testing.assert_array_equal(w @ x, expected)
            delta = np.subtract(p, expected)
            np.testing.assert_array_equal(h.delta, delta)
            assert h.distance_squared == delta @ delta
            representations.add(tuple(w[np.argsort(order)]))
        if weights is None:
            assert len(representations) > 1
        else:
            assert representations == {tuple(weights)}


@test_utils.test(arch=ti.cpu, fast_math=False)
def test_squared_distance_products_and_transitions():
    result = ti.types.struct(status=ti.i32, jvp=ti.f32, dp=ti.math.vec3, dx=ti.math.mat3)

    @ti.kernel
    def products(p: ti.math.vec3, x: ti.math.mat3, dp: ti.math.vec3, dx: ti.math.mat3, seed: ti.f32) -> result:
        a, b, c = x[0, :], x[1, :], x[2, :]
        hit = ti.geometry.closest_point_triangle(p, a, b, c)
        stamp = ti.math.ivec4(0)
        # contact_frame takes point minus center, the opposite of hit.delta.
        frame = sliding.contact_frame(a, b, c, hit.weights, -hit.delta, stamp, True)
        s = 2.0 * frame.length
        j = sliding.contact_jvp(frame, stamp, dx, dp, 0.0)
        zero = ti.math.vec3(0.0)
        g = sliding.contact_vjp(frame, stamp, zero, zero, zero, seed * s)
        return result(g.status, s * j.gap, g.center, g.x)

    @ti.kernel
    def value(p: ti.types.vector(3, ti.f64), x: ti.types.matrix(3, 3, ti.f64)) -> ti.f64:
        return ti.geometry.closest_point_triangle(p, x[0, :], x[1, :], x[2, :], precision="f64").distance_squared

    rng = np.random.default_rng(130)
    seed = -1.25
    step = 2.0**-16
    for pos in ([0.5, 0.25, 1], [0.5, -0.5, 1], [-0.5, -0.25, 1]):
        p = np.array(pos)
        hit = sample(p, *TRI)
        # Vary the query, each vertex independently, then all four together.
        v = rng.normal(size=(4, 3)).astype("f").astype(float)
        for direction in [*np.eye(4), np.ones(4)]:
            rates = v * direction[:, None]
            dp, dx = rates[0], rates[1:]
            r = products(p, TRI, dp, dx, seed)
            assert r.status == sliding.OK
            plus = value(p + step * dp, TRI + step * dx)
            minus = value(p - step * dp, TRI - step * dx)
            np.testing.assert_allclose(r.jvp, (plus - minus) / (2 * step), atol=2e-6, rtol=2e-6)
            pullback = np.vstack((r.dp, np.array(r.dx)))
            np.testing.assert_allclose(seed * r.jvp, (pullback * rates).sum(), atol=2e-6, rtol=2e-6)
            expected = 2 * seed * np.outer(np.r_[1, -np.array(hit.weights)], np.array(hit.delta))
            np.testing.assert_allclose(pullback, expected, atol=2e-6)

    def status(p, tri=TRI):
        return products(p, tri, np.zeros(3), np.zeros((3, 3)), seed).status

    # The derivative guard band must not change the value query's support.
    for y, dim in ((2.0**-18, 2), (0, 1), (-0.25, 1)):
        p = [0.5, y, 1]
        h = sample(p, *TRI)
        assert h.feature == dim and h.distance_squared == 1 + min(0, y) ** 2
        assert status(p) == (sliding.OK if y < 0 else sliding.TRANSITION)
    for x, dim in ((0.25, 1), (0, 0), (-0.25, 0)):
        p = [x, -0.25, 1]
        h = sample(p, *TRI)
        assert h.feature == dim and h.distance_squared == 1.0625 + min(0, x) ** 2
        assert status(p) == (sliding.TRANSITION if x == 0 else sliding.OK)
    assert status([0.5, 0.5, 0]) == sliding.ZERO_DISTANCE
    assert status([0.5, 0, 1], TRI * [1, 0, 1]) == sliding.THIN
