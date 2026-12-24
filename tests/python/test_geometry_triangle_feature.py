from itertools import permutations
from pathlib import Path
from runpy import run_path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._core.integer import _ints, _triangle, _units
from taichi_forge.geometry._queries.triangle_feature import triangle_feature
from taichi_forge.geometry.experimental import sliding

from tests import test_utils


demo = run_path(str(Path(ti.__file__).parent / "examples/features/closed_triangle.py"))
sample = demo["sample"]
material_frame = demo["material_frame"]
material_jvp = demo["material_jvp"]
material_vjp = demo["material_vjp"]
TRI = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)


def reference(p, tri):
    # Independent integer projection compares rational segment distances.
    data = np.vstack((p, tri))
    _, _, den, w, _ = _triangle(*_ints(data, _units(data)))
    return np.array([n / den for n in w])


@test_utils.test(arch=ti.cpu)
def test_local_indices_and_nearby_interiors():
    u, v = [-15, 15, 0], [12, -9, 0]
    shared = [-6, 7, 1]
    eps = 2.0**-26
    folded = [0.5, eps, eps]
    # At the exact shared edge, one f32 implementation gives a spurious
    # 2**-24. The two true face weights on the right-angle fold are 2**-27.
    cases = [
        (shared, [[2, 2, 0], u, v], 1),
        (shared, [v, u, [-5, 4, 0]], 1),
        (folded, TRI, 2),
        (folded, [TRI[1], TRI[0], [0, 0, 2]], 2),
        ([0.5, -0.25, 1], TRI, 1),
        ([-0.5, -0.25, 1], TRI, 0),
        ([0, 0, 1], TRI, 0),
    ]
    for p, tri, feature in cases:
        for order in permutations(range(3)):
            x = np.array(tri)[list(order)]
            w = reference(p, x)
            assert np.count_nonzero(w) == feature + 1
            index = (np.argmax(w), np.argmin(w), -1)[feature]
            h = sample(p, *x)
            assert (h.hull, h.feature, h.index, h.unique) == (2, feature, index, 1)
            np.testing.assert_allclose(h.point, w @ x, rtol=0, atol=1e-14)

    # Off the exact grid and below the sign filter. Never snap to an edge.
    h = sample([0.5, 2.0**-56, 1], *TRI)
    assert (h.hull, h.feature, h.index, h.unique) == (-1, -1, -1, -1)


@test_utils.test(arch=ti.cpu)
def test_degenerate_weight_uniqueness():
    a, b = TRI[:2]
    for x, tri, hull, feature, sole in [
        (1, [a, b / 2, b], 1, 1, None),
        (3, [a, b / 2, b], 1, 0, 2),
        (-1, [a, a, b], 1, 0, None),
        (3, [a, a, b], 1, 0, 2),
        (1 / 3, [a, a, a], 0, 0, None),
    ]:
        for order in permutations(range(3)):
            t = np.array(tri)[list(order)]
            h = sample([x, 0, 1], *t)
            index = order.index(sole) if sole is not None else -1
            assert (h.hull, h.feature, h.index, h.unique) == (hull, feature, index, int(sole is not None))
            np.testing.assert_array_equal(np.array(h.weights) @ t, h.point)


@test_utils.test(arch=ti.cpu, fast_math=False)
def test_nearest_material_point():
    result = ti.types.struct(status=ti.i32, rate=ti.math.vec3, dp=ti.math.vec3, dx=ti.math.mat3)

    @ti.kernel
    def products(
        p: ti.math.vec3,
        x: ti.math.mat3,
        dp: ti.math.vec3,
        dx: ti.math.mat3,
        rest: ti.math.mat3,
        seed: ti.math.vec3,
        selected: ti.i32,
    ) -> result:
        a, b, c = x[0, :], x[1, :], x[2, :]
        stamp = ti.math.ivec4(0)
        hit = ti.geometry.closest_point_triangle(p, a, b, c)
        local = triangle_feature(p, a, b, c)
        frame = material_frame(a, b, c, hit, local, stamp, selected)
        j = material_jvp(frame, stamp, rest, dx, dp)
        g = material_vjp(frame, stamp, rest, seed)
        assert j.status == g.status
        return result(j.status, j.value, g.center, g.x)

    rest = np.array([[1, -2, 0], [0, 1, 3], [-1, 2, 1]], float)
    seed = np.array([0.75, -0.5, 1.25])
    rng = np.random.default_rng(75)
    step = 2.0**-16
    for pos in ([0.5, 0.25, 1], [0.5, -0.5, 1], [-0.5, -0.25, 1]):
        p = np.array(pos)
        for _ in range(3):
            rates = rng.normal(size=(4, 3)).astype("f").astype(float)
            dp, dx = rates[0], rates[1:]
            r = products(p, TRI, dp, dx, rest, seed, 1)
            assert r.status == sliding.OK
            plus = reference(p + step * dp, TRI + step * dx)
            minus = reference(p - step * dp, TRI - step * dx)
            fd = (plus - minus) @ rest / (2 * step)
            np.testing.assert_allclose(r.rate, fd, atol=2e-6, rtol=2e-6)
            pair = np.array(r.dp) @ dp + (np.array(r.dx) * dx).sum()
            np.testing.assert_allclose(seed @ np.array(r.rate), pair, atol=2e-6, rtol=2e-6)

    def status(p, tri=TRI, selected=1):
        return products(p, tri, np.zeros(3), np.zeros((3, 3)), rest, seed, selected).status

    assert status([0.5, 0, 1]) == sliding.TRANSITION
    assert status([0.5, 2.0**-26, 2.0**-26]) == sliding.ZERO_DISTANCE
    assert status([0.5, 0.25, 1], selected=0) == sliding.UNCERTAIN
    assert status([0.5, 0, 1], TRI * [1, 0, 1]) == sliding.UNCERTAIN
    assert status([0.5, 2.0**-56, 1]) == sliding.UNCERTAIN
